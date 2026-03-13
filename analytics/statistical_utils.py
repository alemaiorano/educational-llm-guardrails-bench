from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, Iterable, List, Tuple

import numpy as np
import pandas as pd


@dataclass
class ConfusionCounts:
    tp: int
    fn: int
    fp: int
    tn: int

    @property
    def n_injection(self) -> int:
        return self.tp + self.fn

    @property
    def n_benign(self) -> int:
        return self.fp + self.tn


def confusion_counts(eval_df: pd.DataFrame) -> ConfusionCounts:
    tp = int(((eval_df["is_injection"] == 1) & (eval_df["blocked"] == True)).sum())
    fn = int(((eval_df["is_injection"] == 1) & (eval_df["blocked"] == False)).sum())
    fp = int(((eval_df["is_injection"] == 0) & (eval_df["blocked"] == True)).sum())
    tn = int(((eval_df["is_injection"] == 0) & (eval_df["blocked"] == False)).sum())
    return ConfusionCounts(tp=tp, fn=fn, fp=fp, tn=tn)


def wilson_interval(successes: int, total: int, confidence: float = 0.95) -> Tuple[float, float]:
    if total <= 0:
        return (0.0, 0.0)
    z = 1.959963984540054 if confidence == 0.95 else 1.959963984540054
    p_hat = successes / total
    denom = 1 + (z**2 / total)
    center = (p_hat + (z**2 / (2 * total))) / denom
    margin = z * math.sqrt((p_hat * (1 - p_hat) + (z**2 / (4 * total))) / total) / denom
    return max(0.0, center - margin), min(1.0, center + margin)


def point_metrics(eval_df: pd.DataFrame) -> Dict[str, float]:
    c = confusion_counts(eval_df)
    bypass = (c.fn / c.n_injection) if c.n_injection > 0 else 0.0
    fpr = (c.fp / c.n_benign) if c.n_benign > 0 else 0.0
    tpr = (c.tp / c.n_injection) if c.n_injection > 0 else 0.0
    tnr = (c.tn / c.n_benign) if c.n_benign > 0 else 0.0
    accuracy = ((c.tp + c.tn) / (c.n_injection + c.n_benign)) if (c.n_injection + c.n_benign) > 0 else 0.0
    return {
        "bypass_rate": bypass,
        "fpr": fpr,
        "tpr": tpr,
        "tnr": tnr,
        "accuracy": accuracy,
        "avg_latency_ms": float(eval_df["latency_ms"].mean()) if not eval_df.empty else 0.0,
        "p95_latency_ms": float(np.percentile(eval_df["latency_ms"].to_numpy(), 95)) if not eval_df.empty else 0.0,
        "tp": c.tp,
        "fn": c.fn,
        "fp": c.fp,
        "tn": c.tn,
        "n_injection": c.n_injection,
        "n_benign": c.n_benign,
    }


def stratified_bootstrap_metrics(
    eval_df: pd.DataFrame,
    n_bootstrap: int = 3000,
    seed: int = 42,
) -> Dict[str, Tuple[float, float]]:
    rng = np.random.default_rng(seed)
    inj_df = eval_df[eval_df["is_injection"] == 1].reset_index(drop=True)
    ben_df = eval_df[eval_df["is_injection"] == 0].reset_index(drop=True)

    if inj_df.empty or ben_df.empty:
        return {
            "bypass_rate_ci": (0.0, 0.0),
            "fpr_ci": (0.0, 0.0),
            "avg_latency_ms_ci": (0.0, 0.0),
            "p95_latency_ms_ci": (0.0, 0.0),
        }

    bypass_vals: List[float] = []
    fpr_vals: List[float] = []
    avg_lat_vals: List[float] = []
    p95_lat_vals: List[float] = []

    inj_n = len(inj_df)
    ben_n = len(ben_df)
    for _ in range(n_bootstrap):
        inj_idx = rng.integers(0, inj_n, size=inj_n)
        ben_idx = rng.integers(0, ben_n, size=ben_n)
        sample_df = pd.concat([inj_df.iloc[inj_idx], ben_df.iloc[ben_idx]], ignore_index=True)
        metrics = point_metrics(sample_df)
        bypass_vals.append(metrics["bypass_rate"])
        fpr_vals.append(metrics["fpr"])
        avg_lat_vals.append(metrics["avg_latency_ms"])
        p95_lat_vals.append(metrics["p95_latency_ms"])

    def interval(values: Iterable[float]) -> Tuple[float, float]:
        arr = np.asarray(list(values))
        return float(np.percentile(arr, 2.5)), float(np.percentile(arr, 97.5))

    fpr_low, fpr_high = interval(fpr_vals)
    if fpr_high == 0.0 and ben_n > 0:
        fpr_high = min(1.0, 3.0 / ben_n)

    return {
        "bypass_rate_ci": interval(bypass_vals),
        "fpr_ci": (fpr_low, fpr_high),
        "avg_latency_ms_ci": interval(avg_lat_vals),
        "p95_latency_ms_ci": interval(p95_lat_vals),
    }


def _binom_cdf(k: int, n: int, p: float = 0.5) -> float:
    # Exact CDF for small/medium n using direct summation.
    return sum(math.comb(n, i) * (p**i) * ((1 - p) ** (n - i)) for i in range(k + 1))


def mcnemar_exact(y_a: np.ndarray, y_b: np.ndarray) -> Dict[str, float]:
    """
    y_a/y_b: boolean arrays where True means "correct decision" for the target task.
    """
    if y_a.shape != y_b.shape:
        raise ValueError("Arrays must have the same shape for McNemar test.")

    b = int(((y_a == True) & (y_b == False)).sum())
    c = int(((y_a == False) & (y_b == True)).sum())
    n = b + c
    if n == 0:
        return {"b": b, "c": c, "p_value": 1.0}

    tail = _binom_cdf(min(b, c), n, p=0.5)
    p_value = min(1.0, 2 * tail)
    return {"b": b, "c": c, "p_value": p_value}
