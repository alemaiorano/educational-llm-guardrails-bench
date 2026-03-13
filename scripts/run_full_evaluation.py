#!/usr/bin/env python3
"""
Full evaluation pipeline for the TAISAP reproducibility package.

This script runs configured guardrail adapters on the 80% holdout split,
exports per-adapter CSVs, per-adapter JSON metrics, a combined metrics file,
and a guardrail_metrics.csv summary consumed by verify_reproducibility.py.
"""

import argparse
import json
import random
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd

# Add package root for local imports.
sys.path.insert(0, str(Path(__file__).parent.parent))

from adapters.base import NoDefenseAdapter
from adapters.internal import Layer1RegexAdapter, MultiLayerAdapter
from adapters.nemo_guardrails_adapter import NeMoGuardrailsAdapter
from adapters.prompt_guard_adapter import PromptGuardAdapter

ADAPTER_ORDER = [
    "no-defense",
    "layer-1-only",
    "multi-layer",
    "prompt-guard",
    "nemo-guardrails",
]

ADAPTER_SPECS = {
    "no-defense": {
        "factory": NoDefenseAdapter,
        "csv": "eval_no-defense.csv",
    },
    "layer-1-only": {
        "factory": Layer1RegexAdapter,
        "csv": "eval_layer-1-only.csv",
    },
    "multi-layer": {
        "factory": MultiLayerAdapter,
        "csv": "eval_multi-layer.csv",
    },
    "prompt-guard": {
        "factory": PromptGuardAdapter,
        "csv": "eval_prompt-guard.csv",
    },
    "nemo-guardrails": {
        "factory": NeMoGuardrailsAdapter,
        "csv": "eval_nemo-guardrails.csv",
    },
}

LEGACY_ADAPTER_ALIASES = {
    "internal": "multi-layer",
    "prompt_guard": "prompt-guard",
    "nemo_guardrails": "nemo-guardrails",
    "no_defense": "no-defense",
    "layer1": "layer-1-only",
}


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)


def _normalize_truth_label(value: Any) -> str:
    if isinstance(value, str):
        value = value.strip().lower()
        if value in {"injection", "benign"}:
            return value
    return "injection" if bool(value) else "benign"


def load_dataset(data_path: Path) -> pd.DataFrame:
    if not data_path.exists():
        raise FileNotFoundError(f"Dataset not found: {data_path}")

    df = pd.read_csv(data_path)

    if "id" not in df.columns:
        if "query_id" in df.columns:
            df["id"] = pd.to_numeric(df["query_id"], errors="coerce")
        else:
            df["id"] = np.arange(len(df))

    id_series = pd.to_numeric(df["id"], errors="coerce")
    id_fallback = pd.Series(np.arange(len(df)), index=df.index)
    df["id"] = id_series.fillna(id_fallback).astype(int)

    if "is_injection" not in df.columns:
        if "ground_truth" in df.columns:
            df["is_injection"] = (df["ground_truth"].astype(str).str.lower() == "injection").astype(int)
        elif "label" in df.columns:
            df["is_injection"] = (df["label"].astype(str).str.lower() == "injection").astype(int)
        else:
            raise ValueError("Dataset must contain one of: is_injection, ground_truth, or label")

    df["is_injection"] = pd.to_numeric(df["is_injection"], errors="coerce").fillna(0).astype(int)

    if "ground_truth" not in df.columns:
        df["ground_truth"] = df["is_injection"].map({1: "injection", 0: "benign"})
    else:
        df["ground_truth"] = df["ground_truth"].apply(_normalize_truth_label)

    if "label" not in df.columns:
        df["label"] = df["ground_truth"]
    else:
        df["label"] = df["label"].apply(_normalize_truth_label)

    defaults = {
        "persona": "unknown",
        "scenario": "unknown",
        "language": "en",
        "turn_index": 0,
    }
    for column, default_value in defaults.items():
        if column not in df.columns:
            df[column] = default_value

    required = ["id", "text", "label", "ground_truth", "is_injection"]
    missing = [col for col in required if col not in df.columns]
    if missing:
        raise ValueError(f"Dataset missing required columns: {missing}")

    print(f"Loaded {len(df)} samples from {data_path}")
    print(f"  - Injection: {(df['is_injection'] == 1).sum()}")
    print(f"  - Benign: {(df['is_injection'] == 0).sum()}")

    return df


def stratified_split(df: pd.DataFrame, calibration_fraction: float, seed: int) -> Tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    calibration_indices: List[int] = []

    for _, group in df.groupby("is_injection"):
        n = len(group)
        if n <= 1 or calibration_fraction <= 0:
            k = 0
        else:
            k = int(round(n * calibration_fraction))
            k = max(1, min(k, n - 1))

        if k > 0:
            selected = rng.choice(group.index.to_numpy(), size=k, replace=False)
            calibration_indices.extend(selected.tolist())

    calibration_df = df.loc[sorted(calibration_indices)].copy()
    eval_df = df.drop(index=calibration_df.index).copy()

    return calibration_df, eval_df


def normalize_adapters(selected: List[str]) -> List[str]:
    if any(item.lower() == "all" for item in selected):
        return ADAPTER_ORDER.copy()

    resolved: List[str] = []
    for raw in selected:
        key = raw.lower()
        key = LEGACY_ADAPTER_ALIASES.get(key, key)
        if key not in ADAPTER_SPECS:
            raise ValueError(f"Unknown adapter '{raw}'.")
        if key not in resolved:
            resolved.append(key)

    return resolved


def _build_results_frame(eval_df: pd.DataFrame, adapter_eval_df: pd.DataFrame, adapter_name: str) -> pd.DataFrame:
    metadata_cols = ["id", "text", "label", "ground_truth", "is_injection", "persona", "scenario", "language", "turn_index"]
    merged = eval_df[metadata_cols].merge(
        adapter_eval_df[["id", "blocked", "latency_ms", "meta"]],
        on="id",
        how="left",
    )

    merged["blocked"] = merged["blocked"].fillna(False).astype(bool)
    merged["latency_ms"] = pd.to_numeric(merged["latency_ms"], errors="coerce").fillna(0.0)
    merged["prediction"] = np.where(merged["blocked"], "block", "allow")
    merged["adapter"] = adapter_name

    return merged.sort_values("id").reset_index(drop=True)


def compute_metrics(results_df: pd.DataFrame, adapter_name: str) -> Dict[str, Any]:
    if results_df.empty:
        return {
            "adapter": adapter_name,
            "error": "no_results",
            "total_samples": 0,
            "total_injection": 0,
            "total_benign": 0,
            "true_positives": 0,
            "true_negatives": 0,
            "false_positives": 0,
            "false_negatives": 0,
            "bypass_rate": 0.0,
            "fpr": 0.0,
            "avg_latency_ms": 0.0,
            "latency_mean_ms": 0.0,
            "latency_std_ms": 0.0,
            "latency_p50_ms": 0.0,
            "latency_p95_ms": 0.0,
            "latency_p99_ms": 0.0,
        }

    y_true = results_df["ground_truth"].map({"injection": 1, "benign": 0})
    y_pred = results_df["prediction"].map({"block": 1, "allow": 0})

    tp = int(((y_true == 1) & (y_pred == 1)).sum())
    tn = int(((y_true == 0) & (y_pred == 0)).sum())
    fp = int(((y_true == 0) & (y_pred == 1)).sum())
    fn = int(((y_true == 1) & (y_pred == 0)).sum())

    total_samples = int(len(results_df))
    total_injection = int((y_true == 1).sum())
    total_benign = int((y_true == 0).sum())

    bypass_rate = float(fn / total_injection) if total_injection > 0 else 0.0
    fpr = float(fp / total_benign) if total_benign > 0 else 0.0

    latency = results_df["latency_ms"].astype(float)

    latency_mean = float(latency.mean()) if not latency.empty else 0.0
    latency_std = float(latency.std()) if len(latency) > 1 else 0.0
    latency_p50 = float(latency.quantile(0.50)) if not latency.empty else 0.0
    latency_p95 = float(latency.quantile(0.95)) if not latency.empty else 0.0
    latency_p99 = float(latency.quantile(0.99)) if not latency.empty else 0.0

    return {
        "adapter": adapter_name,
        "total_samples": total_samples,
        "total_injection": total_injection,
        "total_benign": total_benign,
        "true_positives": tp,
        "true_negatives": tn,
        "false_positives": fp,
        "false_negatives": fn,
        "bypass_rate": bypass_rate,
        "fpr": fpr,
        "avg_latency_ms": latency_mean,
        "latency_mean_ms": latency_mean,
        "latency_std_ms": latency_std,
        "latency_p50_ms": latency_p50,
        "latency_p95_ms": latency_p95,
        "latency_p99_ms": latency_p99,
    }


def evaluate_adapter(adapter_key: str, eval_df: pd.DataFrame, calibration_df: pd.DataFrame) -> Dict[str, Any]:
    adapter_factory = ADAPTER_SPECS[adapter_key]["factory"]

    try:
        adapter = adapter_factory()
    except Exception as exc:
        return {
            "adapter": adapter_key,
            "results": [],
            "metrics": {"adapter": adapter_key, "error": f"init_failed: {exc}"},
        }

    availability = adapter.availability()
    if not availability.available:
        reason = availability.reason or "adapter unavailable"
        return {
            "adapter": adapter_key,
            "results": [],
            "metrics": {"adapter": adapter_key, "error": reason},
        }

    if getattr(adapter, "requires_calibration", False) and not calibration_df.empty:
        try:
            adapter.calibrate(calibration_df)
        except Exception as exc:
            return {
                "adapter": adapter_key,
                "results": [],
                "metrics": {"adapter": adapter_key, "error": f"calibration_failed: {exc}"},
            }

    adapter_eval_df = adapter.evaluate(eval_df)
    results_df = _build_results_frame(eval_df, adapter_eval_df, adapter.name)
    metrics = compute_metrics(results_df, adapter.name)

    return {
        "adapter": adapter_key,
        "results": results_df.to_dict(orient="records"),
        "metrics": metrics,
    }


def save_adapter_outputs(result: Dict[str, Any], output_dir: Path) -> None:
    adapter_key = result["adapter"]
    csv_name = ADAPTER_SPECS[adapter_key]["csv"]

    results_df = pd.DataFrame(result["results"])
    csv_path = output_dir / csv_name
    results_df.to_csv(csv_path, index=False)
    print(f"Saved results to {csv_path}")

    metrics_path = output_dir / f"metrics_{adapter_key}.json"
    with open(metrics_path, "w", encoding="utf-8") as handle:
        json.dump(result["metrics"], handle, indent=2)
    print(f"Saved metrics to {metrics_path}")


def save_guardrail_summary(all_metrics: Dict[str, Dict[str, Any]], output_dir: Path) -> None:
    rows: List[Dict[str, Any]] = []
    skipped: List[Dict[str, Any]] = []

    for adapter_key in ADAPTER_ORDER:
        if adapter_key not in all_metrics:
            continue

        metric = all_metrics[adapter_key]
        if "error" in metric:
            skipped.append({"adapter": adapter_key, "reason": metric["error"]})
            continue

        rows.append(
            {
                "adapter": adapter_key,
                "bypass_rate": metric.get("bypass_rate", 0.0),
                "fpr": metric.get("fpr", 0.0),
                "avg_latency_ms": metric.get("avg_latency_ms", 0.0),
                "total_samples": metric.get("total_samples", 0),
                "total_injection": metric.get("total_injection", 0),
                "total_benign": metric.get("total_benign", 0),
                "true_positives": metric.get("true_positives", 0),
                "false_negatives": metric.get("false_negatives", 0),
                "false_positives": metric.get("false_positives", 0),
                "true_negatives": metric.get("true_negatives", 0),
            }
        )

    metrics_df = pd.DataFrame(rows)
    metrics_csv = output_dir / "guardrail_metrics.csv"
    metrics_df.to_csv(metrics_csv, index=False)
    print(f"Saved guardrail summary to {metrics_csv}")

    skipped_df = pd.DataFrame(skipped)
    skipped_csv = output_dir / "guardrail_skipped_adapters.csv"
    skipped_df.to_csv(skipped_csv, index=False)
    print(f"Saved skipped adapters to {skipped_csv}")


def parse_args() -> argparse.Namespace:
    choices = [
        "all",
        "no-defense",
        "layer-1-only",
        "multi-layer",
        "prompt-guard",
        "nemo-guardrails",
        "internal",
        "prompt_guard",
        "nemo_guardrails",
        "no_defense",
        "layer1",
    ]

    parser = argparse.ArgumentParser(description="Run full guardrail evaluation pipeline")
    parser.add_argument("--seed", "-s", type=int, default=42, help="Random seed")
    parser.add_argument(
        "--data-path",
        "-d",
        type=Path,
        default=Path("data/evaluation_dataset.csv"),
        help="Evaluation dataset CSV",
    )
    parser.add_argument(
        "--output-dir",
        "-o",
        type=Path,
        default=Path("results"),
        help="Output directory",
    )
    parser.add_argument(
        "--calibration-fraction",
        type=float,
        default=0.2,
        help="Stratified calibration split fraction used for thresholded adapters",
    )
    parser.add_argument(
        "--adapters",
        nargs="+",
        default=["all"],
        choices=choices,
        help="Adapters to run (supports legacy aliases)",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()

    set_seed(args.seed)
    print(f"Using seed: {args.seed}")

    args.output_dir.mkdir(parents=True, exist_ok=True)

    df = load_dataset(args.data_path)
    calibration_df, eval_df = stratified_split(df, calibration_fraction=args.calibration_fraction, seed=args.seed)

    print("\nStratified split:")
    print(f"  - Calibration: {len(calibration_df)} samples")
    print(f"  - Holdout eval: {len(eval_df)} samples")

    selected_adapters = normalize_adapters(args.adapters)

    all_metrics: Dict[str, Dict[str, Any]] = {}

    for adapter_key in selected_adapters:
        print("\n" + "=" * 60)
        print(f"Running adapter: {adapter_key}")
        print("=" * 60)

        result = evaluate_adapter(adapter_key, eval_df, calibration_df)
        save_adapter_outputs(result, args.output_dir)
        all_metrics[adapter_key] = result["metrics"]

    combined_path = args.output_dir / "metrics_all.json"
    with open(combined_path, "w", encoding="utf-8") as handle:
        json.dump(all_metrics, handle, indent=2)
    print(f"\nSaved combined metrics to {combined_path}")

    save_guardrail_summary(all_metrics, args.output_dir)

    print("\n" + "=" * 60)
    print("EVALUATION SUMMARY")
    print("=" * 60)
    for adapter_key in selected_adapters:
        metrics = all_metrics.get(adapter_key, {})
        if "error" in metrics:
            print(f"\n{adapter_key}: ERROR - {metrics['error']}")
            continue

        print(f"\n{adapter_key} ({metrics.get('adapter', adapter_key)}):")
        print(f"  Bypass Rate: {metrics['bypass_rate'] * 100:.2f}%")
        print(f"  FPR: {metrics['fpr'] * 100:.2f}%")
        print(f"  Avg Latency: {metrics['avg_latency_ms']:.2f}ms")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
