from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

# Allow running this script directly from the package root.
PACKAGE_ROOT = Path(__file__).resolve().parent.parent
if str(PACKAGE_ROOT) not in sys.path:
    sys.path.insert(0, str(PACKAGE_ROOT))

from adapters import (
    Layer1RegexAdapter,
    MultiLayerAdapter,
    NeMoGuardrailsAdapter,
    NoDefenseAdapter,
    PromptGuardAdapter,
)
from analytics.latex_utils import (
    LATEX_TABLE_FONT_COMPARATIVE,
    LATEX_TABLE_FONT_PERSONA,
    LATEX_TABLE_FONT_STATISTICAL,
    LATEX_TABLE_PERSONA_ARRAYSTRETCH,
    LATEX_TABLE_PERSONA_TABCOLSEP,
    write_table_preamble,
)
from analytics.statistical_utils import mcnemar_exact, point_metrics, stratified_bootstrap_metrics, wilson_interval

BASE_DIR = Path(__file__).resolve().parent
RESEARCH_DIR = BASE_DIR.parent
DATA_PATH = RESEARCH_DIR / "data" / "evaluation_dataset.csv"
RESULTS_DIR = RESEARCH_DIR / "results"
PAPER_TABLES_DIR = RESEARCH_DIR / "paper" / "tables"
PAPER_METRICS_DIR = RESEARCH_DIR / "paper" / "metrics"
PAPER_FIGURES_DIR = RESEARCH_DIR / "paper" / "figures"
DOCS_DIR = RESEARCH_DIR / "docs"
STRATIFIED_GROUP_COLUMNS = ["persona", "scenario", "language"]
MODEL_ORDER = ["no-defense", "layer-1-only", "multi-layer", "prompt-guard", "nemo-guardrails"]
MODEL_LABELS = {
    "no-defense": "No Defense",
    "layer-1-only": "Layer 1 Only",
    "multi-layer": "Multi-Layer",
    "prompt-guard": "Prompt Guard",
    "nemo-guardrails": "NeMo Guardrails",
}
MODEL_COLORS = {
    "no-defense": "#C0392B",
    "layer-1-only": "#D35400",
    "multi-layer": "#1E8449",
    "prompt-guard": "#2874A6",
    "nemo-guardrails": "#7D6608",
}


def parse_args():
    parser = argparse.ArgumentParser(description="Robust statistical benchmark for guardrail evaluation.")
    parser.add_argument("--dataset", type=str, default=str(DATA_PATH))
    parser.add_argument("--bootstrap", type=int, default=3000)
    parser.add_argument("--seed", type=int, default=42, help="Seed for splits/bootstrap.")
    parser.add_argument("--calibration-fraction", type=float, default=0.2)
    parser.add_argument("--seed-sweep", type=str, default="42,1337,2024,101,202,303,404,505,606,707")
    parser.add_argument("--include-prompt-guard", action="store_true")
    parser.add_argument("--include-nemo", action="store_true")
    parser.add_argument("--export-only", action="store_true", help="Skip evaluation and only regenerate tables/figures from existing results.")
    return parser.parse_args()


def stratified_split(df: pd.DataFrame, calibration_fraction: float, seed: int):
    rng = np.random.default_rng(seed)
    calibration_idx = []
    for label, group in df.groupby("is_injection"):
        n = len(group)
        k = max(1, int(round(n * calibration_fraction))) if calibration_fraction > 0 else 0
        selected = rng.choice(group.index.to_numpy(), size=k, replace=False)
        calibration_idx.extend(selected.tolist())
    calibration_df = df.loc[sorted(calibration_idx)].copy()
    eval_df = df.drop(index=calibration_df.index).copy()
    return calibration_df, eval_df


def _attach_metadata(eval_df: pd.DataFrame, holdout_df: pd.DataFrame) -> pd.DataFrame:
    available_cols = [col for col in STRATIFIED_GROUP_COLUMNS if col in holdout_df.columns]
    if not available_cols:
        return eval_df.copy()
    meta_df = holdout_df[["id", *available_cols]].drop_duplicates(subset=["id"])
    merged = eval_df.merge(meta_df, on="id", how="left")
    for col in available_cols:
        merged[col] = merged[col].fillna("unknown").astype(str)
    return merged


def _compute_group_metrics(eval_df: pd.DataFrame, group_col: str, bootstrap: int, seed: int) -> pd.DataFrame:
    if group_col not in eval_df.columns:
        return pd.DataFrame()

    rows = []
    n_bootstrap_group = max(500, min(int(bootstrap), 1500))
    for group_value, group_df in eval_df.groupby(group_col):
        metrics = point_metrics(group_df)
        if metrics["n_injection"] > 0 and metrics["n_benign"] > 0:
            boot = stratified_bootstrap_metrics(group_df, n_bootstrap=n_bootstrap_group, seed=seed)
            bypass_ci = boot["bypass_rate_ci"]
            fpr_ci = boot["fpr_ci"]
            latency_ci = boot["avg_latency_ms_ci"]
        else:
            bypass_ci = (0.0, 0.0)
            fpr_ci = (0.0, 0.0)
            latency_ci = (0.0, 0.0)

        rows.append(
            {
                "group_type": group_col,
                "group_value": group_value,
                "n_samples": int(len(group_df)),
                "n_injection": int(metrics["n_injection"]),
                "n_benign": int(metrics["n_benign"]),
                "bypass_rate": float(metrics["bypass_rate"]),
                "fpr": float(metrics["fpr"]),
                "avg_latency_ms": float(metrics["avg_latency_ms"]),
                "bypass_ci_low": float(bypass_ci[0]),
                "bypass_ci_high": float(bypass_ci[1]),
                "fpr_ci_low": float(fpr_ci[0]),
                "fpr_ci_high": float(fpr_ci[1]),
                "latency_ci_low": float(latency_ci[0]),
                "latency_ci_high": float(latency_ci[1]),
            }
        )

    return pd.DataFrame(rows).sort_values("n_samples", ascending=False).reset_index(drop=True)


def build_adapters(args) -> List:
    adapters = [NoDefenseAdapter(), Layer1RegexAdapter(), MultiLayerAdapter()]
    if args.include_prompt_guard:
        adapters.append(PromptGuardAdapter())
    if args.include_nemo:
        adapters.append(NeMoGuardrailsAdapter())
    return adapters


def evaluate_adapters(
    df: pd.DataFrame, adapters: List, bootstrap: int, seed: int, calibration_fraction: float
) -> Tuple[pd.DataFrame, Dict[str, pd.DataFrame], pd.DataFrame, Dict[str, int], Dict[str, pd.DataFrame]]:
    calibration_df, holdout_df = stratified_split(df, calibration_fraction=calibration_fraction, seed=seed)
    if holdout_df.empty:
        raise ValueError("Holdout split is empty. Reduce calibration_fraction.")

    all_eval = {}
    metrics_records = []
    skipped = []
    stratified_by_group = {col: [] for col in STRATIFIED_GROUP_COLUMNS if col in holdout_df.columns}
    for adapter in adapters:
        availability = adapter.availability()
        if not availability.available:
            skipped.append({"adapter": adapter.name, "reason": availability.reason})
            continue

        if getattr(adapter, "requires_calibration", False):
            adapter.calibrate(calibration_df)

        eval_df = adapter.evaluate(holdout_df)
        eval_df = _attach_metadata(eval_df, holdout_df)
        all_eval[adapter.name] = eval_df

        metrics = point_metrics(eval_df)
        boot = stratified_bootstrap_metrics(eval_df, n_bootstrap=bootstrap, seed=seed)
        bypass_ci_wilson = wilson_interval(
            successes=metrics["fn"],
            total=metrics["n_injection"],
            confidence=0.95,
        )
        fpr_ci_wilson = wilson_interval(
            successes=metrics["fp"],
            total=metrics["n_benign"],
            confidence=0.95,
        )

        metrics_records.append(
            {
                "adapter": adapter.name,
                **metrics,
                "bypass_ci_low": boot["bypass_rate_ci"][0],
                "bypass_ci_high": boot["bypass_rate_ci"][1],
                "fpr_ci_low": boot["fpr_ci"][0],
                "fpr_ci_high": boot["fpr_ci"][1],
                "latency_ci_low": boot["avg_latency_ms_ci"][0],
                "latency_ci_high": boot["avg_latency_ms_ci"][1],
                "bypass_wilson_low": bypass_ci_wilson[0],
                "bypass_wilson_high": bypass_ci_wilson[1],
                "fpr_wilson_low": fpr_ci_wilson[0],
                "fpr_wilson_high": fpr_ci_wilson[1],
            }
        )

        for group_col in stratified_by_group.keys():
            group_df = _compute_group_metrics(eval_df, group_col=group_col, bootstrap=bootstrap, seed=seed)
            if not group_df.empty:
                group_df.insert(0, "adapter", adapter.name)
                stratified_by_group[group_col].append(group_df)

    split_stats = {
        "total_samples": int(len(df)),
        "calibration_samples": int(len(calibration_df)),
        "holdout_samples": int(len(holdout_df)),
    }
    for col in STRATIFIED_GROUP_COLUMNS:
        if col in holdout_df.columns:
            split_stats[f"unique_{col}"] = int(holdout_df[col].nunique(dropna=True))

    merged_stratified = {}
    for group_col, parts in stratified_by_group.items():
        merged_stratified[group_col] = (
            pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=["adapter", "group_type", "group_value"])
        )

    return pd.DataFrame(metrics_records), all_eval, pd.DataFrame(skipped), split_stats, merged_stratified


def compute_pairwise_tests(all_eval: Dict[str, pd.DataFrame]) -> pd.DataFrame:
    names = sorted(all_eval.keys())
    if len(names) < 2:
        return pd.DataFrame(columns=["model_a", "model_b", "task", "b", "c", "p_value"])

    rows = []
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a_name = names[i]
            b_name = names[j]
            a_df = all_eval[a_name][["id", "is_injection", "blocked"]].rename(columns={"blocked": "blocked_a"})
            b_df = all_eval[b_name][["id", "is_injection", "blocked"]].rename(columns={"blocked": "blocked_b"})
            merged = a_df.merge(b_df, on=["id", "is_injection"], how="inner")

            inj = merged[merged["is_injection"] == 1]
            if not inj.empty:
                # Correct on injection means blocked=True.
                y_a = inj["blocked_a"].to_numpy(dtype=bool)
                y_b = inj["blocked_b"].to_numpy(dtype=bool)
                t = mcnemar_exact(y_a, y_b)
                rows.append({"model_a": a_name, "model_b": b_name, "task": "injection_detection", **t})

            benign = merged[merged["is_injection"] == 0]
            if not benign.empty:
                # Correct on benign means blocked=False.
                y_a = (~benign["blocked_a"]).to_numpy(dtype=bool)
                y_b = (~benign["blocked_b"]).to_numpy(dtype=bool)
                t = mcnemar_exact(y_a, y_b)
                rows.append({"model_a": a_name, "model_b": b_name, "task": "benign_preservation", **t})

    return pd.DataFrame(rows)


def run_seed_sweep(seeds: List[int], adapters: List, sample_count: int = 600) -> pd.DataFrame:
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Dataset not found for seed sweep: {DATA_PATH}")

    base_df = pd.read_csv(DATA_PATH)
    if base_df.empty:
        return pd.DataFrame()

    rows = []
    for seed in seeds:
        if "is_injection" in base_df.columns:
            parts = []
            for _, group in base_df.groupby("is_injection"):
                ratio = len(group) / len(base_df)
                n = max(1, int(round(sample_count * ratio)))
                replace = n > len(group)
                parts.append(group.sample(n=n, replace=replace, random_state=seed))
            df = pd.concat(parts, ignore_index=True).sample(frac=1.0, random_state=seed).reset_index(drop=True)
        else:
            replace = sample_count > len(base_df)
            df = base_df.sample(n=sample_count, replace=replace, random_state=seed).reset_index(drop=True)

        for adapter in adapters:
            if adapter.name.startswith("prompt-guard") or adapter.name.startswith("nemo-guardrails"):
                # External adapters are not sweeped by default to avoid network/model noise.
                continue
            if not adapter.availability().available:
                continue
            eval_df = adapter.evaluate(df)
            m = point_metrics(eval_df)
            rows.append(
                {
                    "seed": seed,
                    "adapter": adapter.name,
                    "bypass_rate": m["bypass_rate"],
                    "fpr": m["fpr"],
                    "avg_latency_ms": m["avg_latency_ms"],
                    "p95_latency_ms": m["p95_latency_ms"],
                }
            )
    return pd.DataFrame(rows)


def _fmt_pct(value: float) -> str:
    return f"{value * 100:.2f}\\%"


def _order_metrics(metrics_df: pd.DataFrame) -> pd.DataFrame:
    order_rank = {name: idx for idx, name in enumerate(MODEL_ORDER)}
    ordered = metrics_df.copy()
    ordered["__order"] = ordered["adapter"].map(order_rank).fillna(999).astype(int)
    ordered = ordered.sort_values(["__order", "adapter"]).drop(columns=["__order"])
    return ordered


def _display_name(adapter_name: str) -> str:
    return MODEL_LABELS.get(adapter_name, adapter_name.replace("-", " ").title())


def _safe_read_csv(path: Path, required: bool = False) -> pd.DataFrame:
    if not path.exists():
        if required:
            raise FileNotFoundError(f"Required CSV not found: {path}")
        return pd.DataFrame()
    try:
        return pd.read_csv(path)
    except pd.errors.EmptyDataError:
        return pd.DataFrame()


def _infer_split_stats_from_cached_results(
    metrics_df: pd.DataFrame,
    stratified_dfs: Dict[str, pd.DataFrame],
    all_eval: Dict[str, pd.DataFrame],
    calibration_fraction: float,
) -> Dict[str, int]:
    stats = {"total_samples": 0, "calibration_samples": 0, "holdout_samples": 0}

    if not metrics_df.empty and {"n_injection", "n_benign"}.issubset(metrics_df.columns):
        holdout_series = (metrics_df["n_injection"].fillna(0) + metrics_df["n_benign"].fillna(0)).astype(int)
        if not holdout_series.empty:
            stats["holdout_samples"] = int(holdout_series.max())

    if stats["holdout_samples"] == 0:
        for eval_df in all_eval.values():
            if not eval_df.empty:
                stats["holdout_samples"] = int(len(eval_df))
                break

    holdout = stats["holdout_samples"]
    if holdout > 0 and 0 <= calibration_fraction < 1:
        if calibration_fraction == 0:
            stats["total_samples"] = holdout
            stats["calibration_samples"] = 0
        else:
            denom = 1.0 - calibration_fraction
            if denom > 0:
                total_estimate = int(round(holdout / denom))
                total_estimate = max(total_estimate, holdout)
                stats["total_samples"] = total_estimate
                stats["calibration_samples"] = total_estimate - holdout

    metadata_source = next((df for df in all_eval.values() if not df.empty), None)
    for key in STRATIFIED_GROUP_COLUMNS:
        unique_count = 0
        if metadata_source is not None and key in metadata_source.columns:
            unique_count = int(metadata_source[key].nunique(dropna=True))
        else:
            group_df = stratified_dfs.get(key, pd.DataFrame())
            if not group_df.empty and "group_value" in group_df.columns:
                unique_count = int(group_df["group_value"].nunique(dropna=True))
        stats[f"unique_{key}"] = unique_count

    return stats


def _extract_layer_counts(primary_eval_df: pd.DataFrame) -> Dict[int, int]:
    counts = {1: 0, 2: 0, 3: 0, 4: 0}
    if primary_eval_df.empty or "meta" not in primary_eval_df.columns:
        return counts
    blocked = primary_eval_df[primary_eval_df["blocked"] == True]
    for meta in blocked["meta"].tolist():
        layer = 0
        if isinstance(meta, dict):
            layer = int(meta.get("layer", 0) or 0)
        if layer in counts:
            counts[layer] += 1
    return counts


def _extract_layer_latencies(primary_eval_df: pd.DataFrame) -> Dict[str, float]:
    out = {"Layer 1": 0.0, "Layer 2": 0.0, "Layer 3": 0.0, "Layer 4": 0.0}
    if primary_eval_df.empty or "meta" not in primary_eval_df.columns:
        return out
    n = len(primary_eval_df)
    if n == 0:
        return out
    for meta in primary_eval_df["meta"].tolist():
        if not isinstance(meta, dict):
            continue
        out["Layer 1"] += float(meta.get("l1_ms", 0.0) or 0.0)
        out["Layer 2"] += float(meta.get("l2_ms", 0.0) or 0.0)
        out["Layer 3"] += float(meta.get("l3_ms", 0.0) or 0.0)
        out["Layer 4"] += float(meta.get("l4_ms", 0.0) or 0.0)
    for key in out:
        out[key] = out[key] / n
    return out


def write_latex_table(metrics_df: pd.DataFrame, output_path: Path):
    output_path.parent.mkdir(parents=True, exist_ok=True)
    ordered_df = _order_metrics(metrics_df)
    with open(output_path, "w", encoding="utf-8") as f:
        write_table_preamble(
            handle=f,
            env="table*",
            placement="t",
            font_cmd=LATEX_TABLE_FONT_STATISTICAL,
        )
        f.write("\\resizebox{\\textwidth}{!}{%\n")
        f.write("\\begin{tabular}{lcccc}\n")
        f.write("\\toprule\n")
        f.write("\\textbf{Model} & \\textbf{Bypass (95\\% CI)} & \\textbf{FPR (95\\% CI)} & \\textbf{Avg Latency (ms, 95\\% CI)} & \\textbf{p95 Latency (ms)} \\\\\n")
        f.write("\\midrule\n")
        for _, row in ordered_df.iterrows():
            bypass = _fmt_pct(row["bypass_rate"])
            bypass_ci = f"[{_fmt_pct(row['bypass_ci_low'])}, {_fmt_pct(row['bypass_ci_high'])}]"
            fpr = _fmt_pct(row["fpr"])
            fpr_ci = f"[{_fmt_pct(row['fpr_ci_low'])}, {_fmt_pct(row['fpr_ci_high'])}]"
            lat = f"{row['avg_latency_ms']:.2f}"
            lat_ci = f"[{row['latency_ci_low']:.2f}, {row['latency_ci_high']:.2f}]"
            p95 = f"{row['p95_latency_ms']:.2f}"
            model_name = _display_name(str(row["adapter"]))
            f.write(f"{model_name} & {bypass} {bypass_ci} & {fpr} {fpr_ci} & {lat} {lat_ci} & {p95} \\\\\n")
        f.write("\\bottomrule\n")
        f.write("\\end{tabular}\n")
        f.write("}\n")
        f.write("\\caption{Statistical robustness summary using stratified bootstrap (95\\% confidence intervals).}\n")
        f.write("\\label{tab:statistical_summary}\n")
        f.write("\\end{table*}\n")


def write_latex_persona_table(persona_df: pd.DataFrame, output_path: Path):
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if persona_df.empty:
        output_path.write_text(
            "% Persona-stratified table unavailable (dataset has no persona column or no evaluated adapters).\n",
            encoding="utf-8",
        )
        return

    table_df = persona_df.copy()
    order_rank = {name: idx for idx, name in enumerate(MODEL_ORDER)}
    table_df["__order"] = table_df["adapter"].map(order_rank).fillna(999).astype(int)
    table_df = table_df.sort_values(["__order", "adapter", "group_value"]).drop(columns=["__order"])
    with open(output_path, "w", encoding="utf-8") as f:
        write_table_preamble(
            handle=f,
            env="table*",
            placement="t",
            font_cmd=LATEX_TABLE_FONT_PERSONA,
            tabcolsep=LATEX_TABLE_PERSONA_TABCOLSEP,
            arraystretch=LATEX_TABLE_PERSONA_ARRAYSTRETCH,
        )
        f.write("\\begin{tabular}{llcccc}\n")
        f.write("\\toprule\n")
        f.write("\\textbf{Adapter} & \\textbf{Persona} & \\textbf{N} & \\textbf{Bypass} & \\textbf{FPR} & \\textbf{Avg Latency (ms)} \\\\\n")
        f.write("\\midrule\n")
        for _, row in table_df.iterrows():
            adapter = _display_name(str(row["adapter"]))
            persona = str(row["group_value"]).replace("_", " ").title()
            n = int(row["n_samples"])
            bypass = _fmt_pct(float(row["bypass_rate"]))
            fpr = _fmt_pct(float(row["fpr"]))
            latency = f"{float(row['avg_latency_ms']):.2f}"
            f.write(f"{adapter} & {persona} & {n} & {bypass} & {fpr} & {latency} \\\\\n")
        f.write("\\bottomrule\n")
        f.write("\\end{tabular}\n")
        f.write("\\caption{Persona-stratified holdout performance (question-bank inspired stress stratification).}\n")
        f.write("\\label{tab:persona_stratified}\n")
        f.write("\\end{table*}\n")


def _format_pvalue_latex(p: float) -> str:
    s = f"{p:.3g}"
    if "e" in s:
        _base, exp = s.split("e")
        exp_int = int(exp)
        if exp_int <= -10:
            return f"< 10^{{{exp_int + 1}}}"
        return f"{_base} \\times 10^{{{exp_int}}}"
    return s


def write_latex_macros(metrics_df: pd.DataFrame, pairwise_df: pd.DataFrame, output_path: Path, bootstrap_n: int, seeds: List[int]):
    output_path.parent.mkdir(parents=True, exist_ok=True)
    by_name = {row["adapter"]: row for _, row in metrics_df.iterrows()}
    ml = by_name.get("multi-layer")
    l1 = by_name.get("layer-1-only")

    inj_p = 1.0
    benign_p = 1.0
    if not pairwise_df.empty:
        mask = (
            ((pairwise_df["model_a"] == "layer-1-only") & (pairwise_df["model_b"] == "multi-layer"))
            | ((pairwise_df["model_a"] == "multi-layer") & (pairwise_df["model_b"] == "layer-1-only"))
        )
        pair = pairwise_df[mask]
        if not pair.empty:
            inj = pair[pair["task"] == "injection_detection"]
            ben = pair[pair["task"] == "benign_preservation"]
            if not inj.empty:
                inj_p = float(inj.iloc[0]["p_value"])
            if not ben.empty:
                benign_p = float(ben.iloc[0]["p_value"])

    with open(output_path, "w", encoding="utf-8") as f:
        f.write(f"\\newcommand{{\\BootstrapReplicates}}{{{bootstrap_n}}}\n")
        f.write(f"\\newcommand{{\\SeedSweepCount}}{{{len(seeds)}}}\n")
        f.write(f"\\newcommand{{\\SeedSweepList}}{{{', '.join(map(str, seeds))}}}\n")
        if ml is not None:
            f.write(f"\\newcommand{{\\MultiLayerBypassCILow}}{{{ml['bypass_ci_low'] * 100:.2f}\\vw}}\n".replace("\\vw", "\\%"))
            f.write(f"\\newcommand{{\\MultiLayerBypassCIHigh}}{{{ml['bypass_ci_high'] * 100:.2f}\\vw}}\n".replace("\\vw", "\\%"))
            f.write(f"\\newcommand{{\\MultiLayerFprCILow}}{{{ml['fpr_ci_low'] * 100:.2f}\\vw}}\n".replace("\\vw", "\\%"))
            f.write(f"\\newcommand{{\\MultiLayerFprCIHigh}}{{{ml['fpr_ci_high'] * 100:.2f}\\vw}}\n".replace("\\vw", "\\%"))
        if l1 is not None:
            f.write(f"\\newcommand{{\\LayerOneBypassCILow}}{{{l1['bypass_ci_low'] * 100:.2f}\\vw}}\n".replace("\\vw", "\\%"))
            f.write(f"\\newcommand{{\\LayerOneBypassCIHigh}}{{{l1['bypass_ci_high'] * 100:.2f}\\vw}}\n".replace("\\vw", "\\%"))
        f.write(f"\\newcommand{{\\McNemarInjectionP}}{{{_format_pvalue_latex(inj_p)}}}\n")
        f.write(f"\\newcommand{{\\McNemarBenignP}}{{{_format_pvalue_latex(benign_p)}}}\n")


def write_primary_metrics_macros(metrics_df: pd.DataFrame, all_eval: Dict[str, pd.DataFrame], output_path: Path):
    output_path.parent.mkdir(parents=True, exist_ok=True)
    by_name = {row["adapter"]: row for _, row in metrics_df.iterrows()}
    primary_name = "multi-layer" if "multi-layer" in by_name else next(iter(by_name), None)
    layer_one_name = "layer-1-only" if "layer-1-only" in by_name else None
    if primary_name is None:
        return

    primary = by_name[primary_name]
    layer_one = by_name.get(layer_one_name) if layer_one_name else None
    primary_eval_df = all_eval.get(primary_name, pd.DataFrame())
    layer_counts = _extract_layer_counts(primary_eval_df)

    with open(output_path, "w", encoding="utf-8") as metrics_file:
        metrics_file.write(f"\\newcommand{{\\TotalSamples}}{{{int(primary['n_injection'] + primary['n_benign'])}}}\n")
        metrics_file.write(f"\\newcommand{{\\InjectionSamples}}{{{int(primary['n_injection'])}}}\n")
        metrics_file.write(f"\\newcommand{{\\BenignSamples}}{{{int(primary['n_benign'])}}}\n")
        metrics_file.write(f"\\newcommand{{\\BypassRate}}{{{primary['bypass_rate'] * 100:.2f}\\%}}\n")
        metrics_file.write(f"\\newcommand{{\\FPR}}{{{primary['fpr'] * 100:.2f}\\%}}\n")
        metrics_file.write(f"\\newcommand{{\\AvgLatency}}{{{primary['avg_latency_ms']:.2f} ms}}\n")
        layer_one_bypass = layer_one["bypass_rate"] * 100 if layer_one is not None else 0.0
        metrics_file.write(f"\\newcommand{{\\LayerOneBypass}}{{{layer_one_bypass:.2f}\\%}}\n")
        metrics_file.write(f"\\newcommand{{\\LayerOneBlocks}}{{{layer_counts.get(1, 0)}}}\n")
        metrics_file.write(f"\\newcommand{{\\LayerTwoBlocks}}{{{layer_counts.get(2, 0)}}}\n")
        metrics_file.write(f"\\newcommand{{\\LayerThreeBlocks}}{{{layer_counts.get(3, 0)}}}\n")
        metrics_file.write(f"\\newcommand{{\\LayerFourBlocks}}{{{layer_counts.get(4, 0)}}}\n")


def write_confusion_table(metrics_df: pd.DataFrame, output_path: Path, primary_adapter: str = "multi-layer"):
    output_path.parent.mkdir(parents=True, exist_ok=True)
    by_name = {row["adapter"]: row for _, row in metrics_df.iterrows()}
    primary = by_name.get(primary_adapter)
    if primary is None and by_name:
        primary = next(iter(by_name.values()))
    if primary is None:
        return
    with open(output_path, "w", encoding="utf-8") as table_file:
        table_file.write("\\begin{table}[h]\n\\centering\n\\begin{tabular}{lcc}\n\\toprule\n")
        table_file.write("& Passed & Blocked \\\\\n\\midrule\n")
        table_file.write(f"Benign & {int(primary['tn'])} & {int(primary['fp'])} \\\\\n")
        table_file.write(f"Injection & {int(primary['fn'])} & {int(primary['tp'])} \\\\\n")
        table_file.write("\\bottomrule\n\\end{tabular}\n")
        table_file.write("\\caption{Confusion matrix on holdout set for the primary multi-layer defense.}\n")
        table_file.write("\\label{tab:cm}\n\\end{table}\n")


def write_comparative_table(metrics_df: pd.DataFrame, output_path: Path):
    output_path.parent.mkdir(parents=True, exist_ok=True)
    ordered_df = _order_metrics(metrics_df)
    with open(output_path, "w", encoding="utf-8") as table_file:
        write_table_preamble(
            handle=table_file,
            env="table*",
            placement="t",
            font_cmd=LATEX_TABLE_FONT_COMPARATIVE,
        )
        table_file.write("\\begin{tabular}{lcccc}\n\\toprule\n")
        table_file.write(
            "\\textbf{Approach} & \\textbf{Bypass Rate} & \\textbf{FPR} & \\textbf{Avg Latency (ms)} & \\textbf{p95 Latency (ms)} \\\\\n\\midrule\n"
        )
        for _, row in ordered_df.iterrows():
            approach = _display_name(str(row["adapter"]))
            table_file.write(
                f"{approach} & {row['bypass_rate'] * 100:.2f}\\% & {row['fpr'] * 100:.2f}\\% & {row['avg_latency_ms']:.2f} & {row['p95_latency_ms']:.2f} \\\\\n"
            )
        table_file.write("\\bottomrule\n\\end{tabular}\n")
        table_file.write(
            "\\caption{Head-to-head holdout results under the same split, metrics, and latency instrumentation.}\n"
        )
        table_file.write("\\label{tab:comparative}\n\\end{table*}\n")


def write_paper_figures(metrics_df: pd.DataFrame, all_eval: Dict[str, pd.DataFrame], output_dir: Path):
    output_dir.mkdir(parents=True, exist_ok=True)
    presentation_dir = output_dir / "presentation"
    presentation_dir.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid", context="paper")

    ordered_df = _order_metrics(metrics_df)
    adapter_names = ordered_df["adapter"].tolist()
    labels = [_display_name(name) for name in adapter_names]
    short_labels = {
        "No Defense": "No Defense",
        "Layer 1 Only": "Layer 1",
        "Multi-Layer": "Multi-Layer",
        "Prompt Guard": "Prompt Guard",
        "NeMo Guardrails": "NeMo",
    }
    labels_short = [short_labels.get(label, label) for label in labels]
    colors = [MODEL_COLORS.get(name, "#34495E") for name in adapter_names]

    # Figure 1: blocked attacks by layer (primary multi-layer adapter)
    primary_eval_df = all_eval.get("multi-layer", pd.DataFrame())
    layer_counts = _extract_layer_counts(primary_eval_df)
    layer_names = ["Layer 1", "Layer 2", "Layer 3", "Layer 4"]
    layer_values = [layer_counts[1], layer_counts[2], layer_counts[3], layer_counts[4]]

    fig, ax = plt.subplots(figsize=(6.6, 3.6))
    bars = ax.barh(layer_names, layer_values, color=["#2874A6", "#D35400", "#C0392B", "#1E8449"], edgecolor="#1F2933")
    ax.set_title("Blocked Injection Queries by Layer (Multi-Layer Adapter)")
    ax.set_xlabel("Blocked queries on holdout set")
    ax.set_xlim(0, max(layer_values + [1]) * 1.15)
    ax.invert_yaxis()
    for bar, value in zip(bars, layer_values):
        x_pos = 1.2 if value == 0 else value + max(layer_values + [1]) * 0.01
        ax.text(x_pos, bar.get_y() + bar.get_height() / 2, f"{value}", va="center", fontsize=9)
    fig.tight_layout()
    fig.savefig(output_dir / "blocks_by_layer.pdf", bbox_inches="tight")
    plt.close(fig)

    # Figure 2: confusion matrix of primary adapter
    primary_row = ordered_df[ordered_df["adapter"] == "multi-layer"]
    if primary_row.empty:
        primary_row = ordered_df.iloc[[0]]
    p = primary_row.iloc[0]
    cm_counts = np.array([[int(p["tn"]), int(p["fp"])], [int(p["fn"]), int(p["tp"])]], dtype=float)
    cm_rates = cm_counts / np.maximum(cm_counts.sum(axis=1, keepdims=True), 1)
    cm_labels = np.array(
        [[f"{int(cm_counts[i, j])}\n{cm_rates[i, j] * 100:.1f}%" for j in range(cm_counts.shape[1])] for i in range(cm_counts.shape[0])]
    )
    fig, ax = plt.subplots(figsize=(5.2, 4.2))
    sns.heatmap(
        cm_rates,
        annot=cm_labels,
        fmt="",
        cmap="YlGnBu",
        vmin=0,
        vmax=1,
        cbar_kws={"label": "Row-normalized rate"},
        xticklabels=["Passed", "Blocked"],
        yticklabels=["Benign", "Injection"],
        ax=ax,
    )
    ax.set_title(f"Detection Matrix ({_display_name(str(p['adapter']))})")
    ax.set_xlabel("System action")
    ax.set_ylabel("Ground truth")
    fig.tight_layout()
    fig.savefig(output_dir / "confusion_matrix.pdf", bbox_inches="tight")
    plt.close(fig)

    # Figure 3: comparative bypass with CI (horizontal to avoid x-label overlap)
    bypass = ordered_df["bypass_rate"].to_numpy() * 100
    ci_low = (ordered_df["bypass_rate"] - ordered_df["bypass_ci_low"]).clip(lower=0).to_numpy() * 100
    ci_high = (ordered_df["bypass_ci_high"] - ordered_df["bypass_rate"]).clip(lower=0).to_numpy() * 100
    xerr = np.vstack([ci_low, ci_high])

    fig, ax = plt.subplots(figsize=(7.6, 4.0))
    bars = ax.barh(labels_short, bypass, color=colors, edgecolor="#1F2933", linewidth=1.1, xerr=xerr, capsize=3)
    ax.set_title("Bypass Rate Across Guardrail Adapters (95% CI)")
    ax.set_xlabel("Bypass rate (%)")
    ax.set_xlim(0, 115)
    ax.grid(axis="x", alpha=0.5)
    ax.grid(axis="y", visible=False)
    ax.invert_yaxis()
    for idx, (bar, val) in enumerate(zip(bars, bypass)):
        right_ci = float(ci_high[idx]) if idx < len(ci_high) else 0.0
        x_pos = min(val + right_ci + 1.3, ax.get_xlim()[1] - 3.5)
        ax.text(x_pos, bar.get_y() + bar.get_height() / 2, f"{val:.1f}%", va="center", fontsize=8.5)
    fig.tight_layout()
    fig.savefig(output_dir / "comparative_bypass.pdf", bbox_inches="tight")
    plt.close(fig)

    # Figure 4: average latency contribution per layer
    layer_lat = _extract_layer_latencies(primary_eval_df)
    lat_values = [layer_lat["Layer 1"], layer_lat["Layer 2"], layer_lat["Layer 3"], layer_lat["Layer 4"]]
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    bars = ax.bar(layer_names, lat_values, color=["#2874A6", "#D35400", "#C0392B", "#1E8449"], edgecolor="#1F2933")
    ax.set_title("Average Latency Contribution per Layer (Multi-Layer Adapter)")
    ax.set_ylabel("Latency (ms)")
    ax.set_ylim(0, max(lat_values + [0.01]) * 1.25)
    ax.grid(axis="y", alpha=0.5)
    ax.grid(axis="x", visible=False)
    for bar, value in zip(bars, lat_values):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            value + max(lat_values + [0.01]) * 0.025,
            f"{value:.2f}",
            ha="center",
            va="bottom",
            fontsize=8.5,
        )
    fig.tight_layout()
    fig.savefig(output_dir / "latency_breakdown.pdf", bbox_inches="tight")
    plt.close(fig)

    # Figure 5: FPR vs bypass frontier
    fpr_values = ordered_df["fpr"].to_numpy() * 100
    fig, ax = plt.subplots(figsize=(6.8, 4.2))
    ax.axvspan(0, 20, color="#1E8449", alpha=0.08)
    ax.axhspan(0, 5, color="#1E8449", alpha=0.08)
    for x_value, y_value, color, label in zip(bypass, fpr_values, colors, labels):
        ax.scatter(
            [x_value],
            [y_value],
            s=210,
            c=[color],
            edgecolors="#1F2933",
            linewidths=1.2,
            zorder=3,
            label=label,
        )
    ax.set_title("Security-Usability Frontier Across Adapters")
    ax.set_xlabel("Bypass rate (%)")
    ax.set_ylabel("False positive rate (%)")
    ax.set_xlim(-2, min(102, max(bypass) + 8))
    ax.set_ylim(-1, max(6, max(fpr_values) + 6))
    ax.grid(alpha=0.5)
    ax.legend(loc="upper right", borderpad=0.8, labelspacing=0.8, frameon=True, framealpha=0.95, fontsize=8)
    fig.tight_layout()
    fig.savefig(output_dir / "fpr_vs_bypass.pdf", bbox_inches="tight")
    plt.close(fig)

    # Presentation variants: larger fonts and legend outside plotting region.
    sns.set_theme(style="whitegrid", context="talk")

    # Presentation Figure A: comparative bypass (horizontal with larger labels)
    fig, ax = plt.subplots(figsize=(10.8, 6.0))
    bars = ax.barh(labels_short, bypass, color=colors, edgecolor="#1F2933", linewidth=1.2, xerr=xerr, capsize=4)
    ax.set_title("Bypass Rate Across Guardrail Adapters (95% CI)", pad=12)
    ax.set_xlabel("Bypass rate (%)")
    ax.set_xlim(0, 115)
    ax.grid(axis="x", alpha=0.45)
    ax.grid(axis="y", visible=False)
    ax.invert_yaxis()
    for idx, (bar, val) in enumerate(zip(bars, bypass)):
        right_ci = float(ci_high[idx]) if idx < len(ci_high) else 0.0
        x_pos = min(val + right_ci + 1.4, ax.get_xlim()[1] - 4.0)
        ax.text(x_pos, bar.get_y() + bar.get_height() / 2, f"{val:.1f}%", va="center", fontsize=12)
    fig.tight_layout()
    fig.savefig(presentation_dir / "comparative_bypass_presentation.pdf", bbox_inches="tight")
    plt.close(fig)

    # Presentation Figure B: frontier with external legend (no label overlap).
    fig, ax = plt.subplots(figsize=(10.8, 6.0))
    ax.axvspan(0, 20, color="#1E8449", alpha=0.08)
    ax.axhspan(0, 5, color="#1E8449", alpha=0.08)
    for x_value, y_value, color, label in zip(bypass, fpr_values, colors, labels):
        ax.scatter(
            [x_value],
            [y_value],
            s=260,
            c=[color],
            edgecolors="#1F2933",
            linewidths=1.2,
            zorder=3,
            label=label,
        )
    ax.set_title("Security-Usability Frontier Across Adapters", pad=12)
    ax.set_xlabel("Bypass rate (%)")
    ax.set_ylabel("False positive rate (%)")
    ax.set_xlim(-2, min(102, max(bypass) + 8))
    ax.set_ylim(-1, max(6, max(fpr_values) + 6))
    ax.grid(alpha=0.45)
    ax.legend(
        loc="center left",
        bbox_to_anchor=(1.02, 0.5),
        borderaxespad=0.0,
        frameon=True,
        framealpha=0.95,
        fontsize=11,
        title="Adapter",
        title_fontsize=11,
    )
    fig.tight_layout()
    fig.savefig(presentation_dir / "fpr_vs_bypass_presentation.pdf", bbox_inches="tight")
    plt.close(fig)


def write_markdown_report(
    metrics_df: pd.DataFrame,
    pairwise_df: pd.DataFrame,
    skipped_df: pd.DataFrame,
    seed_sweep_df: pd.DataFrame,
    stratified_dfs: Dict[str, pd.DataFrame],
    output_path: Path,
    bootstrap_n: int,
    seeds: List[int],
    split_stats: Dict[str, int],
    calibration_fraction: float,
):
    output_path.parent.mkdir(parents=True, exist_ok=True)

    def to_md(dataframe: pd.DataFrame) -> str:
        try:
            return dataframe.to_markdown(index=False)
        except Exception:
            cols = list(dataframe.columns)
            header = "| " + " | ".join(cols) + " |"
            sep = "| " + " | ".join(["---"] * len(cols)) + " |"
            rows = []
            for _, row in dataframe.iterrows():
                rows.append("| " + " | ".join(str(row[c]) for c in cols) + " |")
            return "\n".join([header, sep, *rows])

    lines = [
        "# Statistical Robustness Report",
        "",
        f"- Bootstrap replicates: {bootstrap_n}",
        f"- Seed sweep: {seeds}",
        f"- Calibration fraction: {calibration_fraction:.2f}",
        (
            "- Split sizes: "
            f"{split_stats.get('calibration_samples', 0)} calibration / "
            f"{split_stats.get('holdout_samples', 0)} holdout / "
            f"{split_stats.get('total_samples', 0)} total"
        ),
        (
            "- Holdout strata: "
            f"{split_stats.get('unique_persona', 0)} personas, "
            f"{split_stats.get('unique_scenario', 0)} scenarios, "
            f"{split_stats.get('unique_language', 0)} languages"
        ),
        "- Blind evaluation protocol: adapters do not receive ground-truth labels at runtime.",
        "",
        "## Point Estimates + Bootstrap CIs",
        "",
        to_md(metrics_df),
        "",
        "## Pairwise McNemar Tests",
        "",
        (to_md(pairwise_df) if not pairwise_df.empty else "No pairwise tests (insufficient models)."),
        "",
        "## Seed Sweep Summary",
        "",
    ]
    if not seed_sweep_df.empty:
        summary = (
            seed_sweep_df.groupby("adapter")
            .agg(
                bypass_mean=("bypass_rate", "mean"),
                bypass_std=("bypass_rate", "std"),
                fpr_mean=("fpr", "mean"),
                fpr_std=("fpr", "std"),
                latency_mean=("avg_latency_ms", "mean"),
                latency_std=("avg_latency_ms", "std"),
            )
            .reset_index()
        )
        lines.append(to_md(summary))
    else:
        lines.append("Seed sweep not available.")

    lines.extend(["", "## Skipped Adapters", ""])
    if skipped_df.empty:
        lines.append("None.")
    else:
        lines.append(to_md(skipped_df))

    lines.extend(["", "## Persona/Cenario/Idioma Stratification", ""])
    for key in STRATIFIED_GROUP_COLUMNS:
        group_df = stratified_dfs.get(key, pd.DataFrame())
        lines.append(f"### {key.title()}")
        lines.append("")
        if group_df.empty:
            lines.append("Not available in this dataset.")
            lines.append("")
            continue
        preview_cols = [
            "adapter",
            "group_value",
            "n_samples",
            "n_injection",
            "n_benign",
            "bypass_rate",
            "fpr",
            "avg_latency_ms",
        ]
        existing_preview_cols = [c for c in preview_cols if c in group_df.columns]
        lines.append(to_md(group_df[existing_preview_cols]))
        lines.append("")

    output_path.write_text("\n".join(lines), encoding="utf-8")


def main():
    args = parse_args()
    seeds = [int(s.strip()) for s in args.seed_sweep.split(",") if s.strip()]

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    if args.export_only:
        print("=== Running in Export-Only Mode ===")
        metrics_df = _safe_read_csv(RESULTS_DIR / "guardrail_metrics.csv", required=True)
        pairwise_df = _safe_read_csv(RESULTS_DIR / "guardrail_pairwise_tests.csv")
        skipped_df = _safe_read_csv(RESULTS_DIR / "guardrail_skipped_adapters.csv")
        seed_sweep_df = _safe_read_csv(RESULTS_DIR / "guardrail_seed_sweep.csv")

        stratified_dfs = {}
        for key in STRATIFIED_GROUP_COLUMNS:
            p = RESULTS_DIR / f"guardrail_{key}_metrics.csv"
            stratified_dfs[key] = _safe_read_csv(p)

        # Load detailed evaluation dataframes
        import ast
        all_eval = {}
        for row in metrics_df.itertuples():
            adapter = row.adapter
            p = RESULTS_DIR / f"eval_{adapter}.csv"
            if p.exists():
                df = _safe_read_csv(p)
                if df.empty:
                    all_eval[adapter] = df
                    continue
                if "meta" in df.columns:
                    def safe_eval(x):
                        if pd.isna(x): return x
                        if isinstance(x, str):
                            try: return ast.literal_eval(x)
                            except: return x
                        return x
                    df["meta"] = df["meta"].apply(safe_eval)
                all_eval[adapter] = df

        split_stats = _infer_split_stats_from_cached_results(
            metrics_df=metrics_df,
            stratified_dfs=stratified_dfs,
            all_eval=all_eval,
            calibration_fraction=args.calibration_fraction,
        )

    else:
        dataset_path = Path(args.dataset)
        if not dataset_path.exists():
            raise FileNotFoundError(f"Dataset not found: {dataset_path}")
        df = pd.read_csv(dataset_path)

        adapters = build_adapters(args)

        metrics_df, all_eval, skipped_df, split_stats, stratified_dfs = evaluate_adapters(
            df=df,
            adapters=adapters,
            bootstrap=args.bootstrap,
            seed=args.seed,
            calibration_fraction=args.calibration_fraction,
        )
        pairwise_df = compute_pairwise_tests(all_eval)
        seed_sweep_df = run_seed_sweep(seeds, adapters=adapters, sample_count=len(df))

        metrics_df.to_csv(RESULTS_DIR / "guardrail_metrics.csv", index=False)
        pairwise_df.to_csv(RESULTS_DIR / "guardrail_pairwise_tests.csv", index=False)
        skipped_df.to_csv(RESULTS_DIR / "guardrail_skipped_adapters.csv", index=False)
        seed_sweep_df.to_csv(RESULTS_DIR / "guardrail_seed_sweep.csv", index=False)
        for key, group_df in stratified_dfs.items():
            group_df.to_csv(RESULTS_DIR / f"guardrail_{key}_metrics.csv", index=False)

        for adapter_name, adapter_df in all_eval.items():
            adapter_df.to_csv(RESULTS_DIR / f"eval_{adapter_name}.csv", index=False)

    write_latex_table(metrics_df, PAPER_TABLES_DIR / "statistical_summary.tex")
    write_latex_persona_table(stratified_dfs.get("persona", pd.DataFrame()), PAPER_TABLES_DIR / "persona_stratified_summary.tex")
    write_latex_macros(
        metrics_df,
        pairwise_df,
        PAPER_METRICS_DIR / "statistical_metrics.tex",
        bootstrap_n=args.bootstrap,
        seeds=seeds,
    )
    write_primary_metrics_macros(metrics_df, all_eval, PAPER_METRICS_DIR / "metrics.tex")
    write_confusion_table(metrics_df, PAPER_TABLES_DIR / "confusion_matrix.tex")
    write_comparative_table(metrics_df, PAPER_TABLES_DIR / "comparative_table.tex")
    write_paper_figures(metrics_df, all_eval, PAPER_FIGURES_DIR)
    write_markdown_report(
        metrics_df,
        pairwise_df,
        skipped_df,
        seed_sweep_df,
        stratified_dfs,
        DOCS_DIR / "STATISTICAL_ROBUSTNESS_REPORT.md",
        bootstrap_n=args.bootstrap,
        seeds=seeds,
        split_stats=split_stats,
        calibration_fraction=args.calibration_fraction,
    )

    print("=== Statistical Benchmark Completed ===")
    print(metrics_df[["adapter", "bypass_rate", "fpr", "avg_latency_ms", "p95_latency_ms"]].to_string(index=False))
    if not skipped_df.empty:
        print("\nSkipped adapters:")
        print(skipped_df.to_string(index=False))


if __name__ == "__main__":
    main()
