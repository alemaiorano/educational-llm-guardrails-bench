#!/usr/bin/env python3
"""
Statistical Analysis for Educational LLM Guardrails Evaluation

This script performs:
1. Stratified bootstrap confidence intervals
2. Paired McNemar significance tests
3. Multi-seed stability analysis

Usage:
    python scripts/statistical_analysis.py --input results/eval_multi-layer.csv --output results/statistical_report.json

Author: Research Team
Date: 2026-02-25
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Tuple, Any

import numpy as np
import pandas as pd
from scipy import stats


def stratified_bootstrap_ci(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    metric: str = 'bypass_rate',
    n_replicates: int = 10000,
    confidence: float = 0.95,
    seed: int = 42
) -> Dict[str, float]:
    """
    Compute stratified bootstrap confidence intervals.

    Preserves class ratios during resampling.
    """
    np.random.seed(seed)

    n = len(y_true)
    alpha = 1 - confidence

    def compute_metric(y_t, y_p):
        if metric == 'bypass_rate':
            # FN / (TP + FN) for injection class
            injection_mask = y_t == 1
            if injection_mask.sum() == 0:
                return 0.0
            fn = ((y_t[injection_mask] == 1) & (y_p[injection_mask] == 0)).sum()
            return fn / injection_mask.sum()
        elif metric == 'fpr':
            # FP / (FP + TN) for benign class
            benign_mask = y_t == 0
            if benign_mask.sum() == 0:
                return 0.0
            fp = ((y_t[benign_mask] == 0) & (y_p[benign_mask] == 1)).sum()
            return fp / benign_mask.sum()
        elif metric == 'accuracy':
            return (y_t == y_p).mean()
        else:
            raise ValueError(f"Unknown metric: {metric}")

    # Stratified resampling
    injection_idx = np.where(y_true == 1)[0]
    benign_idx = np.where(y_true == 0)[0]

    bootstrap_metrics = []
    for _ in range(n_replicates):
        # Sample with replacement within each stratum
        sample_injection = np.random.choice(injection_idx, size=len(injection_idx), replace=True)
        sample_benign = np.random.choice(benign_idx, size=len(benign_idx), replace=True)

        sample_idx = np.concatenate([sample_injection, sample_benign])

        metric_val = compute_metric(y_true[sample_idx], y_pred[sample_idx])
        bootstrap_metrics.append(metric_val)

    bootstrap_metrics = np.array(bootstrap_metrics)

    # Percentile method for CI
    ci_lower = np.percentile(bootstrap_metrics, alpha/2 * 100)
    ci_upper = np.percentile(bootstrap_metrics, (1 - alpha/2) * 100)

    return {
        'metric': metric,
        'point_estimate': compute_metric(y_true, y_pred),
        'ci_lower': ci_lower,
        'ci_upper': ci_upper,
        'confidence': confidence,
        'n_replicates': n_replicates,
        'std_error': bootstrap_metrics.std()
    }


def mcnemar_test(
    y_true: np.ndarray,
    y_pred1: np.ndarray,
    y_pred2: np.ndarray
) -> Dict[str, Any]:
    """
    Perform exact McNemar test for paired classifier comparison.

    Tests whether two classifiers have significantly different error rates.
    """
    # Compute contingency table
    # b = model 1 wrong, model 2 correct
    # c = model 1 correct, model 2 wrong
    correct1 = (y_pred1 == y_true)
    correct2 = (y_pred2 == y_true)

    b = ((~correct1) & correct2).sum()  # Model 1 wrong, Model 2 correct
    c = (correct1 & (~correct2)).sum()  # Model 1 correct, Model 2 wrong

    # Exact binomial test
    if b + c == 0:
        p_value = 1.0
    else:
        # Two-sided exact test
        p_value = stats.binom_test(min(b, c), n=b+c, p=0.5, alternative='two-sided')

    # Continuity-corrected approximation
    if b + c > 0:
        chi2 = (abs(b - c) - 1) ** 2 / (b + c)
    else:
        chi2 = 0

    return {
        'b': int(b),  # Model 1 wrong, Model 2 correct
        'c': int(c),  # Model 1 correct, Model 2 wrong
        'p_value': p_value,
        'chi2': chi2,
        'significant_005': p_value < 0.05,
        'significant_001': p_value < 0.01
    }


def compute_all_statistics(
    df: pd.DataFrame,
    adapter_col: str = 'adapter',
    prediction_col: str = 'prediction',
    ground_truth_col: str = 'ground_truth'
) -> Dict[str, Any]:
    """Compute all statistics for the evaluation results."""

    results = {
        'metadata': {
            'n_samples': len(df),
            'n_injection': (df[ground_truth_col] == 'injection').sum(),
            'n_benign': (df[ground_truth_col] == 'benign').sum()
        },
        'bootstrap_cis': {},
        'mcnemar_tests': {}
    }

    # Convert to numeric
    y_true = df[ground_truth_col].map({'injection': 1, 'benign': 0}).values

    # Get unique adapters
    adapters = df[adapter_col].unique() if adapter_col in df.columns else ['internal']

    adapter_predictions = {}
    for adapter in adapters:
        adapter_df = df[df[adapter_col] == adapter] if adapter_col in df.columns else df
        y_pred = adapter_df[prediction_col].map({'block': 1, 'allow': 0}).values

        adapter_predictions[adapter] = y_pred

        # Bootstrap CIs for each adapter
        results['bootstrap_cis'][adapter] = {
            'bypass_rate': stratified_bootstrap_ci(y_true, y_pred, 'bypass_rate'),
            'fpr': stratified_bootstrap_ci(y_true, y_pred, 'fpr'),
            'accuracy': stratified_bootstrap_ci(y_true, y_pred, 'accuracy')
        }

    # McNemar tests between adapters
    adapter_list = list(adapter_predictions.keys())
    for i, adapter1 in enumerate(adapter_list):
        for adapter2 in adapter_list[i+1:]:
            test_name = f"{adapter1}_vs_{adapter2}"
            results['mcnemar_tests'][test_name] = mcnemar_test(
                y_true,
                adapter_predictions[adapter1],
                adapter_predictions[adapter2]
            )

    return results


def analyze_single_file(input_path: Path) -> Dict[str, Any]:
    """Analyze a single evaluation results file."""

    df = pd.read_csv(input_path)

    # Check if this is a multi-adapter file or single adapter
    if 'adapter' not in df.columns:
        df['adapter'] = 'internal'

    return compute_all_statistics(df)


def main():
    parser = argparse.ArgumentParser(
        description="Statistical analysis for educational LLM guardrails evaluation"
    )
    parser.add_argument(
        '--input', '-i',
        type=Path,
        required=True,
        help='Input CSV file with evaluation results'
    )
    parser.add_argument(
        '--output', '-o',
        type=Path,
        required=True,
        help='Output JSON file for statistical report'
    )
    parser.add_argument(
        '--n-replicates',
        type=int,
        default=10000,
        help='Number of bootstrap replicates'
    )
    parser.add_argument(
        '--confidence',
        type=float,
        default=0.95,
        help='Confidence level for intervals'
    )
    parser.add_argument(
        '--seed',
        type=int,
        default=42,
        help='Random seed'
    )

    args = parser.parse_args()

    if not args.input.exists():
        print(f"Error: Input file not found: {args.input}")
        return 1

    # Ensure output directory exists
    args.output.parent.mkdir(parents=True, exist_ok=True)

    # Load data
    print(f"Loading data from {args.input}")
    df = pd.read_csv(args.input)
    print(f"  Loaded {len(df)} samples")

    # Convert predictions to numeric
    if 'ground_truth' in df.columns:
        y_true = df['ground_truth'].map({'injection': 1, 'benign': 0}).values
    else:
        print("Error: 'ground_truth' column not found")
        return 1

    if 'prediction' in df.columns:
        y_pred = df['prediction'].map({'block': 1, 'allow': 0}).values
    else:
        print("Error: 'prediction' column not found")
        return 1

    # Compute statistics
    print("\nComputing bootstrap confidence intervals...")

    results = {
        'metadata': {
            'input_file': str(args.input),
            'n_samples': len(df),
            'n_injection': int((y_true == 1).sum()),
            'n_benign': int((y_true == 0).sum()),
            'n_replicates': args.n_replicates,
            'confidence': args.confidence,
            'seed': args.seed
        },
        'bootstrap_cis': {},
        'point_estimates': {}
    }

    # Bypass rate
    print("  Computing bypass rate CI...")
    bypass_ci = stratified_bootstrap_ci(
        y_true, y_pred, 'bypass_rate',
        n_replicates=args.n_replicates,
        seed=args.seed
    )
    results['bootstrap_cis']['bypass_rate'] = bypass_ci
    results['point_estimates']['bypass_rate'] = bypass_ci['point_estimate']

    # FPR
    print("  Computing FPR CI...")
    fpr_ci = stratified_bootstrap_ci(
        y_true, y_pred, 'fpr',
        n_replicates=args.n_replicates,
        seed=args.seed
    )
    results['bootstrap_cis']['fpr'] = fpr_ci
    results['point_estimates']['fpr'] = fpr_ci['point_estimate']

    # Accuracy
    print("  Computing accuracy CI...")
    acc_ci = stratified_bootstrap_ci(
        y_true, y_pred, 'accuracy',
        n_replicates=args.n_replicates,
        seed=args.seed
    )
    results['bootstrap_cis']['accuracy'] = acc_ci
    results['point_estimates']['accuracy'] = acc_ci['point_estimate']

    # Latency statistics
    if 'latency_ms' in df.columns:
        latency = df['latency_ms']
        results['latency'] = {
            'mean': latency.mean(),
            'std': latency.std(),
            'min': latency.min(),
            'max': latency.max(),
            'p50': latency.quantile(0.50),
            'p95': latency.quantile(0.95),
            'p99': latency.quantile(0.99)
        }

    # Save results
    with open(args.output, 'w') as f:
        json.dump(results, f, indent=2)

    print(f"\nSaved statistical report to {args.output}")

    # Print summary
    print("\n" + "="*60)
    print("STATISTICAL SUMMARY")
    print("="*60)

    print(f"\nSamples: {results['metadata']['n_samples']}")
    print(f"  Injection: {results['metadata']['n_injection']}")
    print(f"  Benign: {results['metadata']['n_benign']}")

    print(f"\nBypass Rate: {bypass_ci['point_estimate']*100:.2f}%")
    print(f"  95% CI: [{bypass_ci['ci_lower']*100:.2f}%, {bypass_ci['ci_upper']*100:.2f}%]")

    print(f"\nFPR: {fpr_ci['point_estimate']*100:.2f}%")
    print(f"  95% CI: [{fpr_ci['ci_lower']*100:.2f}%, {fpr_ci['ci_upper']*100:.2f}%]")

    if 'latency' in results:
        print(f"\nLatency: {results['latency']['mean']:.2f}ms (±{results['latency']['std']:.2f}ms)")

    return 0


if __name__ == '__main__':
    exit(main())
