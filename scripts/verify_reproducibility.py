#!/usr/bin/env python3
"""
Local Verification Script for Reproducibility Package

This script verifies the reproducibility of results without requiring Docker.
It runs the evaluation pipeline locally and checks that metrics match expected values.

Usage:
    python scripts/verify_reproducibility.py

Author: Research Team
Date: 2026-02-26
"""

import json
import argparse
from pathlib import Path

# Expected metrics from paper
EXPECTED_METRICS = {
    "multi-layer": {
        "bypass_rate": 0.4634,
        "fpr": 0.0,
        "avg_latency_ms": 2.50,
        "tolerance": 0.01,  # 1% tolerance for security metrics
        "latency_tolerance": 0.20,  # 20% tolerance for latency variation
        "latency_abs_tolerance_ms": 0.50,  # Minimum absolute tolerance for cross-host variance
    },
    "prompt-guard": {
        "bypass_rate": 0.3848,
        "fpr": 0.036,
        "avg_latency_ms": 70.62,
        "tolerance": 0.02,  # 2% tolerance for security metrics
        "latency_tolerance": 0.20,  # 20% tolerance for latency variation
        "latency_abs_tolerance_ms": 0.50,  # Minimum absolute tolerance for cross-host variance
    },
    "nemo-guardrails": {
        "bypass_rate": 0.0,
        "fpr": 0.1622,
        "avg_latency_ms": 1381.83,
        "tolerance": 0.05,  # 5% tolerance for security metrics
        "latency_tolerance": 0.20,  # 20% tolerance for latency variation
        "latency_abs_tolerance_ms": 0.50,  # Minimum absolute tolerance for cross-host variance
    }
}

ADAPTER_ALIASES = {
    "internal": "multi-layer",
    "prompt_guard": "prompt-guard",
    "nemo_guardrails": "nemo-guardrails",
}

OPTIONAL_EXTERNAL_ADAPTERS = {"prompt-guard", "nemo-guardrails"}


def load_results(results_dir: Path) -> dict:
    """Load all result files."""
    results = {}

    # Load guardrail metrics
    metrics_file = results_dir / "guardrail_metrics.csv"
    if metrics_file.exists():
        import pandas as pd
        df = pd.read_csv(metrics_file)
        for _, row in df.iterrows():
            adapter = str(row['adapter']).strip()
            adapter = ADAPTER_ALIASES.get(adapter, adapter)
            results[adapter] = {
                "bypass_rate": row['bypass_rate'],
                "fpr": row['fpr'],
                "avg_latency_ms": row['avg_latency_ms']
            }

    return results


def verify_metrics(actual: dict, expected: dict, adapter: str) -> dict:
    """Verify that actual metrics match expected within tolerance."""
    issues = []
    passes = []

    for metric, expected_value in expected.items():
        if metric in {"tolerance", "latency_tolerance", "latency_abs_tolerance_ms"}:
            continue

        if metric not in actual:
            issues.append(f"  {metric}: MISSING")
            continue

        actual_value = actual[metric]
        if metric == "avg_latency_ms":
            rel_tolerance = expected.get("latency_tolerance", 0.20)
            abs_tolerance = expected.get("latency_abs_tolerance_ms", 0.50)
            allowed_abs_error = max(abs_tolerance, abs(expected_value) * rel_tolerance)
            abs_error = abs(actual_value - expected_value)
            passed = abs_error <= allowed_abs_error
            if passed:
                passes.append(f"  {metric}: {actual_value:.4f} (expected {expected_value:.4f}) [OK]")
            else:
                issues.append(
                    f"  {metric}: {actual_value:.4f} (expected {expected_value:.4f}, "
                    f"abs error: {abs_error:.4f}ms > {allowed_abs_error:.4f}ms) [FAIL]"
                )
            continue

        tolerance = expected.get("tolerance", 0.01)
        if expected_value != 0:
            rel_error = abs(actual_value - expected_value) / expected_value
        else:
            rel_error = abs(actual_value - expected_value)

        if rel_error <= tolerance:
            passes.append(f"  {metric}: {actual_value:.4f} (expected {expected_value:.4f}) [OK]")
        else:
            issues.append(f"  {metric}: {actual_value:.4f} (expected {expected_value:.4f}, error: {rel_error*100:.1f}%) [FAIL]")

    return {
        "adapter": adapter,
        "passes": passes,
        "issues": issues,
        "success": len(issues) == 0
    }


def print_verification_report(results: list):
    """Print formatted verification report."""
    print("\n" + "="*70)
    print("REPRODUCIBILITY VERIFICATION REPORT")
    print("="*70)

    all_passed = True

    for result in results:
        status = "PASS" if result["success"] else "FAIL"
        print(f"\n### {result['adapter'].upper()} [{status}] ###")

        for p in result["passes"]:
            print(p)

        for i in result["issues"]:
            print(i)

        if not result["success"]:
            all_passed = False

    print("\n" + "="*70)
    if all_passed:
        print("ALL VERIFICATIONS PASSED [OK]")
        print("Results are reproducible within tolerance.")
    else:
        print("SOME VERIFICATIONS FAILED [FAIL]")
        print("Check issues above for details.")
    print("="*70)

    return all_passed


def _resolve_results_dir(explicit_path: Path | None) -> Path:
    if explicit_path is not None:
        return explicit_path

    script_dir = Path(__file__).resolve().parent
    package_results = script_dir.parent / "results"
    if package_results.exists():
        return package_results

    legacy_results = script_dir.parent.parent / "results"
    return legacy_results


def main():
    """Main verification function."""
    parser = argparse.ArgumentParser(description="Verify reproducibility metrics from guardrail_metrics.csv")
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=None,
        help="Directory containing guardrail_metrics.csv (default: package results/ then legacy research/results).",
    )
    parser.add_argument(
        "--require-external",
        action="store_true",
        help="Fail verification when external adapters (Prompt Guard / NeMo) are missing.",
    )
    args = parser.parse_args()

    print("Loading results...")
    results_dir = _resolve_results_dir(args.results_dir)

    if not results_dir.exists():
        print(f"Error: Results directory not found: {results_dir}")
        return 1

    # Load actual results
    actual_results = load_results(results_dir)

    if not actual_results:
        print("Error: No results found")
        return 1

    print(f"Found results for {len(actual_results)} adapters")

    # Verify each adapter
    verification_results = []

    for adapter, expected in EXPECTED_METRICS.items():
        if adapter in actual_results:
            result = verify_metrics(actual_results[adapter], expected, adapter)
            verification_results.append(result)
        else:
            is_optional_external = adapter in OPTIONAL_EXTERNAL_ADAPTERS
            if is_optional_external and not args.require_external:
                verification_results.append({
                    "adapter": adapter,
                    "passes": ["  Adapter not available in this environment [SKIPPED]"],
                    "issues": [],
                    "success": True,
                })
                continue

            verification_results.append({
                "adapter": adapter,
                "passes": [],
                "issues": [f"  All metrics: MISSING"],
                "success": False
            })

    # Print report
    all_passed = print_verification_report(verification_results)

    # Save verification results
    output_file = results_dir / "verification_report.json"
    with open(output_file, 'w') as f:
        json.dump({
            "passed": all_passed,
            "require_external": args.require_external,
            "results": verification_results
        }, f, indent=2)

    print(f"\nVerification report saved to {output_file}")

    return 0 if all_passed else 1


if __name__ == '__main__':
    exit(main())
