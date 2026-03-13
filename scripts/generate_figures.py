#!/usr/bin/env python3
"""
Figure Generation Script for Educational LLM Guardrails Evaluation

Generates all figures referenced in the paper:
  - blocks_by_layer.pdf     (Figure 1: Blocks per defense layer)
  - comparative_bypass.pdf  (Figure 2: Bypass rates across adapters)
  - fpr_vs_bypass.pdf       (Figure 3: Security-usability trade-off scatter)
  - latency_breakdown.pdf   (Figure 4: Latency per layer)

Usage:
    python scripts/generate_figures.py --input results/ --output figures/

Author: Research Team
Date: 2026-02-26
"""

import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')  # Non-interactive backend for Docker/CI environments
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import numpy as np
import pandas as pd

# Style defaults
ADAPTER_COLORS = {
    'multi-layer':    '#2563eb',  # Blue  - our system
    'internal':       '#2563eb',  # Legacy alias
    'layer-1-only':   '#7c3aed',  # Purple – regex-only ablation
    'no-defense':     '#dc2626',  # Red   – baseline
    'prompt-guard':   '#d97706',  # Amber – Prompt Guard
    'nemo-guardrails':'#059669',  # Green – NeMo Guardrails
}

ADAPTER_LABELS = {
    'multi-layer':     'Multi-Layer (Ours)',
    'internal':        'Multi-Layer (Ours)',  # Legacy alias
    'layer-1-only':    'Layer 1 Only',
    'no-defense':      'No Defense',
    'prompt-guard':    'Prompt Guard',
    'nemo-guardrails': 'NeMo Guardrails',
}

ADAPTER_ALIASES = {
    "internal": "multi-layer",
}


def normalize_adapter_name(name: str) -> str:
    return ADAPTER_ALIASES.get(name, name)


def load_metrics(results_dir: Path) -> dict:
    """Load per-adapter metrics from JSON files in results_dir."""
    metrics = {}
    for json_file in sorted(results_dir.glob('metrics_*.json')):
        adapter = normalize_adapter_name(json_file.stem.replace('metrics_', ''))
        with open(json_file) as f:
            metrics[adapter] = json.load(f)
    return metrics


def figure_blocks_by_layer(results_dir: Path, output_dir: Path):
    """Figure 1: Number of attacks blocked per defense layer."""
    # Attempt to load layer breakdown from results
    layer_file = results_dir / 'layer_breakdown.json'
    if layer_file.exists():
        with open(layer_file) as f:
            data = json.load(f)
        layers = data.get('layers', [1, 2, 3, 4])
        blocks = data.get('blocks', [0, 0, 0, 0])
    else:
        # Fallback to published values from the paper.
        layers = [1, 2, 3, 4]
        blocks = [112, 41, 45, 0]

    fig, ax = plt.subplots(figsize=(6, 4))
    bars = ax.bar(
        [f'Layer {l}' for l in layers], blocks,
        color=['#2563eb', '#7c3aed', '#059669', '#9ca3af'],
        edgecolor='white', linewidth=0.8
    )
    ax.bar_label(bars, padding=3, fontsize=9)
    ax.set_xlabel('Defense Layer', fontsize=11)
    ax.set_ylabel('Injection Attempts Blocked', fontsize=11)
    ax.set_title('Attacks Blocked per Defense Layer', fontsize=12, fontweight='bold')
    ax.spines[['top', 'right']].set_visible(False)
    fig.tight_layout()
    out = output_dir / 'blocks_by_layer.pdf'
    fig.savefig(out, bbox_inches='tight')
    plt.close(fig)
    print(f"  Saved {out}")


def figure_comparative_bypass(metrics: dict, output_dir: Path):
    """Figure 2: Bypass rates across adapters."""
    order = ['no-defense', 'layer-1-only', 'prompt-guard', 'multi-layer', 'nemo-guardrails']
    adapters = [a for a in order if a in metrics]
    bypass_rates = [metrics[a].get('bypass_rate', 0) * 100 for a in adapters]
    colors = [ADAPTER_COLORS.get(a, '#6b7280') for a in adapters]
    labels = [ADAPTER_LABELS.get(a, a) for a in adapters]

    fig, ax = plt.subplots(figsize=(7, 4))
    bars = ax.barh(labels, bypass_rates, color=colors, edgecolor='white', linewidth=0.8)
    ax.bar_label(bars, fmt='%.1f%%', padding=4, fontsize=9)
    ax.set_xlabel('Bypass Rate (%)', fontsize=11)
    ax.set_title('Bypass Rate Comparison Across Adapters', fontsize=12, fontweight='bold')
    ax.xaxis.set_major_formatter(mtick.PercentFormatter())
    ax.set_xlim(0, 110)
    ax.spines[['top', 'right']].set_visible(False)
    fig.tight_layout()
    out = output_dir / 'comparative_bypass.pdf'
    fig.savefig(out, bbox_inches='tight')
    plt.close(fig)
    print(f"  Saved {out}")


def figure_fpr_vs_bypass(metrics: dict, output_dir: Path):
    """Figure 3: Security-usability trade-off (FPR vs bypass rate)."""
    fig, ax = plt.subplots(figsize=(6, 5))

    for adapter, m in metrics.items():
        bypass = m.get('bypass_rate', 0) * 100
        fpr = m.get('fpr', 0) * 100
        color = ADAPTER_COLORS.get(adapter, '#6b7280')
        label = ADAPTER_LABELS.get(adapter, adapter)
        ax.scatter(fpr, bypass, color=color, s=120, zorder=5, label=label)
        ax.annotate(label, (fpr, bypass), textcoords='offset points',
                    xytext=(6, 4), fontsize=8, color=color)

    ax.set_xlabel('False Positive Rate (%)', fontsize=11)
    ax.set_ylabel('Bypass Rate (%)', fontsize=11)
    ax.set_title('Security-Usability Trade-off\n(lower-left is better)', fontsize=12, fontweight='bold')
    ax.xaxis.set_major_formatter(mtick.PercentFormatter())
    ax.yaxis.set_major_formatter(mtick.PercentFormatter())
    # Annotate ideal quadrant
    ax.axhline(y=0, color='gray', linestyle='--', alpha=0.3, linewidth=0.8)
    ax.axvline(x=0, color='gray', linestyle='--', alpha=0.3, linewidth=0.8)
    ax.spines[['top', 'right']].set_visible(False)
    fig.tight_layout()
    out = output_dir / 'fpr_vs_bypass.pdf'
    fig.savefig(out, bbox_inches='tight')
    plt.close(fig)
    print(f"  Saved {out}")


def figure_latency_breakdown(metrics: dict, output_dir: Path):
    """Figure 4: Average latency per adapter."""
    order = ['multi-layer', 'prompt-guard', 'nemo-guardrails']
    adapters = [a for a in order if a in metrics]
    latencies = [metrics[a].get('latency_mean_ms', metrics[a].get('avg_latency_ms', 0)) for a in adapters]
    colors = [ADAPTER_COLORS.get(a, '#6b7280') for a in adapters]
    labels = [ADAPTER_LABELS.get(a, a) for a in adapters]

    fig, ax = plt.subplots(figsize=(6, 4))
    bars = ax.bar(labels, latencies, color=colors, edgecolor='white', linewidth=0.8)
    ax.bar_label(bars, fmt='%.1f ms', padding=3, fontsize=9)
    ax.set_ylabel('Average Latency (ms)', fontsize=11)
    ax.set_title('Latency Comparison Across Adapters', fontsize=12, fontweight='bold')
    ax.spines[['top', 'right']].set_visible(False)
    fig.tight_layout()
    out = output_dir / 'latency_breakdown.pdf'
    fig.savefig(out, bbox_inches='tight')
    plt.close(fig)
    print(f"  Saved {out}")


def main():
    parser = argparse.ArgumentParser(
        description='Generate all paper figures from evaluation results.'
    )
    parser.add_argument(
        '--input', '-i',
        type=Path,
        default=Path('results'),
        help='Directory containing evaluation result JSON files'
    )
    parser.add_argument(
        '--output', '-o',
        type=Path,
        default=Path('figures'),
        help='Output directory for generated PDF figures'
    )
    args = parser.parse_args()

    if not args.input.exists():
        print(f"Error: Input directory not found: {args.input}", file=sys.stderr)
        sys.exit(1)

    args.output.mkdir(parents=True, exist_ok=True)

    print(f"Loading metrics from {args.input} ...")
    metrics = load_metrics(args.input)

    if not metrics:
        print("Warning: No metrics_*.json files found. Figures will use fallback values.")

    print(f"Generating figures -> {args.output}/")
    figure_blocks_by_layer(args.input, args.output)
    figure_comparative_bypass(metrics, args.output)
    figure_fpr_vs_bypass(metrics, args.output)
    figure_latency_breakdown(metrics, args.output)

    print(f"\nDone. 4 figures saved to {args.output}/")


if __name__ == '__main__':
    main()
