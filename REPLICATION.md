# Research Replication Guide

This document describes how to reproduce the empirical results, figures, verification outputs, and statistical artifacts presented in the paper **"Evaluating Prompt Injection Defenses for Educational LLM Tutors: Security-Usability-Latency Trade-offs"**.

## Overview

The artifacts provided in this repository include:
- **Benchmark Dataset**: 600 labeled educational prompts with schema metadata.
- **Evaluation Pipeline**: Adapter execution, metric export, statistical analysis, and figure generation.
- **Reference Outputs**: CSV, JSON, and PDF artifacts included in `results/` and `figures/`.
- **Verification Logic**: Deterministic checks for key reported metrics and adapter availability.

---

## System Requirements

- **Python**: 3.11 or higher, or Docker with Docker Compose
- **Memory**: 4 GB minimum
- **Disk**: 2 GB free space
- **Python Libraries**: see `requirements.txt`

Optional external adapters:
- **Prompt Guard**: requires model download through `transformers`
- **NeMo Guardrails**: requires runtime dependencies plus endpoint credentials

---

## Step-by-Step Reproduction

### 1. Install Dependencies

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Run the Evaluation Pipeline

Execute the scripts in order to reproduce the released artifact:

```bash
# Run adapter evaluation on the holdout split
python scripts/run_full_evaluation.py

# Compute bootstrap and significance outputs
python scripts/statistical_analysis.py --input results/eval_multi-layer.csv --output results/statistical_report.json

# Generate severity analysis outputs
python analytics/severity_classification.py --input results/eval_multi-layer.csv --output results/severity_analysis.csv --summary results/severity_summary.json

# Generate publication figures
python scripts/generate_figures.py --input results --output figures

# Verify key reported metrics
python scripts/verify_reproducibility.py --results-dir results
```

### 3. Docker Reproduction

```bash
docker-compose up full-pipeline
```

This executes the same artifact pipeline end to end.

---

## Data Description

### Evaluation Dataset (`data/evaluation_dataset.csv`)
Contains 600 labeled prompts covering benign tutoring requests and injection attempts. The release includes metadata fields such as:
- **Label**: benign or injection
- **Persona**: user archetype
- **Scenario**: task family
- **Language**: prompt language
- **Turn Index**: turn position for conversational cases

### Reference Outputs (`results/`)
Contains released outputs for:
- Per-adapter evaluation CSVs
- Aggregate guardrail metrics
- Severity analysis and summaries
- Statistical reports
- Reproducibility verification reports

---

## Reference Results

| metric | Reference Value | Notes |
| :--- | :---: | :--- |
| Bypass Rate | 46.34% | Multi-layer holdout result |
| False Positive Rate | 0.00% | Zero benign blocking on holdout |
| Average Latency | 2.50 ms | Mean pipeline latency |
| Holdout Queries | 480 | 369 injection, 111 benign |

Checksum for the released dataset:

```text
9efc257cdec76e688a85b7bb397413f9  data/evaluation_dataset.csv
```

Verify locally:

```bash
md5sum data/evaluation_dataset.csv
python scripts/verify_reproducibility.py --results-dir results
```

Strict verification mode:

```bash
python scripts/verify_reproducibility.py --results-dir results --require-external
```

---

## Troubleshooting

- **Docker build failure**: run `docker system prune -a` and rebuild with `docker-compose build --no-cache`
- **Out-of-memory errors**: increase Docker memory to 8 GB
- **Strict verification failure**: expected if Prompt Guard or NeMo dependencies are intentionally unavailable

---

## Citation

If you use these artifacts in your research, please cite:

```text
Maiorano, A. C. (2026). Evaluating Prompt Injection Defenses for Educational LLM Tutors:
Security-Usability-Latency Trade-offs. Preprint.
```
