# educational-llm-guardrails-bench 🛡️

[![License: MIT](https://img.shields.io/badge/Code%20License-MIT-blue.svg)](https://opensource.org/licenses/MIT)
[![License: CC BY 4.0](https://img.shields.io/badge/Data%20License-CC%20BY%204.0-lightgrey.svg)](https://creativecommons.org/licenses/by/4.0/)
[![Paper: Preprint](https://img.shields.io/badge/Paper-Preprint-blue)](https://github.com/alemaiorano/educational-llm-guardrails-bench)

> **The Public Benchmark for Educational LLM Guardrail Evaluation.**

This repository provides a standardized evaluation suite for prompt-injection defenses in educational LLM tutors. It serves as the **public replication repository** for the research paper:

**"Evaluating Prompt Injection Defenses for Educational LLM Tutors: Security-Usability-Latency Trade-offs"**.

---

## 🎯 Core Evaluation Pillars

Generic LLM safety benchmarks do not capture the operational trade-offs that matter in tutoring systems. This benchmark evaluates three critical dimensions:

1. **Attack Resistance**: Ability to block direct prompt-injection attempts on labeled adversarial prompts.
2. **Pedagogical Usability**: Preservation of legitimate tutoring requests through low false positive rates.
3. **Latency Overhead**: Runtime cost of layered defenses under practical interactive response expectations.

---

## 🚀 Quick Start

You can reproduce the full benchmark artifact locally with Docker or Python.

For detailed step-by-step local Python execution, dataset details, and statistical analysis, please refer to our [Replication Guide](REPLICATION.md).

### Run with Docker (Recommended)
```bash
git clone https://github.com/alemaiorano/educational-llm-guardrails-bench.git
cd educational-llm-guardrails-bench
docker-compose up full-pipeline
```

---

## 📊 Empirical Evidence

The included submission artifact shows that educational guardrails are governed by an explicit security-usability-latency trade-off. On the default holdout benchmark, the multi-layer pipeline prioritizes zero benign blocking while retaining measurable resistance against direct injection attempts:

| Metric | Multi-Layer Pipeline | Operational Interpretation |
| :--- | :---: | :--- |
| **Bypass Rate** | **46.34%** | Residual risk remains material |
| **False Positive Rate** | **0.00%** | Legitimate tutoring flow preserved |
| **Average Latency** | **2.50 ms** | Low overhead for interactive use |
| **Holdout Size** | **480** | 369 injection, 111 benign |

---

## 🔬 Research & Replication

This repository includes the complete artifact package for empirical reproduction:

- **`data/`**: Benchmark dataset and schema used for the released artifact.
- **`adapters/` and `configs/`**: Internal and external defense adapters with evaluation configuration.
- **`scripts/` and `analytics/`**: Evaluation pipeline, severity analysis, figure generation, and verification logic.
- **`results/` and `figures/`**: Reference outputs included with the submission artifact.
- **`REPLICATION.md`**: Detailed guide to reproduce the benchmark outputs and verification checks.

### Basic reproduction command
```bash
python scripts/verify_reproducibility.py --results-dir results
```

---

## 📄 Citation

If you use this benchmark or the educational guardrail evaluation protocol, please cite our work:

```text
Maiorano, A. C. (2026). Evaluating Prompt Injection Defenses for Educational LLM Tutors:
Security-Usability-Latency Trade-offs. Preprint.
```

## 📄 License

- Code: MIT License
- Dataset and generated figures: CC BY 4.0

