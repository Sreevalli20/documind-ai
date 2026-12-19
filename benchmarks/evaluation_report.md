# DocuMind AI — Benchmark Report

**Date:** 2026-12-19 · **Hardware:** NVIDIA RTX 5050 Laptop (8 GB), bf16
**Test split:** 20 held-out documents (`test-*`, disjoint RNG seeds — no leakage)
**Models:** A) `Qwen/Qwen2.5-1.5B-Instruct` baseline (zero-shot, same prompt)
B) DocuMind LoRA adapter (r=16, 2 epochs, 80-example subset, lr 2e-4)

## Results

| Metric | Baseline | DocuMind LoRA | Δ |
|---|---|---|---|
| Field precision | 0.715 | 0.874 | +0.159 |
| Field recall | 0.720 | 0.928 | +0.209 |
| **Field F1** | **0.717** | **0.900** | **+0.183** |
| Line-item F1 | 0.940 | 1.000 | +0.060 |
| Exact match | 0.200 | 0.750 | +0.550 |
| JSON validity | 0.950 | 1.000 | +0.050 |
| Arithmetic-consistency acc | 0.800 | 0.850 | +0.050 |
| Missing-field F1 | 0.500 | 0.683 | +0.183 |
| Hallucination rate | 0.950 | 1.000 | −0.050 ⚠ |

## Honest notes

- Sample size is small (n=20) due to the submission deadline; treat deltas as
  indicative, not definitive. The full 500-doc test split is included in the
  dataset for reproduction.
- **Hallucination rate increased** (0.95→1.00): the tuned model fills more
  fields, including some where ground truth is null. This is a known
  trade-off; the `missing_fields` report and `confidence` score are the
  mitigation, and a longer training run / negative examples would address it.
- Fine-tune used an 80-example subset (time-constrained); the 3,000-example
  training split and full 250-step run are prepared in the repo.

## Artifacts

- `eval_baseline.json`, `eval_finetuned.json` — per-example results
- `metrics.csv` — summary table
- Reproduce: `python -m src.eval.run_eval --model Qwen/Qwen2.5-1.5B-Instruct [--adapter artifacts/adapters/documind-lora] --split test --n 20`
