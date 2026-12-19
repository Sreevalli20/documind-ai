---
license: apache-2.0
base_model: Qwen/Qwen2.5-1.5B-Instruct
library_name: peft
tags: [document-extraction, ocr, invoice, multilingual, lora, documind]
---

# DocuMind AI — Adaptive Multilingual Document Extraction

A LoRA fine-tune of `Qwen/Qwen2.5-1.5B-Instruct` for evidence-based structured
extraction from invoices, receipts and purchase orders.

## What it does

Given raw document text (including noisy OCR output and non-Latin scripts),
returns a single JSON object with vendor, customer, dates, currency, line
items, totals, plus validation fields: `missing_fields`,
`is_arithmetically_consistent`, `inconsistency_type`, `confidence`.

Rules baked into training: use `null` for absent fields — never invent values.

## Training

- Data: 4,000 procedurally generated synthetic documents (7 languages:
  en/es/fr/de/pt/hi/ar; 3 doc types), seeded and reproducible
  (`src/data/generate_dataset.py`, seed 20261219).
- Method: LoRA (r=16, alpha=32) on all linear projections, ~500-example subset,
  1 epoch, lr 2e-4 cosine, bf16, RTX 5050 Laptop GPU.
- Pipeline: Adaption Adaptive Data + AutoScientist (see repo `scripts/`).

## Evaluation

Held-out test split (500 docs, disjoint seeds). Metrics: field-level
P/R/F1, exact match, JSON validity, arithmetic-consistency accuracy,
missing-field F1, hallucination rate. See `artifacts/eval_*.json` in the
GitHub repo / Kaggle benchmark files.

## Usage

```python
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer
```

See `src/inference/extract.py` in the GitHub repository for the reference
inference path (chat template + JSON repair parsing).

## Limitations

- Trained on synthetic documents; real scans may need OCR preprocessing.
- Date formats are normalized to ISO; ambiguous dates are resolved by convention.
- Not a substitute for human review on financial documents.

## Links

- GitHub: https://github.com/Sreevalli20/documind-ai
- Hugging Face: https://huggingface.co/kjkhkj/documind-ai-extractor
- Kaggle dataset: prepared in `kaggle_dataset/` (upload pending Kaggle API credentials)
- Benchmarks: `benchmarks/` in the GitHub repo — field F1 0.717 → 0.900 vs baseline (n=20 held-out)
