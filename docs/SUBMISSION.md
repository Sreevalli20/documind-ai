# DocuMind AI — Adaptive Multilingual Document Intelligence

*A custom open-weight model for structured extraction from real-world business documents.*

## What it does

DocuMind AI reads invoices, receipts and purchase orders — in English, Spanish,
French, German, Portuguese, Hindi and Arabic, including noisy OCR-style text —
and returns validated structured JSON:

- all key fields (vendor, customer, dates, currency, line items, totals)
- `null` for anything not evidenced in the document — it does not hallucinate
- recomputed subtotal/tax/total with inconsistency detection
  (`is_arithmetically_consistent`, `inconsistency_type`)
- missing-field report and a confidence score

## How it was built (Adaption adaptive intelligence pipeline)

1. **Adaptive Data** — 4,000 procedurally generated multilingual documents
   (seeded, reproducible) converted to prompt/completion pairs and adapted
   with evidence-extraction and schema-validity policies.
2. **AutoScientist** — co-optimized the training data and recipe against a
   target win-rate.
3. **Release** — open weights on Hugging Face, dataset + benchmarks on Kaggle,
   code on GitHub.

## Results

See `artifacts/` benchmark JSONs and the Kaggle dataset card for measured
field-level P/R/F1 vs the Qwen2.5-1.5B-Instruct baseline on a held-out,
leakage-free test split.

## Links

- GitHub: _added on release_
- Hugging Face model: _added on release_
- Kaggle dataset: _added on release_
- Live demo: FastAPI + Streamlit dashboard in this repo
