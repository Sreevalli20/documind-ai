# DocuMind Synthetic Business Documents

An original, fully synthetic dataset of multilingual business documents for
document-intelligence fine-tuning and benchmarking.

## Composition

| Split | Examples |
|-------|----------|
| train | 3,000 |
| val   | 500   |
| test  | 500   |

- **Languages**: en, es, fr, de, pt, hi, ar (~uniform)
- **Document types**: invoice, receipt, purchase_order (~uniform)
- **Difficulty axes** (sampled per-example):
  - missing fields (0–30% per optional field)
  - arithmetic inconsistencies (~17% of docs: wrong printed total)
  - OCR-style noise (digit/char corruption, whitespace, line swaps)
  - ambiguous numeric dates (MM/DD vs DD/MM)
  - 6 currencies incl. 0-decimal JPY and RTL Arabic

## Format

`*.jsonl` — one JSON object per line:

- `train.jsonl` / `val.jsonl` / `test.jsonl`: `{"prompt", "completion"}` pairs
  for SFT (Adaption raw mode compatible).
- `all_metadata.jsonl`: same rows plus `id` and `metadata`
  (`document_text`, `truth`, `language`, `doc_type`, `has_inconsistency`).

Splits use disjoint RNG seeds — no document appears in more than one split.

## Regeneration

```bash
python src/data/generate_dataset.py --out data --train 3000 --val 500 --test 500
```

Seed: `20261219` (train), `+1` (val), `+2` (test).

## License

CC-BY-4.0. All content is procedurally generated; no real personal data.
