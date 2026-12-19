# LinkedIn announcement (draft — post manually or via authorized account)

🚀 I built DocuMind AI — an adaptive multilingual document intelligence model for the Adaptive Intelligence Challenge 2026 (HackCulture × Adaption).

Most document AI is static and English-first. DocuMind extracts structured, validated JSON from invoices, receipts and purchase orders across 7 languages (EN/ES/FR/DE/PT/HI/AR) — including noisy OCR text — and it refuses to hallucinate: missing fields return null, and it recomputes totals to flag arithmetic inconsistencies automatically.

How it was built on Adaption:
• Adaptive Data — 4,000 procedurally generated multilingual business docs → training-ready prompt/completion pairs
• AutoScientist — co-optimized data + training recipe for a custom LoRA on Qwen2.5-1.5B
• Benchmarked vs the base model on a held-out, leakage-free test split: field-level F1, exact match, JSON validity, hallucination rate

🔓 Fully open: code on GitHub, weights on Hugging Face, dataset + benchmarks on Kaggle.

#AdaptiveIntelligenceChallenge #HackCulture #Adaption #OpenSource #DocumentAI
