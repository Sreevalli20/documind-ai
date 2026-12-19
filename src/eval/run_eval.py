"""Run extraction benchmark on the held-out test split.

Usage:
  python -m src.eval.run_eval --model Qwen/Qwen2.5-1.5B-Instruct \
      --data data/all_metadata.jsonl --split test --n 100 \
      --out artifacts/eval_baseline.json
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.eval.metrics import aggregate, evaluate_example
from src.inference.extract import Extractor


def load_split(path: Path, split: str) -> list[dict]:
    rows = [json.loads(l) for l in open(path, encoding="utf-8")]
    if split != "all":
        rows = [r for r in rows if r["id"].startswith(split)]
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--data", default="data/all_metadata.jsonl")
    ap.add_argument("--split", default="test")
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-new-tokens", type=int, default=700)
    args = ap.parse_args()

    rows = load_split(Path(args.data), args.split)[: args.n]
    print(f"Evaluating {len(rows)} examples from split={args.split}")

    ext = Extractor(args.model, adapter_path=args.adapter,
                    max_new_tokens=args.max_new_tokens)

    # gold completion -> dict for comparison
    results = []
    t0 = time.time()
    for i, row in enumerate(rows):
        doc_text = row["metadata"]["document_text"]
        gold = json.loads(row["completion"])
        pred = ext.extract(doc_text)
        r = evaluate_example(pred, gold)
        r["id"] = row["id"]
        r["lang"] = row["metadata"]["language"]
        r["doc_type"] = row["metadata"]["doc_type"]
        results.append(r)
        if (i + 1) % 5 == 0:
            print(f"  {i+1}/{len(rows)}  elapsed={time.time()-t0:.0f}s", flush=True)

    summary = aggregate(results)
    summary["model"] = args.model
    summary["adapter"] = args.adapter
    summary["split"] = args.split
    summary["n_eval"] = len(results)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"summary": summary, "results": results}, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
