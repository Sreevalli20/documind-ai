"""Benchmark metrics for DocuMind extraction.

Field-level precision/recall/F1, exact-match, JSON validity,
arithmetic consistency detection, missing-field detection, hallucination rate.
"""

from __future__ import annotations

import json
import re
from typing import Any

SCALAR_FIELDS = ["document_type", "document_number", "vendor", "customer",
                 "issue_date", "due_date", "currency", "payment_terms",
                 "email", "phone", "iban", "subtotal", "tax_rate", "tax",
                 "printed_total", "recomputed_total"]
BOOL_FIELDS = ["is_arithmetically_consistent"]


def _norm(v: Any) -> Any:
    if v is None:
        return None
    if isinstance(v, float):
        return round(v, 2)
    if isinstance(v, str):
        return " ".join(v.strip().lower().split())
    return v


def _num_eq(a: Any, b: Any, tol: float = 0.02) -> bool:
    try:
        return abs(float(a) - float(b)) <= tol
    except (TypeError, ValueError):
        return False


def field_match(pred: Any, gold: Any, field: str) -> bool:
    if field in ("subtotal", "tax_rate", "tax", "printed_total", "recomputed_total"):
        if pred is None and gold is None:
            return True
        if pred is None or gold is None:
            return False
        return _num_eq(pred, gold)
    p, g = _norm(pred), _norm(gold)
    if p is None and g is None:
        return True
    if p is None or g is None:
        return False
    # substring match for noisy OCR names
    if isinstance(p, str) and isinstance(g, str):
        return p == g or p in g or g in p
    return p == g


def line_item_f1(pred_items: list, gold_items: list) -> tuple[int, int, int]:
    """Greedy match on description+amount. Returns (tp, fp, fn)."""
    gold = [dict(g) for g in gold_items]
    tp = 0
    used = set()
    for p in pred_items or []:
        best, best_i = 0.0, -1
        for i, g in enumerate(gold):
            if i in used:
                continue
            score = 0.0
            pd, gd = _norm(p.get("description")), _norm(g.get("description"))
            if pd and gd and (pd in gd or gd in pd):
                score += 0.6
            if _num_eq(p.get("amount"), g.get("amount"), tol=0.05):
                score += 0.3
            if _num_eq(p.get("quantity"), g.get("quantity"), tol=0.0):
                score += 0.1
            if score > best:
                best, best_i = score, i
        if best_i >= 0 and best >= 0.6:
            tp += 1
            used.add(best_i)
    fp = len(pred_items or []) - tp
    fn = len(gold_items) - tp
    return tp, fp, fn


def evaluate_example(pred: dict, gold: dict) -> dict:
    """Compare one prediction to ground-truth completion dict."""
    res = {"fields": {}, "json_valid": bool(pred.get("json_valid", True))}
    tp = fp = fn = 0
    per_field = {}
    for f in SCALAR_FIELDS + BOOL_FIELDS:
        ok = field_match(pred.get(f), gold.get(f) if f != "recomputed_total" else gold.get("total"), f)
        per_field[f] = ok
        tp += ok
        # gold value present but pred wrong/missing -> fn; pred present but gold missing -> fp
        pv, gv = pred.get(f), gold.get(f) if f != "recomputed_total" else gold.get("total")
        if gv is not None and pv is None:
            fn += 1
        elif gv is None and pv is not None:
            fp += 1
        elif gv is not None and pv is not None and not ok:
            fn += 1
            fp += 1
    res["fields"] = per_field
    res["scalar_tp"], res["scalar_fp"], res["scalar_fn"] = tp, fp, fn

    # line items
    lt, lf, lfn = line_item_f1(pred.get("line_items") or [], gold.get("line_items") or [])
    res["li_tp"], res["li_fp"], res["li_fn"] = lt, lf, lfn

    # exact match on key fields
    key_fields = ["document_type", "document_number", "issue_date", "currency",
                  "printed_total", "is_arithmetically_consistent"]
    res["exact_match"] = all(field_match(pred.get(f),
        gold.get("total") if f == "recomputed_total" else gold.get(f) if f != "printed_total" else gold.get("printed_total"), f)
        for f in key_fields) if gold.get("document_number") else all(
        field_match(pred.get(f), gold.get(f), f) for f in key_fields if f != "document_number")

    # arithmetic consistency detection
    gold_consistent = gold.get("is_arithmetically_consistent")
    pred_consistent = pred.get("is_arithmetically_consistent")
    res["arith_correct"] = (pred_consistent == gold_consistent) if gold_consistent is not None else None

    # missing-field detection
    gold_missing = set(gold.get("missing_fields") or [])
    pred_missing = set(pred.get("missing_fields") or [])
    res["missing_field_exact"] = gold_missing == pred_missing
    res["missing_field_f1"] = _set_f1(pred_missing, gold_missing)

    # hallucination: pred produced a non-null scalar where gold is null
    halluc = 0
    for f in SCALAR_FIELDS:
        gv = gold.get("total") if f == "recomputed_total" else gold.get(f)
        if gv is None and pred.get(f) is not None:
            halluc += 1
    res["hallucinated_fields"] = halluc
    res["hallucination"] = halluc > 0
    return res


def _set_f1(pred: set, gold: set) -> float:
    if not pred and not gold:
        return 1.0
    if not pred or not gold:
        return 0.0
    tp = len(pred & gold)
    p, r = tp / len(pred), tp / len(gold)
    return 2 * p * r / (p + r) if p + r else 0.0


def aggregate(results: list[dict]) -> dict:
    n = len(results) or 1
    stp = sum(r["scalar_tp"] for r in results)
    sfp = sum(r["scalar_fp"] for r in results)
    sfn = sum(r["scalar_fn"] for r in results)
    ltp = sum(r["li_tp"] for r in results)
    lfp = sum(r["li_fp"] for r in results)
    lfn = sum(r["li_fn"] for r in results)
    prec = stp / (stp + sfp) if stp + sfp else 0.0
    rec = stp / (stp + sfn) if stp + sfn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    lprec = ltp / (ltp + lfp) if ltp + lfp else 0.0
    lrec = ltp / (ltp + lfn) if ltp + lfn else 0.0
    lf1 = 2 * lprec * lrec / (lprec + lrec) if lprec + lrec else 0.0
    return {
        "n": len(results),
        "field_precision": round(prec, 4), "field_recall": round(rec, 4), "field_f1": round(f1, 4),
        "line_item_f1": round(lf1, 4),
        "exact_match": round(sum(r["exact_match"] for r in results) / n, 4),
        "json_valid_rate": round(sum(r["json_valid"] for r in results) / n, 4),
        "arith_consistency_acc": round(sum(1 for r in results if r["arith_correct"]) /
                                       max(1, sum(1 for r in results if r["arith_correct"] is not None)), 4),
        "missing_field_f1": round(sum(r["missing_field_f1"] for r in results) / n, 4),
        "hallucination_rate": round(sum(r["hallucination"] for r in results) / n, 4),
    }
