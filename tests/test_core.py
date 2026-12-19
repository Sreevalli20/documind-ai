import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.generate_dataset import build_document
from src.eval.metrics import evaluate_example, aggregate
from src.inference.extract import parse_json_response


@pytest.fixture
def sample():
    import random
    rng = random.Random(0)
    doc, truth = build_document(rng, "invoice", "en", missing_prob=0.0,
                                inconsistent_prob=1.0, noise_prob=0.0)
    gold = json.loads(json.dumps(truth))
    gold["recomputed_total"] = truth["total"]
    gold["printed_total"] = truth["printed_total"]
    gold["is_arithmetically_consistent"] = truth["is_arithmetically_consistent"]
    return doc, truth, gold


def test_document_generation(sample):
    doc, truth, _ = sample
    assert doc.text
    assert truth["line_items"]
    assert truth["subtotal"] > 0


def test_parse_json_response_clean():
    raw = '{"document_type": "invoice", "vendor": "Acme", "printed_total": 100.0}'
    out = parse_json_response(raw)
    assert out["json_valid"] is True
    assert out["document_type"] == "invoice"
    assert out["vendor"] == "Acme"


def test_parse_json_response_invalid():
    out = parse_json_response("no json here at all")
    assert out.get("json_valid") is False or "raw_output" in out


def test_parse_json_response_trailing_comma():
    raw = '{"vendor": "Acme", "total": 50.0,}'
    out = parse_json_response(raw)
    assert out["vendor"] == "Acme"


def test_evaluate_perfect_prediction(sample):
    doc, truth, gold = sample
    pred = dict(gold)
    pred["recomputed_total"] = truth["total"]
    r = evaluate_example(pred, gold)
    assert r["scalar_fp"] == 0
    assert r["scalar_fn"] == 0
    assert r["arith_correct"] is True


def test_hallucination_detected(sample):
    doc, truth, gold = sample
    # gold has iban=None (missing prob 0 -> maybe present); force test:
    gold2 = dict(gold)
    gold2["iban"] = None
    pred = dict(gold)
    pred["iban"] = "FAKEIBAN123"
    r = evaluate_example(pred, gold2)
    assert r["hallucinated_fields"] >= 1


def test_aggregate():
    results = [{"scalar_tp": 5, "scalar_fp": 1, "scalar_fn": 1,
                "li_tp": 2, "li_fp": 0, "li_fn": 0,
                "exact_match": True, "json_valid": True,
                "arith_correct": True, "missing_field_f1": 1.0,
                "hallucination": False}]
    s = aggregate(results)
    assert s["n"] == 1
    assert s["field_f1"] > 0
    assert s["json_valid_rate"] == 1.0


def test_multilingual_generation():
    import random
    for lang in ["es", "fr", "de", "pt", "hi", "ar"]:
        rng = random.Random(hash(lang) % 1000)
        doc, truth = build_document(rng, "receipt", lang, noise_prob=0.0)
        assert doc.text.strip()
        assert truth["language"] == lang
