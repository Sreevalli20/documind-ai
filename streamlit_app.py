"""DocuMind AI — Streamlit dashboard."""

import json
import sys
from pathlib import Path

import pandas as pd
import requests
import streamlit as st

API = "http://localhost:8000"

st.set_page_config(page_title="DocuMind AI", page_icon="📄", layout="wide")
st.title("DocuMind AI — Adaptive Multilingual Document Intelligence")
st.caption("Extract structured JSON from invoices, receipts & purchase orders — "
           "with validation, inconsistency detection and hallucination guards.")

page = st.sidebar.radio("Navigate", ["Extract", "Benchmark", "Model Info", "Dataset"])


def render_result(res: dict):
    valid = res.pop("json_valid", None)
    raw = res.pop("raw_output", None)
    if raw:
        st.error("Model output was not valid JSON.")
        st.code(raw[:2000])
    cols = st.columns(3)
    cols[0].metric("Document", res.get("document_type") or "—")
    cols[1].metric("Number", res.get("document_number") or "—")
    cols[2].metric("Total", res.get("printed_total") if res.get("printed_total") is not None else "—")

    left, right = st.columns(2)
    with left:
        st.subheader("Extracted fields")
        fields = {k: v for k, v in res.items()
                  if k not in ("line_items", "missing_fields")}
        st.json(fields)
        if res.get("line_items"):
            st.subheader("Line items")
            st.dataframe(pd.json_normalize(res["line_items"]))
    with right:
        st.subheader("Validation report")
        st.write(f"**Arithmetic consistent:** {res.get('is_arithmetically_consistent')}")
        st.write(f"**Inconsistency:** {res.get('inconsistency_type') or 'none'}")
        st.write(f"**Missing fields:** {', '.join(res.get('missing_fields') or []) or 'none'}")
        st.write(f"**Confidence:** {res.get('confidence')}")
        if res.get("recomputed_total") is not None and res.get("printed_total") is not None:
            st.write(f"**Printed total:** {res['printed_total']}  |  "
                     f"**Recomputed:** {res['recomputed_total']}")


if page == "Extract":
    up = st.file_uploader("Upload a document (.txt)", type=["txt"])
    manual = st.text_area("Or paste document text", height=250)
    text = ""
    if up is not None:
        text = up.read().decode("utf-8", errors="replace")
    elif manual.strip():
        text = manual
    if st.button("Extract", type="primary") and text:
        with st.spinner("Running extraction..."):
            try:
                r = requests.post(f"{API}/extract/file" if up is not None else f"{API}/extract",
                                  files={"file": (up.name, text.encode(), "text/plain")} if up is not None else None,
                                  json=None if up is not None else {"text": text}, timeout=300)
                r.raise_for_status()
                render_result(r.json()["result"])
            except requests.ConnectionError:
                st.error("Backend not reachable. Start it with: uvicorn src.api.main:app --port 8000")
            except Exception as e:
                st.error(f"Extraction failed: {e}")

elif page == "Benchmark":
    st.subheader("Benchmark results (held-out test split)")
    try:
        data = requests.get(f"{API}/benchmark", timeout=10).json()
        if not data:
            st.info("No benchmark results yet. Run src/eval/run_eval.py first.")
        rows = []
        for name, s in data.items():
            if s:
                rows.append({"model": name, **{k: s.get(k) for k in
                    ["field_precision", "field_recall", "field_f1", "exact_match",
                     "json_valid_rate", "arith_consistency_acc",
                     "missing_field_f1", "hallucination_rate", "n_eval"]}})
        if rows:
            df = pd.DataFrame(rows)
            st.dataframe(df, use_container_width=True)
            st.bar_chart(df.set_index("model")[["field_f1", "exact_match"]])
    except requests.ConnectionError:
        st.error("Backend not reachable.")

elif page == "Model Info":
    try:
        st.json(requests.get(f"{API}/model/info", timeout=10).json())
    except requests.ConnectionError:
        st.error("Backend not reachable.")
    st.markdown("""**Architecture**: instruction-tuned causal LM (Qwen2.5-1.5B-Instruct base)
    + LoRA adapters trained on 3,000 synthetic multilingual business documents
    (invoices, receipts, purchase orders in en/es/fr/de/pt/hi/ar) with evidence-based
    extraction rules, null-for-missing policy and arithmetic validation.""")

elif page == "Dataset":
    st.subheader("DocuMind Synthetic Dataset")
    st.write("4,000 documents · 7 languages · 3 document types · reproducible seed 20261219")
    if Path("data/dataset_summary.json").exists():
        st.json(json.loads(Path("data/dataset_summary.json").read_text()))
    st.code("python src/data/generate_dataset.py --out data --train 3000 --val 500 --test 500")
