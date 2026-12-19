"""DocuMind AI — FastAPI backend."""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from src.inference.extract import Extractor, parse_json_response

app = FastAPI(title="DocuMind AI", version="1.0.0")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"],
                   allow_headers=["*"])

_extractor: Extractor | None = None


def get_extractor() -> Extractor:
    global _extractor
    if _extractor is None:
        model = "artifacts/adapters/documind-lora" if Path(
            "artifacts/adapters/documind-lora/adapter_config.json").exists() else \
            "Qwen/Qwen2.5-1.5B-Instruct"
        adapter = "artifacts/adapters/documind-lora" if model != "Qwen/Qwen2.5-1.5B-Instruct" else None
        _extractor = Extractor(model, adapter_path=adapter)
    return _extractor


class ExtractRequest(BaseModel):
    text: str


class ExtractResponse(BaseModel):
    result: dict
    valid_json: bool


@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": _extractor is not None}


@app.get("/model/info")
def model_info():
    adapter = Path("artifacts/adapters/documind-lora/adapter_config.json").exists()
    return {"base_model": "Qwen/Qwen2.5-1.5B-Instruct",
            "fine_tuned": adapter,
            "adapter_path": "artifacts/adapters/documind-lora" if adapter else None,
            "supported_languages": ["en", "es", "fr", "de", "pt", "hi", "ar"],
            "document_types": ["invoice", "receipt", "purchase_order"]}


@app.post("/extract", response_model=ExtractResponse)
def extract(req: ExtractRequest):
    if not req.text.strip():
        raise HTTPException(400, "Empty document text")
    try:
        result = get_extractor().extract(req.text)
    except Exception as e:
        raise HTTPException(500, f"Extraction failed: {e}")
    return ExtractResponse(result=result, valid_json=bool(result.get("json_valid", True)))


@app.post("/extract/file")
async def extract_file(file: UploadFile = File(...)):
    raw = await file.read()
    text = raw.decode("utf-8", errors="replace")
    try:
        result = get_extractor().extract(text)
    except Exception as e:
        raise HTTPException(500, f"Extraction failed: {e}")
    return {"filename": file.filename, "result": result}


@app.get("/benchmark")
def benchmark():
    """Return latest benchmark summaries if present."""
    out = {}
    for name in ["baseline", "finetuned", "adaption"]:
        p = Path(f"artifacts/eval_{name}.json")
        if p.exists():
            out[name] = json.loads(p.read_text()).get("summary")
    return out
