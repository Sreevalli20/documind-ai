"""DocuMind inference: load a HF causal LM (optionally a PEFT adapter) and
extract structured JSON from document text."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

SCHEMA_KEYS = [
    "document_type", "document_number", "vendor", "customer", "issue_date",
    "due_date", "currency", "payment_terms", "email", "phone", "iban",
    "line_items", "subtotal", "tax_rate", "tax", "printed_total",
    "recomputed_total", "is_arithmetically_consistent", "inconsistency_type",
    "missing_fields", "confidence",
]


class Extractor:
    def __init__(self, model_path: str, adapter_path: str | None = None,
                 device: str | None = None, max_new_tokens: int = 700):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.tokenizer = AutoTokenizer.from_pretrained(model_path)
        dtype = torch.bfloat16 if self.device == "cuda" else torch.float32
        self.model = AutoModelForCausalLM.from_pretrained(
            model_path, torch_dtype=dtype, device_map=self.device)
        self.adapter_path = adapter_path
        if adapter_path:
            from peft import PeftModel
            self.model = PeftModel.from_pretrained(self.model, adapter_path)
        self.model.eval()
        self.max_new_tokens = max_new_tokens

    @classmethod
    def from_adapter(cls, base_model: str, adapter_path: str, **kw):
        return cls(base_model, adapter_path=adapter_path, **kw)

    def extract(self, document_text: str, instruction: str | None = None) -> dict[str, Any]:
        from src.data.generate_dataset import INSTRUCTION  # reuse canonical prompt
        prompt = f"{instruction or INSTRUCTION}{document_text}\n\nJSON:"
        messages = [{"role": "user", "content": prompt}]
        text = self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True)
        inputs = self.tokenizer(text, return_tensors="pt").to(self.device)
        with torch.inference_mode():
            out = self.model.generate(
                **inputs, max_new_tokens=self.max_new_tokens,
                do_sample=False, pad_token_id=self.tokenizer.eos_token_id)
        gen = out[0][inputs["input_ids"].shape[1]:]
        raw = self.tokenizer.decode(gen, skip_special_tokens=True)
        return parse_json_response(raw)


def parse_json_response(raw: str) -> dict[str, Any]:
    """Robustly parse model output into the schema dict. Never raises."""
    result: dict[str, Any] = {k: None for k in SCHEMA_KEYS}
    result["line_items"] = []
    result["missing_fields"] = []
    result["is_arithmetically_consistent"] = None

    # extract first {...} block
    m = re.search(r"\{.*\}", raw, re.DOTALL)
    if not m:
        result["raw_output"] = raw[:2000]
        return result
    try:
        data = json.loads(m.group(0))
    except json.JSONDecodeError:
        # try to repair trailing commas
        try:
            data = json.loads(re.sub(r",(\s*[}\]])", r"\1", m.group(0)))
        except json.JSONDecodeError:
            result["raw_output"] = raw[:2000]
            result["json_valid"] = False
            return result
    result["json_valid"] = True
    for k in SCHEMA_KEYS:
        if k in data:
            result[k] = data[k]
    return result
