"""LoRA SFT training for DocuMind (local fallback / warm-start path).

Fine-tunes a small open-weight causal LM on prompt/completion pairs using
chat template formatting. Saves adapter to artifacts/adapters/<name>.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import torch
from torch.utils.data import Dataset
from transformers import (AutoModelForCausalLM, AutoTokenizer,
                          Trainer, TrainingArguments)


class JsonlDataset(Dataset):
    def __init__(self, path: str, tokenizer, max_len: int = 1536):
        self.rows = [json.loads(l) for l in open(path, encoding="utf-8")]
        self.tok = tokenizer
        self.max_len = max_len

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        row = self.rows[i]
        # instruction is embedded in prompt already; wrap in chat template
        text = self.tok.apply_chat_template(
            [{"role": "user", "content": row["prompt"]}],
            tokenize=False, add_generation_prompt=True)
        full = text + row["completion"] + self.tok.eos_token
        enc = self.tok(full, truncation=True, max_length=self.max_len,
                       padding="max_length", return_tensors="pt")
        input_ids = enc["input_ids"].squeeze(0)
        labels = input_ids.clone()
        # mask prompt tokens: only train on completion
        prompt_ids = self.tok(text, truncation=True, max_length=self.max_len,
                              return_tensors="pt")["input_ids"].squeeze(0)
        labels[: len(prompt_ids)] = -100
        return {"input_ids": input_ids, "labels": labels,
                "attention_mask": enc["attention_mask"].squeeze(0)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--train", default="data/train.jsonl")
    ap.add_argument("--val", default="data/val.jsonl")
    ap.add_argument("--out", default="artifacts/adapters/documind-lora")
    ap.add_argument("--epochs", type=float, default=2.0)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--max-len", type=int, default=1536)
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--limit", type=int, default=0, help="cap examples (debug)")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(args.model)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    train_path, val_path = args.train, args.val
    if args.limit:
        for p in (train_path, val_path):
            lines = open(p, encoding="utf-8").read().splitlines()[: args.limit]
            tmp = Path(p).with_suffix(".tmp.jsonl")
            tmp.write_text("\n".join(lines), encoding="utf-8")
        train_path = str(Path(train_path).with_suffix(".tmp.jsonl"))
        val_path = str(Path(val_path).with_suffix(".tmp.jsonl"))

    model = AutoModelForCausalLM.from_pretrained(
        args.model, torch_dtype=torch.bfloat16 if device == "cuda" else torch.float32)
    model.config.use_cache = False

    from peft import LoraConfig, get_peft_model
    lora = LoraConfig(r=args.lora_r, lora_alpha=32, lora_dropout=0.05,
                      bias="none", task_type="CAUSAL_LM",
                      target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                                      "gate_proj", "up_proj", "down_proj"])
    model = get_peft_model(model, lora)
    model.print_trainable_parameters()

    train_ds = JsonlDataset(train_path, tok, args.max_len)
    val_ds = JsonlDataset(val_path, tok, args.max_len)

    targs = TrainingArguments(
        output_dir=args.out + "_ckpt",
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch,
        per_device_eval_batch_size=args.batch,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        warmup_ratio=0.03,
        logging_steps=20,
        eval_strategy="epoch",
        save_strategy="epoch",
        bf16=device == "cuda",
        gradient_checkpointing=True,
        report_to=[],
        dataloader_num_workers=0,
    )
    trainer = Trainer(model=model, args=targs, train_dataset=train_ds,
                      eval_dataset=val_ds)
    trainer.train()
    model.save_pretrained(args.out)
    tok.save_pretrained(args.out)
    print(f"Adapter saved to {args.out}")


if __name__ == "__main__":
    main()
