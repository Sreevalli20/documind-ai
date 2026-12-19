"""LoRA SFT training for DocuMind — lightweight custom loop (no Trainer).

Fine-tunes LoRA adapters on a causal LM over prompt/completion JSONL pairs.
Saves adapter to --out via peft save_pretrained.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import torch
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, get_cosine_schedule_with_warmup


class JsonlDataset(Dataset):
    def __init__(self, path: str, tokenizer, max_len: int = 2048):
        self.tok = tokenizer
        self.max_len = max_len
        self.rows = []
        skipped = 0
        for line in open(path, encoding="utf-8"):
            row = json.loads(line)
            text = tokenizer.apply_chat_template(
                [{"role": "user", "content": row["prompt"]}],
                tokenize=False, add_generation_prompt=True)
            prompt_len = len(tokenizer(text, add_special_tokens=False)["input_ids"])
            full_len = len(tokenizer(text + row["completion"] + tokenizer.eos_token,
                                     add_special_tokens=False)["input_ids"])
            if prompt_len >= max_len - 32 or full_len > max_len:
                skipped += 1
                continue
            self.rows.append((text, row["completion"], prompt_len))
        print(f"dataset {path}: {len(self.rows)} usable, {skipped} skipped")

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        text, completion, prompt_len = self.rows[i]
        full = text + completion + self.tok.eos_token
        enc = self.tok(full, truncation=True, max_length=self.max_len)
        input_ids = enc["input_ids"]
        labels = list(input_ids)
        labels[:prompt_len] = [-100] * prompt_len
        return {"input_ids": input_ids, "labels": labels,
                "attention_mask": enc["attention_mask"]}


def collate(batch):
    maxlen = max(len(b["input_ids"]) for b in batch)
    pad = 0
    out = {"input_ids": [], "labels": [], "attention_mask": []}
    for b in batch:
        n = maxlen - len(b["input_ids"])
        out["input_ids"].append(b["input_ids"] + [pad] * n)
        out["labels"].append(b["labels"] + [-100] * n)
        out["attention_mask"].append(b["attention_mask"] + [0] * n)
    return {k: torch.tensor(v, dtype=torch.long) for k, v in out.items()}


def evaluate_loss(model, dl, device):
    model.eval()
    total, n = 0.0, 0
    with torch.no_grad():
        for batch in dl:
            batch = {k: v.to(device) for k, v in batch.items()}
            out = model(**batch)
            total += out.loss.item() * len(batch["input_ids"])
            n += len(batch["input_ids"])
    model.train()
    return total / max(n, 1)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--train", default="data/train_small.jsonl")
    ap.add_argument("--val", default="data/val_small.jsonl")
    ap.add_argument("--out", default="artifacts/adapters/documind-lora")
    ap.add_argument("--epochs", type=float, default=1.0)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--batch", type=int, default=2)
    ap.add_argument("--max-len", type=int, default=2048)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(args.model)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    train_path, val_path = args.train, args.val
    if args.limit:
        for p in (train_path, val_path):
            src = Path(p)
            tmp = src.with_name(src.stem + f"_lim{args.limit}.jsonl")
            tmp.write_text("\n".join(src.read_text(encoding="utf-8").splitlines()[: args.limit]),
                           encoding="utf-8")
        train_path = str(Path(train_path).with_name(Path(train_path).stem + f"_lim{args.limit}.jsonl"))
        val_path = str(Path(val_path).with_name(Path(val_path).stem + f"_lim{args.limit}.jsonl"))

    model = AutoModelForCausalLM.from_pretrained(
        args.model, torch_dtype=torch.bfloat16 if device == "cuda" else torch.float32)
    model.config.use_cache = False
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()

    from peft import LoraConfig, get_peft_model
    lora = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, bias="none",
                      task_type="CAUSAL_LM",
                      target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                                      "gate_proj", "up_proj", "down_proj"])
    model = get_peft_model(model, lora)
    model.print_trainable_parameters()
    model.to(device)
    model.train()

    train_ds = JsonlDataset(train_path, tok, args.max_len)
    val_ds = JsonlDataset(val_path, tok, args.max_len)
    train_dl = DataLoader(train_ds, batch_size=args.batch, shuffle=True,
                          collate_fn=collate, num_workers=0)
    val_dl = DataLoader(val_ds, batch_size=args.batch, collate_fn=collate,
                        num_workers=0)

    steps_per_epoch = math.ceil(len(train_dl))
    total_steps = int(steps_per_epoch * args.epochs)
    opt = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad),
                            lr=args.lr, weight_decay=0.0)
    sched = get_cosine_schedule_with_warmup(opt, int(0.03 * total_steps), total_steps)

    step = 0
    t0 = time.time()
    best = float("inf")
    for epoch in range(math.ceil(args.epochs)):
        for batch in train_dl:
            if step >= total_steps:
                break
            batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
            out = model(**batch)
            loss = out.loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                [p for p in model.parameters() if p.requires_grad], 1.0)
            opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)
            step += 1
            if step % 10 == 0:
                print(f"step {step}/{total_steps} loss={loss.item():.4f} "
                      f"lr={sched.get_last_lr()[0]:.2e} elapsed={time.time()-t0:.0f}s",
                      flush=True)
        vl = evaluate_loss(model, val_dl, device)
        print(f"epoch {epoch+1} val_loss={vl:.4f}", flush=True)
        if vl < best:
            best = vl
            model.save_pretrained(args.out)
            tok.save_pretrained(args.out)
            print(f"saved adapter -> {args.out}", flush=True)
        if step >= total_steps:
            break

    # ensure something saved even if val never improved path
    if not Path(args.out, "adapter_config.json").exists():
        model.save_pretrained(args.out)
        tok.save_pretrained(args.out)
    print("done", flush=True)


if __name__ == "__main__":
    main()
