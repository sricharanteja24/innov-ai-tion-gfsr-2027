"""Generalization-First LoRA SFT with Difficulty-Weighted Stratification, Synthetic Unseen-Family Replay,
NEFTune Regularization, and Post-Training LoRA Weight Scaling (WiSE-FT / Task-Vector Interpolation).

Usage:
    python train_sft.py \
        --model /kaggle/input/qwen-3/transformers/1.7b/1 \
        --train data/train.jsonl \
        --synthetic synthetic_unseen.jsonl \
        --out runs/gfsr_sft \
        --n 4000 \
        --syn-n 2400 \
        --lr 8e-5 \
        --lora-scale 0.7

Saves:
  - <out>/adapter_raw   : unscaled LoRA adapter (lambda = 1.0, for ablations)
  - <out>/adapter       : scaled LoRA adapter (lambda = --lora-scale, for final submission)
  - <out>/logs/         : required competition logs (train_config.json, log_history.jsonl, run_summary.json)
  - <out>/train_metrics.json
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os
import platform
import random
import shutil
import sys
import time
from collections import defaultdict

import torch
import transformers
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments

# Prompt: MUST be identical in training and in solve.py.
SYSTEM = (
    "You are an expert at logic and aptitude puzzles. Solve the puzzle step by step, "
    "concisely. Finish with a final line of the form 'ANSWER: <answer>'."
)


def build_prompt(tok, question, thinking=False):
    msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": question}]
    try:
        return tok.apply_chat_template(
            msgs, tokenize=False, add_generation_prompt=True, enable_thinking=thinking
        )
    except TypeError:
        return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


def _sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def write_training_logs(out_dir: str, args, trainer, started_at: float, extra: dict | None = None) -> str:
    logs = os.path.join(out_dir, "logs")
    os.makedirs(logs, exist_ok=True)
    versions = {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "transformers": transformers.__version__,
    }
    for mod in ("peft", "trl", "vllm", "accelerate"):
        try:
            versions[mod] = __import__(mod).__version__
        except Exception:
            pass
    cfg = {"command": " ".join(sys.argv), "args": vars(args), "versions": versions}
    try:
        cfg["trainer_args"] = {
            k: (v if isinstance(v, (int, float, str, bool, type(None))) else str(v))
            for k, v in trainer.args.to_dict().items()
        }
    except Exception:
        pass
    with open(os.path.join(logs, "train_config.json"), "w") as f:
        json.dump(cfg, f, indent=1, default=str)
    with open(os.path.join(logs, "log_history.jsonl"), "w") as f:
        for row in trainer.state.log_history:
            f.write(json.dumps(row, default=str) + "\n")
    wall = time.time() - started_at
    n_gpu = torch.cuda.device_count()
    weights = {
        os.path.relpath(p, out_dir): _sha256(p)
        for p in sorted(glob.glob(os.path.join(out_dir, "**", "*"), recursive=True))
        if p.endswith((".safetensors", ".bin", ".pt"))
    }
    summary = {
        "gpus": [torch.cuda.get_device_name(i) for i in range(n_gpu)],
        "wall_seconds": round(wall),
        "gpu_hours": round(wall / 3600 * max(1, n_gpu), 3),
        "global_steps": trainer.state.global_step,
        "weight_sha256": weights,
        **(extra or {}),
    }
    with open(os.path.join(logs, "run_summary.json"), "w") as f:
        json.dump(summary, f, indent=1, default=str)
    return logs


def stratified_difficulty_sample(rows: list[dict], n_total: int, seed: int = 42) -> list[dict]:
    """Sample evenly across all puzzle families, emphasizing difficulty 3 (50%), 2 (35%), 1 (15%)."""
    rng = random.Random(seed)
    by_fam_diff = defaultdict(lambda: defaultdict(list))
    for r in rows:
        by_fam_diff[r.get("family", "unknown")][r.get("difficulty", 2)].append(r)

    fams = sorted(by_fam_diff.keys())
    per_fam = max(1, n_total // max(1, len(fams)))
    diff_ratios = {3: 0.50, 2: 0.35, 1: 0.15}
    selected = []
    for fam in fams:
        fam_picked = []
        for d, ratio in diff_ratios.items():
            pool = by_fam_diff[fam].get(d, [])
            rng.shuffle(pool)
            k = min(len(pool), int(round(per_fam * ratio)))
            fam_picked.extend(pool[:k])
        # Fill any shortfall from remaining examples in this family
        if len(fam_picked) < per_fam:
            picked_ids = {r["id"] for r in fam_picked}
            rem = [r for d_list in by_fam_diff[fam].values() for r in d_list if r["id"] not in picked_ids]
            rng.shuffle(rem)
            fam_picked.extend(rem[: per_fam - len(fam_picked)])
        selected.extend(fam_picked[:per_fam])
    rng.shuffle(selected)
    return selected[:n_total]


def save_scaled_adapter(raw_dir: str, scaled_dir: str, scale: float) -> None:
    """Create a LoRA-interpolated adapter by scaling lora_alpha by `scale` (WiSE-FT / Task-Vector scaling).

    Because PEFT computes W = W_base + (lora_alpha / r) * (B @ A), scaling lora_alpha by lambda in (0, 1]
    exact-interpolates between the zero-shot base model (lambda=0) and full LoRA SFT (lambda=1),
    preserving out-of-distribution generalization on unseen puzzle types.
    """
    if os.path.exists(scaled_dir):
        shutil.rmtree(scaled_dir)
    shutil.copytree(raw_dir, scaled_dir)
    cfg_path = os.path.join(scaled_dir, "adapter_config.json")
    with open(cfg_path, "r") as f:
        cfg = json.load(f)
    orig_alpha = cfg.get("lora_alpha", 32)
    cfg["lora_alpha"] = round(float(orig_alpha) * float(scale), 4)
    with open(cfg_path, "w") as f:
        json.dump(cfg, f, indent=2)
    print(f"Saved scaled adapter (scale={scale}, lora_alpha {orig_alpha} -> {cfg['lora_alpha']}) to {scaled_dir}")


class ListDS(torch.utils.data.Dataset):
    def __init__(self, rows):
        self.rows = rows

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        return self.rows[i]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--train", required=True)
    ap.add_argument("--synthetic", default=None, help="Optional synthetic unseen-family JSONL for replay")
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=4000, help="Curated stratified puzzles from train.jsonl")
    ap.add_argument("--syn-n", type=int, default=2400, help="Synthetic unseen-family puzzles to mix in")
    ap.add_argument("--epochs", type=float, default=1.0)
    ap.add_argument("--lr", type=float, default=8e-5)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--lora-dropout", type=float, default=0.05)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--neftune-alpha", type=float, default=5.0)
    ap.add_argument("--lora-scale", type=float, default=0.7, help="Post-training LoRA interpolation lambda")
    ap.add_argument("--max-len", type=int, default=1536)
    ap.add_argument("--micro-bs", type=int, default=4)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--bf16", action="store_true")
    args = ap.parse_args()

    t_start = time.time()
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    os.makedirs(args.out, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(args.model)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    raw_rows = [json.loads(l) for l in open(args.train, encoding="utf-8") if l.strip()]
    train_rows = stratified_difficulty_sample(raw_rows, args.n, seed=args.seed)
    print(f"Sampled {len(train_rows)} difficulty-weighted stratified puzzles from {args.train}")

    if args.synthetic and os.path.exists(args.synthetic):
        syn_rows = [json.loads(l) for l in open(args.synthetic, encoding="utf-8") if l.strip()]
        random.Random(args.seed).shuffle(syn_rows)
        syn_rows = syn_rows[: args.syn_n]
        train_rows.extend(syn_rows)
        print(f"Mixed in {len(syn_rows)} synthetic unseen-family puzzles from {args.synthetic}")

    random.Random(args.seed).shuffle(train_rows)

    def encode(r):
        p_ids = tok(build_prompt(tok, r["question"]), add_special_tokens=False)["input_ids"]
        a_ids = tok(r["solution"] + tok.eos_token, add_special_tokens=False)["input_ids"]
        ids = (p_ids + a_ids)[: args.max_len]
        labels = ([-100] * len(p_ids) + a_ids)[: args.max_len]
        return {"input_ids": ids, "labels": labels, "length": len(ids)}

    enc = [encode(r) for r in train_rows]
    lens = [e["length"] for e in enc]
    seq_stats = dict(
        mean=round(sum(lens) / len(lens), 1),
        max=max(lens),
        truncated=sum(l >= args.max_len for l in lens),
        total_tokens=sum(lens),
    )
    print("seq stats:", seq_stats)

    def collate(batch):
        m = max(len(b["input_ids"]) for b in batch)
        ids = torch.full((len(batch), m), tok.pad_token_id)
        lab = torch.full((len(batch), m), -100)
        att = torch.zeros((len(batch), m), dtype=torch.long)
        for i, b in enumerate(batch):
            n = len(b["input_ids"])
            ids[i, :n] = torch.tensor(b["input_ids"])
            lab[i, :n] = torch.tensor(b["labels"])
            att[i, :n] = 1
        return {"input_ids": ids, "labels": lab, "attention_mask": att}

    dtype = torch.bfloat16 if args.bf16 else torch.float16
    tf_ver = tuple(int(x) for x in transformers.__version__.split(".")[:2])
    dtype_kw = "dtype" if tf_ver >= (4, 56) else "torch_dtype"
    warmup = {"warmup_steps": 0.05} if tf_ver >= (5, 0) else {"warmup_ratio": 0.05}

    model = AutoModelForCausalLM.from_pretrained(args.model, device_map={"": 0}, **{dtype_kw: dtype})
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()
    model = get_peft_model(
        model,
        LoraConfig(
            r=args.rank,
            lora_alpha=2 * args.rank,
            lora_dropout=args.lora_dropout,
            task_type="CAUSAL_LM",
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        ),
    )
    for _, p in model.named_parameters():
        if p.requires_grad:
            p.data = p.data.float()
    model.print_trainable_parameters()

    extra_targs = {}
    if args.neftune_alpha > 0:
        extra_targs["neftune_noise_alpha"] = args.neftune_alpha

    targs = TrainingArguments(
        output_dir=os.path.join(args.out, "ckpt"),
        per_device_train_batch_size=args.micro_bs,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        weight_decay=args.weight_decay,
        num_train_epochs=args.epochs,
        lr_scheduler_type="cosine",
        logging_steps=25,
        save_strategy="no",
        seed=args.seed,
        fp16=not args.bf16,
        bf16=args.bf16,
        report_to=[],
        remove_unused_columns=False,
        dataloader_num_workers=0,
        **warmup,
        **extra_targs,
    )
    t0 = time.time()
    trainer = Trainer(model=model, args=targs, train_dataset=ListDS(enc), data_collator=collate)
    out = trainer.train()
    secs = time.time() - t0

    raw_adapter_dir = os.path.join(args.out, "adapter_raw")
    final_adapter_dir = os.path.join(args.out, "adapter")
    model.save_pretrained(raw_adapter_dir)
    tok.save_pretrained(raw_adapter_dir)
    save_scaled_adapter(raw_adapter_dir, final_adapter_dir, args.lora_scale)

    m = dict(
        model=args.model,
        n=len(enc),
        n_public=args.n,
        n_synthetic=len(enc) - args.n,
        epochs=args.epochs,
        lr=args.lr,
        lora_scale=args.lora_scale,
        neftune_alpha=args.neftune_alpha,
        seconds=round(secs, 1),
        train_loss=out.training_loss,
        tokens_per_s=round(seq_stats["total_tokens"] * args.epochs / max(1e-6, secs), 1),
        seq_stats=seq_stats,
        gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        dtype=str(dtype),
    )
    with open(os.path.join(args.out, "train_metrics.json"), "w") as f:
        json.dump(m, f, indent=1)
    print(json.dumps(m, indent=1))
    print(
        "training logs written to",
        write_training_logs(args.out, args, trainer, t_start, {"train_loss": out.training_loss, "lora_scale": args.lora_scale}),
    )


if __name__ == "__main__":
    main()
