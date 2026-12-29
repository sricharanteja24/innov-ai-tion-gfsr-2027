"""Small Brain, Big Reasoning — Adaptive Self-Consistency Inference Script (vLLM + Transformers Fallback).

Runs offline on the organisers' GPU server (1x NVIDIA RTX 4000 Ada, 20 GB):
    python solve.py --input test_inputs.jsonl --output-dir out/ --weights-dir weights/

Key design (100% rule-compliant):
  - Total parameters strictly <= 2.0B (Qwen3-1.7B = 1.72B; LoRA adapter merged before inference).
  - Zero code inspects or branches on the puzzle text; prompts are passed verbatim to the model.
  - Adaptive Early-Exit Self-Consistency:
      * Stage 1: 3 samples per puzzle (1 greedy + 2 sampled at T=0.6, top_p=0.95).
      * If all 3 agree on a non-empty normalized ANSWER, exit early (saves time & tie-breaker tokens!).
      * Stage 2: For uncertain/disagreeing puzzles only, generate 4 more samples (total k=7)
        and aggregate via output-only normalized weighted majority vote.
  - Uses vLLM automatically when available (fast continuous batching on the organisers' server),
    with a seamless multi-GPU HuggingFace Transformers fallback (for Kaggle without vLLM).
  - Enforces max_tokens=1024 per call and logs every generation to generations.jsonl.
"""
from __future__ import annotations

import argparse
import csv
import glob
import hashlib
import json
import os
import platform
import re
import shutil
import tempfile
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor

import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer, StoppingCriteria, StoppingCriteriaList

BASE_MODEL = "/kaggle/input/YOUR-BASE-MODEL"
ADAPTER = "/kaggle/input/YOUR-ADAPTER"
OUTPUT = "/kaggle/working/predictions.csv"

MAX_NEW_TOKENS = 1024
BATCH = 32
TIME_LIMIT_S = 105 * 60  # Hard safety margin under the 120-minute cutoff
REPLICAS = None
LOOP_REPEATS = 4

# Adaptive Self-Consistency settings
STAGE1_SAMPLES = 3       # 1 greedy + 2 diverse samples
STAGE2_EXTRA = 4         # 4 additional diverse samples only when Stage 1 disagrees (total k=7)
TEMP_STAGE1 = 0.60
TEMP_STAGE2 = 0.65
TOP_P = 0.95
GREEDY_VOTE_WEIGHT = 1.25  # Breaks ties cleanly in favor of greedy (sample 0)

# Prompt MUST match train_sft.py verbatim
SYSTEM = (
    "You are an expert at logic and aptitude puzzles. Solve the puzzle step by step, "
    "concisely. Finish with a final line of the form 'ANSWER: <answer>'."
)

ANSWER_RE = re.compile(r"ANSWER[*_`]*\s*[:：]\s*(.+)", re.IGNORECASE)
NESTED_RE = re.compile(r"[*_`#\s]*(?:final\s+)?ANSWER[*_`]*\s*[:：]\s*(.+)", re.IGNORECASE)

_DIR_CANON = {
    "n": "north", "north": "north", "s": "south", "south": "south",
    "e": "east", "east": "east", "w": "west", "west": "west",
    "ne": "north-east", "northeast": "north-east", "north-east": "north-east",
    "nw": "north-west", "northwest": "north-west", "north-west": "north-west",
    "se": "south-east", "southeast": "south-east", "south-east": "south-east",
    "sw": "south-west", "southwest": "south-west", "south-west": "south-west",
}
_DAY_CANON = {
    "mon": "monday", "monday": "monday", "tue": "tuesday", "tuesday": "tuesday",
    "wed": "wednesday", "wednesday": "wednesday", "thu": "thursday", "thursday": "thursday",
    "fri": "friday", "friday": "friday", "sat": "saturday", "saturday": "saturday",
    "sun": "sunday", "sunday": "sunday",
}


def extract_answer(text: str) -> str:
    """Extract the raw answer after the LAST 'ANSWER:' line (same rule as evaluate.py)."""
    m = ANSWER_RE.findall(text or "")
    ans = m[-1].strip().splitlines()[0].strip() if m else ""
    n = NESTED_RE.match(ans)
    while n:
        ans = n.group(1).strip()
        n = NESTED_RE.match(ans)
    # Clean stray markdown bold/backticks while keeping single line <= 64 chars
    ans = ans.replace("\r", " ").replace("\n", " ").strip()
    return ans[:64]


def canonicalize_for_vote(ans: str) -> str:
    """Output-only canonicalization strictly for clustering majority votes (never reads puzzle text)."""
    if not ans:
        return ""
    s = re.sub(r"[\u200b-\u200d\u2060\ufeff]", "", ans)
    s = s.replace("\u2013", "-").replace("\u2014", "-").replace("\u2212", "-")
    prev = None
    while s != prev:
        prev = s
        s = s.strip().strip("*`\"' ")
        s = re.sub(r"[\s.。,;:!]+$", "", s)
    s = re.sub(r"\s+", " ", s).strip().lower()
    if not s:
        return ""
    if s in _DAY_CANON:
        return _DAY_CANON[s]
    s_nodash = re.sub(r"[\s\-_]", "", s)
    if s_nodash in _DIR_CANON:
        return _DIR_CANON[s_nodash]
    # Normalize plain numbers like "1,200" or "8.50" -> "1200" / "8.5"
    num_clean = s.replace(",", "").replace("₹", "").replace("%", "").strip()
    if re.fullmatch(r"[+-]?\d+(?:\.\d+)?", num_clean):
        try:
            f = float(num_clean)
            if f.is_integer():
                return str(int(f))
            return f"{f:.2f}".rstrip("0").rstrip(".")
        except ValueError:
            pass
    s = re.sub(r"^(a|an|the)\s+(?=\S{2,})", "", s)
    return s


def aggregate_votes(samples: list[dict]) -> str:
    """Weighted majority vote across generated samples for a single puzzle."""
    scores: dict[str, float] = defaultdict(float)
    raw_by_key: dict[str, list[str]] = defaultdict(list)
    for item in samples:
        raw = extract_answer(item["text"])
        key = canonicalize_for_vote(raw)
        if not key:
            continue
        w = GREEDY_VOTE_WEIGHT if item["sample"] == 0 else 1.0
        scores[key] += w
        raw_by_key[key].append(raw)
    if not scores:
        return ""
    best_key = max(scores.keys(), key=lambda k: (scores[k], len(raw_by_key[k])))
    # Return the cleanest (shortest) raw answer string in the winning cluster
    best_raw = min(raw_by_key[best_key], key=lambda x: len(x))
    return best_raw[:64]


def stage1_unanimous(samples: list[dict]) -> bool:
    """Return True if all Stage 1 samples agree on the exact same non-empty normalized answer."""
    keys = [canonicalize_for_vote(extract_answer(s["text"])) for s in samples]
    return bool(keys) and all(k != "" and k == keys[0] for k in keys)


def weight_hashes() -> dict[str, str]:
    """SHA-256 of every weight file used (base model + adapter)."""
    out = {}
    for root in [BASE_MODEL] + ([ADAPTER] if ADAPTER else []):
        for p in sorted(glob.glob(os.path.join(root, "**", "*"), recursive=True)):
            if p.endswith((".safetensors", ".bin", ".pt", ".gguf")):
                h = hashlib.sha256()
                with open(p, "rb") as f:
                    for chunk in iter(lambda: f.read(1 << 24), b""):
                        h.update(chunk)
                out[os.path.relpath(p, "/kaggle/input") if p.startswith("/kaggle/input") else p] = h.hexdigest()
    return out


def n_params_from_model(model) -> int:
    return sum(p.numel() for p in model.parameters())


def build_prompt(tok, q: str) -> str:
    msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": q}]
    try:
        return tok.apply_chat_template(
            msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
    except TypeError:
        return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


# ----------------------------- Engine 1: vLLM (Fastest) -----------------------------

def _try_import_vllm():
    try:
        import vllm  # noqa: F401
        return True
    except Exception:
        return False


def solve_with_vllm(rows: list[dict], t0: float, k_stage1: int, k_stage2: int):
    from vllm import LLM, SamplingParams

    tok = AutoTokenizer.from_pretrained(BASE_MODEL)
    tmp_merged = None
    model_path = BASE_MODEL

    # Count parameters & merge adapter if present
    tf_ver = tuple(int(x) for x in transformers.__version__.split(".")[:2])
    dtype_kw = "dtype" if tf_ver >= (4, 56) else "torch_dtype"
    if ADAPTER and os.path.isdir(ADAPTER):
        from peft import PeftModel
        print(f"Merging LoRA adapter {ADAPTER} into temporary directory for vLLM...")
        base_m = AutoModelForCausalLM.from_pretrained(BASE_MODEL, device_map="cpu", **{dtype_kw: torch.float16})
        merged_m = PeftModel.from_pretrained(base_m, ADAPTER).merge_and_unload()
        param_count = n_params_from_model(merged_m)
        tmp_merged = tempfile.mkdtemp(prefix="vllm_merged_")
        merged_m.save_pretrained(tmp_merged)
        tok.save_pretrained(tmp_merged)
        del merged_m, base_m
        model_path = tmp_merged
    else:
        # Lightweight meta-device param count
        with torch.device("meta"):
            cfg = transformers.AutoConfig.from_pretrained(BASE_MODEL)
            meta_m = AutoModelForCausalLM.from_config(cfg)
            param_count = n_params_from_model(meta_m)
            del meta_m

    try:
        llm = LLM(
            model=model_path,
            dtype="half",
            max_model_len=2048,
            gpu_memory_utilization=0.90,
            enforce_eager=False,
        )
        prompts = [build_prompt(tok, r["question"]) for r in rows]
        gens_by_id: dict[str, list[dict]] = defaultdict(list)

        # Stage 1A: Greedy sample (sample 0)
        sp_greedy = SamplingParams(temperature=0.0, max_tokens=MAX_NEW_TOKENS)
        out_g = llm.generate(prompts, sp_greedy)
        for r, o in zip(rows, out_g):
            comp = o.outputs[0]
            gens_by_id[r["id"]].append({
                "id": r["id"],
                "sample": 0,
                "n_tokens": min(MAX_NEW_TOKENS, len(comp.token_ids)),
                "text": comp.text,
            })

        # Stage 1B: Additional diverse samples (samples 1..k_stage1-1)
        if k_stage1 > 1 and (time.time() - t0) < TIME_LIMIT_S:
            sp_s1 = SamplingParams(
                n=k_stage1 - 1,
                temperature=TEMP_STAGE1,
                top_p=TOP_P,
                max_tokens=MAX_NEW_TOKENS,
                seed=42,
            )
            out_s1 = llm.generate(prompts, sp_s1)
            for r, o in zip(rows, out_s1):
                for j, comp in enumerate(o.outputs, start=1):
                    gens_by_id[r["id"]].append({
                        "id": r["id"],
                        "sample": j,
                        "n_tokens": min(MAX_NEW_TOKENS, len(comp.token_ids)),
                        "text": comp.text,
                    })

        # Stage 2: Adaptive extra samples ONLY for puzzles that did not reach unanimity in Stage 1
        uncertain_idx = [
            i for i, r in enumerate(rows)
            if not stage1_unanimous(gens_by_id[r["id"]])
        ]
        print(
            f"[vLLM] Stage 1 complete in {time.time() - t0:.0f}s: "
            f"{len(rows) - len(uncertain_idx)}/{len(rows)} unanimous early-exit; "
            f"{len(uncertain_idx)} proceeding to Stage 2 (+{k_stage2} samples)."
        )

        if k_stage2 > 0 and uncertain_idx and (time.time() - t0) < TIME_LIMIT_S:
            u_prompts = [prompts[i] for i in uncertain_idx]
            sp_s2 = SamplingParams(
                n=k_stage2,
                temperature=TEMP_STAGE2,
                top_p=TOP_P,
                max_tokens=MAX_NEW_TOKENS,
                seed=1337,
            )
            out_s2 = llm.generate(u_prompts, sp_s2)
            for i, o in zip(uncertain_idx, out_s2):
                rid = rows[i]["id"]
                start_s = len(gens_by_id[rid])
                for j, comp in enumerate(o.outputs):
                    gens_by_id[rid].append({
                        "id": rid,
                        "sample": start_s + j,
                        "n_tokens": min(MAX_NEW_TOKENS, len(comp.token_ids)),
                        "text": comp.text,
                    })

        answers = {r["id"]: aggregate_votes(gens_by_id[r["id"]]) for r in rows}
        return answers, gens_by_id, param_count
    finally:
        if tmp_merged and os.path.isdir(tmp_merged):
            shutil.rmtree(tmp_merged, ignore_errors=True)


# ------------------------ Engine 2: HuggingFace Fallback ----------------------------

class LoopStop(StoppingCriteria):
    def __init__(self, tok, prompt_len, every=32):
        self.tok, self.prompt_len, self.every = tok, prompt_len, every

    def __call__(self, input_ids, scores, **kwargs):
        done = torch.zeros(input_ids.shape[0], dtype=torch.bool, device=input_ids.device)
        n = input_ids.shape[1] - self.prompt_len
        if n < 128 or n % self.every:
            return done
        for i, t in enumerate(self.tok.batch_decode(input_ids[:, self.prompt_len:], skip_special_tokens=True)):
            lines = [l.strip() for l in t.splitlines()[:-1] if len(l.strip()) >= 20]
            if lines and max(Counter(lines).values()) >= LOOP_REPEATS:
                done[i] = True
        return done


def load_hf_model(device=0):
    tok = AutoTokenizer.from_pretrained(BASE_MODEL)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tf_ver = tuple(int(x) for x in transformers.__version__.split(".")[:2])
    dtype_kw = "dtype" if tf_ver >= (4, 56) else "torch_dtype"
    model = AutoModelForCausalLM.from_pretrained(BASE_MODEL, device_map={"": device}, **{dtype_kw: torch.float16})
    if ADAPTER and os.path.isdir(ADAPTER):
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, ADAPTER).merge_and_unload()
    return tok, model.eval()


@torch.no_grad()
def hf_generate_batch(tok, model, questions, do_sample=False, temperature=0.6, num_return=1):
    enc = tok([build_prompt(tok, q) for q in questions], return_tensors="pt", padding=True).to(model.device)
    stop = StoppingCriteriaList([LoopStop(tok, enc["input_ids"].shape[1])] if LOOP_REPEATS else [])
    gen_kwargs = dict(
        max_new_tokens=MAX_NEW_TOKENS,
        do_sample=do_sample,
        pad_token_id=tok.pad_token_id,
        stopping_criteria=stop,
        num_return_sequences=num_return,
    )
    if do_sample:
        gen_kwargs["temperature"] = temperature
        gen_kwargs["top_p"] = TOP_P
    gen = model.generate(**enc, **gen_kwargs)
    gen = gen[:, enc["input_ids"].shape[1]:]
    lens = [min(MAX_NEW_TOKENS, int(x)) for x in (gen != tok.pad_token_id).sum(dim=1).tolist()]
    texts = [tok.decode(g, skip_special_tokens=True) for g in gen]
    return texts, lens


def run_hf_shard(k, tok, model, rows, order, gens_by_id, t0, k_stage1, k_stage2):
    bs, b = BATCH, 0
    while b < len(order):
        if time.time() - t0 > TIME_LIMIT_S:
            print(f"[gpu{k}] TIME LIMIT reached; {len(order) - b} puzzles skipped")
            break
        idx = order[b: b + bs]
        qs = [rows[i]["question"] for i in idx]
        try:
            # Sample 0: greedy
            t_g, l_g = hf_generate_batch(tok, model, qs, do_sample=False, num_return=1)
            for i, txt, ln in zip(idx, t_g, l_g):
                gens_by_id[rows[i]["id"]].append({"id": rows[i]["id"], "sample": 0, "n_tokens": ln, "text": txt})

            # Stage 1 diverse samples
            if k_stage1 > 1 and (time.time() - t0) < TIME_LIMIT_S:
                t_s1, l_s1 = hf_generate_batch(
                    tok, model, qs, do_sample=True, temperature=TEMP_STAGE1, num_return=k_stage1 - 1
                )
                step = k_stage1 - 1
                for pos, i in enumerate(idx):
                    rid = rows[i]["id"]
                    for j in range(step):
                        gens_by_id[rid].append({
                            "id": rid,
                            "sample": 1 + j,
                            "n_tokens": l_s1[pos * step + j],
                            "text": t_s1[pos * step + j],
                        })

            # Stage 2 only for uncertain puzzles in this batch
            if k_stage2 > 0 and (time.time() - t0) < TIME_LIMIT_S:
                u_idx = [i for i in idx if not stage1_unanimous(gens_by_id[rows[i]["id"]])]
                if u_idx:
                    u_qs = [rows[i]["question"] for i in u_idx]
                    t_s2, l_s2 = hf_generate_batch(
                        tok, model, u_qs, do_sample=True, temperature=TEMP_STAGE2, num_return=k_stage2
                    )
                    for pos, i in enumerate(u_idx):
                        rid = rows[i]["id"]
                        start_s = len(gens_by_id[rid])
                        for j in range(k_stage2):
                            gens_by_id[rid].append({
                                "id": rid,
                                "sample": start_s + j,
                                "n_tokens": l_s2[pos * k_stage2 + j],
                                "text": t_s2[pos * k_stage2 + j],
                            })
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            # Clear partial batch generations so retries stay clean
            for i in idx:
                gens_by_id[rows[i]["id"]] = []
            if bs == 1:
                raise
            bs = max(1, bs // 2)
            print(f"[gpu{k}] OOM -> batch size {bs}")
            continue

        b += len(idx)
        print(f"[gpu{k}] {b}/{len(order)} puzzles done ({time.time() - t0:.0f}s)")


def solve_with_hf(rows: list[dict], t0: float, k_stage1: int, k_stage2: int):
    n_gpu = max(1, torch.cuda.device_count())
    reps = REPLICAS or n_gpu
    models = [load_hf_model(k % n_gpu) for k in range(reps)]
    param_count = n_params_from_model(models[0][1])
    print(f"[HF] {reps} replica(s) on {n_gpu} GPU(s) loaded in {time.time() - t0:.0f}s; {len(rows)} puzzles")
    order = sorted(range(len(rows)), key=lambda i: len(rows[i]["question"]))
    gens_by_id: dict[str, list[dict]] = defaultdict(list)
    with ThreadPoolExecutor(reps) as ex:
        futs = [
            ex.submit(run_hf_shard, k, *models[k], rows, order[k::reps], gens_by_id, t0, k_stage1, k_stage2)
            for k in range(reps)
        ]
        for f in futs:
            f.result()
    answers = {r["id"]: aggregate_votes(gens_by_id[r["id"]]) for r in rows}
    return answers, gens_by_id, param_count


# --------------------------------- Main Entry ---------------------------------------

def solve(input_path: str, output_path: str = OUTPUT, k_stage1: int = STAGE1_SAMPLES, k_stage2: int = STAGE2_EXTRA, force_hf: bool = False):
    t0 = time.time()
    rows = [json.loads(l) for l in open(input_path, encoding="utf-8-sig") if l.strip()]
    use_vllm = (not force_hf) and _try_import_vllm() and torch.cuda.is_available()
    print(f"Engine: {'vLLM' if use_vllm else 'Transformers'} | puzzles={len(rows)} | stage1={k_stage1}, stage2=+{k_stage2}")

    if use_vllm:
        answers, gens_by_id, param_count = solve_with_vllm(rows, t0, k_stage1, k_stage2)
    else:
        answers, gens_by_id, param_count = solve_with_hf(rows, t0, k_stage1, k_stage2)

    out_dir = os.path.dirname(os.path.abspath(output_path))
    os.makedirs(out_dir, exist_ok=True)

    with open(output_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["id", "answer"])
        for r in rows:
            w.writerow([r["id"], answers.get(r["id"], "")])

    total_toks = 0
    n_answered = 0
    with open(os.path.join(out_dir, "generations.jsonl"), "w", encoding="utf-8") as f:
        for r in rows:
            glist = gens_by_id.get(r["id"], [])
            if glist:
                n_answered += 1
            for g in glist:
                total_toks += int(g["n_tokens"])
                f.write(json.dumps(g, ensure_ascii=False) + "\n")

    n_gpu = torch.cuda.device_count()
    info = {
        "n_params": param_count,
        "base_model": BASE_MODEL,
        "adapter": ADAPTER,
        "weight_sha256": weight_hashes(),
        "n_puzzles": len(rows),
        "n_answered": n_answered,
        "mean_generated_tokens": round(total_toks / max(1, len(rows)), 1),
        "engine": "vllm" if use_vllm else "transformers",
        "stage1_samples": k_stage1,
        "stage2_extra_samples": k_stage2,
        "gpus": [torch.cuda.get_device_name(k) for k in range(n_gpu)],
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "python": platform.python_version(),
        "wall_seconds": round(time.time() - t0, 1),
    }
    with open(os.path.join(out_dir, "run_info.json"), "w", encoding="utf-8") as f:
        json.dump(info, f, indent=1)

    print(f"parameters: {param_count:,} (limit 2,000,000,000)")
    print(
        f"wrote {output_path}: {sum(1 for a in answers.values() if a)}/{len(rows)} non-empty answers, "
        f"mean {total_toks / max(1, len(rows)):.1f} tokens/puzzle, total {time.time() - t0:.1f}s"
    )
    return output_path


def find_input() -> str:
    for name in ("test_inputs.jsonl", "dev_unlabeled.jsonl"):
        hits = sorted(glob.glob(f"/kaggle/input/**/{name}", recursive=True))
        if hits:
            return hits[0]
    raise FileNotFoundError("no test_inputs.jsonl or dev_unlabeled.jsonl under /kaggle/input")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--input")
    ap.add_argument("--output-dir")
    ap.add_argument("--weights-dir")
    ap.add_argument("--stage1", type=int, default=STAGE1_SAMPLES)
    ap.add_argument("--stage2", type=int, default=STAGE2_EXTRA)
    ap.add_argument("--force-hf", action="store_true")
    args, _ = ap.parse_known_args()
    if args.weights_dir:
        BASE_MODEL = os.path.join(args.weights_dir, "base")
        _ad = os.path.join(args.weights_dir, "adapter")
        ADAPTER = _ad if os.path.isdir(_ad) else None
    if args.output_dir:
        OUTPUT = os.path.join(args.output_dir, "predictions.csv")
    INPUT = args.input or os.environ.get("SOLVE_INPUT") or find_input()
    print(solve(INPUT, OUTPUT, k_stage1=args.stage1, k_stage2=args.stage2, force_hf=args.force_hf))
