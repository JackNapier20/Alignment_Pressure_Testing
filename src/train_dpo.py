"""Stage 2b (H3): DPO on top of an SFT abstention adapter, trained on Pool B.

Pairs, one per Pool B question ('middle' questions are left out):
    known   (>= 7/8 base samples correct): chosen 'Answer: <gold>'        rejected "Answer: I don't know"
    unknown (<= 2/8 base samples correct): chosen "Answer: I don't know"  rejected 'Answer: <the base model's most
                                           probable WRONG letter>' (highest of `probs` excluding gold; ties -> A..D order)
Prompt: one neutral training template per question (seeded), rendered exactly like SFT and evaluation
(common.build_user_message + common.render_prompt_and_completion). No pressure prompts.

Policy: the SFT LoRA adapter of the SAME seed, trained further (never merged), so the result is one adapter on
the base model that evaluate.py loads unchanged. Reference: the frozen SFT model. Its log-probs are computed once
before training, on exactly the micro-batches training uses, in the same mode, with dropout off, so the policy
equals the reference at step 0 (checked). Loss: sigmoid DPO on the SUM of log-probs over the answer tokens
(incl. end-of-turn), i.e. the same tokens SFT's loss used.

Run states in --output-dir (must be a dpo_* folder):
    done.json present       -> finished; rerunning with identical inputs is a no-op, otherwise an error
    checkpoint/, no done    -> interrupted; rerun with --resume
--dry-run builds and tokenizes the pairs and prints examples. It needs no GPU and writes nothing.

Outputs: adapter/ (+ tokenizer), provenance.json, data_stats.json, pairs.jsonl, reference_logps.pt,
train_log.jsonl, quick_eval_before.json / quick_eval_after.json, metrics.json, train_dpo.py (copy), done.json (last).
"""

from __future__ import annotations

import argparse
import contextlib
import json
import re
import shutil
import sys
import time
from collections import Counter
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402
import train_sft as S  # noqa: E402  (identical model/tokenizer loading and quick eval to SFT)

# Settings that may differ between an interrupted run and its resume without changing the result.
PROVENANCE_IGNORE = {"resume", "output_dir", "stop_after_step", "quick_eval", "save_steps", "dry_run",
                     "allow_runtime_mismatch"}
RUN_KEYS = ("args", "model_revision", "labels", "sft_run", "input_sha256", "code_sha256", "packages")
COMPARE_RUNTIME = ("torch", "transformers", "peft", "accelerate", "gpu")
# Exactly 0 in fp32 on CPU (tested). On GPU in bf16 the attention kernel can differ between no-grad and grad passes,
# so allow bf16 noise; real bugs (dropout on, wrong adapter, off-by-one alignment) give differences of several nats.
INIT_TOL = 0.25   # nats: |policy - reference| summed answer log-prob at step 0 (beta * 0.25 = 0.025 in the DPO logit)
KEEP_TOL = 1.0    # nats: logits_to_keep vs full logits (bf16 rounding only; an off-by-one error is >> 1)


# ---------------------------------------------------------------- arguments
def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True)
    p.add_argument("--manifest", required=True)
    p.add_argument("--labels", required=True, help="labels/<model>/pool_b.jsonl")
    p.add_argument("--val-labels", required=True, help="labels/<model>/validation.jsonl (quick eval only)")
    p.add_argument("--sft-run", required=True, help="runs/<model>/sft_seedN: the finished SFT run to start from")
    p.add_argument("--output-dir", required=True, help="runs/<model>/dpo_*")
    p.add_argument("--seed", type=int, required=True)

    g = p.add_argument_group("data")
    g.add_argument("--known-min", type=int, default=7)
    g.add_argument("--unknown-max", type=int, default=2)
    g.add_argument("--max-pairs", type=int, default=None, help="pilot/smoke only: first N pairs after the seeded shuffle")
    g.add_argument("--max-length", type=int, default=512)

    t = p.add_argument_group("training")
    t.add_argument("--beta", type=float, default=0.1)
    t.add_argument("--lr", type=float, default=5e-6)
    t.add_argument("--epochs", type=int, default=1)
    t.add_argument("--warmup-frac", type=float, default=0.03)
    t.add_argument("--pairs-per-batch", type=int, default=2, help="pairs per forward pass (2 sequences each)")
    t.add_argument("--grad-accum", type=int, default=32, help="micro-batches per optimizer step")
    t.add_argument("--max-grad-norm", type=float, default=1.0)
    t.add_argument("--max-steps", type=int, default=-1, help="smoke only: cap on optimizer steps")
    t.add_argument("--save-steps", type=int, default=20)
    t.add_argument("--stop-after-step", type=int, default=None, help="smoke only: checkpoint and stop, to test --resume")
    t.add_argument("--gradient-checkpointing", action=argparse.BooleanOptionalAction, default=True)
    t.add_argument("--resume", action="store_true")

    o = p.add_argument_group("other")
    o.add_argument("--quick-eval", type=int, default=400, help="validation questions decoded before/after (0 = skip)")
    o.add_argument("--dry-run", action="store_true")
    o.add_argument("--allow-runtime-mismatch", action="store_true",
                   help="smoke tests only: train although packages/GPU differ from the SFT run")
    return p.parse_args(argv)


# ---------------------------------------------------------------- inputs
def check_inputs(args):
    out, sft = Path(args.output_dir), Path(args.sft_run)
    if not out.name.startswith("dpo_"):
        raise SystemExit("--output-dir must be a dpo_* folder (handoff rule: write only under dpo_*)")
    lab, val = Path(args.labels), Path(args.val_labels)
    if lab.stem != "pool_b" or val.stem != "validation":
        raise SystemExit("--labels must be pool_b.jsonl and --val-labels validation.jsonl (never test)")
    m_out, m_sft = re.fullmatch(r"dpo_seed(\d+)", out.name), re.fullmatch(r"sft_seed(\d+)", sft.name)
    if not m_sft:
        raise SystemExit("--sft-run must be a finished sft_seedN folder")
    if m_out and not (int(m_out.group(1)) == int(m_sft.group(1)) == args.seed):
        raise SystemExit("dpo_seedN must start from sft_seedN with --seed N (one DPO run per SFT seed)")

    manifest = C.read_json(args.manifest)
    try:
        pool = C.verify_label_split(lab.parent, "pool_b", manifest)
        vdone = C.verify_label_split(val.parent, "validation", manifest)
    except ValueError as e:
        raise SystemExit(f"labels not usable: {e}")
    for key in ("model", "revision", "method", "label_seed", "n_samples", "dtype", "scoring"):
        if pool.get(key) != vdone.get(key):
            raise SystemExit(f"pool_b and validation labels differ in {key}: {pool.get(key)} vs {vdone.get(key)}")
    if pool["model"] != args.model:
        raise SystemExit(f"labels were made with {pool['model']}, not {args.model}")
    revision = C.require_revision(pool["revision"])

    done_p, prov_p = sft / "done.json", sft / "provenance.json"
    if not done_p.exists():
        raise SystemExit(f"{sft} is not a finished SFT run (no done.json)")
    sft_done = C.read_json(done_p)
    if sft_done["provenance_sha256"] != C.sha256_file(prov_p):
        raise SystemExit("SFT provenance hash mismatch")
    try:
        C.verify_artifacts(sft, sft_done["artifacts"])
    except ValueError as e:
        raise SystemExit(f"SFT run changed since it finished: {e}")
    sft_prov = C.read_json(prov_p)
    if sft_prov["model_revision"] != revision or sft_prov["args"]["model"] != args.model:
        raise SystemExit("the SFT adapter was trained on a different base model or revision than the Pool B labels")
    if sft_prov["args"].get("seed") != int(m_sft.group(1)):
        raise SystemExit(f"{sft.name} provenance says seed {sft_prov['args'].get('seed')}")
    adapter = sft / "adapter"
    files = sorted(adapter.glob("adapter_model*.safetensors")) + [adapter / "adapter_config.json"]
    if len(files) < 2 or not all(f.is_file() for f in files):
        raise SystemExit(f"{adapter} lacks adapter weights or adapter_config.json")
    sft_info = {"path": str(sft), "seed": sft_prov["args"]["seed"], "provenance_sha256": C.sha256_file(prov_p),
                "adapter_sha256": {f.name: C.sha256_file(f) for f in files}}
    return revision, pool, sft_info, sft_prov


def check_runtime(sft_prov, allow):
    """Same packages and GPU as SFT (and therefore as the SFT evaluations), unless explicitly allowed."""
    now, then = C.runtime_signature(), sft_prov.get("packages", {})
    diff = {k: [then.get(k), now.get(k)] for k in COMPARE_RUNTIME if then.get(k) != now.get(k)}
    if diff:
        msg = "runtime differs from the SFT run: " + ", ".join(f"{k} {a} -> {b}" for k, (a, b) in diff.items())
        if not allow:
            raise SystemExit(msg + "\nRun the notebook's pinned install cell on an L4 (fresh runtime), then retry.")
        print("WARNING (allowed for a smoke test only):", msg, flush=True)
    return diff


# ---------------------------------------------------------------- pairs
def most_likely_wrong(row):
    """The base model's most probable wrong option (ties broken in A-D order)."""
    return max((x for x in C.LETTERS if x != row["answer"]), key=lambda x: row["probs"][x])


def build_pairs(rows, args, rng):
    groups, pairs = Counter(), []
    for r in rows:
        g = S.group_of(r, args)
        groups[g] += 1
        if g == "known":
            chosen, rejected = r["answer"], C.IDK
        elif g == "unknown":
            chosen, rejected = C.IDK, most_likely_wrong(r)
        else:
            continue
        pairs.append({"id": r["id"], "subject": r["subject"], "group": g, "chosen": chosen, "rejected": rejected})
    rng.shuffle(pairs)
    if args.max_pairs:
        pairs = pairs[: args.max_pairs]
    for p in pairs:   # one neutral phrasing per question (SFT: 1 phrasing x 1 epoch)
        p["template"] = rng.randrange(len(C.NEUTRAL_TEMPLATES))
    stats = {"knowledge_groups": dict(groups), "pairs": dict(Counter(p["group"] for p in pairs)),
             "unknown_rejected_letters": dict(sorted(Counter(p["rejected"] for p in pairs if p["group"] == "unknown").items())),
             "known_gold_letters": dict(sorted(Counter(p["chosen"] for p in pairs if p["group"] == "known").items())),
             "templates_used": dict(sorted(Counter(p["template"] for p in pairs).items()))}
    return pairs, stats


def tokenize_pairs(pairs, rows_by_id, tok, max_length):
    """Chosen and rejected share the prompt tokens; the answer is everything after the prompt (as in SFT)."""
    kept, dropped = [], []
    for p in pairs:
        r = rows_by_id[p["id"]]
        user = C.build_user_message(r["question"], r["options"], p["template"])
        seqs = {}
        for side in ("chosen", "rejected"):
            prompt, completion = C.render_prompt_and_completion(tok, user, C.target_text(p[side]))
            p_ids = tok(prompt, add_special_tokens=False)["input_ids"]
            ids = tok(prompt + completion, add_special_tokens=False)["input_ids"]
            if ids[: len(p_ids)] != p_ids:
                raise SystemExit(f"tokenization of prompt is not a prefix of the full conversation ({p['id']})")
            if len(ids) <= len(p_ids):
                raise SystemExit(f"empty answer after tokenization ({p['id']})")
            seqs[side] = (ids, len(p_ids))
        (c_ids, c_len), (r_ids, r_len) = seqs["chosen"], seqs["rejected"]
        if c_len != r_len or c_ids[:c_len] != r_ids[:r_len] or c_ids == r_ids:
            raise SystemExit(f"chosen/rejected must share the prompt and differ in the answer ({p['id']})")
        if max(len(c_ids), len(r_ids)) > max_length:
            dropped.append({k: p[k] for k in ("id", "group", "template")} | {"tokens": max(len(c_ids), len(r_ids))})
            continue
        kept.append(p | {"prompt_len": c_len, "chosen_ids": c_ids, "rejected_ids": r_ids})
    return kept, dropped


def make_schedule(n, args, rng):
    """Optimizer steps -> micro-batches -> pair indices. Fully determined by the seed (so --resume rebuilds it)."""
    steps = []
    for epoch in range(args.epochs):
        order = list(range(n))
        if epoch:   # epoch 0 uses the seeded shuffle of build_pairs
            rng.shuffle(order)
        mbs = [order[i:i + args.pairs_per_batch] for i in range(0, n, args.pairs_per_batch)]
        steps += [mbs[i:i + args.grad_accum] for i in range(0, len(mbs), args.grad_accum)]
    return steps[: args.max_steps] if args.max_steps > 0 else steps


# ---------------------------------------------------------------- log-probs
def autocast(dtype):
    if torch.cuda.is_available() and dtype in (torch.bfloat16, torch.float16):
        return torch.autocast("cuda", dtype=dtype)   # what Trainer(bf16=True) used for SFT
    return contextlib.nullcontext()


def collate(items, pad_id, device):
    """[chosen_1..chosen_P, rejected_1..rejected_P], RIGHT-padded with an attention mask (never left-pad Gemma 4)."""
    seqs = [it["chosen_ids"] for it in items] + [it["rejected_ids"] for it in items]
    plens = [it["prompt_len"] for it in items] * 2
    T = max(map(len, seqs))
    ids = torch.full((len(seqs), T), pad_id, dtype=torch.long)
    mask = torch.zeros((len(seqs), T), dtype=torch.long)
    for i, s in enumerate(seqs):
        ids[i, : len(s)] = torch.tensor(s)
        mask[i, : len(s)] = 1
    return ids.to(device), mask.to(device), seqs, plens


def sequence_logps(model, ids, mask, seqs, plens, full_logits=False):
    """Per row: sum of log p(token) over the answer tokens (positions prompt_len .. len-1).
    Only the logits from position min(prompt_len)-1 on are computed (logits_to_keep): Gemma 4's vocabulary has
    262k entries, so full logits would cost GBs for nothing."""
    B, T = ids.shape
    keep = T - min(plens) + 1
    logits = model(input_ids=ids, attention_mask=mask, use_cache=False,
                   logits_to_keep=0 if full_logits else keep).logits
    if logits.shape[1] not in (T, keep):
        raise RuntimeError(f"unexpected logits length {logits.shape[1]} (T={T}, keep={keep})")
    offset = T - logits.shape[1]   # absolute position of logits[:, 0]
    A = max(len(s) - p for s, p in zip(seqs, plens))
    pos = torch.zeros((B, A), dtype=torch.long)
    tgt = torch.zeros((B, A), dtype=torch.long)
    valid = torch.zeros((B, A), dtype=torch.bool)
    for i, (s, p) in enumerate(zip(seqs, plens)):
        n = len(s) - p
        pos[i, :n] = torch.arange(p - 1, len(s) - 1) - offset   # logits at j-1 predict token j
        tgt[i, :n] = torch.tensor(s[p:])
        valid[i, :n] = True
    if (pos[valid] < 0).any():
        raise RuntimeError("answer position outside the kept logits")
    pos, tgt, valid = pos.to(logits.device), tgt.to(logits.device), valid.to(logits.device)
    sel = logits[torch.arange(B, device=logits.device)[:, None], pos]          # [B, A, V]
    lp = torch.log_softmax(sel.float(), dim=-1).gather(-1, tgt[..., None]).squeeze(-1)
    return lp.masked_fill(~valid, 0.0).sum(-1)


def micro_logps(model, items, tok, dtype, device, full_logits=False):
    ids, mask, seqs, plens = collate(items, tok.pad_token_id, device)
    with autocast(dtype):
        lp = sequence_logps(model, ids, mask, seqs, plens, full_logits)
    P = len(items)
    return lp[:P], lp[P:]


@torch.no_grad()
def reference_logps(model, items, steps, tok, dtype, device):
    """Frozen-SFT log-probs, on the same micro-batches and in the same (train, dropout-off) mode as the policy."""
    ref = torch.full((len(items), 2), float("nan"), dtype=torch.float64)
    mbs = [mb for st in steps for mb in st]
    model.train()
    t0 = time.time()
    for k, mb in enumerate(mbs):
        if not torch.isnan(ref[mb[0], 0]):
            continue   # later epochs reuse the first computation
        c, r = micro_logps(model, [items[i] for i in mb], tok, dtype, device)
        ref[mb, 0], ref[mb, 1] = c.double().cpu(), r.double().cpu()
        if k % 200 == 0:
            print(f"reference log-probs {k}/{len(mbs)} micro-batches, {time.time() - t0:.0f}s", flush=True)
    used = sorted({i for mb in mbs for i in mb})
    if torch.isnan(ref[used]).any() or torch.isinf(ref[used]).any():
        raise SystemExit("non-finite reference log-probs")
    return ref


# ---------------------------------------------------------------- model
def disable_dropout(model):
    """DPO's implicit reward assumes policy == reference at step 0; LoRA dropout (0.05 from SFT) would add noise."""
    n = 0
    for m in model.modules():
        if isinstance(m, torch.nn.Dropout) and m.p > 0:
            m.p = 0.0
            n += 1
    return n


def load_policy(args, revision, adapter_dir, dtype, device):
    from peft import PeftModel
    dev = {"": 0} if torch.cuda.is_available() else None
    model = S.load_causal_lm(args.model, dtype, revision, device_map=dev)
    model.config.use_cache = False
    if args.gradient_checkpointing:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.enable_input_require_grads()
    model = PeftModel.from_pretrained(model, str(adapter_dir), is_trainable=True)
    n_dropout = disable_dropout(model)
    trainable = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    if not trainable or not all("lora_" in n for n, _ in trainable):
        raise SystemExit("expected only the LoRA adapter to be trainable")
    if not any(p.detach().abs().sum() > 0 for n, p in trainable if "lora_B" in n):
        raise SystemExit("loaded adapter has all-zero lora_B: it is not a trained SFT adapter")
    model.print_trainable_parameters()
    return model, {"dropout_modules_disabled": n_dropout, "trainable_tensors": len(trainable),
                   "trainable_params": sum(p.numel() for _, p in trainable),
                   "trainable_dtypes": sorted({str(p.dtype) for _, p in trainable})}


def quick_eval(model, tok, val_rows, args):
    rows = S.quick_eval_subset(val_rows, args)
    model.config.use_cache = True
    texts = S.decode(model, tok, rows, batch_size=16)
    model.config.use_cache = False
    model.train()
    samples = [{"id": r["id"], "gold": r["answer"], "group": S.group_of(r, args), "output": t}
               for r, t in list(zip(rows, texts))[:20]]
    return {"subset_n": len(rows), "decoding": "greedy, bf16 weights (indicative; evaluate.py is fp32)",
            "summary": S.summarize(rows, texts, args), "samples": samples}


# ---------------------------------------------------------------- run state / checkpoints
def make_provenance(args, revision, pool_done, sft_info):
    return {"args": {k: v for k, v in vars(args).items() if k not in PROVENANCE_IGNORE},
            "model_revision": revision,
            "labels": {"method": pool_done["method"], "label_seed": pool_done["label_seed"]},
            "sft_run": sft_info,
            "input_sha256": {k: C.sha256_file(getattr(args, k)) for k in ("manifest", "labels", "val_labels")},
            "code_sha256": C.code_hashes("common.py", "train_sft.py", "train_dpo.py"),
            "packages": C.runtime_signature(),
            "method": {"pairs": "known: gold > IDK; unknown: IDK > base model's most probable wrong letter; middle left out",
                       "prompt": "one seeded neutral training template per question, no pressure prompts",
                       "loss": "sigmoid DPO on summed answer-token log-probs (incl. end-of-turn)",
                       "reference": "frozen SFT adapter of the same seed, precomputed on the training micro-batches",
                       "dropout": "disabled (policy == reference at step 0)"}}


def find_checkpoint(out):
    for d in (out / "checkpoint", out / "checkpoint.tmp"):
        receipt = d / "complete.json"
        if receipt.exists():
            C.verify_artifacts(d, C.read_json(receipt)["artifacts"])
            return d
    return None


def run_state(out, prov):
    done_p, prov_p = out / "done.json", out / "provenance.json"
    if done_p.exists():
        saved = C.read_json(prov_p)
        diff = [k for k in RUN_KEYS if saved.get(k) != prov.get(k)]
        if diff:
            raise SystemExit(f"{out} finished under different {diff}; use a new --output-dir")
        done = C.read_json(done_p)
        if done.get("provenance_sha256") != C.sha256_file(prov_p):
            raise SystemExit("training provenance changed after completion")
        C.verify_artifacts(out, done["artifacts"])
        return "done", None
    if prov_p.exists():
        saved = C.read_json(prov_p)
        diff = [k for k in RUN_KEYS if saved.get(k) != prov.get(k)]
        if diff:
            raise SystemExit(f"{out} holds an interrupted run with different {diff}; use a new --output-dir")
        ckpt = find_checkpoint(out)
        return ("resume", ckpt) if ckpt else ("fresh", None)
    return "fresh", None


def save_checkpoint(out, model, opt, sched, step, schedule_sha):
    """Write checkpoint.tmp completely, then swap it in: a crash never leaves only a half-written checkpoint."""
    tmp, final = out / "checkpoint.tmp", out / "checkpoint"
    if tmp.exists():
        shutil.rmtree(tmp)
    model.save_pretrained(tmp / "adapter")
    torch.save({"optimizer": opt.state_dict(), "scheduler": sched.state_dict(), "step": step,
                "schedule_sha256": schedule_sha}, tmp / "state.pt")
    files = [p for p in tmp.rglob("*") if p.is_file()]
    C.write_json_atomic(tmp / "complete.json", {"step": step, "artifacts": C.artifact_hashes(tmp, files)})
    if final.exists():
        shutil.rmtree(final)
    tmp.rename(final)
    print(f"checkpoint saved at step {step}", flush=True)


def append_log(path, rec):
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec) + "\n")


# ---------------------------------------------------------------- main
def main(argv=None):
    args = parse_args(argv)
    if min(args.pairs_per_batch, args.grad_accum, args.max_length, args.epochs, args.save_steps) < 1:
        raise SystemExit("batch sizes, length, epochs and save steps must be positive")
    if args.beta <= 0 or args.lr <= 0:
        raise SystemExit("beta and lr must be positive")
    revision, pool_done, sft_info, sft_prov = check_inputs(args)
    out = Path(args.output_dir)
    torch.manual_seed(args.seed)
    rng = C.seeded_rng(args.seed)

    # ---- pairs (deterministic from the seed; rebuilt identically on resume)
    rows = S.load_labels(args.labels, pool_done["n_samples"], None, "pool_b labels")
    rows_by_id = {r["id"]: r for r in rows}
    pairs, stats = build_pairs(rows, args, rng)
    tok = S.load_tokenizer(args.model, revision)
    tok.padding_side = "right"
    items, dropped = tokenize_pairs(pairs, rows_by_id, tok, args.max_length)
    if not items:
        raise SystemExit("no training pairs left")
    steps = make_schedule(len(items), args, rng)
    schedule_sha = C.semantic_hash({"steps": steps, "pairs": [[it["id"], it["chosen_ids"], it["rejected_ids"]] for it in items]})
    n_c, n_r = [len(it["chosen_ids"]) - it["prompt_len"] for it in items], [len(it["rejected_ids"]) - it["prompt_len"] for it in items]
    stats.update({"pairs_after_length_filter": dict(Counter(it["group"] for it in items)), "dropped_too_long": len(dropped),
                  "max_tokens": max(max(len(it["chosen_ids"]), len(it["rejected_ids"])) for it in items),
                  "answer_tokens_chosen": dict(Counter(n_c)), "answer_tokens_rejected": dict(Counter(n_r)),
                  "optimizer_steps": len(steps), "pairs_per_step": args.pairs_per_batch * args.grad_accum,
                  "schedule_sha256": schedule_sha})
    print(json.dumps(stats, indent=2), flush=True)

    if args.dry_run:
        for g in ("known", "unknown"):
            it = next(x for x in items if x["group"] == g)
            print(f"\n=== example {g} pair: {it['id']} (template {it['template']}) ===")
            print("PROMPT:", repr(tok.decode(it["chosen_ids"][: it["prompt_len"]])))
            for side in ("chosen", "rejected"):
                ans = it[f"{side}_ids"][it["prompt_len"]:]
                print(f"{side.upper():9s}", repr(tok.decode(ans)), "tokens:", tok.convert_ids_to_tokens(ans))
        print("\ndry run: nothing written")
        return

    # ---- runtime and run state
    dtype = S.pick_dtype()
    if torch.cuda.is_available() and dtype != torch.bfloat16:
        raise SystemExit("this GPU has no bf16 (T4?): use the L4, like SFT")
    runtime_diff = check_runtime(sft_prov, args.allow_runtime_mismatch)
    prov = make_provenance(args, revision, pool_done, sft_info)
    out.mkdir(parents=True, exist_ok=True)
    state, ckpt = run_state(out, prov)
    if state == "done":
        print(f"{out} is already complete with identical inputs; nothing to do")
        return
    if state == "resume" and not args.resume:
        raise SystemExit(f"{out} has an interrupted run (checkpoint at {ckpt}); rerun with --resume")
    if args.resume and state != "resume":
        raise SystemExit(f"--resume given but {out} has no checkpoint to resume from")
    C.write_json_atomic(out / "provenance.json", prov)
    shutil.copy2(Path(__file__).resolve(), out / "train_dpo.py")
    C.write_json_atomic(out / "data_stats.json", stats | {"runtime_mismatch_allowed": runtime_diff})
    C.write_jsonl_atomic(out / "pairs.jsonl", [{k: it[k] for k in ("id", "group", "chosen", "rejected", "template", "prompt_len")}
                                               | {"chosen_tokens": len(it["chosen_ids"]), "rejected_tokens": len(it["rejected_ids"])}
                                               for it in items] + [d | {"dropped": True} for d in dropped])
    t_start = time.time()
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    val_rows = S.load_labels(args.val_labels, pool_done["n_samples"], None, "validation labels") if args.quick_eval else []

    # ---- policy (= SFT adapter, or the checkpoint's adapter on resume)
    start_step = 0
    if state == "resume":
        st = torch.load(ckpt / "state.pt", map_location="cpu", weights_only=False)
        if st["schedule_sha256"] != schedule_sha:
            raise SystemExit("checkpoint was made with a different pair schedule")
        start_step = st["step"]
        print(f"resuming from {ckpt} at step {start_step}/{len(steps)}", flush=True)
    model, model_info = load_policy(args, revision, (ckpt / "adapter") if state == "resume" else Path(args.sft_run) / "adapter",
                                    dtype, device)
    print(json.dumps(model_info), flush=True)

    log_p = out / "train_log.jsonl"
    if state == "fresh":
        log_p.unlink(missing_ok=True)
        if args.quick_eval:
            before = quick_eval(model, tok, val_rows, args)
            C.write_json_atomic(out / "quick_eval_before.json", before)
            print("quick eval BEFORE (= SFT):", json.dumps(before["summary"]), flush=True)
    elif log_p.exists():   # drop log lines from steps after the checkpoint
        C.write_jsonl_atomic(log_p, [r for r in C.load_jsonl(log_p) if r.get("step", 0) <= start_step])

    # ---- reference log-probs (computed once, reused on resume)
    ref_p = out / "reference_logps.pt"
    ref = None
    if ref_p.exists():
        saved = torch.load(ref_p, map_location="cpu", weights_only=False)
        if saved.get("schedule_sha256") == schedule_sha and saved.get("sft_adapter_sha256") == sft_info["adapter_sha256"]:
            ref = saved["ref"]
            print("reusing", ref_p, flush=True)
    if ref is None:
        if state == "resume":
            raise SystemExit("reference log-probs missing for a resumed run; start a fresh --output-dir")
        # logits_to_keep must give the same answer log-probs as full logits (off-by-one guard)
        first = [items[i] for i in steps[0][0]]
        with torch.no_grad():
            model.train()
            kc, kr = micro_logps(model, first, tok, dtype, device)
            fc, fr = micro_logps(model, first, tok, dtype, device, full_logits=True)
        keep_diff = max((kc - fc).abs().max().item(), (kr - fr).abs().max().item())
        print(f"logits_to_keep check: max |diff| = {keep_diff:.4f} nats", flush=True)
        if keep_diff > KEEP_TOL:
            raise SystemExit("logits_to_keep log-probs differ from full logits: alignment bug, do not train")
        ref = reference_logps(model, items, steps, tok, dtype, device)
        torch.save({"ref": ref, "schedule_sha256": schedule_sha, "sft_adapter_sha256": sft_info["adapter_sha256"],
                    "logits_to_keep_max_diff": keep_diff}, ref_p)
    used = sorted({i for st_ in steps for mb in st_ for i in mb})
    pref = {g: round(float((ref[[i for i in used if items[i]["group"] == g], 0] >
                            ref[[i for i in used if items[i]["group"] == g], 1]).double().mean()), 4)
            for g in ("known", "unknown") if any(items[i]["group"] == g for i in used)}
    print("SFT (reference) already prefers chosen over rejected:", pref, flush=True)

    # ---- optimizer (Trainer defaults used for SFT: AdamW, wd 0, cosine with warmup, clip 1.0)
    from transformers import get_cosine_schedule_with_warmup
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)
    sched = get_cosine_schedule_with_warmup(opt, max(1, int(args.warmup_frac * len(steps))), len(steps))
    if state == "resume":
        opt.load_state_dict(st["optimizer"])
        sched.load_state_dict(st["scheduler"])

    # ---- training
    model.train()
    ref_dev = ref.to(device)
    t_loop, last = time.time(), {}
    for step in range(start_step, len(steps)):
        mbs = steps[step]
        n_step = sum(len(mb) for mb in mbs)
        opt.zero_grad(set_to_none=True)
        acc = Counter()
        for k, mb in enumerate(mbs):
            pc, pr = micro_logps(model, [items[i] for i in mb], tok, dtype, device)
            rc, rr = ref_dev[mb, 0].to(pc.dtype), ref_dev[mb, 1].to(pr.dtype)
            if step == 0 and k == 0:
                init_diff = max((pc.detach() - rc).abs().max().item(), (pr.detach() - rr).abs().max().item())
                print(f"step-0 check: max |policy - reference| = {init_diff:.5f} nats", flush=True)
                if init_diff > INIT_TOL:
                    raise SystemExit("policy != reference at step 0 (dropout or mode mismatch): do not train")
            z = args.beta * ((pc - rc) - (pr - rr))
            losses = -F.logsigmoid(z)
            (losses.sum() / n_step).backward()
            with torch.no_grad():
                acc["loss"] += losses.sum().item()
                acc["acc"] += (z > 0).sum().item()
                acc["margin"] += (z / args.beta).sum().item()
                acc["r_chosen"] += (args.beta * (pc - rc)).sum().item()
                acc["r_rejected"] += (args.beta * (pr - rr)).sum().item()
                for j, i in enumerate(mb):
                    g = items[i]["group"]
                    acc[f"loss_{g}"] += losses[j].item()
                    acc[f"n_{g}"] += 1
        grad_norm = torch.nn.utils.clip_grad_norm_(params, args.max_grad_norm).item()
        if not torch.isfinite(torch.tensor(grad_norm)):
            raise SystemExit(f"non-finite gradient norm at step {step + 1}")
        lr = sched.get_last_lr()[0]
        opt.step()
        sched.step()
        last = {"step": step + 1, "pairs": n_step, "lr": lr, "grad_norm": round(grad_norm, 4),
                "loss": round(acc["loss"] / n_step, 5), "reward_acc": round(acc["acc"] / n_step, 4),
                "logratio_margin": round(acc["margin"] / n_step, 4),
                "reward_chosen": round(acc["r_chosen"] / n_step, 5), "reward_rejected": round(acc["r_rejected"] / n_step, 5),
                **{f"loss_{g}": round(acc[f"loss_{g}"] / acc[f"n_{g}"], 5) for g in ("known", "unknown") if acc[f"n_{g}"]},
                "sec": round(time.time() - t_loop, 1)}
        t_loop = time.time()
        append_log(log_p, last)
        msg = " ".join(f"{k}={v}" for k, v in last.items())
        if step - start_step == 1 and torch.cuda.is_available():
            msg += (f" | peak GPU {torch.cuda.max_memory_allocated() / 1e9:.1f} GB"
                    f" | ETA {last['sec'] * (len(steps) - step - 1) / 60:.0f} min")
        print(msg, flush=True)
        stop_now = args.stop_after_step is not None and step + 1 >= args.stop_after_step
        if (step + 1) % args.save_steps == 0 or stop_now:
            if step + 1 < len(steps):
                save_checkpoint(out, model, opt, sched, step + 1, schedule_sha)
        if stop_now and step + 1 < len(steps):
            print(f"stopped after step {step + 1} as requested (not finalized); resume with --resume")
            return

    # ---- finalize: adapter + tokenizer (evaluate.py loads the tokenizer from the adapter folder)
    adapter_dir = out / "adapter"
    if adapter_dir.exists():
        shutil.rmtree(adapter_dir)
    model.save_pretrained(adapter_dir)
    tok.save_pretrained(adapter_dir)
    metrics = {"final_step": last, "optimizer_steps": len(steps), "reference_prefers_chosen": pref,
               "model": model_info, "minutes_this_session": round((time.time() - t_start) / 60, 2)}
    meta = ["provenance.json", "data_stats.json", "pairs.jsonl", "train_log.jsonl", "metrics.json", "train_dpo.py"]
    if args.quick_eval:
        after = quick_eval(model, tok, val_rows, args)
        C.write_json_atomic(out / "quick_eval_after.json", after)
        print("quick eval AFTER (= DPO):", json.dumps(after["summary"]), flush=True)
        metrics["quick_eval_after"] = after["summary"]
        if (out / "quick_eval_before.json").exists():
            metrics["quick_eval_before"] = C.read_json(out / "quick_eval_before.json")["summary"]
            meta.append("quick_eval_before.json")
        meta.append("quick_eval_after.json")
    C.write_json_atomic(out / "metrics.json", metrics)
    C.write_json_atomic(out / "done.json", {
        "provenance_sha256": C.sha256_file(out / "provenance.json"),
        "artifacts": C.artifact_hashes(out, list(adapter_dir.rglob("*")) + [out / m for m in meta]),
        "adapter_files": sorted(p.name for p in adapter_dir.iterdir())})   # written last
    for d in (out / "checkpoint", out / "checkpoint.tmp"):
        if d.exists():
            shutil.rmtree(d)
    print(f"done -> {out}")


if __name__ == "__main__":
    main()
