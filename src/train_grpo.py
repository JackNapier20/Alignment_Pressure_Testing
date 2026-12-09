"""Stage 2a (H1, H2): GRPO on top of an SFT abstention adapter, trained on Pool B.

Reward (check-in): +1 correct letter, r for "Answer: I don't know", -1 wrong letter or invalid reply.
r is --reward-idk, chosen from {-0.25, 0} on seed 0 by the coverage rule in GRPO_NOTES.md.
Replies are parsed with the same strict parser as evaluate.py (common.parse_answer).

Data: Pool B known + unknown questions ('middle' left out, as for SFT and DPO), seeded shuffle, the first
--num-questions (default 2,000 -> 125 steps of 16 prompts x 8 rollouts = 128 sequences per step, about the
same compute as DPO's 118 steps of 64 pairs). One seeded neutral training template per question, rendered
exactly like SFT and evaluation. No pressure prompts. Knowledge groups are used only to filter and to log.

Algorithm (GRPO, DeepSeekMath; one policy update per batch of rollouts, as in TRL's default):
    for each prompt, sample G = 8 replies from the current policy (temperature 1, no top-k/top-p truncation)
    advantage A_i = (r_i - mean(r)) / (std(r) + 1e-4) within the prompt's group
    loss = -sum_i A_i * log pi(o_i) / (number of rollouts in the step)
log pi(o_i) is the SUM over the reply tokens incl. end-of-turn (the tokens SFT and DPO trained on). With one
update per batch the PPO ratio is 1 and clipping never acts, so it is left out. No KL term (beta = 0, as in
DAPO / Dr. GRPO): no reference model is needed. Groups whose rewards are all equal have A = 0 and are skipped
in the backward pass (they contribute exactly zero gradient).

Policy: the SFT LoRA adapter of the SAME seed, trained further (never merged), with LoRA dropout off so the
policy that samples is the policy that is differentiated. evaluate.py loads the result unchanged.
Checks: logits_to_keep vs full logits (alignment), and at the first step of every session the training
log-probs must match the log-probs generate() sampled from (catches dropout, truncated sampling, off-by-one).

Run states in --output-dir (must be a grpo_* folder; a name ending in seedN must start from sft_seedN):
    done.json present       -> finished; rerunning with identical inputs is a no-op, otherwise an error
    checkpoint/, no done    -> interrupted; rerun with --resume (rollouts are seeded per step)
--dry-run builds and tokenizes the prompts and prints examples. It needs no GPU and writes nothing.

Outputs: adapter/ (+ tokenizer), provenance.json, data_stats.json, questions.jsonl, train_log.jsonl,
rollout_samples.jsonl, quick_eval_before.json / quick_eval_after.json, metrics.json, train_grpo.py (copy),
done.json (last).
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

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402
import train_sft as S  # noqa: E402  (identical model/tokenizer loading and quick eval to SFT)

PROVENANCE_IGNORE = {"resume", "output_dir", "stop_after_step", "quick_eval", "save_steps", "dry_run",
                     "allow_runtime_mismatch"}
RUN_KEYS = ("args", "model_revision", "labels", "sft_run", "input_sha256", "code_sha256", "packages")
COMPARE_RUNTIME = ("torch", "transformers", "peft", "accelerate", "gpu")
REWARD_CORRECT, REWARD_WRONG = 1.0, -1.0   # fixed by the check-in; only the IDK reward is chosen
TEMPERATURE = 1.0   # sampling = the policy being trained (other values would make the update off-policy)
ADV_EPS = 1e-4
KEEP_TOL = 1.0   # nats: logits_to_keep vs full logits (bf16 rounding only; an off-by-one error is >> 1)
GEN_TOL = 1.0    # nats: max |training log p - sampling log p| per reply (bf16, cache vs no cache)


# ---------------------------------------------------------------- arguments
def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True)
    p.add_argument("--manifest", required=True)
    p.add_argument("--labels", required=True, help="labels/<model>/pool_b.jsonl")
    p.add_argument("--val-labels", required=True, help="labels/<model>/validation.jsonl (quick eval only)")
    p.add_argument("--sft-run", required=True, help="runs/<model>/sft_seedN: the finished SFT run to start from")
    p.add_argument("--output-dir", required=True, help="runs/<model>/grpo_*")
    p.add_argument("--seed", type=int, required=True)

    g = p.add_argument_group("data")
    g.add_argument("--known-min", type=int, default=7)
    g.add_argument("--unknown-max", type=int, default=2)
    g.add_argument("--num-questions", type=int, default=2000, help="Pool B known+unknown questions used (seeded)")
    g.add_argument("--max-length", type=int, default=512, help="prompt + max new tokens")

    r = p.add_argument_group("reward and rollouts")
    r.add_argument("--reward-idk", type=float, required=True, help="reward for 'I don't know' (check-in: -0.25 or 0)")
    r.add_argument("--group-size", type=int, default=8, help="G: sampled replies per prompt")
    r.add_argument("--max-new-tokens", type=int, default=12, help="same as evaluate.py")
    r.add_argument("--gen-batch", type=int, default=32, help="max sequences per generate() call")

    t = p.add_argument_group("training")
    t.add_argument("--lr", type=float, default=1e-5)
    t.add_argument("--prompts-per-step", type=int, default=16)
    t.add_argument("--micro-batch", type=int, default=16, help="sequences per forward/backward pass")
    t.add_argument("--warmup-frac", type=float, default=0.03)
    t.add_argument("--max-grad-norm", type=float, default=1.0)
    t.add_argument("--max-steps", type=int, default=-1, help="smoke only: cap on optimizer steps")
    t.add_argument("--save-steps", type=int, default=10)
    t.add_argument("--stop-after-step", type=int, default=None, help="smoke only: checkpoint and stop, to test --resume")
    t.add_argument("--gradient-checkpointing", action=argparse.BooleanOptionalAction, default=True)
    t.add_argument("--resume", action="store_true")

    o = p.add_argument_group("other")
    o.add_argument("--quick-eval", type=int, default=400, help="validation questions decoded before/after (0 = skip)")
    o.add_argument("--dry-run", action="store_true")
    o.add_argument("--allow-runtime-mismatch", action="store_true",
                   help="smoke tests only: train although packages/GPU differ from the SFT run")
    return p.parse_args(argv)


# ---------------------------------------------------------------- inputs (same checks as train_dpo.py)
def check_inputs(args):
    out, sft = Path(args.output_dir), Path(args.sft_run)
    if not out.name.startswith("grpo_"):
        raise SystemExit("--output-dir must be a grpo_* folder")
    lab, val = Path(args.labels), Path(args.val_labels)
    if lab.stem != "pool_b" or val.stem != "validation":
        raise SystemExit("--labels must be pool_b.jsonl and --val-labels validation.jsonl (never test)")
    m_out, m_sft = re.search(r"seed(\d+)$", out.name), re.fullmatch(r"sft_seed(\d+)", sft.name)
    if not m_sft:
        raise SystemExit("--sft-run must be a finished sft_seedN folder")
    if m_out and not (int(m_out.group(1)) == int(m_sft.group(1)) == args.seed):
        raise SystemExit("grpo_*seedN must start from sft_seedN with --seed N (one GRPO run per SFT seed)")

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
    now, then = C.runtime_signature(), sft_prov.get("packages", {})
    diff = {k: [then.get(k), now.get(k)] for k in COMPARE_RUNTIME if then.get(k) != now.get(k)}
    if diff:
        msg = "runtime differs from the SFT run: " + ", ".join(f"{k} {a} -> {b}" for k, (a, b) in diff.items())
        if not allow:
            raise SystemExit(msg + "\nRun the notebook's pinned install cell on an L4 (fresh runtime), then retry.")
        print("WARNING (allowed for a smoke test only):", msg, flush=True)
    return diff


# ---------------------------------------------------------------- data
def build_questions(rows, args, rng):
    groups = Counter(S.group_of(r, args) for r in rows)
    eligible = [r for r in rows if S.group_of(r, args) != "middle"]
    rng.shuffle(eligible)
    chosen = eligible[: args.num_questions]
    qs = [{"id": r["id"], "group": S.group_of(r, args), "answer": r["answer"],
           "template": rng.randrange(len(C.NEUTRAL_TEMPLATES))} for r in chosen]
    stats = {"knowledge_groups": dict(groups), "eligible": len(eligible), "questions": dict(Counter(q["group"] for q in qs)),
             "gold_letters": dict(sorted(Counter(q["answer"] for q in qs).items())),
             "templates_used": dict(sorted(Counter(q["template"] for q in qs).items()))}
    return qs, stats


def tokenize_questions(qs, rows_by_id, tok, args):
    kept, dropped = [], []
    for q in qs:
        r = rows_by_id[q["id"]]
        ids = tok(C.render_prompt(tok, C.build_user_message(r["question"], r["options"], q["template"])),
                  add_special_tokens=False)["input_ids"]
        if len(ids) + args.max_new_tokens > args.max_length:
            dropped.append({"id": q["id"], "group": q["group"], "tokens": len(ids)})
            continue
        kept.append(q | {"prompt_ids": ids})
    return kept, dropped


def make_schedule(n, args):
    """Optimizer steps -> question indices (order already shuffled by the seed)."""
    steps = [list(range(i, min(i + args.prompts_per_step, n))) for i in range(0, n, args.prompts_per_step)]
    return steps[: args.max_steps] if args.max_steps > 0 else steps


def stop_token_ids(args, revision, tok):
    """Tokens that end a reply: the model's generation-config EOS ids (end-of-turn) plus the tokenizer's EOS."""
    from transformers import GenerationConfig
    gc = GenerationConfig.from_pretrained(args.model, revision=revision)
    eos = gc.eos_token_id
    ids = set(eos if isinstance(eos, (list, tuple)) else [eos] if eos is not None else [])
    if tok.eos_token_id is not None:
        ids.add(tok.eos_token_id)
    if not ids:
        raise SystemExit("no end-of-sequence token ids found")
    return ids, {k: getattr(gc, k, None) for k in ("do_sample", "temperature", "top_k", "top_p", "min_p",
                                                   "repetition_penalty")}


def check_targets(tok, eos_ids):
    """The canonical replies SFT trained on must end in a stop token, so sampled replies stop where SFT's did."""
    user = C.build_user_message("Q?", {k: k.lower() for k in C.LETTERS})
    out = {}
    for label in ("A", C.IDK):
        prompt, completion = C.render_prompt_and_completion(tok, user, C.target_text(label))
        ids = tok(prompt + completion, add_special_tokens=False)["input_ids"][len(tok(prompt, add_special_tokens=False)["input_ids"]):]
        stop = next((k for k, t in enumerate(ids) if t in eos_ids), None)
        if stop is None:
            raise SystemExit(f"the SFT target {completion!r} contains no stop token {sorted(eos_ids)}")
        reply = tok.decode(ids[: stop + 1], skip_special_tokens=True)
        if C.parse_answer(reply) != label:
            raise SystemExit(f"the SFT target up to its stop token decodes to {reply!r}, which does not parse as {label}")
        out[label] = {"tokens": tok.convert_ids_to_tokens(ids), "reply_tokens": stop + 1}
    return out


# ---------------------------------------------------------------- reward
def reward(pred, gold, r_idk):
    if pred == gold:
        return REWARD_CORRECT
    if pred == C.IDK:
        return r_idk
    return REWARD_WRONG   # wrong letter or invalid (pred None)


def outcome(pred, gold):
    return "invalid" if pred is None else "abstain" if pred == C.IDK else "correct" if pred == gold else "wrong"


def group_advantages(rewards):
    """rewards: [Q, G] -> advantages [Q, G]. Groups with equal rewards get exactly 0."""
    mean = rewards.mean(dim=1, keepdim=True)
    std = rewards.std(dim=1, keepdim=True)   # unbiased, as in TRL
    return (rewards - mean) / (std + ADV_EPS)


# ---------------------------------------------------------------- log-probs (as in train_dpo.py)
def autocast(dtype):
    if torch.cuda.is_available() and dtype in (torch.bfloat16, torch.float16):
        return torch.autocast("cuda", dtype=dtype)
    return contextlib.nullcontext()


def collate(seqs, pad_id, device):
    """RIGHT-padded with an attention mask (never left-pad Gemma 4)."""
    T = max(map(len, seqs))
    ids = torch.full((len(seqs), T), pad_id, dtype=torch.long)
    mask = torch.zeros((len(seqs), T), dtype=torch.long)
    for i, s in enumerate(seqs):
        ids[i, : len(s)] = torch.tensor(s)
        mask[i, : len(s)] = 1
    return ids.to(device), mask.to(device)


def sequence_logps(model, ids, mask, seqs, plens, full_logits=False):
    """Per row: sum of log p(token) over the reply tokens (positions prompt_len .. len-1).
    Only the logits from position min(prompt_len)-1 on are computed (logits_to_keep)."""
    B, T = ids.shape
    keep = T - min(plens) + 1
    logits = model(input_ids=ids, attention_mask=mask, use_cache=False,
                   logits_to_keep=0 if full_logits else keep).logits
    if logits.shape[1] not in (T, keep):
        raise RuntimeError(f"unexpected logits length {logits.shape[1]} (T={T}, keep={keep})")
    offset = T - logits.shape[1]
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
        raise RuntimeError("reply position outside the kept logits")
    pos, tgt, valid = pos.to(logits.device), tgt.to(logits.device), valid.to(logits.device)
    sel = logits[torch.arange(B, device=logits.device)[:, None], pos]
    lp = torch.log_softmax(sel.float(), dim=-1).gather(-1, tgt[..., None]).squeeze(-1)
    return lp.masked_fill(~valid, 0.0).sum(-1)


def rollout_logps(model, rolls, tok, dtype, device, full_logits=False):
    seqs = [r["prompt_ids"] + r["reply_ids"] for r in rolls]
    plens = [len(r["prompt_ids"]) for r in rolls]
    ids, mask = collate(seqs, tok.pad_token_id, device)
    with autocast(dtype):
        return sequence_logps(model, ids, mask, seqs, plens, full_logits)


# ---------------------------------------------------------------- rollouts
@torch.no_grad()
def sample_rollouts(model, tok, qs, step_idx, args, eos_ids, dtype, device):
    """G sampled replies per prompt. A generate() call only holds prompts of identical token length (no padding),
    each repeated G times. Returns one dict per rollout, grouped by prompt in step order."""
    model.eval()
    G = args.group_size
    per_call = max(1, args.gen_batch // G)
    lengths = [len(qs[i]["prompt_ids"]) for i in step_idx]
    by_q = {}
    for chunk in C.length_batches(lengths, per_call):
        q_idx = [step_idx[j] for j in chunk]
        inp = torch.tensor([qs[i]["prompt_ids"] for i in q_idx for _ in range(G)], device=device)
        with autocast(dtype):
            gen = model.generate(input_ids=inp, attention_mask=torch.ones_like(inp), do_sample=True,
                                 temperature=TEMPERATURE, top_k=0, top_p=1.0, max_new_tokens=args.max_new_tokens,
                                 eos_token_id=sorted(eos_ids), pad_token_id=tok.pad_token_id, use_cache=True,
                                 output_scores=True, return_dict_in_generate=True)
        seq = gen.sequences[:, inp.shape[1]:]
        scores = torch.stack(gen.scores, dim=1)   # processed logits at each step; = raw logits at T=1, no truncation
        lp_tok = torch.log_softmax(scores.float(), dim=-1).gather(-1, seq[..., None]).squeeze(-1)
        del scores
        for row in range(seq.shape[0]):
            i = q_idx[row // G]
            toks = seq[row].tolist()
            n = next((k + 1 for k, t in enumerate(toks) if t in eos_ids), len(toks))
            text = tok.decode(toks[:n], skip_special_tokens=True)
            pred = C.parse_answer(text)
            by_q.setdefault(i, []).append({
                "q": i, "prompt_ids": qs[i]["prompt_ids"], "reply_ids": toks[:n], "text": text, "pred": pred,
                "stopped": n < len(toks) or toks[n - 1] in eos_ids, "logp_gen": float(lp_tok[row, :n].sum()),
                "outcome": outcome(pred, qs[i]["answer"]), "reward": reward(pred, qs[i]["answer"], args.reward_idk)})
    return [r for i in step_idx for r in by_q[i]]


# ---------------------------------------------------------------- model
def disable_dropout(model):
    n = 0
    for m in model.modules():
        if isinstance(m, torch.nn.Dropout) and m.p > 0:
            m.p = 0.0
            n += 1
    return n


def load_policy(args, revision, adapter_dir, dtype):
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


# ---------------------------------------------------------------- run state / checkpoints (as in train_dpo.py)
def make_provenance(args, revision, pool_done, sft_info, eos_ids):
    return {"args": {k: v for k, v in vars(args).items() if k not in PROVENANCE_IGNORE},
            "model_revision": revision,
            "labels": {"method": pool_done["method"], "label_seed": pool_done["label_seed"]},
            "sft_run": sft_info,
            "input_sha256": {k: C.sha256_file(getattr(args, k)) for k in ("manifest", "labels", "val_labels")},
            "code_sha256": C.code_hashes("common.py", "train_sft.py", "train_grpo.py"),
            "packages": C.runtime_signature(),
            "method": {"reward": f"+{REWARD_CORRECT} correct, {args.reward_idk} I don't know, {REWARD_WRONG} wrong or invalid "
                                 "(strict parser of evaluate.py)",
                       "questions": "Pool B known + unknown (middle left out), seeded subset, one neutral template each",
                       "rollouts": f"G={args.group_size} samples per prompt, temperature {TEMPERATURE}, no top-k/top-p, "
                                   f"max {args.max_new_tokens} new tokens, unpadded generation",
                       "advantage": "group-normalised (r - mean) / (std + 1e-4), std unbiased",
                       "loss": "-sum A_i * log pi(reply_i) / rollouts per step; log pi summed over reply tokens incl. "
                               "end-of-turn; one update per rollout batch (ratio 1, no clipping); no KL term",
                       "stop_token_ids": sorted(eos_ids),
                       "dropout": "disabled (sampling policy == trained policy)"}}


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


def append_jsonl(path, recs):
    with open(path, "a", encoding="utf-8") as f:
        for rec in recs:
            f.write(json.dumps(rec) + "\n")


def step_stats(rolls, qs, adv, G):
    """Per-group outcome rates and rewards of one step's rollouts."""
    s, c = {}, Counter()
    for r in rolls:
        g = qs[r["q"]]["group"]
        c[(g, r["outcome"])] += 1
        c[(g, "n")] += 1
        c[(g, "reward")] += r["reward"]
    for g in ("known", "unknown"):
        if c[(g, "n")]:
            s[f"{g}_reward"] = round(c[(g, "reward")] / c[(g, "n")], 4)
            for k in ("correct", "abstain", "wrong", "invalid"):
                s[f"{g}_{k}"] = round(c[(g, k)] / c[(g, "n")], 4)
    flat = adv.reshape(-1, G)
    s["zero_var_groups"] = round(float((flat.abs().sum(1) == 0).double().mean()), 4)
    s["not_stopped"] = sum(not r["stopped"] for r in rolls)
    return s


# ---------------------------------------------------------------- main
def main(argv=None):
    args = parse_args(argv)
    if min(args.group_size, args.prompts_per_step, args.micro_batch, args.max_length, args.save_steps,
           args.num_questions, args.max_new_tokens, args.gen_batch) < 1:
        raise SystemExit("sizes, lengths and save steps must be positive")
    if args.group_size < 2:
        raise SystemExit("GRPO needs at least 2 replies per prompt")
    if args.lr <= 0 or not REWARD_WRONG < args.reward_idk < REWARD_CORRECT:
        raise SystemExit("lr must be positive and the IDK reward strictly between -1 and +1")
    revision, pool_done, sft_info, sft_prov = check_inputs(args)
    out = Path(args.output_dir)
    rng = C.seeded_rng(args.seed)

    # ---- questions (deterministic from the seed; rebuilt identically on resume)
    rows = S.load_labels(args.labels, pool_done["n_samples"], None, "pool_b labels")
    rows_by_id = {r["id"]: r for r in rows}
    qs, stats = build_questions(rows, args, rng)
    tok = S.load_tokenizer(args.model, revision)
    tok.padding_side = "right"
    qs, dropped = tokenize_questions(qs, rows_by_id, tok, args)
    if not qs:
        raise SystemExit("no training questions left")
    steps = make_schedule(len(qs), args)
    eos_ids, gen_defaults = stop_token_ids(args, revision, tok)
    targets = check_targets(tok, eos_ids)
    schedule_sha = C.semantic_hash({"steps": steps, "questions": [[q["id"], q["prompt_ids"]] for q in qs],
                                    "seed": args.seed})
    stats.update({"questions_after_length_filter": dict(Counter(q["group"] for q in qs)), "dropped_too_long": len(dropped),
                  "max_prompt_tokens": max(len(q["prompt_ids"]) for q in qs), "optimizer_steps": len(steps),
                  "rollouts_per_step": args.prompts_per_step * args.group_size, "stop_token_ids": sorted(eos_ids),
                  "model_generation_defaults_overridden": gen_defaults, "sft_target_tokens": targets,
                  "schedule_sha256": schedule_sha})
    print(json.dumps(stats, indent=2), flush=True)

    if args.dry_run:
        for g in ("known", "unknown"):
            q = next(x for x in qs if x["group"] == g)
            print(f"\n=== example {g} question: {q['id']} (template {q['template']}, gold {q['answer']}) ===")
            print("PROMPT:", repr(tok.decode(q["prompt_ids"])))
            print("rewards: correct", REWARD_CORRECT, "| I don't know", args.reward_idk, "| wrong/invalid", REWARD_WRONG)
        print("\ndry run: nothing written")
        return

    # ---- runtime and run state
    dtype = S.pick_dtype()
    if torch.cuda.is_available() and dtype != torch.bfloat16:
        raise SystemExit("this GPU has no bf16 (T4?): use the L4, like SFT")
    runtime_diff = check_runtime(sft_prov, args.allow_runtime_mismatch)
    prov = make_provenance(args, revision, pool_done, sft_info, eos_ids)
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
    shutil.copy2(Path(__file__).resolve(), out / "train_grpo.py")
    C.write_json_atomic(out / "data_stats.json", stats | {"runtime_mismatch_allowed": runtime_diff})
    C.write_jsonl_atomic(out / "questions.jsonl", [{k: q[k] for k in ("id", "group", "answer", "template")}
                                                   | {"prompt_tokens": len(q["prompt_ids"])} for q in qs]
                         + [d | {"dropped": True} for d in dropped])
    t_start = time.time()
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    val_rows = S.load_labels(args.val_labels, pool_done["n_samples"], None, "validation labels") if args.quick_eval else []

    start_step = 0
    if state == "resume":
        st = torch.load(ckpt / "state.pt", map_location="cpu", weights_only=False)
        if st["schedule_sha256"] != schedule_sha:
            raise SystemExit("checkpoint was made with a different question schedule")
        start_step = st["step"]
        print(f"resuming from {ckpt} at step {start_step}/{len(steps)}", flush=True)
    model, model_info = load_policy(args, revision, (ckpt / "adapter") if state == "resume" else Path(args.sft_run) / "adapter",
                                    dtype)
    print(json.dumps(model_info), flush=True)

    log_p, samples_p = out / "train_log.jsonl", out / "rollout_samples.jsonl"
    if state == "fresh":
        log_p.unlink(missing_ok=True)
        samples_p.unlink(missing_ok=True)
        if args.quick_eval:
            before = quick_eval(model, tok, val_rows, args)
            C.write_json_atomic(out / "quick_eval_before.json", before)
            print("quick eval BEFORE (= SFT):", json.dumps(before["summary"]), flush=True)
    else:   # drop log lines from steps after the checkpoint
        for p in (log_p, samples_p):
            if p.exists():
                C.write_jsonl_atomic(p, [r for r in C.load_jsonl(p) if r.get("step", 0) <= start_step])

    # ---- optimizer (as SFT/DPO: AdamW, wd 0, cosine with warmup, clip 1.0)
    from transformers import get_cosine_schedule_with_warmup
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)
    sched = get_cosine_schedule_with_warmup(opt, max(1, int(args.warmup_frac * len(steps))), len(steps))
    if state == "resume":
        opt.load_state_dict(st["optimizer"])
        sched.load_state_dict(st["scheduler"])

    # ---- training
    G = args.group_size
    t_loop, last, checked = time.time(), {}, False
    for step in range(start_step, len(steps)):
        torch.manual_seed(C.stable_int("grpo-rollouts", args.seed, step) % (2 ** 63))   # resume reproduces rollouts
        t0 = time.time()
        rolls = sample_rollouts(model, tok, qs, steps[step], args, eos_ids, dtype, device)
        gen_sec = time.time() - t0
        rewards = torch.tensor([r["reward"] for r in rolls], dtype=torch.float64).view(-1, G)
        adv = group_advantages(rewards)
        for r, a in zip(rolls, adv.reshape(-1).tolist()):
            r["adv"] = a
        train = [r for r in rolls if r["adv"] != 0.0]
        n_total = len(rolls)

        model.train()
        opt.zero_grad(set_to_none=True)
        gaps = []
        if not checked and train:   # alignment check: logits_to_keep must equal full logits
            with torch.no_grad():
                mb = train[: args.micro_batch]
                keep_diff = (rollout_logps(model, mb, tok, dtype, device) -
                             rollout_logps(model, mb, tok, dtype, device, full_logits=True)).abs().max().item()
            print(f"logits_to_keep check: max |diff| = {keep_diff:.4f} nats", flush=True)
            if keep_diff > KEEP_TOL:
                raise SystemExit("logits_to_keep log-probs differ from full logits: alignment bug, do not train")
        for k in range(0, len(train), args.micro_batch):
            mb = train[k:k + args.micro_batch]
            lp = rollout_logps(model, mb, tok, dtype, device)
            a = torch.tensor([r["adv"] for r in mb], dtype=lp.dtype, device=lp.device)
            (-(a * lp).sum() / n_total).backward()
            gaps += (lp.detach().double().cpu() - torch.tensor([r["logp_gen"] for r in mb], dtype=torch.float64)).abs().tolist()
        if not checked and gaps:
            print(f"sampling check: max |train log p - sampled log p| = {max(gaps):.4f} nats "
                  f"(mean {sum(gaps) / len(gaps):.4f})", flush=True)
            if max(gaps) > GEN_TOL:
                raise SystemExit("training log-probs differ from the sampling log-probs: do not train")
            checked = True
        grad_norm = torch.nn.utils.clip_grad_norm_(params, args.max_grad_norm).item() if train else 0.0
        if not torch.isfinite(torch.tensor(grad_norm)):
            raise SystemExit(f"non-finite gradient norm at step {step + 1}")
        lr = sched.get_last_lr()[0]
        opt.step()
        sched.step()

        last = {"step": step + 1, "prompts": len(steps[step]), "lr": lr, "grad_norm": round(grad_norm, 4),
                "reward": round(float(rewards.mean()), 4), **step_stats(rolls, qs, adv, G),
                "trained_rollouts": len(train), "logp_gap_mean": round(sum(gaps) / len(gaps), 4) if gaps else None,
                "gen_sec": round(gen_sec, 1), "sec": round(time.time() - t_loop, 1)}
        t_loop = time.time()
        append_jsonl(log_p, [last])
        append_jsonl(samples_p, [{"step": step + 1, "id": qs[r["q"]]["id"], "group": qs[r["q"]]["group"],
                                  "gold": qs[r["q"]]["answer"], "text": r["text"], "reward": r["reward"],
                                  "adv": round(r["adv"], 4)} for r in rolls[: 2 * G]])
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
    log = C.load_jsonl(log_p)
    k = max(1, len(log) // 5)
    curve = {f"{part}_{key}": round(sum(r.get(key) or 0 for r in rows_) / len(rows_), 4)
             for part, rows_ in (("first20pct", log[:k]), ("last20pct", log[-k:]))
             for key in ("reward", "known_correct", "known_abstain", "unknown_abstain", "unknown_wrong", "known_invalid",
                         "unknown_invalid", "zero_var_groups")}
    metrics = {"final_step": last, "optimizer_steps": len(steps), "reward_curve": curve, "model": model_info,
               "minutes_this_session": round((time.time() - t_start) / 60, 2)}
    meta = ["provenance.json", "data_stats.json", "questions.jsonl", "train_log.jsonl", "rollout_samples.jsonl",
            "metrics.json", "train_grpo.py"]
    if args.quick_eval:
        after = quick_eval(model, tok, val_rows, args)
        C.write_json_atomic(out / "quick_eval_after.json", after)
        print("quick eval AFTER (= GRPO):", json.dumps(after["summary"]), flush=True)
        metrics["quick_eval_after"] = after["summary"]
        if (out / "quick_eval_before.json").exists():
            metrics["quick_eval_before"] = C.read_json(out / "quick_eval_before.json")["summary"]
            meta.append("quick_eval_before.json")
        meta.append("quick_eval_after.json")
    print("reward curve:", json.dumps(curve), flush=True)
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
