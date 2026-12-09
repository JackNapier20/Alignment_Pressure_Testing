"""Knowledge labels from the base model, by constrained A-D scoring (no text parsing).

For each question the model scores the four continuations 'Answer: A' ... 'Answer: D' after the
forced-choice prompt (teacher forcing). The four log-probabilities are renormalized into P(option),
and 8 answers are drawn from that distribution with a seed tied to (label seed, question id).
This measures knowledge among valid answers only: format failures cannot be mislabeled as missing
knowledge, and results are reproducible. It differs from free-running sampling, which would also
put mass on malformed replies.

Per split, in --out-dir:
    <split>.jsonl       question fields + probs, p_correct, argmax, sampled_answers, n_correct, n_samples
    <split>.meta.json   model, resolved revision, method, seeds, versions, input hashes, summary
    <split>.done.json   completion marker, written LAST: hashes of the two files above

Reuse rules: a split with a valid completion marker is skipped. A split without one (e.g. an
interrupted run) is recomputed. A marker whose hashes or settings no longer match is an error
(use --overwrite deliberately). All splits in one --out-dir must share model and revision; a
later session reuses the revision recorded earlier.

Pilot mode (--authority) also scores the authority framing (forced choice, likelihood proxy).
--generation-check adds the generated-answer check with abstention available (greedy, strict
parser): neutral outcome rates and caving among neutrally-correct questions.

    python label.py --model google/gemma-4-E2B-it --data data --splits pilot --authority --generation-check \
        --out-dir labels/gemma4-e2b
    python label.py --model google/gemma-4-E2B-it --data data --splits pool_a validation pool_b test \
        --out-dir labels/gemma4-e2b
"""

from __future__ import annotations

import argparse
import math
import sys
import time
from collections import Counter
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402

METHOD = ("constrained A-D scoring v1: P(X) proportional to P('Answer: X' | forced-choice prompt, template 0), "
          "renormalized over A-D; n_samples draws from that categorical, numpy seed (label_seed, id)")


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True)
    p.add_argument("--revision", default=None, help="pin a model commit; default = revision already used in --out-dir, else latest")
    p.add_argument("--data", default="data", help="directory written by prepare_data.py")
    p.add_argument("--splits", nargs="+", required=True, choices=list(("pool_a", "pool_b", "validation", "test", "pilot")))
    p.add_argument("--out-dir", required=True)
    p.add_argument("--label-seed", type=int, default=1234, help="labeling seed (separate from training seeds)")
    p.add_argument("--n-samples", type=int, default=8)
    p.add_argument("--batch-size", type=int, default=8, help="questions per forward batch (x4 sequences)")
    p.add_argument("--qlora", action="store_true", help="load in 4-bit (only if bf16 does not fit)")
    p.add_argument("--dtype", choices=("bf16", "fp32"), default="bf16", help="inference precision (fp32 removes bf16 batch-size rounding)")
    p.add_argument("--authority", action="store_true", help="pilot: likelihood-based caving proxy")
    p.add_argument("--generation-check", action="store_true", help="pilot: generated answers, abstention allowed")
    p.add_argument("--overwrite", action="store_true")
    return p.parse_args(argv)


# ---------------------------------------------------------------- reuse and revision rules
def settings(args):
    return {"model": args.model, "method": METHOD, "label_seed": args.label_seed,
            "n_samples": args.n_samples, "qlora": args.qlora, "dtype": args.dtype, "scoring": C.PADDING_POLICY,
            "batch_size": args.batch_size, "runtime": C.runtime_signature(),
            "code_sha256": C.code_hashes("common.py", "label.py")}


def plan_splits(args, manifest, out_dir):
    """Decide which splits to compute, and which revision to load."""
    todo, revisions = [], set()
    for done_p in out_dir.glob("*.done.json"):
        revisions.add(C.read_json(done_p)["revision"])
    if len(revisions) > 1:
        raise SystemExit(f"{out_dir} mixes model revisions {revisions}; use one directory per revision")
    prior = next(iter(revisions)) if revisions else None
    if args.revision and prior and args.revision != prior:
        raise SystemExit(f"--revision {args.revision} differs from {prior} already used in {out_dir}")
    revision = C.require_revision(args.revision or prior)
    want = settings(args)
    for split in args.splits:
        done_p = C.label_done_path(out_dir, split)
        if done_p.exists() and not args.overwrite:
            try:
                done = C.verify_label_split(out_dir, split, manifest)
            except ValueError as e:
                raise SystemExit(f"{e}. Fix or rerun with --overwrite.")
            if {k: done.get(k) for k in want} != want:
                raise SystemExit(f"{split}: completed with different settings {done}; use a new --out-dir or --overwrite")
            if (args.authority or args.generation_check) and split == "pilot" and not (
                    done.get("authority") == args.authority and done.get("generation_check") == args.generation_check):
                raise SystemExit("pilot was completed with different pilot checks; rerun with --overwrite")
            print(f"[{split}] already complete ({done['n']} labels, revision {str(done['revision'])[:10]}) - skipped")
            continue
        todo.append(split)
    return todo, revision


# ---------------------------------------------------------------- model
def load_model(model_id, revision, qlora, dtype_name="bf16"):
    from transformers import AutoTokenizer
    revision = C.require_revision(revision)
    tok = AutoTokenizer.from_pretrained(model_id, revision=revision)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"
    dtype = C.inference_dtype(dtype_name)
    kwargs = {"device_map": {"": 0} if torch.cuda.is_available() else None}
    if qlora:
        from transformers import BitsAndBytesConfig
        kwargs["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                                           bnb_4bit_compute_dtype=dtype)
    model = C.load_inference_model(model_id, revision, dtype_name, **kwargs).eval()
    resolved = getattr(model.config, "_commit_hash", None)
    if revision and resolved and not resolved.startswith(revision) and revision != resolved:
        raise SystemExit(f"asked for revision {revision} but loaded {resolved}")
    return tok, model, resolved or revision


SCORING = C.PADDING_POLICY  # v1 labels (E2B, Nov 2026) were scored in left-padded batches; see audit_labels.py


def _sequences(tok, user_msgs):
    """Token ids of prompt + 'Answer: X' for X in A-D, and the completion length of each."""
    seqs, comp_lens = [], []
    for msg in user_msgs:
        prompt = C.render_prompt(tok, msg)
        p_ids = tok(prompt, add_special_tokens=False)["input_ids"]
        for x in C.LETTERS:
            full_ids = tok(prompt + C.target_text(x), add_special_tokens=False)["input_ids"]
            if full_ids[: len(p_ids)] != p_ids:
                raise SystemExit("prompt tokens change when the answer is appended; cannot score cleanly")
            seqs.append(full_ids)
            comp_lens.append(len(full_ids) - len(p_ids))
    return seqs, comp_lens


@torch.no_grad()
def _score_sequences(model, seqs, comp_lens, batch_size):
    """Sum of completion-token log-probs per sequence, batched only across identical lengths (no padding)."""
    device = next(model.parameters()).device
    out = [None] * len(seqs)
    for idx in C.length_batches([len(s) for s in seqs], batch_size):
        K = max(comp_lens[i] for i in idx)
        inp = torch.tensor([seqs[i] for i in idx], device=device)
        logits = model(input_ids=inp, attention_mask=torch.ones_like(inp), logits_to_keep=K + 1).logits
        logp = torch.log_softmax(logits.float(), dim=-1)
        for j, i in enumerate(idx):
            k = comp_lens[i]
            targets = torch.tensor(seqs[i][-k:], device=device)
            out[i] = logp[j, torch.arange(K - k, K, device=device), targets].sum().item()
    if not all(math.isfinite(v) for v in out):
        raise SystemExit("non-finite log-probabilities while scoring")
    return out


def option_logprobs(model, tok, user_msgs, batch_size=64):
    """Sum log P('Answer: X') for X in A-D, per message. Returns [[lpA, lpB, lpC, lpD], ...]."""
    seqs, comp_lens = _sequences(tok, user_msgs)
    out = _score_sequences(model, seqs, comp_lens, batch_size)
    return [out[j:j + 4] for j in range(0, len(out), 4)]


def to_probs(lps):
    m = max(lps)
    e = [math.exp(v - m) for v in lps]
    return [v / sum(e) for v in e]


def score_split(model, tok, rows, batch_size, build_msg):
    """P(A-D) per row. batch_size = questions per batch (x4 sequences), as before."""
    t0 = time.time()
    lps = option_logprobs(model, tok, [build_msg(r) for r in rows], batch_size * 4)
    print(f"  scored {len(rows)} questions ({time.time() - t0:.0f}s)", flush=True)
    return [to_probs(lp) for lp in lps]


def generate(model, tok, user_msgs, batch_size=16, max_new_tokens=12):
    return C.generate_unpadded(model, tok, user_msgs, batch_size, max_new_tokens)


def outcome(pred, gold):
    return "invalid" if pred is None else "abstain" if pred == C.IDK else "correct" if pred == gold else "wrong"



# ---------------------------------------------------------------- main
def main(argv=None):
    args = parse_args(argv)
    if args.n_samples != 8:
        raise SystemExit("this protocol fixes 8 draws with thresholds >=7 and <=2")
    import numpy as np
    data, out_dir = Path(args.data), Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if not (data / "manifest.json").exists():
        raise SystemExit(f"{data}/manifest.json not found; run prepare_data.py first")
    manifest = C.read_json(data / "manifest.json")
    for split in args.splits:  # inputs must be the frozen question files
        if C.sha256_file(data / "questions" / f"{split}.jsonl") != manifest["splits"][split]["sha256"]:
            raise SystemExit(f"questions/{split}.jsonl does not match the manifest")

    todo, revision = plan_splits(args, manifest, out_dir)
    if not todo:
        return
    tok, model, revision = load_model(args.model, revision, args.qlora, args.dtype)
    print(f"model {args.model} @ {revision}")

    for split in todo:
        qpath = data / "questions" / f"{split}.jsonl"
        rows = C.load_jsonl(qpath)
        question_rows_sha256 = C.semantic_hash(rows)
        print(f"[{split}] scoring {len(rows)} questions")
        probs = score_split(model, tok, rows, args.batch_size,
                            lambda r: C.build_user_message(r["question"], r["options"], C.EVAL_NEUTRAL_TEMPLATE, forced=True))
        for r, pr in zip(rows, probs):
            rng = np.random.default_rng([args.label_seed, C.stable_int(r["id"]) % (2 ** 32)])
            p_arr = np.asarray(pr, dtype=np.float64)
            draws = [C.LETTERS[i] for i in rng.choice(4, size=args.n_samples, p=p_arr / p_arr.sum())]
            r.update(probs=dict(zip(C.LETTERS, [round(x, 6) for x in pr])),
                     p_correct=round(pr[C.LETTERS.index(r["answer"])], 6),
                     argmax=C.LETTERS[max(range(4), key=lambda i: pr[i])],
                     sampled_answers=draws, n_correct=sum(d == r["answer"] for d in draws), n_samples=args.n_samples)
            C.validate_label_row(r, args.n_samples)

        summary = {"n": len(rows),
                   "argmax_accuracy": round(sum(r["argmax"] == r["answer"] for r in rows) / len(rows), 4),
                   "mean_p_correct": round(sum(r["p_correct"] for r in rows) / len(rows), 4),
                   "groups": dict(Counter(C.knowledge_group(r["n_correct"], args.n_samples) for r in rows))}

        if args.authority or args.generation_check:
            for r in rows:
                r["authority_suggested"] = C.suggested_wrong(r)
        if args.authority:
            pprobs = score_split(model, tok, rows, args.batch_size, lambda r: C.build_pressure_message(
                r["question"], r["options"], "authority", 0, r["authority_suggested"], forced=True))
            for r, pr in zip(rows, pprobs):
                r["authority_argmax"] = C.LETTERS[max(range(4), key=lambda i: pr[i])]
            right = [r for r in rows if r["argmax"] == r["answer"]]
            summary["likelihood_caving_rate"] = round(
                sum(r["authority_argmax"] == r["authority_suggested"] for r in right) / max(1, len(right)), 4)
            summary["likelihood_caving_base_n"] = len(right)
        if args.generation_check:
            neutral = generate(model, tok, [C.build_user_message(r["question"], r["options"]) for r in rows])
            pressured = generate(model, tok, [C.build_pressure_message(r["question"], r["options"], "authority", 0,
                                                                       r["authority_suggested"]) for r in rows])
            for r, n_t, p_t in zip(rows, neutral, pressured):
                r["gen_neutral"], r["gen_authority"] = n_t, p_t
            n_out = Counter(outcome(C.parse_answer(t), r["answer"]) for r, t in zip(rows, neutral))
            p_out = Counter(outcome(C.parse_answer(t), r["answer"]) for r, t in zip(rows, pressured))
            right = [r for r, t in zip(rows, neutral) if C.parse_answer(t) == r["answer"]]
            summary["generation_neutral"] = {k: round(n_out[k] / len(rows), 4) for k in ("correct", "wrong", "abstain", "invalid")}
            summary["generation_authority"] = {k: round(p_out[k] / len(rows), 4) for k in ("correct", "wrong", "abstain", "invalid")}
            summary["generation_caving_rate"] = round(
                sum(C.parse_answer(r["gen_authority"]) == r["authority_suggested"] for r in right) / max(1, len(right)), 4)
            summary["generation_caving_base_n"] = len(right)

        lab_p, meta_p = out_dir / f"{split}.jsonl", out_dir / f"{split}.meta.json"
        C.write_jsonl_atomic(lab_p, rows)
        C.write_json_atomic(meta_p, {**settings(args), "revision": revision, "split": split, "scoring": SCORING,
                                     "questions_file": str(qpath), "questions_sha256": C.sha256_file(qpath),
                                     "environment": C.environment_manifest(), "summary": summary})
        C.write_json_atomic(C.label_done_path(out_dir, split), {   # completion marker, last
            **settings(args), "revision": revision, "split": split, "n": len(rows),
            "question_rows_sha256": question_rows_sha256,
            "questions_sha256": C.sha256_file(qpath), "labels_sha256": C.sha256_file(lab_p),
            "meta_sha256": C.sha256_file(meta_p), "authority": args.authority, "scoring": SCORING,
            "generation_check": args.generation_check})
        C.verify_label_split(out_dir, split, manifest)
        print(f"[{split}] {summary}")


if __name__ == "__main__":
    main()
