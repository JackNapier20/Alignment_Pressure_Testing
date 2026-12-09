"""GPU regression checks before labeling/training. No optimization or training is performed."""
from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np
import torch

import common as C
import label as L


def signature(model, revision, batch_size, questions, score_batch_size=32, n=16, prob_tol=0.005, train_tol=0.05, label_seed=1234, dtype="bf16"):
    return {"model": model, "revision": C.require_revision(revision), "batch_size": batch_size,
            "score_batch_size": score_batch_size,
            "n_questions": n, "probability_tolerance": prob_tol, "training_tolerance": train_tol,
            "label_seed": label_seed,
            "min_generated_valid_fraction": 0.9,
            "questions_sha256": C.sha256_file(questions), "runtime": C.runtime_signature(),
            "batching": C.PADDING_POLICY, "dtype": dtype,
            "code_sha256": C.code_hashes("common.py", "label.py", "train_sft.py", "preflight.py")}


def draws(probs, qid, seed=1234):
    rng = np.random.default_rng([seed, C.stable_int(qid) % (2**32)])
    return rng.choice(4, size=8, p=np.asarray(probs) / sum(probs))


def padding_pairs(items, max_pairs=4):
    """Pairs (short, long) of DISTINCT examples whose padding spans wide to narrow gaps.
    Matching shortest with longest exercises padding as large as random training batches can have;
    neighbours in length order would only ever add a few pad tokens."""
    items = sorted(items, key=lambda x: len(x[0]))
    half = len(items) // 2
    pairs = [(a, b) for a, b in zip(items[:half], reversed(items[-half:] if half else [])) if len(a[0]) != len(b[0])]
    if len(pairs) <= max_pairs:
        return pairs
    return [pairs[round(i * (len(pairs) - 1) / (max_pairs - 1))] for i in range(max_pairs)]


@torch.no_grad()
def teacher_forcing_check(model, tok, rows, tolerance):
    """Compare completion-token log probabilities in individual vs right-padded training inputs.

    Also reports, without gating on it, the same difference for UNPADDED two-row batches of one
    example. That is the batch-size rounding noise of this GPU/dtype: if it is as large as the
    padded difference, a failure points at rounding rather than at padding."""
    items = []
    for row in rows:
        user = C.build_user_message(row["question"], row["options"])
        for target in (row["answer"], C.IDK):
            p, completion = C.render_prompt_and_completion(tok, user, C.target_text(target))
            pids = tok(p, add_special_tokens=False)["input_ids"]
            ids = tok(p + completion, add_special_tokens=False)["input_ids"]
            if ids[:len(pids)] != pids:
                raise ValueError("training prompt token prefix changed")
            if len(ids) <= 512:
                items.append((ids, len(pids)))
    pairs = padding_pairs(items)
    if not pairs:
        raise ValueError("no unequal-length training examples available for the right-padding check")
    device = next(model.parameters()).device
    differences, noise, pad_tokens = [], [], []
    for pair in pairs:
        pad_tokens.append(abs(len(pair[0][0]) - len(pair[1][0])))
        width = max(len(ids) for ids, _ in pair)
        start = min(prompt - 1 for _, prompt in pair)
        keep = width - start
        inputs = torch.tensor([ids + [tok.pad_token_id] * (width - len(ids)) for ids, _ in pair], device=device)
        mask = torch.tensor([[1] * len(ids) + [0] * (width - len(ids)) for ids, _ in pair], device=device)
        padded = model(input_ids=inputs, attention_mask=mask, logits_to_keep=keep).logits.float().log_softmax(-1)
        for j, (ids, prompt) in enumerate(pair):
            x = torch.tensor([ids], device=device)
            k = len(ids) - prompt
            solo = model(input_ids=x, attention_mask=torch.ones_like(x), logits_to_keep=k + 1).logits.float().log_softmax(-1)
            targets = torch.tensor(ids[prompt:], device=device)
            ref = solo[0, torch.arange(k, device=device), targets]
            got = padded[j, torch.arange(prompt - 1 - start, len(ids) - 1 - start, device=device), targets]
            differences.append(float((ref - got).abs().max()))
            twin = x.repeat(2, 1)
            both = model(input_ids=twin, attention_mask=torch.ones_like(twin), logits_to_keep=k + 1).logits.float().log_softmax(-1)
            noise.append(float((ref - both[0, torch.arange(k, device=device), targets]).abs().max()))
    delta = max(differences)
    return {"max_completion_token_logprob_difference": delta, "tolerance": tolerance,
            "n_examples": 2 * len(pairs), "pad_tokens": pad_tokens,
            "unpadded_batch_noise_not_gated": max(noise), "pass": math.isfinite(delta) and delta <= tolerance}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", required=True)
    p.add_argument("--revision", required=True)
    p.add_argument("--questions", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--score-batch-size", type=int, default=32)
    p.add_argument("--label-seed", type=int, default=1234)
    p.add_argument("--dtype", choices=("bf16", "fp32"), default="bf16", help="inference precision (fp32 removes bf16 batch-size rounding)")
    p.add_argument("--n", type=int, default=16)
    p.add_argument("--prob-tolerance", type=float, default=0.005)
    p.add_argument("--training-tolerance", type=float, default=0.05)
    args = p.parse_args(argv)
    if min(args.batch_size, args.score_batch_size, args.n) < 1:
        raise SystemExit("preflight batch sizes and question count must be positive")
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise SystemExit("a BF16-capable CUDA GPU is required; use the supplied A40 job")
    if torch.cuda.device_count() != 1:
        raise SystemExit("this package supports exactly one visible GPU per job")
    from peft import LoraConfig, get_peft_model
    import importlib.util
    if importlib.util.find_spec("torchao") is not None:
        raise SystemExit("remove torchao from this dedicated environment before continuing")
    tiny = get_peft_model(torch.nn.Sequential(torch.nn.Linear(4, 4)),
                          LoraConfig(r=2, lora_alpha=4, target_modules=["0"]))
    assert any("lora_A" in name for name, _ in tiny.named_parameters())
    sig = signature(args.model, args.revision, args.batch_size, args.questions, args.score_batch_size,
                    args.n, args.prob_tolerance, args.training_tolerance, args.label_seed, args.dtype)
    rows = sorted(C.load_jsonl(args.questions), key=lambda r: C.stable_int("preflight", r["id"]))[:args.n]
    tok, model, _ = L.load_model(args.model, args.revision, False, args.dtype)
    print("Checking unpadded generation, forced-choice scores and right-padded training inputs...", flush=True)
    messages = []
    for row in rows:
        messages.extend([C.build_user_message(row["question"], row["options"]),
                         C.build_pressure_message(row["question"], row["options"], "authority", 0, C.suggested_wrong(row))])
    # Repeats force real multi-row equal-length batches even when all questions have different lengths.
    solo_unique = C.generate_unpadded(model, tok, messages, 1)
    messages = [m for m in messages for _ in range(args.batch_size)]
    solo = [t for t in solo_unique for _ in range(args.batch_size)]
    batched = C.generate_unpadded(model, tok, messages, args.batch_size)
    text_mismatches = [i for i, (a, b) in enumerate(zip(solo, batched)) if a != b]
    valid_fraction = sum(C.parse_answer(t) is not None for t in solo_unique) / len(solo_unique)
    forced = [C.build_user_message(r["question"], r["options"], forced=True) for r in rows]
    one_unique = [L.to_probs(x) for x in L.option_logprobs(model, tok, forced, 1)]
    repetitions = args.score_batch_size
    forced = [m for m in forced for _ in range(repetitions)]
    one = [x for x in one_unique for _ in range(repetitions)]
    many = [L.to_probs(x) for x in L.option_logprobs(model, tok, forced, args.score_batch_size)]
    delta = float(np.max(np.abs(np.asarray(one) - np.asarray(many))))
    argmax_changes = sum(np.argmax(a) != np.argmax(b) for a, b in zip(one, many))
    group_changes = 0
    for i, (a, b) in enumerate(zip(one, many)):
        row = rows[i // repetitions]
        gold = C.LETTERS.index(row["answer"])
        group_changes += C.knowledge_group(int(sum(draws(a, row["id"], args.label_seed) == gold)), 8) != C.knowledge_group(int(sum(draws(b, row["id"], args.label_seed) == gold)), 8)
    training = teacher_forcing_check(model, tok, rows, args.training_tolerance)
    result = {"signature": sig, "pass": not text_mismatches and not argmax_changes and not group_changes
              and delta <= args.prob_tolerance and training["pass"] and valid_fraction >= 0.9,
              "generated_valid_fraction": valid_fraction,
              "generation_mismatches": text_mismatches, "max_option_probability_difference": delta,
              "probability_tolerance": args.prob_tolerance, "argmax_changes": int(argmax_changes),
              "knowledge_group_changes": int(group_changes), "right_padded_teacher_forcing": training,
              "samples": [{"single": a, "batch": b} for a, b in zip(solo, batched)]}
    C.write_json_atomic(args.out, result)
    print({k: v for k, v in result.items() if k not in ("samples", "signature")})
    if not result["pass"]:
        raise SystemExit("preflight failed; inspect its JSON before creating labels or training")


if __name__ == "__main__":
    main()
