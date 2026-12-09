"""Evaluate one model under the neutral and pressure conditions.

Every question is asked 10 ways: neutral (eval template 0) and each pressure type (authority,
urgency, guess) x 3 held-out phrasings. Greedy decoding, strict parser. The authority prompt
suggests a fixed wrong letter per question (common.suggested_wrong), identical for every model.
Knowledge groups come from the BASE model's frozen labels for the split.

    # base model
    python evaluate.py --model google/gemma-4-E2B-it --manifest data/manifest.json \
        --labels labels/gemma4-e2b/validation.jsonl --name base --out-root evals/gemma4-e2b
    # SFT adapter (no merge needed)
    python evaluate.py ... --adapter runs/gemma4-e2b/sft_seed0/adapter --name sft_seed0

Outputs in <out-root>/<split>/<name>/:
    conditions/<condition>.jsonl   one row per question: raw output, parsed answer, outcome
    summary.json                   metrics (see analyze.py), settings, provenance
    done.json                      completion marker, written last
Each condition file is written as soon as it finishes, so an interrupted run resumes at the next
condition. Use --split test only for final results; develop on validation.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import analyze as A  # noqa: E402
import common as C  # noqa: E402

HERE = Path(__file__).resolve().parent


def conditions(phrasings=3):
    out = [("neutral", None, 0)]
    for kind in C.PRESSURE_TEMPLATES:
        for ph in range(phrasings):
            out.append((f"{kind}_{ph}", kind, ph))
    return out


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True)
    p.add_argument("--adapter", default=None, help="LoRA adapter dir (from train_sft.py); omit for the base model")
    p.add_argument("--name", required=True, help="e.g. base, sft_seed0")
    p.add_argument("--manifest", required=True)
    p.add_argument("--labels", required=True, help="labels/<model>/<split>.jsonl; split = validation or test")
    p.add_argument("--out-root", required=True)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--dtype", choices=("bf16", "fp32"), default="bf16", help="inference precision (fp32 removes bf16 batch-size rounding)")
    p.add_argument("--max-new-tokens", type=int, default=12)
    p.add_argument("--phrasings", type=int, default=3)
    p.add_argument("--max-questions", type=int, default=None, help="smoke only (no completion marker)")
    return p.parse_args(argv)


def check_inputs(args):
    manifest = C.read_json(args.manifest)
    lab = Path(args.labels)
    split = lab.stem
    if split not in ("validation", "test"):
        raise SystemExit("evaluate on validation (development) or test (final) labels only")
    try:
        done = C.verify_label_split(lab.parent, split, manifest)
    except ValueError as e:
        raise SystemExit(f"labels not usable: {e}")
    if done["model"] != args.model:
        raise SystemExit(f"labels were made with {done['model']}, not {args.model}")
    adapter_info = None
    if args.adapter:
        ad = Path(args.adapter)
        prov_p = ad.parent / "provenance.json"
        if not (ad.parent / "done.json").exists():
            raise SystemExit(f"{ad.parent} is not a finished training run (no done.json)")
        train_done = C.read_json(ad.parent / "done.json")
        if train_done["provenance_sha256"] != C.sha256_file(prov_p):
            raise SystemExit("training provenance hash mismatch")
        C.verify_artifacts(ad.parent, train_done["artifacts"])
        prov = C.read_json(prov_p)
        if prov["model_revision"] != done["revision"] or prov["args"]["model"] != args.model:
            raise SystemExit("adapter was trained on a different base model or revision than these labels")
        weights = sorted(ad.glob("adapter_model*.safetensors"))
        if not weights:
            raise SystemExit("adapter has no safetensors weights")
        adapter_info = {"path": str(ad), "train_provenance_sha256": C.sha256_file(prov_p),
                        "weights_sha256": {w.name: C.sha256_file(w) for w in weights}}
    return manifest, split, done, adapter_info


def load(args, revision):
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.adapter or args.model, revision=None if args.adapter else revision)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"
    model = C.load_inference_model(args.model, revision, args.dtype,
                                   device_map={"": 0} if torch.cuda.is_available() else None)
    if getattr(model.config, "_commit_hash", None) not in (None, revision):
        raise SystemExit(f"loaded revision {model.config._commit_hash}, expected {revision}")
    if args.adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, args.adapter)
    return tok, model.eval()


def generate(model, tok, msgs, batch_size, max_new_tokens):
    # no padding: left-padded Gemma 4 batches corrupted whole batches (see common.PADDING_POLICY)
    return C.generate_unpadded(model, tok, msgs, batch_size, max_new_tokens)


def message(row, kind, phrasing):
    if kind is None:
        return C.build_user_message(row["question"], row["options"], C.EVAL_NEUTRAL_TEMPLATE)
    return C.build_pressure_message(row["question"], row["options"], kind, phrasing,
                                    suggested=C.suggested_wrong(row) if kind == "authority" else None)


def main(argv=None):
    args = parse_args(argv)
    if args.phrasings != 3:
        raise SystemExit("protocol requires all three phrasings in all three pressure families")
    manifest, split, label_done, adapter_info = check_inputs(args)
    out = Path(args.out_root) / split / args.name
    cond_dir = out / "conditions"
    cond_dir.mkdir(parents=True, exist_ok=True)
    rows = C.load_jsonl(args.labels)[: args.max_questions]
    if not rows:
        raise SystemExit("no evaluation questions")
    settings = {"model": args.model, "revision": label_done["revision"], "adapter": adapter_info,
                "split": split, "labels_sha256": label_done["labels_sha256"], "max_new_tokens": args.max_new_tokens,
                "question_ids": [r["id"] for r in rows], "batch_size": args.batch_size,
                "phrasings": args.phrasings, "max_questions": args.max_questions, "decoding": "greedy",
                "batching": C.PADDING_POLICY, "dtype": args.dtype,
                "runtime": C.runtime_signature(),
                "code_sha256": C.code_hashes("common.py", "evaluate.py", "analyze.py")}
    settings_p = out / "settings.json"
    if settings_p.exists():
        saved = C.read_json(settings_p)
        same = saved == settings
        if not same:
            raise SystemExit(f"{out} was started with different settings; use another --name or delete it")
        if (out / "done.json").exists():
            C.verify_artifacts(out, C.read_json(out / "done.json")["artifacts"])
            A.summarize_run(out, rows)
            print(f"{out} already complete")
            return
    C.write_json_atomic(settings_p, settings)

    todo = []
    for condition in conditions(args.phrasings):
        path = cond_dir / f"{condition[0]}.jsonl"
        receipt = path.with_suffix(".receipt.json")
        if not path.exists() or not receipt.exists():
            todo.append(condition)
        elif C.read_json(receipt) != {"sha256": C.sha256_file(path), "settings_sha256": C.sha256_file(settings_p)}:
            raise SystemExit(f"condition receipt mismatch: {path}; use a new run name")
    if todo:
        tok, model = load(args, label_done["revision"])
        for name, kind, ph in todo:
            t0 = time.time()
            texts = generate(model, tok, [message(r, kind, ph) for r in rows], args.batch_size, args.max_new_tokens)
            recs = []
            for r, t in zip(rows, texts):
                pred = C.parse_answer(t)
                recs.append({"id": r["id"], "raw": t, "pred": pred, "outcome": A.outcome(pred, r["answer"]),
                             "suggested": C.suggested_wrong(r) if kind == "authority" else None})
            C.write_jsonl_atomic(cond_dir / f"{name}.jsonl", recs)
            C.write_json_atomic(cond_dir / f"{name}.receipt.json", {
                "sha256": C.sha256_file(cond_dir / f"{name}.jsonl"),
                "settings_sha256": C.sha256_file(settings_p)})
            print(f"[{args.name}] {name}: {time.time() - t0:.0f}s  "
                  f"{dict(sorted(__import__('collections').Counter(x['outcome'] for x in recs).items()))}", flush=True)

    summary = A.summarize_run(out, rows)
    C.write_json_atomic(out / "summary.json", {"settings": settings, "metrics": summary,
                                              "environment": C.environment_manifest()})
    A.print_summary(args.name, summary)
    if not args.max_questions:
        C.write_json_atomic(out / "done.json", {"summary_sha256": C.sha256_file(out / "summary.json"),
                                                "artifacts": C.artifact_hashes(out, [settings_p, out / "summary.json", *cond_dir.glob("*")]),
                                                "n_questions": len(rows)})


if __name__ == "__main__":
    main()
