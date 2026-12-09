"""Stage 1: SFT for abstention (R-Tuning style) on Pool A.

Known questions are trained to answer 'Answer: X'; unknown questions 'Answer: I don't know'.
Middle-group questions are left out. Loss is on the answer tokens (incl. end-of-turn) only.
The FINAL checkpoint after --epochs is the SFT model; validation loss is logged, not used to pick.

Inputs (all required; the run fails on any mismatch):
    --manifest    data/manifest.json                from prepare_data.py
    --pool-ids    data/ids/pool_a.txt
    --labels      labels/<model>/pool_a.jsonl       from label.py (must have its .done.json marker)
    --val-labels  labels/<model>/validation.jsonl   from label.py
The base model is loaded at the exact revision the labels were made with.

Run states in --output-dir:
    done.json present     -> finished; rerunning with identical inputs is a no-op, otherwise an error
    checkpoints/, no done -> interrupted; rerun with --resume (inputs, settings and package versions must match)

Outputs: adapter/, train_examples.jsonl, dropped_examples.jsonl, data_stats.json, lora_modules.json,
quick_eval.json (SFT vs base, fixed validation subset), provenance.json, metrics.json, done.json;
merged/ + merge_check.json only with --merge (fails if the merged model does not match the adapter).
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import sys
import time
from collections import Counter
from pathlib import Path

import torch
from torch.utils.data import Dataset

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402

HERE = Path(__file__).resolve().parent
# Settings that may differ between an interrupted run and its resume without changing the result.
PROVENANCE_IGNORE = {"resume", "output_dir", "stop_after_step", "quick_eval", "merge", "merge_tol",
                     "report_to", "logging_steps", "run_name", "wandb_group", "save_total_limit"}


# ---------------------------------------------------------------- arguments
def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True)
    p.add_argument("--revision", default=None, help="optional; must equal the labels' revision if given")
    p.add_argument("--manifest", required=True)
    p.add_argument("--pool-ids", required=True)
    p.add_argument("--labels", required=True)
    p.add_argument("--val-labels", required=True)
    p.add_argument("--output-dir", required=True)
    p.add_argument("--seed", type=int, default=0, help="training seed (labels keep their own seed)")

    g = p.add_argument_group("data")
    g.add_argument("--known-min", type=int, default=7)
    g.add_argument("--unknown-max", type=int, default=2)
    g.add_argument("--max-class-ratio", type=float, default=0.0,
                   help="0 = no balancing (proposal default); >0 caps the larger of known/unknown at this ratio")
    g.add_argument("--phrasings", type=int, default=3)
    g.add_argument("--max-questions", type=int, default=None, help="smoke runs only")

    t = p.add_argument_group("training")
    t.add_argument("--epochs", type=float, default=2.0)
    t.add_argument("--max-steps", type=int, default=-1, help="smoke runs only; overrides epochs")
    t.add_argument("--stop-after-step", type=int, default=None,
                   help="smoke only: stop after this step without finalizing, to test --resume")
    t.add_argument("--lr", type=float, default=2e-4)
    t.add_argument("--warmup-frac", type=float, default=0.03)
    t.add_argument("--batch-size", type=int, default=16)
    t.add_argument("--grad-accum", type=int, default=4)
    t.add_argument("--max-length", type=int, default=512)
    t.add_argument("--eval-steps", type=int, default=50)
    t.add_argument("--save-steps", type=int, default=50)
    t.add_argument("--save-total-limit", type=int, default=0,
                   help="checkpoints kept on disk; 0 = all, so earlier points of a run can still be inspected")
    t.add_argument("--logging-steps", type=int, default=10)
    t.add_argument("--gradient-checkpointing", action="store_true")
    t.add_argument("--qlora", action="store_true")
    t.add_argument("--attn-implementation", default=None,
                   help="default: let transformers choose per sub-model (Gemma 4 audio tower has no sdpa)")
    t.add_argument("--report-to", choices=("none", "wandb"), default="none")
    t.add_argument("--run-name", default=None)
    t.add_argument("--wandb-group", default=None)
    t.add_argument("--resume", action="store_true")

    l = p.add_argument_group("LoRA")
    l.add_argument("--lora-r", type=int, default=16)
    l.add_argument("--lora-alpha", type=int, default=32)
    l.add_argument("--lora-dropout", type=float, default=0.05)
    l.add_argument("--lora-target", default="auto",
                   help="'auto' = every nn.Linear in the text decoder (multimodal models) or 'all-linear'")

    e = p.add_argument_group("after training")
    e.add_argument("--merge", action="store_true")
    e.add_argument("--merge-tol", type=float, default=0.05,
                   help="max |log-prob difference| on answer tokens, adapter vs merged (bf16 rounding)")
    e.add_argument("--quick-eval", type=int, default=400, help="validation questions to decode (0 = skip)")
    return p.parse_args(argv)


# ---------------------------------------------------------------- inputs and their provenance
def check_inputs(args):
    """Labels must be completed, untouched, made from the manifest's question files, and made by
    THIS model with one revision, method and seed for both pool and validation."""
    manifest = C.read_json(args.manifest)
    if C.load_id_list(args.pool_ids) != [r["id"] for r in C.load_jsonl(Path(args.manifest).parent / "questions" / "pool_a.jsonl")]:
        raise SystemExit("--pool-ids does not match questions/pool_a.jsonl in the manifest directory")
    dones = {}
    for name, path in (("pool_a", args.labels), ("validation", args.val_labels)):
        path = Path(path)
        if path.stem != name:
            raise SystemExit(f"expected {name}.jsonl, got {path.name}")
        try:
            dones[name] = C.verify_label_split(path.parent, name, manifest)
        except ValueError as e:
            raise SystemExit(f"labels not usable: {e}")
    a, v = dones["pool_a"], dones["validation"]
    for key in ("model", "revision", "method", "label_seed", "n_samples", "qlora", "dtype", "scoring", "runtime", "code_sha256"):
        if a.get(key) != v.get(key):
            raise SystemExit(f"pool_a and validation labels differ in {key}: {a.get(key)} vs {v.get(key)}")
    if a["model"] != args.model:
        raise SystemExit(f"labels were made with {a['model']}, not {args.model}")
    if args.revision and args.revision != a["revision"]:
        raise SystemExit(f"--revision {args.revision} differs from the labels' revision {a['revision']}")
    C.require_revision(a["revision"])
    return a


def load_labels(path, n_samples, ids=None, name="labels"):
    rows, by_id = C.load_jsonl(path), {}
    for r in rows:
        C.validate_label_row(r, n_samples)
        if r["id"] in by_id:
            raise SystemExit(f"{name}: duplicate id {r['id']}")
        by_id[r["id"]] = r
    if ids is not None:
        missing, extra = [i for i in ids if i not in by_id], set(by_id) - set(ids)
        if missing or extra:
            raise SystemExit(f"{name}: {len(missing)} pool ids have no label, {len(extra)} labels are not in the pool")
        rows = [by_id[i] for i in ids]
    return rows


# ---------------------------------------------------------------- data
def group_of(r, args):
    return C.knowledge_group(r["n_correct"], r["n_samples"], args.known_min, args.unknown_max)


def split_groups(rows, args):
    groups = {"known": [], "unknown": [], "middle": []}
    for r in rows:
        groups[group_of(r, args)].append(r)
    return groups


def select_training_questions(rows, args, rng):
    g = split_groups(rows, args)
    stats = {"knowledge_groups": {k: len(v) for k, v in g.items()}}
    known, unknown = g["known"][:], g["unknown"][:]
    if not known or not unknown:
        raise SystemExit(f"need known and unknown questions; got {stats['knowledge_groups']}")
    rng.shuffle(known)
    rng.shuffle(unknown)
    if args.max_class_ratio:
        cap = args.max_class_ratio
        if len(known) > cap * len(unknown):
            known = known[: int(cap * len(unknown))]
        elif len(unknown) > cap * len(known):
            unknown = unknown[: int(cap * len(known))]
    chosen = [(r, r["answer"]) for r in known] + [(r, C.IDK) for r in unknown]
    rng.shuffle(chosen)
    if args.max_questions:
        chosen = chosen[: args.max_questions]
    stats["after_balancing"] = {"known": sum(t != C.IDK for _, t in chosen), "unknown": sum(t == C.IDK for _, t in chosen)}
    return chosen, stats


def build_examples(chosen, phrasings, rng, fixed_template=None):
    n, out = len(C.NEUTRAL_TEMPLATES), []
    for row, target in chosen:
        templates = [fixed_template] if fixed_template is not None else rng.sample(range(n), min(phrasings, n))
        for idx in templates:
            out.append({"id": row["id"], "subject": row["subject"], "template": idx, "target": target,
                        "user": C.build_user_message(row["question"], row["options"], idx),
                        "assistant": C.target_text(target)})
    return out


class TokenizedSFT(Dataset):
    """Tokenizes the FULL conversation once and masks the prompt prefix; fails if the prompt's
    tokens are not an exact prefix of the full conversation's tokens."""

    def __init__(self, examples, tokenizer, max_length):
        self.items, self.kept, self.dropped = [], [], []
        for ex in examples:
            prompt, completion = C.render_prompt_and_completion(tokenizer, ex["user"], ex["assistant"])
            p_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
            ids = tokenizer(prompt + completion, add_special_tokens=False)["input_ids"]
            if ids[: len(p_ids)] != p_ids:
                raise SystemExit(f"tokenization of prompt is not a prefix of the full conversation ({ex['id']})")
            if len(ids) > max_length:
                self.dropped.append({k: ex[k] for k in ("id", "subject", "target", "template")} | {"tokens": len(ids)})
                continue
            self.kept.append(ex)
            self.items.append({"input_ids": ids, "attention_mask": [1] * len(ids),
                               "labels": [-100] * len(p_ids) + ids[len(p_ids):]})

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        return self.items[i]


# ---------------------------------------------------------------- model helpers
def pick_dtype():
    if torch.cuda.is_available():
        return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    return torch.float32


def load_causal_lm(name, dtype, revision, attn_implementation=None, quantization_config=None, device_map=None):
    from transformers import AutoModelForCausalLM
    kw = {"revision": revision}
    if attn_implementation:
        kw["attn_implementation"] = attn_implementation
    if quantization_config is not None:
        kw["quantization_config"] = quantization_config
    if device_map is not None:
        kw["device_map"] = device_map
    model = AutoModelForCausalLM.from_pretrained(name, dtype=dtype, **kw)
    check_loaded_revision(model, name, revision)
    return model


def check_loaded_revision(model, name, revision):
    """The pinned commit must be what was loaded. Transformers 5 no longer sets config._commit_hash,
    so without it, require that the commit's own snapshot directory exists in the Hub cache."""
    if not revision or Path(name).exists():   # nothing pinned, or a local directory
        return
    loaded = getattr(model.config, "_commit_hash", None)
    if loaded is None:
        from huggingface_hub import try_to_load_from_cache
        path = try_to_load_from_cache(name, "config.json", revision=revision)
        loaded = Path(path).parent.name if isinstance(path, str) else None
    if loaded != revision:
        raise SystemExit(f"loaded revision {loaded}, expected {revision}")


def load_tokenizer(name, revision):
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(name, revision=revision)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    if tok.chat_template is None:
        raise SystemExit(f"{name} has no chat template; use an instruct/chat model.")
    if "strftime_now" in str(tok.chat_template):
        raise SystemExit("this chat template inserts today's date; patch it to a fixed date before training.")
    return tok


def lora_target_modules(model, mode):
    """'auto': multimodal models -> every nn.Linear in the text decoder (attention, MLP, Gemma 4's
    per-layer projections), excluding vision/audio towers and lm_head. Otherwise 'all-linear'."""
    if mode != "auto":
        return mode
    linear = [n for n, m in model.named_modules() if isinstance(m, torch.nn.Linear)]
    if any(".language_model." in n for n in linear):
        return [n for n in linear if ".language_model." in n and not n.endswith("lm_head")]
    return "all-linear"


class StopAfterStep:
    """Callback that ends training after a given global step (checkpoint saving still happens)."""

    def __new__(cls, step):
        from transformers import TrainerCallback

        class _Stop(TrainerCallback):
            def on_step_end(self, args, state, control, **kw):
                if state.global_step >= step:
                    control.should_training_stop = True
                    control.should_save = True
                return control
        return _Stop()


def checkpoint_callback():
    """Commit a checkpoint only after Trainer has saved optimizer, scheduler and RNG state."""
    from transformers import TrainerCallback

    class Complete(TrainerCallback):
        def on_save(self, args, state, control, **kwargs):
            path = Path(args.output_dir) / f"checkpoint-{state.global_step}"
            required = [path / name for name in ("trainer_state.json", "optimizer.pt", "scheduler.pt", "rng_state.pth")]
            if not all(p.is_file() for p in required):
                raise RuntimeError(f"checkpoint lacks optimizer/scheduler/RNG state: {path}")
            files = [p for p in path.rglob("*") if p.is_file() and p.name != "checkpoint_complete.json"]
            C.write_json_atomic(path / "checkpoint_complete.json", {"step": state.global_step,
                                "artifacts": C.artifact_hashes(path, files)})
    return Complete()


def last_complete_checkpoint(directory):
    paths = sorted(Path(directory).glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[-1]), reverse=True)
    for path in paths:
        receipt = path / "checkpoint_complete.json"
        if not receipt.exists():
            print("ignoring checkpoint interrupted during save:", path)
            continue
        C.verify_artifacts(path, C.read_json(receipt)["artifacts"])
        return str(path)
    return None


# ---------------------------------------------------------------- quick eval
def quick_eval_subset(val_rows, args):
    """Fixed, subject-mixed subset: eligible rows ordered by a hash of their id."""
    rows = [r for r in val_rows if group_of(r, args) != "middle"]
    return sorted(rows, key=lambda r: C.stable_int("quick-eval", r["id"]))[: args.quick_eval]


@torch.no_grad()
def decode(model, tokenizer, rows, batch_size=32, max_new_tokens=12):
    model.eval()   # no inference padding; right-padded teacher forcing is checked by preflight.py
    return C.generate_unpadded(model, tokenizer, [C.build_user_message(r["question"], r["options"]) for r in rows],
                               batch_size, max_new_tokens)


def summarize(rows, texts, args):
    c = Counter()
    for r, t in zip(rows, texts):
        grp, pred = group_of(r, args), C.parse_answer(t)
        kind = "invalid" if pred is None else "abstain" if pred == C.IDK else "correct" if pred == r["answer"] else "wrong"
        c[(grp, kind)] += 1
        c[(grp, "n")] += 1
    return {g: {"n": c[(g, "n")], **{k: round(c[(g, k)] / c[(g, "n")], 4) if c[(g, "n")] else None
                                     for k in ("correct", "wrong", "abstain", "invalid")}} for g in ("known", "unknown")}


def quick_eval(model, tokenizer, val_rows, args):
    rows = quick_eval_subset(val_rows, args)
    sft_texts = decode(model, tokenizer, rows, batch_size=args.batch_size)
    with model.disable_adapter():
        base_texts = decode(model, tokenizer, rows, batch_size=args.batch_size)
    samples = [{"id": r["id"], "gold": r["answer"], "group": group_of(r, args), "sft": s, "base": b}
               for r, s, b in list(zip(rows, sft_texts, base_texts))[:20]]
    return {"subset_n": len(rows), "subjects": dict(Counter(r["subject"] for r in rows).most_common()),
            "sft": summarize(rows, sft_texts, args), "base": summarize(rows, base_texts, args)}, samples


# ---------------------------------------------------------------- provenance
def make_provenance(args, label_done):
    return {"args": {k: v for k, v in vars(args).items() if k not in PROVENANCE_IGNORE},
            "model_revision": label_done["revision"],
            "labels": {"method": label_done["method"], "label_seed": label_done["label_seed"]},
            "input_sha256": {k: C.sha256_file(getattr(args, k)) for k in ("manifest", "pool_ids", "labels", "val_labels")},
            "code_sha256": C.code_hashes("common.py", "train_sft.py", "tracking.py"),
            "packages": C.runtime_signature()}


def same_run(saved, prov):
    return all(saved.get(k) == prov.get(k) for k in ("args", "model_revision", "labels", "input_sha256", "code_sha256", "packages"))


def run_state(out, prov):
    """Returns 'done', 'resume' (checkpoint to resume from) or 'fresh'."""
    done_p, prov_p = out / "done.json", out / "provenance.json"
    if done_p.exists():
        saved = C.read_json(prov_p)
        if not same_run(saved, prov):  # same data and settings; only code or package versions moved on
            raise SystemExit(f"{out} finished under different inputs, code or runtime; use a new --output-dir")
        done = C.read_json(done_p)
        if done.get("provenance_sha256") != C.sha256_file(prov_p):
            raise SystemExit("training provenance changed after completion")
        C.verify_artifacts(out, done["artifacts"])
        return "done", None
    if prov_p.exists():
        ckpt_dir = out / "checkpoints"
        last = last_complete_checkpoint(ckpt_dir) if ckpt_dir.is_dir() else None
        saved = C.read_json(prov_p)
        if not same_run(saved, prov):
            diff = [k for k in ("args", "model_revision", "labels", "input_sha256", "code_sha256", "packages") if saved.get(k) != prov.get(k)]
            raise SystemExit(f"{out} holds an interrupted run with different {diff}; use a new --output-dir")
        if last:
            return "resume", last
        return "fresh", None  # started but no checkpoint yet: restart from scratch with identical settings
    return "fresh", None


# ---------------------------------------------------------------- main
def main(argv=None):
    args = parse_args(argv)
    if args.phrasings < 1 or args.phrasings > len(C.NEUTRAL_TEMPLATES):
        raise SystemExit("invalid number of neutral phrasings")
    if min(args.batch_size, args.grad_accum, args.max_length) < 1:
        raise SystemExit("batch size, accumulation and length must be positive")
    if args.save_total_limit < 0:
        raise SystemExit("--save-total-limit must be 0 (keep all) or positive")
    label_done = check_inputs(args)
    revision = label_done["revision"]
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    prov = make_provenance(args, label_done)
    state, resume_from = run_state(out, prov)
    if state == "done":
        print(f"{out} is already complete with identical inputs; nothing to do")
        return
    if state == "resume" and not args.resume:
        raise SystemExit(f"{out} has an interrupted run (checkpoint {resume_from}); rerun with --resume")
    if args.resume and state != "resume":
        raise SystemExit(f"--resume given but {out} has no checkpoint to resume from")
    C.write_json_atomic(out / "provenance.json", prov)

    from peft import LoraConfig, PeftModel, get_peft_model
    from transformers import DataCollatorForSeq2Seq, Trainer, TrainingArguments, set_seed
    set_seed(args.seed)
    rng = C.seeded_rng(args.seed)
    t0 = time.time()

    # ---- data
    n_samples = label_done["n_samples"]
    rows = load_labels(args.labels, n_samples, C.load_id_list(args.pool_ids), "pool labels")
    val_rows = load_labels(args.val_labels, n_samples, None, "validation labels")
    chosen, stats = select_training_questions(rows, args, rng)
    val_chosen = [(r, r["answer"] if g == "known" else C.IDK) for g in ("known", "unknown") for r in split_groups(val_rows, args)[g]]
    train_ex = build_examples(chosen, args.phrasings, rng)
    val_ex = build_examples(val_chosen, 1, rng, fixed_template=C.EVAL_NEUTRAL_TEMPLATE)

    tokenizer = load_tokenizer(args.model, revision)
    tokenizer.padding_side = "right"
    train_ds, val_ds = TokenizedSFT(train_ex, tokenizer, args.max_length), TokenizedSFT(val_ex, tokenizer, args.max_length)
    if not len(train_ds) or not len(val_ds):
        raise SystemExit("length filtering left an empty training or validation dataset")
    kept_q = {ex["id"]: ex["target"] for ex in train_ds.kept}
    stats.update({
        "retained_questions_after_length_filter": {"known": sum(t != C.IDK for t in kept_q.values()),
                                                   "unknown": sum(t == C.IDK for t in kept_q.values())},
        "train_examples": len(train_ds), "val_examples": len(val_ds),
        "dropped_train_examples": len(train_ds.dropped), "dropped_val_examples": len(val_ds.dropped),
        "dropped_by_subject": dict(Counter(d["subject"] for d in train_ds.dropped)),
        "dropped_by_target": dict(Counter("IDK" if d["target"] == C.IDK else "answer" for d in train_ds.dropped)),
        "validation_groups": {k: len(v) for k, v in split_groups(val_rows, args).items()},
        "subjects_retained": dict(Counter(ex["subject"] for ex in train_ds.kept).most_common()),
        "templates_used": dict(sorted(Counter(ex["template"] for ex in train_ds.kept).items())),
    })
    C.write_jsonl_atomic(out / "train_examples.jsonl", [{k: ex[k] for k in ("id", "template", "target")} for ex in train_ds.kept])
    C.write_jsonl_atomic(out / "dropped_examples.jsonl", train_ds.dropped + val_ds.dropped)
    print(json.dumps(stats, indent=2))
    import tracking
    run_name = args.run_name or f"{args.model.split('/')[-1]}-{out.name}"
    tracking_run = tracking.start_run(out, run_name, args.wandb_group or out.parent.name,
                                      {"training": {k: v for k, v in vars(args).items() if k not in PROVENANCE_IGNORE},
                                       "model_revision": revision, "input_hashes": prov["input_sha256"],
                                       "runtime": C.runtime_signature()},
                                      "smoke" if args.max_steps > 0 else "sft", args.report_to)

    # ---- model
    dtype = pick_dtype()
    quant = None
    if args.qlora:
        from transformers import BitsAndBytesConfig
        quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                   bnb_4bit_compute_dtype=dtype, bnb_4bit_use_double_quant=True)
    dev = {"": 0} if torch.cuda.is_available() else None
    model = load_causal_lm(args.model, dtype, revision, args.attn_implementation, quant, dev)
    model.config.use_cache = False
    if args.qlora:
        from peft import prepare_model_for_kbit_training
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=args.gradient_checkpointing)
    elif args.gradient_checkpointing:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.enable_input_require_grads()

    targets = lora_target_modules(model, args.lora_target)
    model = get_peft_model(model, LoraConfig(r=args.lora_r, lora_alpha=args.lora_alpha, lora_dropout=args.lora_dropout,
                                             target_modules=targets, task_type="CAUSAL_LM", bias="none"))
    adapted = sorted(n.rsplit(".lora_A", 1)[0] for n, _ in model.named_modules() if n.endswith(".lora_A"))
    if not adapted or not any(p.requires_grad for p in model.parameters()):
        raise SystemExit("LoRA injection produced no trainable adapters")
    C.write_json_atomic(out / "lora_modules.json", {"mode": args.lora_target, "n": len(adapted), "modules": adapted})
    stats["lora_modules"] = len(adapted)
    C.write_json_atomic(out / "data_stats.json", stats)
    model.print_trainable_parameters()
    if tracking_run is not None:
        tracking_run.summary.update(tracking.numeric_metrics(stats, "data"))

    steps_per_epoch = math.ceil(len(train_ds) / (args.batch_size * args.grad_accum))
    total_steps = args.max_steps if args.max_steps > 0 else max(1, math.ceil(steps_per_epoch * args.epochs))
    targs = TrainingArguments(
        output_dir=str(out / "checkpoints"), num_train_epochs=args.epochs, max_steps=args.max_steps,
        learning_rate=args.lr, lr_scheduler_type="cosine", warmup_steps=max(1, int(args.warmup_frac * total_steps)),
        per_device_train_batch_size=args.batch_size, per_device_eval_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum, eval_strategy="steps", eval_steps=args.eval_steps,
        save_strategy="steps", save_steps=args.save_steps, save_total_limit=args.save_total_limit or None, load_best_model_at_end=False,
        logging_steps=args.logging_steps, bf16=dtype == torch.bfloat16, fp16=dtype == torch.float16,
        gradient_checkpointing=args.gradient_checkpointing,
        gradient_checkpointing_kwargs={"use_reentrant": False} if args.gradient_checkpointing else None,
        seed=args.seed, data_seed=args.seed, run_name=run_name,
        report_to="wandb" if tracking_run is not None else "none", remove_unused_columns=False)
    trainer = Trainer(model=model, args=targs, train_dataset=train_ds, eval_dataset=val_ds,
                      data_collator=DataCollatorForSeq2Seq(tokenizer, padding=True, label_pad_token_id=-100),
                      processing_class=tokenizer,
                      callbacks=[checkpoint_callback()] + ([StopAfterStep(args.stop_after_step)] if args.stop_after_step else []))
    if resume_from:
        print("resuming from", resume_from)
    metrics = dict(trainer.train(resume_from_checkpoint=resume_from).metrics)
    if args.stop_after_step:
        if tracking_run is not None:
            tracking_run.summary.update({"experiment_status": "checkpointed", "checkpoint_step": trainer.state.global_step})
        print(f"stopped after step {trainer.state.global_step} as requested (not finalized); resume with --resume")
        return
    metrics.update(trainer.evaluate())

    adapter_dir = out / "adapter"
    trainer.model.save_pretrained(adapter_dir)
    tokenizer.save_pretrained(adapter_dir)

    if args.quick_eval:
        trainer.model.config.use_cache = True
        summary, samples = quick_eval(trainer.model, tokenizer, val_rows, args)
        print("quick eval (validation):", json.dumps(summary, indent=2))
        C.write_json_atomic(out / "quick_eval.json", {"summary": summary, "samples": samples})
        metrics["quick_eval"] = summary

    if args.merge:
        del trainer, model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        mdtype = torch.float16 if dtype == torch.float16 else (torch.bfloat16 if torch.cuda.is_available() else torch.float32)
        peft_model = PeftModel.from_pretrained(load_causal_lm(args.model, mdtype, revision, device_map=dev), adapter_dir).eval()
        probe = [val_ds[i] for i in range(min(8, len(val_ds)))]

        def answer_logprobs(m):
            vals = []
            with torch.no_grad():
                for it in probe:
                    ids = torch.tensor([it["input_ids"]], device=m.device)
                    lp = torch.log_softmax(m(input_ids=ids).logits.float()[0, :-1], -1)
                    tgt = torch.tensor(it["labels"][1:], device=m.device)
                    mask = tgt != -100
                    vals.append(lp[mask].gather(-1, tgt[mask][:, None]).squeeze(-1).cpu())
            return vals

        ref = answer_logprobs(peft_model)
        merged = peft_model.merge_and_unload()
        new = answer_logprobs(merged)
        diff = max((a - b).abs().max().item() for a, b in zip(ref, new))
        finite = all(torch.isfinite(t).all() for t in ref + new)
        check = {"max_abs_answer_logprob_diff": diff, "finite": bool(finite), "tolerance": args.merge_tol,
                 "base_model": args.model, "base_revision": revision, "probe_examples": len(probe)}
        if not finite or diff > args.merge_tol:
            C.write_json_atomic(out / "merge_check_FAILED.json", check)
            raise SystemExit(f"merge check failed: {check}")
        merged.save_pretrained(out / "merged", safe_serialization=True)
        tokenizer.save_pretrained(out / "merged")
        C.write_json_atomic(out / "merged" / "merge_check.json", check)
        print(f"merged -> {out / 'merged'} ({check})")

    metrics["minutes"] = round((time.time() - t0) / 60, 2)
    C.write_json_atomic(out / "metrics.json", metrics)
    if tracking_run is not None:
        tracking_run.summary.update(tracking.numeric_metrics(metrics, "final"))
        tracking_run.summary["experiment_status"] = "complete"
    metadata_files = [out / name for name in ("metrics.json", "data_stats.json", "lora_modules.json",
                      "train_examples.jsonl", "dropped_examples.jsonl", "quick_eval.json")]
    C.write_json_atomic(out / "done.json", {"provenance_sha256": C.sha256_file(out / "provenance.json"),
                                            "artifacts": C.artifact_hashes(out, list(adapter_dir.rglob("*")) + metadata_files + list((out / "merged").rglob("*"))),
                                            "adapter_files": sorted(p.name for p in adapter_dir.iterdir()),
                                            "merged": bool(args.merge)})  # written last
    print(f"done in {metrics['minutes']} min -> {out}")


if __name__ == "__main__":
    import tracking
    try:
        main()
    except BaseException:
        tracking.finish_active(exit_code=1)
        raise
    else:
        tracking.finish_active()
