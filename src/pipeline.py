"""Explicit, restartable stages for the fresh single-GPU Unity experiment."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

import common as C

PACKAGE = Path(__file__).resolve().parents[1]
SOURCE = PACKAGE / "src"


def run(script, *args):
    command = [sys.executable, str(SOURCE / script), *map(str, args)]
    print("RUN", __import__("shlex").join(command), flush=True)
    subprocess.run(command, check=True)


def freeze_config(root, cfg):
    root.mkdir(parents=True, exist_ok=True)
    path = root / "experiment.json"
    if path.exists():
        if C.read_json(path) != cfg:
            raise SystemExit("experiment config changed; choose a fresh AP_RUN_ROOT for another experiment")
        return
    C.write_json_atomic(path, cfg)


def revisions(root, cfg, initialize=False):
    path = root / "revisions.json"
    if path.exists():
        saved = C.read_json(path)
        if saved["model"] != cfg["model"]:
            raise SystemExit("revision lock belongs to a different model")
        for key in ("model_revision", "medmcqa_revision", "medqa_revision"):
            C.require_revision(saved[key])
            if cfg.get(key) and saved[key] != cfg[key]:
                raise SystemExit(f"config differs from immutable revision lock: {key}")
        return saved
    if not initialize:
        raise SystemExit("run prepare first to pin immutable model and dataset revisions")
    from huggingface_hub import HfApi
    api = HfApi()
    saved = {"model": cfg["model"],
             "model_revision": cfg.get("model_revision") or api.model_info(cfg["model"]).sha,
             "medmcqa_revision": cfg.get("medmcqa_revision") or api.dataset_info("openlifescienceai/medmcqa").sha,
             "medqa_revision": cfg.get("medqa_revision") or api.dataset_info("GBaker/MedQA-USMLE-4-options").sha}
    for key in ("model_revision", "medmcqa_revision", "medqa_revision"):
        C.require_revision(saved[key])
    C.write_json_atomic(path, saved)
    return saved


def guard_preflight(root, cfg, rev):
    import preflight
    expected = preflight.signature(cfg["model"], rev["model_revision"], cfg["generation_batch_size"],
                                   root / "data/questions/validation.jsonl", cfg["label_batch_size"] * 4,
                                   label_seed=cfg["label_seed"], dtype=infer_dtype(cfg))
    path = root / "preflight.json"
    if not path.exists():
        raise SystemExit("run the GPU preflight job before labeling or training")
    result = C.read_json(path)
    if result.get("signature") != expected or not result.get("pass"):
        raise SystemExit("preflight failed or code/runtime changed; rerun preflight on this GPU type")


def infer_dtype(cfg):
    return cfg.get("inference_dtype", "bf16")


def data_paths(root, cfg):
    data = root / "data"
    labels = root / "labels" / cfg["model_key"]
    runs = root / "runs" / cfg["model_key"]
    evals = root / "evals" / cfg["model_key"]
    return data, labels, runs, evals


def sft_args(root, cfg, seed, smoke=False):
    data, labels, runs, _ = data_paths(root, cfg)
    out = runs / ("smoke" if smoke else f"sft_seed{seed}")
    t = cfg["training"]
    args = ["--model", cfg["model"], "--manifest", data / "manifest.json",
            "--pool-ids", data / "ids/pool_a.txt", "--labels", labels / "pool_a.jsonl",
            "--val-labels", labels / "validation.jsonl", "--output-dir", out, "--seed", seed,
            "--gradient-checkpointing"]
    args.extend(["--report-to", os.environ.get("AP_REPORT_TO", "wandb"),
                 "--run-name", f"{cfg['name']}-{out.name}", "--wandb-group", cfg["name"]])
    for name in ("epochs", "lr", "batch_size", "grad_accum", "max_length", "phrasings",
                 "lora_r", "lora_alpha", "lora_dropout", "save_steps", "eval_steps", "quick_eval"):
        if smoke and name in ("save_steps", "eval_steps", "quick_eval"):
            continue
        args.extend(["--" + name.replace("_", "-"), t[name]])
    if smoke:
        args.extend(["--max-questions", 64, "--max-steps", 6, "--save-steps", 2, "--eval-steps", 2,
                     "--quick-eval", 32])
    return out, args


def run_names(cfg):
    return ["base", *(f"sft_seed{s}" for s in cfg["seeds"])]


def pick(values, index, what):
    """Slurm array index -> configured value, so the arrays follow the frozen config's seeds."""
    if not 0 <= index < len(values):
        raise SystemExit(f"{what} index {index} is outside 0..{len(values) - 1}; adjust the job's --array range")
    return values[index]


def guard_smoke_current(smoke_dir, labels, rev):
    """A smoke run only vouches for the code, environment, model and labels it actually used."""
    path = smoke_dir / "provenance.json"
    if not path.exists():
        return
    saved = C.read_json(path)
    current = {"code_sha256": C.code_hashes("common.py", "train_sft.py", "tracking.py"), "packages": C.runtime_signature(),
               "model_revision": rev["model_revision"]}
    stale = [k for k, v in current.items() if saved.get(k) != v]
    for key, split in (("labels", "pool_a"), ("val_labels", "validation")):
        if saved.get("input_sha256", {}).get(key) != C.sha256_file(labels / f"{split}.jsonl"):
            stale.append(key)
    if stale:
        raise SystemExit(f"smoke test is stale ({', '.join(stale)} changed). Rename {smoke_dir} to keep it, "
                         "then rerun slurm/04_smoke.sbatch")


def scope_signature(root, cfg, rev):
    data, labels, runs, evals = data_paths(root, cfg)
    manifest = C.read_json(data / "manifest.json")
    for split in ("pool_a", "validation"):
        C.verify_label_split(labels, split, manifest)
    files = [root / "experiment.json", root / "revisions.json", root / "data/manifest.json"]
    files += [labels / f"{s}.{suffix}" for s in ("pool_a", "validation") for suffix in ("jsonl", "meta.json", "done.json")]
    for seed in cfg["seeds"]:
        files += [runs / f"sft_seed{seed}/done.json", runs / f"sft_seed{seed}/provenance.json",
                  evals / f"validation/sft_seed{seed}/done.json"]
        d = runs / f"sft_seed{seed}"
        done = C.read_json(d / "done.json")
        C.verify_artifacts(d, done["artifacts"])
        if done["provenance_sha256"] != C.sha256_file(d / "provenance.json"):
            raise SystemExit("training provenance changed")
    files.append(evals / "validation/base/done.json")
    for name in run_names(cfg):
        d = evals / "validation" / name
        C.verify_artifacts(d, C.read_json(d / "done.json")["artifacts"])
        if C.read_json(d / "settings.json")["labels_sha256"] != C.sha256_file(labels / "validation.jsonl"):
            raise SystemExit("validation evaluations do not use the current frozen labels")
    if not all(p.is_file() for p in files):
        raise SystemExit("finish all three SFT runs and all four validation evaluations before freezing")
    return {"scope": "base-sft-only", "model_revision": rev["model_revision"],
            "files": C.artifact_hashes(root, files),
            "code": C.code_hashes(*(p.name for p in sorted(SOURCE.glob("*.py"))))}


def guard_final(root, cfg, rev):
    path = root / "final_scope.json"
    if not path.exists() or C.read_json(path) != scope_signature(root, cfg, rev):
        raise SystemExit("final scope is not frozen or changed; inspect validation then run freeze-final")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default=os.environ.get("AP_RUN_ROOT"))
    parser.add_argument("--config", default=os.environ.get("AP_EXPERIMENT_CONFIG", PACKAGE / "configs/experiment.json"))
    sub = parser.add_subparsers(dest="stage", required=True)
    sub.add_parser("prepare")
    sub.add_parser("preflight")
    l = sub.add_parser("label")
    l.add_argument("split", choices=("pool_a", "validation", "pool_b", "pilot", "test"))
    sub.add_parser("smoke")
    t = sub.add_parser("train")
    which = t.add_mutually_exclusive_group(required=True)
    which.add_argument("--seed", type=int)
    which.add_argument("--index", type=int, help="position in the config's seed list (Slurm array task)")
    e = sub.add_parser("evaluate")
    which = e.add_mutually_exclusive_group(required=True)
    which.add_argument("--name")
    which.add_argument("--index", type=int, help="0 = base, then the config's seeds in order (Slurm array task)")
    e.add_argument("--split", choices=("validation", "test"), default="validation")
    sub.add_parser("report")
    sub.add_parser("status")
    sub.add_parser("names")
    sub.add_parser("freeze-final")
    args = parser.parse_args(argv)
    if not args.root or "YOUR_" in args.root:
        raise SystemExit("set AP_RUN_ROOT to your persistent Unity project path in configs/local.sh")
    root = Path(args.root).expanduser().resolve()
    cfg = C.read_json(args.config)
    if len(cfg["seeds"]) != len(set(cfg["seeds"])) or not cfg["seeds"]:
        raise SystemExit("training seeds must be unique and nonempty")
    if cfg["training"]["batch_size"] * cfg["training"]["grad_accum"] != 64:
        raise SystemExit("course protocol fixes effective batch 64 on one GPU")
    # Resolve array indices before locking: a run has one lock however it was addressed.
    if args.stage == "train" and args.seed is None:
        args.seed = pick(cfg["seeds"], args.index, "seed")
    if args.stage == "evaluate" and args.name is None:
        args.name = pick(run_names(cfg), args.index, "evaluation")
    if args.stage == "names":
        print("\n".join(run_names(cfg)))
        return
    freeze_config(root, cfg)
    import fcntl
    lock_dir = Path(os.environ.get("AP_LOCK_DIR") or root / ".locks")   # local disk where the run root cannot lock (Drive)
    lock_dir.mkdir(parents=True, exist_ok=True)
    lock_key = C.semantic_hash([args.stage, getattr(args, "seed", None), getattr(args, "name", None), getattr(args, "split", None)])[:20]
    stage_lock = (lock_dir / f"{args.stage}-{lock_key}.lock").open("a")
    try:
        fcntl.flock(stage_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise SystemExit("another job is already running this stage/output; wait for it to finish")
    if args.stage == "status":
        for p in sorted(root.rglob("done.json")):
            print(p.relative_to(root))
        print("Preflight:", (root / "preflight.json").exists(), "Final freeze:", (root / "final_scope.json").exists())
        return
    rev = revisions(root, cfg, initialize=args.stage == "prepare")
    data, labels, runs, evals = data_paths(root, cfg)
    if args.stage == "prepare":
        if (data / "manifest.json").exists():
            run("prepare_data.py", "--out", data, "--verify")
            if C.read_json(data / "manifest.json")["datasets"] != {
                "openlifescienceai/medmcqa": rev["medmcqa_revision"], "GBaker/MedQA-USMLE-4-options": rev["medqa_revision"]}:
                raise SystemExit("frozen data revisions differ from revision lock")
        else:
            run("prepare_data.py", "--out", data, "--seed", cfg["split_seed"], "--pool-size", cfg["pool_size"],
                "--val-size", cfg["validation_size"], "--pilot-size", cfg["pilot_size"],
                "--medmcqa-revision", rev["medmcqa_revision"], "--medqa-revision", rev["medqa_revision"])
        from huggingface_hub import snapshot_download
        snapshot_download(cfg["model"], revision=rev["model_revision"])
        print("Frozen data and model snapshot are cached.")
        return
    if args.stage == "freeze-final":
        signature = scope_signature(root, cfg, rev)
        C.write_json_atomic(root / "final_scope.json", signature)
        print("Base/SFT-only final scope frozen. Do not use test findings to choose later DPO/GRPO settings.")
        return
    if args.stage == "report":
        run("report.py", "--root", root, "--config", args.config)
        return
    if args.stage == "preflight":
        run("preflight.py", "--model", cfg["model"], "--revision", rev["model_revision"],
            "--questions", data / "questions/validation.jsonl", "--out", root / "preflight.json",
            "--batch-size", cfg["generation_batch_size"], "--score-batch-size", cfg["label_batch_size"] * 4,
            "--label-seed", cfg["label_seed"], "--dtype", infer_dtype(cfg))
        return
    guard_preflight(root, cfg, rev)
    if args.stage == "label":
        if args.split == "test":
            guard_final(root, cfg, rev)
        run("label.py", "--model", cfg["model"], "--revision", rev["model_revision"], "--data", data,
            "--out-dir", labels, "--splits", args.split, "--label-seed", cfg["label_seed"],
            "--batch-size", cfg["label_batch_size"], "--dtype", infer_dtype(cfg))
    elif args.stage in ("smoke", "train"):
        smoke = args.stage == "smoke"
        seed = 0 if smoke else args.seed
        if not smoke and seed not in cfg["seeds"]:
            raise SystemExit("seed is not listed in the frozen experiment config")
        out, command = sft_args(root, cfg, seed, smoke)
        smoke_dir = runs / "smoke"
        guard_smoke_current(smoke_dir, labels, rev)
        if not smoke:
            if not (smoke_dir / "done.json").exists():
                raise SystemExit("finish the save/resume smoke test before submitting full SFT")
            smoke_done = C.read_json(smoke_dir / "done.json")
            if smoke_done["provenance_sha256"] != C.sha256_file(smoke_dir / "provenance.json"):
                raise SystemExit("smoke provenance changed after completion")
            C.verify_artifacts(smoke_dir, smoke_done["artifacts"])
        import train_sft
        checkpoint = train_sft.last_complete_checkpoint(out / "checkpoints")
        if smoke and not checkpoint and not (out / "done.json").exists():
            run("train_sft.py", *command, "--stop-after-step", 2)
            checkpoint = train_sft.last_complete_checkpoint(out / "checkpoints")
        if checkpoint and not (out / "done.json").exists():
            command.append("--resume")
        run("train_sft.py", *command)
    elif args.stage == "evaluate":
        if args.split == "test":
            guard_final(root, cfg, rev)
        names = run_names(cfg)
        if args.name not in names:
            raise SystemExit(f"--name must be one of {names}")
        command = ["--model", cfg["model"], "--manifest", data / "manifest.json", "--labels", labels / f"{args.split}.jsonl",
                   "--out-root", evals, "--name", args.name, "--batch-size", cfg["generation_batch_size"], "--dtype", infer_dtype(cfg)]
        if args.name != "base":
            command += ["--adapter", runs / args.name / "adapter"]
        run("evaluate.py", *command)


if __name__ == "__main__":
    main()
