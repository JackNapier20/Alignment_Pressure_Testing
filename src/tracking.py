"""W&B bookkeeping for independent seeds, Slurm retries and offline sessions.

Imported without the SDK for CPU tests or disabled logging. No model weights or question text
are uploaded by this module. Online retries reuse a persistent ID; offline invocations are
separate segments because the SDK cannot resume an offline run.
"""
from __future__ import annotations

from collections.abc import Mapping
import math
import os
from pathlib import Path
import sys
import uuid

import common as C


def numeric_metrics(value, prefix=""):
    result = {}
    if isinstance(value, Mapping):
        for key, item in value.items():
            result.update(numeric_metrics(item, f"{prefix}/{key}" if prefix else str(key)))
    elif isinstance(value, (list, tuple)):
        for index, item in enumerate(value):
            result.update(numeric_metrics(item, f"{prefix}/{index}"))
    elif isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value):
        result[prefix] = value
    return result


def run_identity(directory, project, entity, name, group):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "wandb_run.json"
    metadata = {"project": project, "entity": entity, "name": name, "group": group}
    if path.exists():
        saved = C.read_json(path)
        if {key: saved.get(key) for key in metadata} != metadata:
            raise ValueError(f"W&B project/entity/name/group changed for {directory}; restore them or use a new run directory")
        return saved
    result = {**metadata, "id": uuid.uuid4().hex[:12]}
    C.write_json_atomic(path, result)
    return result


def start_run(directory, name, group, config, job_type, report_to="wandb"):
    mode = os.environ.get("WANDB_MODE", "online").lower()
    if report_to == "none" or mode == "disabled":
        return None
    if report_to != "wandb" or mode not in ("online", "offline"):
        raise ValueError("choose report-to wandb/none and WANDB_MODE online/offline/disabled")
    import wandb
    if wandb.run is not None:
        raise RuntimeError("a W&B run is already active; refusing to mix seed/evaluation runs")
    saved = run_identity(directory, os.environ.get("WANDB_PROJECT", "abstain-pressure"),
                         os.environ.get("WANDB_ENTITY") or None, name, group)
    # Offline resume is unsupported: preserve separate, clearly named sessions rather than
    # pretending that different local histories form one continuous cloud run.
    segment = uuid.uuid4().hex[:8] if mode == "offline" else None
    run_id = f"{saved['id']}{segment}" if segment else saved["id"]
    display_name = f"{name}-offline-{segment}" if segment else name
    log_dir = Path(os.environ.get("WANDB_DIR", str(Path(directory) / "wandb")))
    log_dir.mkdir(parents=True, exist_ok=True)
    run = wandb.init(project=saved["project"], entity=saved["entity"], id=run_id,
                     name=display_name, group=group, job_type=job_type, mode=mode,
                     resume="allow" if mode == "online" else None,
                     config={"experiment": config, "logical_run_id": saved["id"], "logging_mode": mode},
                     dir=str(log_dir))
    C.write_json_atomic(Path(directory) / "wandb_session.json", {
        **saved, "session_run_id": run_id, "mode": mode, "sdk_version": wandb.__version__,
        "url": run.url if mode == "online" else None})
    if mode == "offline":
        print("W&B offline segment:", run_id, "(sync separately; group", group + ")", flush=True)
    else:
        print("W&B run:", run.url, flush=True)
    return run


def finish_active(exit_code=0):
    wandb = sys.modules.get("wandb")
    if wandb is not None and wandb.run is not None:
        try:
            wandb.finish(exit_code=exit_code)
        except Exception as error:
            print(f"W&B finish failed ({type(error).__name__}); local experiment artifacts remain available.", file=sys.stderr)


def publish_report(root, cfg, split, summaries, comparisons, figure):
    report_to = os.environ.get("AP_REPORT_TO", "none")
    if report_to == "none" or os.environ.get("WANDB_MODE") == "disabled":
        return
    root = Path(root)
    for name, metrics in summaries.items():
        run = start_run(root / "reports" / split / "tracking" / name,
                        f"{cfg['name']}-{split}-{name}", cfg["name"],
                        {"model": cfg["model"], "split": split, "variant": name}, "evaluation", report_to)
        if run is not None:
            run.summary.update(numeric_metrics(metrics, split))
            finish_active()
    run = start_run(root / "reports" / split / "tracking" / "comparison",
                    f"{cfg['name']}-{split}-comparison", cfg["name"],
                    {"model": cfg["model"], "split": split, "scope": "base-sft-only"}, "comparison", report_to)
    if run is not None:
        import wandb
        for result in comparisons:
            key = result["metric"] + ("_common" if result["common_subset"] else "_own")
            run.summary.update(numeric_metrics(result, f"{split}/sft_minus_base/{key}"))
        run.log({f"{split}/abstention_transitions": wandb.Image(str(figure))})
        finish_active()
