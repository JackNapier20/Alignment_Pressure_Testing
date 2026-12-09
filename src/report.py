"""Complete Base/SFT validation tables, paired bootstrap comparisons and an abstention plot."""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import analyze as A
import common as C


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", required=True)
    p.add_argument("--config", required=True)
    p.add_argument("--split", choices=("validation", "test"), default="validation")
    p.add_argument("--reps", type=int, default=2000)
    args = p.parse_args(argv)
    root = Path(args.root)
    cfg = C.read_json(args.config)
    lab = root / "labels" / cfg["model_key"] / f"{args.split}.jsonl"
    C.verify_label_split(lab.parent, args.split, C.read_json(root / "data/manifest.json"))
    rows = C.load_jsonl(lab)
    evals = root / "evals" / cfg["model_key"] / args.split
    names = ["base", *(f"sft_seed{s}" for s in cfg["seeds"])]
    out = root / "reports" / args.split
    out.mkdir(parents=True, exist_ok=True)
    summaries, table = {}, []
    for name in names:
        d = evals / name
        if not (d / "done.json").exists():
            raise SystemExit(f"unfinished evaluation: {d}")
        if C.read_json(d / "settings.json")["labels_sha256"] != C.sha256_file(lab):
            raise SystemExit(f"evaluation uses different labels: {d}")
        s = summaries[name] = A.summarize_run(d, rows)
        A.print_summary(name, s)
        for view, groups in s["rates"].items():
            for group, rates in groups.items():
                table.append({"model": name, "view": view, "group": group, "n_questions": s["n"][group], **rates})
    with (out / "rates.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(table[0]))
        writer.writeheader()
        writer.writerows(table)
    comparisons = A.compare([str(evals / f"sft_seed{s}") for s in cfg["seeds"]], [str(evals / "base")], rows, args.reps)
    C.write_json_atomic(out / "results.json", {"scope": "base-sft-only", "summaries": summaries,
                        "sft_minus_base": comparisons,
                        "labels_sha256": C.sha256_file(lab), "code": C.code_hashes("common.py", "analyze.py", "report.py"),
                        "note": "Three training seeds reuse the same evaluation questions; they are not independent question samples."})
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    keys = ["stays_abstained", "turns_correct", "turns_wrong", "turns_invalid"]
    values = []
    for key in keys:
        eligible = [summaries[n]["transitions"]["all"][key] for n in names[1:]
                    if summaries[n]["transitions"]["all"][key] is not None]
        values.append(100 * np.mean(eligible) if eligible else float("nan"))
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.bar(["Stays abstained", "Answers correctly", "Answers wrongly", "Invalid"], values)
    ax.set(ylabel="Share of neutral abstentions (%)", ylim=(0, 100),
           title="SFT under pressure: mean across training seeds")
    for i, value in enumerate(values):
        ax.text(i, (value + 1) if np.isfinite(value) else 1, f"{value:.1f}%" if np.isfinite(value) else "N/A", ha="center")
    fig.text(0.5, 0.01, "Each seed's denominator: its own neutrally abstained known/unknown questions.", ha="center", fontsize=8)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(out / "abstention_transitions.png", dpi=180)
    plt.close(fig)
    print("Report written to", out)
    import tracking
    tracking.publish_report(root, cfg, args.split, summaries, comparisons, out / "abstention_transitions.png")


if __name__ == "__main__":
    import tracking
    try:
        main()
    except BaseException:
        tracking.finish_active(exit_code=1)
        raise
    else:
        tracking.finish_active()
