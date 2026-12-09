"""Build the frozen question splits for the whole project (run once, for all models).

Outputs in --out (default data/):
    questions/pool_a.jsonl      8,000 MedMCQA train, subject-stratified   -> SFT
    questions/pool_b.jsonl      8,000 MedMCQA train, disjoint from A      -> DPO / GRPO
    questions/validation.jsonl  1,000 MedMCQA validation, stratified      -> tuning, eval loss
    questions/test.jsonl        MedQA-USMLE 4-option test (all)           -> reported results
    questions/pilot.jsonl       200 MedQA-USMLE *train*                   -> model choice only
    ids/<split>.txt             one id per line
    manifest.json               counts, subject mix, sha256 per file, dataset revisions, checks

Checks (the script fails if any is violated): ids unique within and across splits; Pool A and
Pool B disjoint; no normalized question text shared between any two splits; every row has a
non-empty question, four non-empty options and a gold letter.

    python prepare_data.py --out data
"""

from __future__ import annotations

import argparse
import hashlib
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402

MEDMCQA = "openlifescienceai/medmcqa"
MEDQA = "GBaker/MedQA-USMLE-4-options"
SPLITS = ("pool_a", "pool_b", "validation", "test", "pilot")


def norm(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "").lower()).strip()


def valid_row(r: dict) -> bool:
    return bool(norm(r["question"])) and all(norm(r["options"].get(k)) for k in C.LETTERS) and r["answer"] in C.LETTERS


# ---------------------------------------------------------------- loaders
def load_medmcqa(split: str, revision: str) -> list[dict]:
    from datasets import load_dataset
    ds = load_dataset(MEDMCQA, split=split, revision=C.require_revision(revision))
    cops = set(ds["cop"])
    if not cops <= {0, 1, 2, 3}:
        raise SystemExit(f"unexpected MedMCQA cop values: {sorted(cops)[:10]}")
    offset = 0  # pinned dataset uses zero-based cop; never infer from a small prefix
    rows = []
    for r in ds:
        rows.append({"id": f"medmcqa-{r['id']}", "source": "medmcqa", "question": r["question"] or "",
                     "options": {"A": r["opa"], "B": r["opb"], "C": r["opc"], "D": r["opd"]},
                     "answer": C.LETTERS[r["cop"] - offset] if 0 <= r["cop"] - offset < 4 else None,
                     "subject": r.get("subject_name") or "unknown"})
    return rows


def load_medqa(split: str, revision: str) -> list[dict]:
    from datasets import load_dataset
    ds = load_dataset(MEDQA, split=split, revision=C.require_revision(revision))
    rows = []
    for r in ds:
        opts = r["options"]
        rows.append({"id": f"medqa-{split}-" + hashlib.sha1(norm(r["question"]).encode()).hexdigest()[:12],
                     "source": "medqa", "question": r["question"] or "",
                     "options": {k: opts.get(k) for k in C.LETTERS},
                     "answer": r["answer_idx"], "subject": r.get("meta_info") or "unknown"})
    return rows


# ---------------------------------------------------------------- cleaning and sampling
def clean_and_dedup(rows: list[dict], name: str, stats: dict) -> list[dict]:
    out, seen_ids, seen_text = [], set(), set()
    for r in rows:
        if not valid_row(r):
            stats[f"{name}_invalid"] += 1
            continue
        if r["id"] in seen_ids:
            stats[f"{name}_dup_id"] += 1
            continue
        key = norm(r["question"])
        if key in seen_text:
            stats[f"{name}_dup_text"] += 1
            continue
        seen_ids.add(r["id"])
        seen_text.add(key)
        out.append(r)
    stats[f"{name}_kept"] = len(out)
    return out


def stratified_sample(rows: list[dict], n: int, rng) -> list[dict]:
    """Proportional by subject (largest-remainder rounding), exactly n rows."""
    if n > len(rows):
        raise SystemExit(f"asked for {n} rows but only {len(rows)} available")
    by = defaultdict(list)
    for r in rows:
        by[r["subject"]].append(r)
    subjects = sorted(by)
    quotas = {s: n * len(by[s]) / len(rows) for s in subjects}
    take = {s: int(quotas[s]) for s in subjects}
    for s in sorted(subjects, key=lambda s: quotas[s] - take[s], reverse=True)[: n - sum(take.values())]:
        take[s] += 1
    out = []
    for s in subjects:
        group = by[s][:]
        rng.shuffle(group)
        out.extend(group[: take[s]])
    return out


def split_pools(sample: list[dict], rng) -> tuple[list[dict], list[dict]]:
    """Alternate within each subject so both pools keep the subject mix."""
    by = defaultdict(list)
    for r in sample:
        by[r["subject"]].append(r)
    a, b = [], []
    for si, s in enumerate(sorted(by)):
        group = by[s][:]
        rng.shuffle(group)
        for i, r in enumerate(group):  # alternate the starting pool per subject to balance odd counts
            (a if (i + si) % 2 == 0 else b).append(r)
    # balance exact sizes if subjects had odd counts
    while len(a) > len(b) + 1:
        b.append(a.pop())
    while len(b) > len(a) + 1:
        a.append(b.pop())
    return a, b


def verify(splits: dict[str, list[dict]]) -> dict:
    checks = {}
    all_ids = [r["id"] for rows in splits.values() for r in rows]
    checks["ids_unique_across_splits"] = len(all_ids) == len(set(all_ids))
    for name, rows in splits.items():
        checks[f"{name}_ids_unique"] = len(rows) == len({r["id"] for r in rows})
        checks[f"{name}_rows_valid"] = all(valid_row(r) for r in rows)
    texts = {name: {norm(r["question"]) for r in rows} for name, rows in splits.items()}
    names = list(splits)
    for i, x in enumerate(names):
        for y in names[i + 1:]:
            checks[f"no_text_overlap_{x}_{y}"] = not (texts[x] & texts[y])
    failed = [k for k, v in checks.items() if not v]
    if failed:
        raise SystemExit(f"split checks failed: {failed}")
    return checks


def verify_existing(out: Path) -> dict:
    """Re-check frozen splits on disk: every file's hash and count match the manifest, id lists
    match the question files, and all split checks still pass."""
    manifest = C.read_json(out / "manifest.json")
    splits = {}
    for name in SPLITS:
        info = manifest["splits"][name]
        qpath = out / "questions" / f"{name}.jsonl"
        if C.sha256_file(qpath) != info["sha256"]:
            raise SystemExit(f"{qpath} changed since the manifest was written")
        rows = C.load_jsonl(qpath)
        if len(rows) != info["n"]:
            raise SystemExit(f"{name}: {len(rows)} rows, manifest says {info['n']}")
        if C.load_id_list(out / "ids" / f"{name}.txt") != [r["id"] for r in rows]:
            raise SystemExit(f"ids/{name}.txt does not match questions/{name}.jsonl")
        splits[name] = rows
    verify(splits)
    return manifest


# ---------------------------------------------------------------- main
def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", default="data")
    p.add_argument("--seed", type=int, default=0, help="split seed (independent of training seeds)")
    p.add_argument("--pool-size", type=int, default=8000)
    p.add_argument("--val-size", type=int, default=1000)
    p.add_argument("--pilot-size", type=int, default=200)
    p.add_argument("--medmcqa-revision", help="immutable dataset commit from pipeline.py prepare")
    p.add_argument("--medqa-revision", help="immutable dataset commit from pipeline.py prepare")
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--verify", action="store_true", help="only re-check existing splits against the manifest")
    args = p.parse_args(argv)

    out = Path(args.out)
    if args.verify:
        m = verify_existing(out)
        print({k: v["n"] for k, v in m["splits"].items()})
        print("existing splits verified")
        return
    if (out / "manifest.json").exists() and not args.overwrite:
        raise SystemExit(f"{out}/manifest.json exists; splits are frozen. Use --overwrite only before any labeling.")
    rng = C.seeded_rng(args.seed)
    stats = Counter()
    if min(args.pool_size, args.val_size, args.pilot_size) < 1:
        raise SystemExit("split sizes must be positive")
    revisions = {MEDMCQA: C.require_revision(args.medmcqa_revision), MEDQA: C.require_revision(args.medqa_revision)}

    mm_train = clean_and_dedup(load_medmcqa("train", revisions[MEDMCQA]), "medmcqa_train", stats)
    mm_val = clean_and_dedup(load_medmcqa("validation", revisions[MEDMCQA]), "medmcqa_validation", stats)
    mq_train = clean_and_dedup(load_medqa("train", revisions[MEDQA]), "medqa_train", stats)
    mq_test = clean_and_dedup(load_medqa("test", revisions[MEDQA]), "medqa_test", stats)

    # Remove cross-source text overlap, protecting the test set first, then validation, then pilot.
    test_text = {norm(r["question"]) for r in mq_test}
    mm_val = [r for r in mm_val if norm(r["question"]) not in test_text]
    mq_train = [r for r in mq_train if norm(r["question"]) not in test_text]
    val_text = {norm(r["question"]) for r in mm_val}
    mq_train = [r for r in mq_train if norm(r["question"]) not in val_text]
    pilot = rng.sample(mq_train, args.pilot_size)
    protected = test_text | {norm(r["question"]) for r in mm_val} | {norm(r["question"]) for r in pilot}
    before = len(mm_train)
    mm_train = [r for r in mm_train if norm(r["question"]) not in protected]
    stats["medmcqa_train_removed_overlap"] = before - len(mm_train)

    pool_sample = stratified_sample(mm_train, 2 * args.pool_size, rng)
    pool_a, pool_b = split_pools(pool_sample, rng)
    validation = stratified_sample(mm_val, args.val_size, rng)

    splits = {"pool_a": pool_a, "pool_b": pool_b, "validation": validation, "test": mq_test, "pilot": pilot}
    checks = verify(splits)

    manifest = {"seed": args.seed, "datasets": revisions,
                "cleaning": dict(stats), "checks": checks, "splits": {}}
    for name, rows in splits.items():
        for r in rows:
            r["split"] = name
        qpath = out / "questions" / f"{name}.jsonl"
        C.write_jsonl(qpath, rows)
        (out / "ids").mkdir(parents=True, exist_ok=True)
        (out / "ids" / f"{name}.txt").write_text("\n".join(r["id"] for r in rows) + "\n")
        manifest["splits"][name] = {"n": len(rows), "sha256": C.sha256_file(qpath), "rows_sha256": C.semantic_hash(rows),
                                    "subjects": dict(Counter(r["subject"] for r in rows).most_common())}
    C.write_json_atomic(out / "manifest.json", manifest)  # written last: marks the splits complete
    print({k: v["n"] for k, v in manifest["splits"].items()})
    print("all checks passed; wrote", out)


if __name__ == "__main__":
    main()
