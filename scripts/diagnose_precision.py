"""Is a preflight failure bf16 rounding or a batching bug? Writes nothing into preflight/labels."""
import json, os, sys, time
from pathlib import Path
import numpy as np, torch
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import common as C, label as L, preflight as P

def load(model, rev, dtype, attn):
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model, revision=rev)
    kw = {"attn_implementation": attn} if attn else {}   # None = per-tower default: the audio tower has no sdpa
    return tok, C.load_inference_model(model, rev, dtype, device_map={"": 0}, **kw).eval()

def score(m, tok, msgs, bs):
    """One question per batch (its 4 options repeated), so only batch size changes."""
    reps = max(1, bs // 4)
    out = []
    for x in msgs:
        out.append(L.option_logprobs(m, tok, [x] * reps, bs)[0])
    return np.array(out)

def compare(a, b, rows, seed):
    pa, pb = np.array([L.to_probs(x) for x in a]), np.array([L.to_probs(x) for x in b])
    flips = 0
    for x, y, r in zip(pa, pb, rows):
        g = C.LETTERS.index(r["answer"])
        n = [int((P.draws(z, r["id"], seed) == g).sum()) for z in (x, y)]
        flips += C.knowledge_group(n[0], 8) != C.knowledge_group(n[1], 8)
    return f"logprob {np.abs(a - b).max():.4f}  prob {np.abs(pa - pb).max():.4f}  argmax {int((pa.argmax(1) != pb.argmax(1)).sum())}  group {flips}/{len(rows)}"

def main():
    root = Path(os.environ["AP_RUN_ROOT"])
    cfg, rev = C.read_json(root / "experiment.json"), C.read_json(root / "revisions.json")
    rows = sorted(C.load_jsonl(root / "data/questions/validation.jsonl"), key=lambda r: C.stable_int("preflight", r["id"]))[:64]
    msgs = [C.build_user_message(r["question"], r["options"], forced=True) for r in rows]
    seed, ref = cfg["label_seed"], None
    for name, dtype, attn in (("fp32 default", "fp32", None), ("bf16 default", "bf16", None), ("bf16 eager", "bf16", "eager")):
        tok = m = None; torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
        tok, m = load(cfg["model"], rev["model_revision"], dtype, attn)
        print(f"\n=== {name} (text attention: {m.config.get_text_config()._attn_implementation})", flush=True)
        t0 = time.time(); one = score(m, tok, msgs, 1); t1 = time.time() - t0
        print("repeat batch 1 :", compare(one, score(m, tok, msgs, 1), rows, seed), flush=True)
        for bs in (4, 32):
            t0 = time.time(); s = score(m, tok, msgs, bs); t = time.time() - t0
            print(f"batch {bs:2d} vs 1  :", compare(one, s, rows, seed), f" ({t:.0f}s; batch 1 {t1:.0f}s)", flush=True)
        if ref is None: ref = one
        else: print("batch 1 vs fp32:", compare(ref, one, rows, seed)); print("batch 32 vs fp32:", compare(ref, s, rows, seed))
        print("right padding  :", P.teacher_forcing_check(m, tok, rows[:16], 0.05))
        print(f"peak GPU GB    : {torch.cuda.max_memory_allocated() / 1e9:.1f}", flush=True)

if __name__ == "__main__":
    main()
