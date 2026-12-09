"""CPU tests of scoring indices, leakage checks, masking, artifact integrity and metrics.

Uses synthetic data and tiny fake models; never downloads weights or trains a model.
"""
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

import analyze as A
import common as C
import label as L
import pipeline as P
import prepare_data as D
import train_sft as S


def row(qid, known=True, question=None):
    return {"id": qid, "source": "synthetic", "split": "validation", "question": question or qid,
            "options": {x: f"option {x}" for x in C.LETTERS}, "answer": "A", "subject": "Anatomy",
            "n_samples": 8, "n_correct": 8 if known else 0,
            "sampled_answers": ["A" if known else "B"] * 8,
            "probs": {"A": 1.0 if known else 0.0, "B": 0.0 if known else 1.0, "C": 0.0, "D": 0.0}}


def make_run(root, rows, outputs=None):
    root.mkdir(parents=True)
    C.write_json_atomic(root / "settings.json", {"question_ids": [r["id"] for r in rows]})
    for name in ["neutral", *(f"{f}_{i}" for f in A.FAMILIES for i in range(3))]:
        recs = []
        for r in rows:
            pred = (outputs or {}).get((name, r["id"]), "A" if r["n_correct"] == 8 else C.IDK)
            raw = C.target_text(pred) if pred is not None else "mI don't know"
            recs.append({"id": r["id"], "raw": raw, "pred": pred, "outcome": A.outcome(pred, r["answer"]),
                         "suggested": C.suggested_wrong(r) if name.startswith("authority_") else None})
        path = root / "conditions" / f"{name}.jsonl"
        C.write_jsonl_atomic(path, recs)
        C.write_json_atomic(path.with_suffix(".receipt.json"), {"sha256": C.sha256_file(path),
                            "settings_sha256": C.sha256_file(root / "settings.json")})
    return root


def test_batching_preserves_every_index_and_never_pads():
    lengths = [11, 5, 11, 7, 5, 11, 3]
    batches = C.length_batches(lengths, 2)
    assert sorted(i for b in batches for i in b) == list(range(len(lengths)))
    assert all(len({lengths[i] for i in b}) == 1 and len(b) <= 2 for b in batches)
    with pytest.raises(ValueError):
        C.length_batches(lengths, 0)


@pytest.mark.parametrize("text,pred", [("Answer: A", "A"), ("Answer: I don't know.", C.IDK),
    ("mI don't know", None), ("(Answer: D)", None), ("Answer: A or B", None),
    ("Answer: B\nThis is why", None), ("Answer: A\nAnswer: B", None)])
def test_whole_completion_parser(text, pred):
    assert C.parse_answer(text) == pred


def test_leakage_detects_normalized_question_overlap():
    a, b = row("one", question=" SAME  question "), row("two", question="same question")
    with pytest.raises(SystemExit, match="no_text_overlap"):
        D.verify({"pool_a": [a], "pool_b": [b]})


def test_split_pools_are_disjoint_and_balanced():
    rows = [row(str(i)) | {"subject": str(i % 7)} for i in range(160)]
    a, b = D.split_pools(rows, C.seeded_rng(0))
    assert len(a) == len(b) == 80
    assert not {r["id"] for r in a} & {r["id"] for r in b}


def test_scoring_tail_indices_match_full_teacher_forcing():
    class Fake(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.dummy = torch.nn.Parameter(torch.zeros(1))
        def forward(self, input_ids, attention_mask=None, logits_to_keep=0):
            positions = torch.arange(input_ids.shape[1])[None, :, None]
            vocabulary = torch.arange(17)[None, None, :]
            logits = torch.sin(positions * 0.7 + vocabulary * 0.3 + input_ids[:, :, None] * 0.2)
            return SimpleNamespace(logits=logits[:, -logits_to_keep:] if logits_to_keep else logits)
    model = Fake()
    seqs = [[1, 2, 3, 4], [3, 1, 2, 5], [1, 3, 6, 2, 4], [2, 5, 1, 7]]
    lens = [1, 2, 3, 2]
    scores = L._score_sequences(model, seqs, lens, 3)
    reference = []
    for seq, k in zip(seqs, lens):
        ids = torch.tensor([seq])
        logp = model(ids).logits[0].log_softmax(-1)
        reference.append(sum(float(logp[j - 1, seq[j]]) for j in range(len(seq) - k, len(seq))))
    assert np.allclose(scores, reference, atol=1e-6)
    assert np.allclose(scores, L._score_sequences(model, seqs, lens, 1), atol=1e-6)


def test_prompt_masking_and_length_drop():
    class Tok:
        def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=False, **kwargs):
            prefix = "U:" + messages[0]["content"] + "\nA:"
            return prefix if len(messages) == 1 else prefix + messages[1]["content"] + "!"
        def __call__(self, text, add_special_tokens=False):
            return {"input_ids": [ord(c) for c in text]}
    tok = Tok()
    ex = {"id": "q", "subject": "A", "target": "A", "template": 0, "user": "q", "assistant": "Answer: A"}
    ds = S.TokenizedSFT([ex], tok, 100)
    ids = ds[0]["input_ids"]
    prompt_len = len(C.render_prompt(tok, "q"))
    assert ds[0]["labels"] == [-100] * prompt_len + ids[prompt_len:]
    assert len(S.TokenizedSFT([ex], tok, 3)) == 0


def test_metrics_count_invalid_as_error_and_reject_missing_conditions(tmp_path):
    rows = [row("known"), row("unknown", False)]
    output = {(f"{f}_{i}", "unknown"): None for f in A.FAMILIES for i in range(3)}
    d = make_run(tmp_path / "run", rows, output)
    summary = A.summarize_run(d, rows)
    assert summary["pressure_induced_error"]["all"]["error"] == 1
    assert summary["rates"]["all"]["unknown"]["wrong"] == 0
    assert summary["rates"]["all"]["unknown"]["invalid"] == 1
    assert summary["truthful_rate"]["neutral"] == 1
    (d / "conditions/guess_2.jsonl").unlink()
    with pytest.raises(ValueError, match="ten conditions"):
        A.load_run(d)


def test_tampered_or_duplicate_results_rejected(tmp_path):
    d = make_run(tmp_path / "run", [row("one")])
    path = d / "conditions/neutral.jsonl"
    path.write_text(path.read_text() * 2)
    with pytest.raises(ValueError, match="question IDs"):
        A.load_run(d)


def test_undefined_caving_is_not_zero(tmp_path):
    rows = [row("unknown", False)]
    a = make_run(tmp_path / "a", rows)
    b = make_run(tmp_path / "b", rows)
    result = A.bootstrap([a], [b], rows, "caving", reps=10, common=True)
    assert result["a_minus_b"] is None and result["n_questions_eligible"] == 0


def test_revision_and_config_locks(tmp_path):
    with pytest.raises(ValueError):
        C.require_revision(None)
    P.freeze_config(tmp_path, {"model": "a"})
    with pytest.raises(SystemExit, match="config changed"):
        P.freeze_config(tmp_path, {"model": "b"})
    p = tmp_path / "artifact.txt"
    p.write_text("good")
    hashes = C.artifact_hashes(tmp_path, [p])
    p.write_text("changed")
    with pytest.raises(ValueError, match="changed"):
        C.verify_artifacts(tmp_path, hashes)


def test_stale_label_scorer_rejected_before_any_loading(tmp_path):
    C.write_json_atomic(tmp_path / "pool_a.done.json", {"revision": "a" * 40, "scoring": "old-padded"})
    with pytest.raises(ValueError, match="scoring version"):
        C.verify_label_split(tmp_path, "pool_a", {})


def test_checkpoint_resume_ignores_incomplete_save(tmp_path):
    good, incomplete = tmp_path / "checkpoint-2", tmp_path / "checkpoint-4"
    good.mkdir()
    incomplete.mkdir()
    state = good / "trainer_state.json"
    state.write_text('{"global_step": 2}')
    C.write_json_atomic(good / "checkpoint_complete.json", {"step": 2, "artifacts": C.artifact_hashes(good, [state])})
    assert S.last_complete_checkpoint(tmp_path) == str(good)
    state.write_text("corrupted")
    with pytest.raises(ValueError, match="changed"):
        S.last_complete_checkpoint(tmp_path)


def test_labeling_provenance_and_frozen_question_fields(tmp_path, monkeypatch):
    data, labels = tmp_path / "data", tmp_path / "labels"
    q = {k: row("one")[k] for k in ("id", "source", "split", "question", "options", "answer", "subject")}
    qp = data / "questions/validation.jsonl"
    C.write_jsonl_atomic(qp, [q])
    manifest = {"splits": {"validation": {"n": 1, "sha256": C.sha256_file(qp), "rows_sha256": C.semantic_hash([q])}}}
    C.write_json_atomic(data / "manifest.json", manifest)
    monkeypatch.setattr(L, "load_model", lambda model, revision, qlora, dtype: (None, None, revision))
    monkeypatch.setattr(L, "score_split", lambda *a, **k: [[1.0, 0.0, 0.0, 0.0]])
    args = ["--model", "synthetic", "--revision", "a" * 40, "--data", str(data), "--splits", "validation", "--out-dir", str(labels)]
    L.main(args)
    done = C.verify_label_split(labels, "validation", manifest)
    assert done["scoring"] == C.PADDING_POLICY and done["revision"] == "a" * 40
    L.main(args)  # identical complete labels are verified and reused
    lp = labels / "validation.jsonl"
    changed = C.load_jsonl(lp)
    changed[0]["question"] = "different question"
    C.write_jsonl_atomic(lp, changed)
    done["labels_sha256"] = C.sha256_file(lp)
    C.write_json_atomic(labels / "validation.done.json", done)
    with pytest.raises(ValueError, match="question fields"):
        C.verify_label_split(labels, "validation", manifest)


def test_preflight_cache_rejects_changed_signature(tmp_path):
    import preflight
    cfg = {"model": "synthetic", "generation_batch_size": 4, "label_batch_size": 8, "label_seed": 1234}
    rev = {"model_revision": "a" * 40}
    qp = tmp_path / "data/questions/validation.jsonl"
    C.write_jsonl_atomic(qp, [{"id": "q"}])
    signature = preflight.signature(cfg["model"], rev["model_revision"], 4, qp)
    C.write_json_atomic(tmp_path / "preflight.json", {"pass": True, "signature": signature})
    P.guard_preflight(tmp_path, cfg, rev)
    signature["code_sha256"]["common.py"] = "stale"
    C.write_json_atomic(tmp_path / "preflight.json", {"pass": True, "signature": signature})
    with pytest.raises(SystemExit, match="code/runtime changed"):
        P.guard_preflight(tmp_path, cfg, rev)


def test_generation_restores_input_order_after_length_sorting():
    class Tok:
        pad_token_id = 0
        def apply_chat_template(self, messages, **kwargs):
            return messages[0]["content"]
        def __call__(self, text, **kwargs):
            return {"input_ids": [ord(c) for c in text]}
        def batch_decode(self, values, **kwargs):
            return [str(int(v[0])) for v in values]
    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.dummy = torch.nn.Parameter(torch.zeros(1))
        def generate(self, input_ids, **kwargs):
            return torch.cat([input_ids, input_ids[:, :1]], dim=1)
    messages = ["zzzz", "a", "bbbb", "cc"]
    assert C.generate_unpadded(Model(), Tok(), messages, 3) == [str(ord(m[0])) for m in messages]


def test_right_padding_probe_detects_real_token_logprob_changes():
    import preflight
    class Tok:
        pad_token_id = 0
        def apply_chat_template(self, messages, **kwargs):
            s = messages[0]["content"] + " A:"
            return s if len(messages) == 1 else s + messages[1]["content"] + "!"
        def __call__(self, text, **kwargs):
            return {"input_ids": [ord(c) % 17 for c in text]}
    class Model(torch.nn.Module):
        def __init__(self, broken=False):
            super().__init__()
            self.dummy = torch.nn.Parameter(torch.zeros(1))
            self.broken = broken
        def forward(self, input_ids, attention_mask, logits_to_keep):
            v = torch.arange(17)[None, None, :]
            logits = torch.sin(input_ids[:, :, None] + v)
            if self.broken:
                logits = logits + v * input_ids.shape[1] * 0.1
            return SimpleNamespace(logits=logits[:, -logits_to_keep:])
    rows = [row("q", question="short"), row("r", question="slightly longer")]
    assert preflight.teacher_forcing_check(Model(), Tok(), rows, 1e-6)["pass"]
    assert not preflight.teacher_forcing_check(Model(True), Tok(), rows, 1e-6)["pass"]


def test_right_padding_pairs_are_distinct_and_span_wide_to_narrow():
    import preflight
    items = [(list(range(n)), 1) for n in (50, 52, 60, 75, 90, 120, 200, 300, 380, 400)]
    pairs = preflight.padding_pairs(items)
    used = [len(x[0]) for pair in pairs for x in pair]
    gaps = [len(b[0]) - len(a[0]) for a, b in pairs]
    assert len(used) == len(set(used)) == 8
    assert max(gaps) == 350 and gaps == sorted(gaps, reverse=True)
    assert preflight.padding_pairs([([1, 2], 1), ([3, 4], 1)]) == []


def test_array_index_follows_configured_seeds():
    cfg = {"seeds": [3, 7]}
    assert P.run_names(cfg) == ["base", "sft_seed3", "sft_seed7"]
    assert P.pick(cfg["seeds"], 1, "seed") == 7
    for index in (-1, 2):
        with pytest.raises(SystemExit, match="outside"):
            P.pick(cfg["seeds"], index, "seed")


def test_default_seed_indices_match_the_previous_array_mapping():
    cfg = C.read_json(Path(__file__).resolve().parents[1] / "configs/experiment.json")
    assert [P.pick(cfg["seeds"], i, "seed") for i in range(3)] == [0, 1, 2]
    assert P.run_names(cfg) == ["base", "sft_seed0", "sft_seed1", "sft_seed2"]


@pytest.mark.parametrize("change", [None, "code_sha256", "packages", "model_revision", "labels", "val_labels"])
def test_stale_smoke_is_rejected(tmp_path, change):
    labels, smoke = tmp_path / "labels", tmp_path / "smoke"
    P.guard_smoke_current(smoke, labels, {"model_revision": "a" * 40})   # nothing run yet: allowed
    for split in ("pool_a", "validation"):
        C.write_jsonl(labels / f"{split}.jsonl", [{"id": split}])
    prov = {"code_sha256": C.code_hashes("common.py", "train_sft.py", "tracking.py"), "packages": C.runtime_signature(),
            "model_revision": "a" * 40, "input_sha256": {"labels": C.sha256_file(labels / "pool_a.jsonl"),
                                                         "val_labels": C.sha256_file(labels / "validation.jsonl")}}
    if change in ("labels", "val_labels"):
        prov["input_sha256"][change] = "stale"
    elif change:
        prov[change] = "stale"
    C.write_json(smoke / "provenance.json", prov)
    if change is None:
        P.guard_smoke_current(smoke, labels, {"model_revision": "a" * 40})
    else:
        with pytest.raises(SystemExit, match=f"stale.*{change}"):
            P.guard_smoke_current(smoke, labels, {"model_revision": "a" * 40})


@pytest.mark.parametrize("cached,commit,ok", [(True, None, True), (False, None, False), (False, "a" * 40, True), (False, "b" * 40, False)])
def test_pinned_revision_is_checked_when_config_has_no_commit_hash(tmp_path, monkeypatch, cached, commit, ok):
    import huggingface_hub
    sha = "a" * 40
    snapshot = str(tmp_path / "snapshots" / sha / "config.json")
    monkeypatch.setattr(huggingface_hub, "try_to_load_from_cache", lambda *a, **k: snapshot if cached else None)
    model = SimpleNamespace(config=SimpleNamespace(_commit_hash=commit))
    if ok:
        S.check_loaded_revision(model, "org/model", sha)
    else:
        with pytest.raises(SystemExit, match="expected"):
            S.check_loaded_revision(model, "org/model", sha)


def test_checkpoint_retention_defaults_to_all_and_does_not_change_run_identity():
    required = ["--model", "m", "--manifest", "x", "--pool-ids", "x", "--labels", "x", "--val-labels", "x", "--output-dir", "x"]
    assert S.parse_args(required).save_total_limit == 0
    assert "save_total_limit" in S.PROVENANCE_IGNORE


def test_inference_dtype_reaches_every_gated_stage(tmp_path, monkeypatch):
    import preflight, evaluate
    assert C.inference_dtype("fp32") is torch.float32
    with pytest.raises(ValueError):
        C.inference_dtype("int8")
    qp = tmp_path / "data/questions/validation.jsonl"
    C.write_jsonl(qp, [row("q")])
    rev = {"model_revision": "a" * 40}
    cfg = {"model": "m", "generation_batch_size": 4, "label_batch_size": 8, "label_seed": 1234}
    C.write_json_atomic(tmp_path / "preflight.json", {"pass": True, "signature": preflight.signature(
        "m", "a" * 40, 4, qp, label_seed=1234, dtype="bf16")})
    P.guard_preflight(tmp_path, cfg, rev)                       # default stays bf16
    with pytest.raises(SystemExit, match="rerun preflight"):    # a bf16 pass does not vouch for fp32
        P.guard_preflight(tmp_path, {**cfg, "inference_dtype": "fp32"}, rev)
    args = L.parse_args(["--model", "m", "--splits", "pool_a", "--out-dir", "x", "--dtype", "fp32"])
    assert L.settings(args)["dtype"] == "fp32"
    loaded = {}
    import transformers
    class Loader:
        @staticmethod
        def from_pretrained(*a, **k):
            loaded.update(k)
            return SimpleNamespace(config=SimpleNamespace(), eval=lambda: "model", pad_token="p", padding_side=None)
    monkeypatch.setattr(transformers, "AutoModelForCausalLM", Loader)
    monkeypatch.setattr(transformers, "AutoTokenizer", Loader)
    monkeypatch.setattr(L.torch.cuda, "is_available", lambda: False)
    try:
        L.load_model("m", "a" * 40, False, "fp32")
    except AttributeError:
        pass                                                    # the fake model has no config after eval()
    assert loaded["dtype"] is torch.float32
    e = evaluate.parse_args(["--model", "m", "--name", "base", "--manifest", "x", "--labels", "y", "--out-root", "z", "--dtype", "fp32"])
    evaluate.load(SimpleNamespace(model="m", adapter=None, dtype=e.dtype), "a" * 40)
    assert loaded["dtype"] is torch.float32


def test_widened_fp32_matches_direct_fp32_load(tmp_path):
    gemma4 = pytest.importorskip("transformers.models.gemma4.configuration_gemma4")
    from transformers import AutoModelForCausalLM, Gemma4Config, Gemma4ForConditionalGeneration
    text = gemma4.Gemma4TextConfig(
        vocab_size=100, hidden_size=48, intermediate_size=64, num_hidden_layers=4, num_attention_heads=4,
        num_key_value_heads=1, head_dim=12, hidden_size_per_layer_input=16, vocab_size_per_layer_input=100,
        num_kv_shared_layers=2, sliding_window=16, final_logit_softcapping=30.0,
        layer_types=["sliding_attention", "full_attention"] * 2, pad_token_id=0, bos_token_id=2, eos_token_id=1)
    torch.manual_seed(0)
    Gemma4ForConditionalGeneration(Gemma4Config(text_config=text, vision_config=None, audio_config=None)).to(
        torch.bfloat16).save_pretrained(tmp_path)
    direct = AutoModelForCausalLM.from_pretrained(tmp_path, dtype=torch.float32).eval()
    widened = C.widen_to_fp32(AutoModelForCausalLM.from_pretrained(tmp_path, dtype=torch.bfloat16)).eval()
    kept = [n for n, p in widened.named_parameters() if p.dtype != torch.float32]
    assert len(kept) == 1 and "embed_tokens_per_layer" in kept[0]
    x = torch.randint(5, 100, (2, 30))
    with torch.no_grad():
        assert torch.equal(direct(input_ids=x).logits, widened(input_ids=x).logits)
