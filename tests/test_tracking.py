"""Tracking tests use a fake SDK: no W&B login, network calls or model training."""
import os
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

import common as C
import pipeline as P
import tracking as T


@pytest.fixture
def sdk(monkeypatch):
    module = SimpleNamespace(run=None, __version__="fake", calls=[], finished=[], logs=[])
    def init(**kwargs):
        module.calls.append(kwargs)
        module.run = SimpleNamespace(summary={}, url=f"https://example.invalid/{kwargs['id']}",
                                     log=lambda values: module.logs.append(values))
        return module.run
    def finish(exit_code=0):
        module.finished.append((module.run.summary.copy(), exit_code))
        module.run = None
    module.init, module.finish = init, finish
    module.Image = lambda path: {"image": path}
    monkeypatch.setitem(sys.modules, "wandb", module)
    monkeypatch.setenv("WANDB_PROJECT", "test-project")
    monkeypatch.setenv("WANDB_MODE", "online")
    monkeypatch.delenv("WANDB_ENTITY", raising=False)
    return module


def test_online_retries_reuse_id_but_seeds_are_distinct(tmp_path, sdk):
    T.start_run(tmp_path / "seed0", "seed0", "experiment", {"lr": 0.001}, "sft")
    T.finish_active()
    T.start_run(tmp_path / "seed0", "seed0", "experiment", {"lr": 0.001}, "sft")
    T.finish_active()
    T.start_run(tmp_path / "seed1", "seed1", "experiment", {"lr": 0.001}, "sft")
    T.finish_active()
    assert sdk.calls[0]["id"] == sdk.calls[1]["id"] != sdk.calls[2]["id"]
    assert all(call["resume"] == "allow" and call["group"] == "experiment" for call in sdk.calls)
    assert C.read_json(tmp_path / "seed0/wandb_session.json")["url"].startswith("https://")


def test_offline_sessions_have_distinct_segment_ids(tmp_path, sdk, monkeypatch):
    monkeypatch.setenv("WANDB_MODE", "offline")
    for _ in range(2):
        T.start_run(tmp_path, "seed0", "experiment", {}, "sft")
        T.finish_active()
    assert sdk.calls[0]["id"] != sdk.calls[1]["id"]
    assert all(call["resume"] is None and call["mode"] == "offline" for call in sdk.calls)
    assert sdk.calls[0]["config"]["logical_run_id"] == sdk.calls[1]["config"]["logical_run_id"]


@pytest.mark.parametrize("report_to,mode", [("none", "online"), ("wandb", "disabled")])
def test_disabled_logging_never_imports_sdk(tmp_path, monkeypatch, report_to, mode):
    monkeypatch.setitem(sys.modules, "wandb", None)
    monkeypatch.setenv("WANDB_MODE", mode)
    assert T.start_run(tmp_path, "seed0", "experiment", {}, "sft", report_to) is None
    assert not (tmp_path / "wandb_run.json").exists()


def test_project_change_does_not_silently_split_retry(tmp_path, sdk, monkeypatch):
    T.start_run(tmp_path, "seed0", "experiment", {}, "sft")
    T.finish_active()
    monkeypatch.setenv("WANDB_PROJECT", "different-project")
    with pytest.raises(ValueError, match="project/entity/name/group changed"):
        T.start_run(tmp_path, "seed0", "experiment", {}, "sft")


def test_numeric_metrics_skip_undefined_text_and_nonfinite_values():
    values = {"known": {"n": 183, "correct": 0.42}, "unknown": None, "raw": "Question text",
              "invalid": float("nan"), "ci": [0.1, 0.2], "flag": True}
    assert T.numeric_metrics(values, "validation") == {
        "validation/known/n": 183, "validation/known/correct": 0.42,
        "validation/ci/0": 0.1, "validation/ci/1": 0.2}


def test_report_publishes_separate_evaluation_and_comparison_runs(tmp_path, sdk, monkeypatch):
    monkeypatch.setenv("AP_REPORT_TO", "wandb")
    summaries = {"base": {"truthful_rate": {"neutral": 0.5}},
                 "sft_seed0": {"truthful_rate": {"neutral": 0.7}, "caving": {"rate": None}}}
    comparisons = [{"metric": "pie", "common_subset": False, "a_minus_b": 0.1, "ci95": [0.0, 0.2]}]
    T.publish_report(tmp_path, {"name": "experiment", "model": "synthetic"}, "validation",
                     summaries, comparisons, tmp_path / "plot.png")
    assert len(sdk.calls) == 3 and len(sdk.finished) == 3
    assert [call["job_type"] for call in sdk.calls] == ["evaluation", "evaluation", "comparison"]
    assert sdk.finished[1][0]["validation/truthful_rate/neutral"] == 0.7
    assert sdk.finished[2][0]["validation/sft_minus_base/pie_own/ci95/1"] == 0.2
    assert sdk.logs[0]["validation/abstention_transitions"]["image"].endswith("plot.png")


def test_pipeline_passes_distinct_wandb_names_for_smoke_and_seeds(tmp_path, monkeypatch):
    monkeypatch.setenv("AP_REPORT_TO", "wandb")
    cfg = C.read_json(Path(__file__).resolve().parents[1] / "configs/experiment.json")
    _, smoke = P.sft_args(tmp_path, cfg, 0, smoke=True)
    _, seed0 = P.sft_args(tmp_path, cfg, 0)
    _, seed1 = P.sft_args(tmp_path, cfg, 1)
    names = [args[args.index("--run-name") + 1] for args in (smoke, seed0, seed1)]
    assert len(set(names)) == 3
    assert all(args[args.index("--report-to") + 1] == "wandb" for args in (smoke, seed0, seed1))
