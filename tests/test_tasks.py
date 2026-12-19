"""Extra dataset configs: prompts, isolation from SST-2, loading and output naming."""
import json

import pytest

from order_effect.analysis import scope_for
from order_effect.config import REPO_ROOT, ConfigError, data_settings, load_config
from order_effect.data import data_fingerprint, fetch, prepare_data, sample, synthetic_records
from order_effect.prompts import LETTER_CLASS, ORDERS, demos_in_order, prompt_format, render

TASKS = ("cola", "subj", "irony", "sst2w1", "sst2w2")


def _cfg(tag, profile="full"):
    return load_config(profile, REPO_ROOT / "configs" / f"{tag}.json")


def test_base_config_is_unchanged_by_tasks():
    """Guards the published SST-2 shard and data keys."""
    cfg = load_config("full")
    assert "task" not in cfg and prompt_format(cfg) == {}
    assert data_fingerprint(cfg, "REV").startswith("15c0714df3c999e0")
    assert scope_for("full") == {"profile": "full", "label": "full", "prefix": "", "synthetic": False, "final": True}


@pytest.mark.parametrize("tag", TASKS)
def test_task_shares_design_but_not_keys(tag):
    cfg, base = _cfg(tag), load_config("full")
    changed = {k for k in cfg if cfg[k] != base.get(k)}
    assert changed <= {"dataset", "labels", "task"}  # same models, seeds, sizes, precision, bootstrap
    assert data_fingerprint(cfg, "REV") != data_fingerprint(base, "REV")
    scope = scope_for("full", cfg["task"])
    assert scope["prefix"] == f"{tag}-" and scope["final"]
    assert scope_for("core", cfg["task"], 8)["prefix"] == f"{tag}-8shot-"


def test_task_prompt():
    assert render([("a b", 0), ("c d", 1)], "q", **prompt_format(_cfg("cola"))) == (
        "Sentence: a b\nAcceptability: unacceptable\n\nSentence: c d\nAcceptability: acceptable\n\n"
        "Sentence: q\nAcceptability:")


def test_fixture_rejects_task_and_bad_task(tmp_path):
    with pytest.raises(ConfigError, match="fixture"):
        _cfg("cola", "fixture")
    raw = json.loads((REPO_ROOT / "configs" / "cola.json").read_text())
    raw["extends"] = str(REPO_ROOT / "configs" / "study.json")
    del raw["task"]["files"]
    (tmp_path / "bad.json").write_text(json.dumps(raw))
    with pytest.raises(ConfigError, match="task"):
        load_config("full", tmp_path / "bad.json")


def _fake_loader(monkeypatch, names):
    datasets = pytest.importorskip("datasets")
    rows = {"text": ["x y", "z w"], "label": [1, 0], "label_text": [names[1], names[0]]}
    ds = datasets.Dataset.from_dict(rows)
    monkeypatch.setattr(datasets, "load_dataset", lambda *a, **k: {"train": ds, "validation": ds})


def test_fetch_without_idx_or_classlabel(monkeypatch):
    _fake_loader(monkeypatch, ["objective", "subjective"])
    records = fetch(_cfg("subj"), "REV")
    assert [r["id"] for r in records] == ["train-0", "train-1", "validation-0", "validation-1"]
    assert [r["label"] for r in records[:2]] == [1, 0]


def test_fetch_rejects_swapped_labels(monkeypatch):
    _fake_loader(monkeypatch, ["subjective", "objective"])
    with pytest.raises(ValueError, match="label names"):
        fetch(_cfg("subj"), "REV")


def test_deep_profile_keeps_the_study_sets_and_reviews():
    records = synthetic_records()
    small = {"pool_size": 60, "development_size": 8, "evaluation_size": 8, "pilot_size": 4}
    core = sample(records, {**data_settings(load_config("core")), **small})
    deep = sample(records, {**data_settings(load_config("deep")), **small})
    assert len(deep["demo_sets"]) == 10 and deep["demo_sets"][:3] == core["demo_sets"]
    assert deep["splits"] == core["splits"]


@pytest.mark.parametrize("shots", [8, 16])
def test_more_shots_nest_and_reverse_exactly(tmp_path, shots):
    pool = {"pool_size": 60}  # the fixture's default pool is too small for three 16-shot sets
    cfg = load_config("fixture", shots=shots) | pool
    base = prepare_data(tmp_path, load_config("fixture") | pool, "synthetic-v1").demo_set(0)
    demo_set = prepare_data(tmp_path, cfg, "synthetic-v1").demo_set(0)
    assert {L: demo_set["demos"][L]["id"] for L in "ABCD"} == {L: base["demos"][L]["id"] for L in "ABCD"}
    for order in ORDERS:
        demos = demos_in_order(demo_set, order)
        assert len(demos) == shots == len({d["id"] for d in demo_set["demos"].values()})
        assert demos[::-1] == demos_in_order(demo_set, order[::-1])
        assert [y for _, y in demos] == [LETTER_CLASS[c] for c in order for _ in range(shots // 4)]


def test_shots_run_is_separate_and_invalid_counts_rejected(tmp_path):
    from conftest import run_fixture

    a = run_fixture(tmp_path)[3]
    b = run_fixture(tmp_path, load_config("fixture", shots=8))[3]
    assert {g.fingerprint for g in a}.isdisjoint(g.fingerprint for g in b)
    with pytest.raises(ConfigError, match="shots"):
        load_config("core", shots=6)
