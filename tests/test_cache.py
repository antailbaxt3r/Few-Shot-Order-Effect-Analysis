import json

import numpy as np
import pytest
from conftest import CountingFactory, run_fixture

from order_effect import experiment
from order_effect.analysis import analyze_run
from order_effect.cache import CALIBRATION_ID, IncompleteRunError, ShardError, scan, validate_shard, write_shard
from order_effect.config import load_config
from order_effect.experiment import build_plan, load_score_groups
from order_effect.methods import stable_sigmoid


def _arrays(ids, z=None):
    z = np.linspace(-2, 2, len(ids) + 1) if z is None else z
    return {"query_id": np.array(ids + [CALIBRATION_ID]), "kind": np.array(["query"] * len(ids) + ["calibration"]),
            "log_odds": z, "p_positive": stable_sigmoid(z), "token_count": np.full(len(ids) + 1, 7)}


def test_write_validate_roundtrip(tmp_path):
    ids = ["v-1", "v-2", "v-3"]
    write_shard(tmp_path, "ABCD", _arrays(ids), {"fingerprint": "fp"}, ids)
    arrays = validate_shard(tmp_path, "ABCD", "fp", ids)
    assert list(arrays["query_id"]) == ids + [CALIBRATION_ID]
    assert not list(tmp_path.glob(".*partial*"))
    with pytest.raises(ShardError, match="fingerprint"):
        validate_shard(tmp_path, "ABCD", "other", ids)


@pytest.mark.parametrize("mutate,match", [
    (lambda a: a.update(query_id=np.array(["v-1", "v-1", "v-3", CALIBRATION_ID])), "duplicate"),
    (lambda a: a.update(kind=np.array(["query"] * 4)), "calibration"),
    (lambda a: a.update(log_odds=np.array([0.0, np.inf, 1.0, 0.0])), "non-finite"),
    (lambda a: a.update(p_positive=np.array([0.5, 0.5, 0.5, 0.5])), "sigmoid"),
])
def test_invalid_arrays_rejected(tmp_path, mutate, match):
    ids = ["v-1", "v-2", "v-3"]
    arrays = _arrays(ids)
    mutate(arrays)
    with pytest.raises(ShardError, match=match):
        write_shard(tmp_path, "ABCD", arrays, {"fingerprint": "fp"}, ids)


def test_resume_after_interruption_and_no_rescoring(tmp_path):
    interrupted = CountingFactory(fail_after=10)  # warmup + 9 shards, then "disconnect"
    with pytest.raises(KeyboardInterrupt):
        run_fixture(tmp_path, factory=interrupted)
    cfg, data, pins, groups = run_fixture(tmp_path, factory=(resumed := CountingFactory()))
    assert resumed.scorer.calls == 1 + 15  # warmup + only the missing shards
    again = CountingFactory()
    run_fixture(tmp_path, factory=again)
    assert again.loads == 0 and again.scorer.calls == 0  # complete shards: model never loaded
    assert len(load_score_groups(groups, data)) == 1


def test_corrupt_shard_isolated_and_recomputed(tmp_path):
    cfg, data, pins, groups = run_fixture(tmp_path)
    g = groups[0]
    path = g.folder / "ABDC.npz"
    path.write_bytes(path.read_bytes()[:-10] + b"0123456789")
    status = scan(g.folder, g.orders, g.fingerprint, g.query_ids, isolate_invalid=False)
    assert status["ABDC"].startswith("invalid: checksum")
    factory = CountingFactory()
    run_fixture(tmp_path, factory=factory)
    assert factory.scorer.calls == 1 + 1
    assert (g.folder / "invalid").exists() and any((g.folder / "invalid").iterdir())


def test_tampered_sidecar_and_orphan_files(tmp_path):
    cfg, data, pins, groups = run_fixture(tmp_path)
    g = groups[0]
    (g.folder / "ACBD.json").unlink()                      # scores without sidecar
    (g.folder / "ADBC.npz").unlink()                       # sidecar without scores
    (g.folder / ".BACD.npz.partial-stale").write_bytes(b"x")  # stale temporary file is ignored
    status = scan(g.folder, g.orders, g.fingerprint, g.query_ids, isolate_invalid=False)
    assert status["ACBD"].startswith("invalid") and status["ADBC"].startswith("invalid")
    assert status["BACD"] == "complete"


def test_missing_calibration_on_disk_is_invalid(tmp_path):
    cfg, data, pins, groups = run_fixture(tmp_path)
    g = groups[0]
    with np.load(g.folder / "ABCD.npz") as npz:
        arrays = {k: npz[k] for k in npz.files}
    keep = arrays["kind"] != "calibration"
    np.savez_compressed(g.folder / "ABCD.npz", **{k: v[keep] for k, v in arrays.items()})
    meta = json.loads((g.folder / "ABCD.json").read_text())
    from order_effect.cache import sha256_file
    meta.update(sha256=sha256_file(g.folder / "ABCD.npz"))
    (g.folder / "ABCD.json").write_text(json.dumps(meta))
    with pytest.raises(ShardError):
        validate_shard(g.folder, "ABCD", g.fingerprint, g.query_ids)


def test_stale_template_changes_keys(tmp_path, monkeypatch):
    cfg, data, pins, groups = run_fixture(tmp_path)
    monkeypatch.setattr(experiment, "TEMPLATE_ID", "a different template")
    new = build_plan(tmp_path, cfg, data, pins)
    assert new[0].fingerprint != groups[0].fingerprint
    factory = CountingFactory()
    run_inference_groups = experiment.run_inference
    run_inference_groups(tmp_path, cfg, new, factory)
    assert factory.scorer.calls == 1 + 24


def test_changed_model_revision_changes_keys(tmp_path):
    cfg, data, pins, groups = run_fixture(tmp_path)
    changed = {**pins, "models": {cfg["models"][0]: "another-revision"}}
    new = build_plan(tmp_path, cfg, data, changed)
    assert new[0].fingerprint != groups[0].fingerprint and new[0].folder != groups[0].folder


def test_harmless_plot_change_reuses_inference(tmp_path, monkeypatch):
    cfg, data, pins, groups = run_fixture(tmp_path)
    changed = {**cfg, "figure_dpi": cfg["figure_dpi"] + 50}
    assert [g.fingerprint for g in build_plan(tmp_path, changed, data, pins)] == [g.fingerprint for g in groups]
    factory = CountingFactory()
    run_fixture(tmp_path, cfg=changed, factory=factory)
    assert factory.loads == 0


def test_incomplete_analysis_rejected(tmp_path):
    cfg, data, pins, groups = run_fixture(tmp_path)
    (groups[0].folder / "DCBA.npz").unlink()
    with pytest.raises(IncompleteRunError, match="DCBA"):
        analyze_run(tmp_path, cfg, data, groups, pins)
    from order_effect.__main__ import main
    assert main(["analyze", "--profile", "fixture", "--root", str(tmp_path)]) == 2


def test_status_counts(tmp_path):
    cfg = load_config("fixture")
    assert experiment.status_report(tmp_path, cfg)["complete_shards"] == 0
    run_fixture(tmp_path)
    report = experiment.status_report(tmp_path, cfg)
    assert report["complete_shards"] == 24 and report["scores"] == 24 * 9 == report["expected_scores"]
