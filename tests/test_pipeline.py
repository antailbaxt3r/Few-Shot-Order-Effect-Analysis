import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from order_effect.__main__ import main
from order_effect.config import REPO_ROOT, load_config
from order_effect.data import data_fingerprint
from order_effect.export import FIGURE_NAMES, export_final, replay, verify_sums

TABLES = ["per_order", "per_set", "summary", "paired_effects", "position", "endpoints", "failures", "example_probs"]


def _analysis_dir(root: Path) -> Path:
    dirs = list((root / "analysis").iterdir())
    assert len(dirs) == 1
    return dirs[0]


@pytest.fixture(scope="module")
def two_runs(tmp_path_factory):
    roots = [tmp_path_factory.mktemp(f"run{i}") for i in range(2)]
    for root in roots:
        assert main(["run", "--profile", "fixture", "--root", str(root)]) == 0
    return roots


def _assert_tables_close(a: Path, b: Path, tol: float = 1e-9):
    for name in TABLES:
        x, y = pd.read_csv(a / f"{name}.csv"), pd.read_csv(b / f"{name}.csv")
        assert list(x.columns) == list(y.columns), name
        assert len(x) == len(y), name
        for col in x.columns:
            if pd.api.types.is_numeric_dtype(x[col]):
                assert np.allclose(x[col], y[col], atol=tol, equal_nan=True), (name, col)
            else:
                assert (x[col].astype(str) == y[col].astype(str)).all(), (name, col)


def test_fixture_runs_are_reproducible(two_runs):
    a, b = (_analysis_dir(r) for r in two_runs)
    assert a.name == b.name
    _assert_tables_close(a / "tables", b / "tables", tol=0)
    verify_sums(a)


def test_fixture_outputs_labelled_synthetic(two_runs):
    out = _analysis_dir(two_runs[0])
    assert out.name.startswith("SYNTHETIC-fixture-")
    for name in TABLES:
        assert set(pd.read_csv(out / "tables" / f"{name}.csv").scope) == {"SYNTHETIC fixture"}
    assert "SYNTHETIC" in (out / "findings.md").read_text()
    assert "SYNTHETIC" in (out / "report_tables" / "main.tex").read_text()
    manifest = json.loads((out / "manifest.json").read_text())
    assert manifest["scope"]["synthetic"] and not manifest["scope"]["final"]


def test_fixture_data_isolated_from_real():
    fixture, core = load_config("fixture"), load_config("core")
    assert data_fingerprint(fixture, "synthetic-v1") != data_fingerprint(core, "synthetic-v1")


def test_synthetic_final_export_rejected(two_runs, tmp_path):
    with pytest.raises(ValueError, match="SYNTHETIC"):
        export_final(_analysis_dir(two_runs[0]), tmp_path)
    assert main(["export", "--profile", "fixture", "--root", str(two_runs[0])]) == 2
    assert not (two_runs[0] / "exports").exists()


def test_expected_plots_readable(two_runs):
    import matplotlib.image as mpimg

    figs = _analysis_dir(two_runs[0]) / "figures"
    for name in FIGURE_NAMES:
        img = mpimg.imread(figs / f"{name}.png")
        assert img.ndim == 3 and img.shape[0] > 400 and img.shape[1] > 800
        assert (figs / f"{name}.pdf").read_bytes()[:5] == b"%PDF-"


def test_replay_offline_matches(two_runs, tmp_path):
    out = _analysis_dir(two_runs[0])
    code = f"""
import socket, sys
def blocked(*a, **k): raise RuntimeError("network access during replay")
socket.socket.connect = blocked
socket.create_connection = blocked
from order_effect.export import replay
replay({str(out / 'replay.zip')!r}, {str(tmp_path / 'recreated')!r})
heavy = [m for m in ("torch", "transformers", "datasets", "huggingface_hub") if m in sys.modules]
assert not heavy, heavy
"""
    env = {"PATH": "/usr/bin:/bin", "HF_HUB_OFFLINE": "1", "PYTHONPATH": str(REPO_ROOT), "MPLBACKEND": "Agg"}
    subprocess.run([sys.executable, "-c", code], check=True, cwd=tmp_path, env=env)
    _assert_tables_close(out / "tables", tmp_path / "recreated" / "tables")
    verify_sums(tmp_path / "recreated")
    for name in FIGURE_NAMES:
        assert (tmp_path / "recreated" / "figures" / f"{name}.png").exists()
    assert not (tmp_path / "recreated" / "private").exists()


def test_replay_bundle_has_no_text(two_runs, tmp_path):
    import zipfile

    out = _analysis_dir(two_runs[0])
    texts = json.loads(next((two_runs[0] / "data").glob("*/private_text.json")).read_text())
    with zipfile.ZipFile(out / "replay.zip") as zf:
        blob = b"".join(zf.read(n) for n in zf.namelist())
        assert "SHA256SUMS" in zf.namelist() and "scores.npz" in zf.namelist()
    assert not any(t.encode() in blob for t in texts.values() if len(t) > 20)


def test_replay_rejects_tampered_bundle(two_runs, tmp_path):
    import zipfile

    src = _analysis_dir(two_runs[0]) / "replay.zip"
    bad = tmp_path / "bad.zip"
    with zipfile.ZipFile(src) as zin, zipfile.ZipFile(bad, "w") as zout:
        for n in zin.namelist():
            data = zin.read(n)
            zout.writestr(n, data.replace(b"1", b"0") if n == "truth.csv" else data)
    with pytest.raises(ValueError, match="checksum"):
        replay(bad, tmp_path / "out")


def test_cli_validation(tmp_path):
    with pytest.raises(SystemExit):
        main(["run", "--profile", "nonsense", "--root", str(tmp_path)])
    f = tmp_path / "file"
    f.write_text("x")
    with pytest.raises(SystemExit):
        main(["status", "--profile", "fixture", "--root", str(f)])
    with pytest.raises(SystemExit):
        main(["package-source", "--output", str(tmp_path / "x.tar")])


def test_final_export_mechanics(two_runs, tmp_path):
    """Promote a copy of the fixture analysis to final scope only to exercise the export path."""
    import shutil
    import zipfile

    from order_effect.analysis import write_checksums

    src = tmp_path / "core-copy"
    shutil.copytree(_analysis_dir(two_runs[0]), src)
    manifest = json.loads((src / "manifest.json").read_text())
    manifest["scope"].update(synthetic=False, final=True, label="core", profile="core")
    (src / "manifest.json").write_text(json.dumps(manifest))
    write_checksums(src)
    archive = export_final(src, tmp_path / "exports")
    names = zipfile.ZipFile(archive).namelist()
    assert "replay.zip" in names and "SHA256SUMS" in names and "report_tables/numbers.tex" in names
    assert not [n for n in names if n.startswith("private/")]
    results = tmp_path / "results"
    zipfile.ZipFile(archive).extractall(results)
    verify_sums(results)


def test_hub_sync_pull_throttled_push_and_privacy(tmp_path, monkeypatch, capsys):
    """Hugging Face calls are mocked at the network boundary."""
    import huggingface_hub

    calls = []

    class FakeApi:
        def __init__(self, token=None):
            self.token = token

        def create_repo(self, repo_id, **kw):
            calls.append(("create", repo_id, kw["private"]))

        def repo_info(self, repo_id, **kw):
            return type("Info", (), {"private": True})()

        def upload_folder(self, **kw):
            calls.append(("push", kw["commit_message"], tuple(kw["ignore_patterns"])))

    monkeypatch.setattr(huggingface_hub, "HfApi", FakeApi)
    monkeypatch.setattr(huggingface_hub, "snapshot_download", lambda *a, **k: calls.append(
        ("shards", k["allow_patterns"]) if "allow_patterns" in k else ("pull", k["ignore_patterns"])))
    assert main(["run", "--profile", "fixture", "--root", str(tmp_path), "--hub-repo", "someone/runs"]) == 0
    kinds = [c[0] for c in calls]
    assert kinds[:4] == ["create", "pull", "shards", "push"] and calls[0][2] is True  # private repo
    assert "shards/**" in calls[1][1] and len(calls[2][1]) == 1  # only this run's shard folder is fetched
    assert kinds.count("push") == 2  # one throttled push during scoring + the final push
    assert calls[-1][1] == "run --profile fixture" and "**/invalid/**" in calls[-1][2]
    capsys.readouterr()
    status = ["status", "--profile", "fixture", "--root", str(tmp_path), "--hub-repo", "someone/runs", "--json"]
    assert main(status) == 0
    assert json.loads(capsys.readouterr().out)["complete_shards"] == 24  # pull messages stay off stdout
    assert [c[0] for c in calls].count("shards") == 1  # complete locally, so not fetched again

    class PublicApi(FakeApi):
        def repo_info(self, repo_id, **kw):
            return type("Info", (), {"private": False})()

    monkeypatch.setattr(huggingface_hub, "HfApi", PublicApi)
    with pytest.raises(RuntimeError, match="public"):
        main(["status", "--profile", "fixture", "--root", str(tmp_path), "--hub-repo", "someone/runs"])
