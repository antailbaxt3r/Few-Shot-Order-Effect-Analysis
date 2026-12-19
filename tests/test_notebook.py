import ast
import re
import subprocess
import sys
import zipfile

import pytest

from order_effect.config import REPO_ROOT
from order_effect.export import REQUIRED_SOURCE, UnsafeArchiveError, package_source, safe_extract

nbformat = pytest.importorskip("nbformat")
NOTEBOOK = REPO_ROOT / "notebooks" / "Order_Effect_Colab.ipynb"


def _code_without_magics(source: str) -> str:
    """Replace IPython line magics / shell escapes with `pass`, keeping indentation."""
    lines = []
    for line in source.splitlines():
        stripped = line.lstrip()
        lines.append(line[: len(line) - len(stripped)] + "pass" if stripped.startswith(("%", "!")) else line)
    return "\n".join(lines)


def test_notebook_schema_and_order():
    nb = nbformat.read(NOTEBOOK, as_version=4)
    nbformat.validate(nb)
    assert nb.metadata.get("accelerator") == "GPU"
    kinds = [c.cell_type for c in nb.cells]
    assert kinds[0] == "markdown" and kinds[-1] == "markdown" and kinds[1:-1] == ["code"] * (len(kinds) - 2)
    intro = nb.cells[0].source
    for phrase in ("Change runtime type", "package-source", "21,672", "43,344", "504", "replay", "HF_TOKEN"):
        assert phrase in intro
    settings = nb.cells[1].source
    assert 'PROFILE = "pilot"' in settings and "ROOT = " in settings and "SOURCE_ZIP = " in settings
    assert "drive.mount" in settings and "files.upload" in settings and 'STORAGE = "hf"' in settings
    assert "%pip install -q -r requirements.txt" in nb.cells[2].source
    assert "torch.cuda.is_available()" in nb.cells[3].source
    joined = "\n".join(c.source for c in nb.cells)
    assert not re.search(r"hf_[A-Za-z0-9]{20,}|api_key|password", joined)  # no credential values
    assert all(not c.get("outputs") for c in nb.cells if c.cell_type == "code")


def test_notebook_code_cells_compile():
    nb = nbformat.read(NOTEBOOK, as_version=4)
    for i, cell in enumerate(nb.cells):
        if cell.cell_type == "code":
            ast.parse(_code_without_magics(cell.source), filename=f"cell {i}")


def test_source_archive_contents(tmp_path):
    out = package_source(tmp_path / "order-effect-source.zip")
    names = zipfile.ZipFile(out).namelist()
    assert set(REQUIRED_SOURCE) <= set(names)
    assert "notebooks/Order_Effect_Colab.ipynb" in names and any(n.startswith("tests/test_") for n in names)
    banned = (".zip", ".npz", ".safetensors", ".bin", ".pt", ".env", ".pem", ".key")
    assert not [n for n in names if n.endswith(banned) or "/." in n or "__pycache__" in n or "private" in n]
    assert package_source(tmp_path / "again.zip").read_bytes() == out.read_bytes()  # deterministic


def test_source_archive_excludes_itself(tmp_path):
    out = package_source(REPO_ROOT / "configs" / "self-test.zip")
    try:
        assert "configs/self-test.zip" not in zipfile.ZipFile(out).namelist()
    finally:
        out.unlink()


@pytest.mark.parametrize("name", ["../evil.txt", "/abs/evil.txt", "a/../../evil.txt", "C:/evil.txt", "a\\..\\b"])
def test_path_traversal_rejected(tmp_path, name):
    bad = tmp_path / "bad.zip"
    with zipfile.ZipFile(bad, "w") as zf:
        zf.writestr(name, "x")
    with pytest.raises(UnsafeArchiveError):
        safe_extract(bad, tmp_path / "out")
    assert not (tmp_path / "evil.txt").exists()


def test_symlink_member_rejected(tmp_path):
    bad = tmp_path / "link.zip"
    info = zipfile.ZipInfo("link")
    info.external_attr = 0o120777 << 16
    with zipfile.ZipFile(bad, "w") as zf:
        zf.writestr(info, "/etc/passwd")
    with pytest.raises(UnsafeArchiveError):
        safe_extract(bad, tmp_path / "out")


def test_fixture_workflow_from_extracted_zip(tmp_path):
    src = tmp_path / "src"
    safe_extract(package_source(tmp_path / "s.zip"), src)
    root = tmp_path / "scratch-fixture"
    env = {"PATH": "/usr/bin:/bin", "MPLBACKEND": "Agg", "HOME": str(tmp_path)}
    result = subprocess.run([sys.executable, "-m", "order_effect", "run", "--profile", "fixture", "--root", str(root)],
                            cwd=src, env=env, capture_output=True, text=True)
    assert result.returncode == 0, result.stdout[-2000:] + result.stderr[-2000:]
    out = next((root / "analysis").glob("SYNTHETIC-fixture-*"))
    assert (out / "replay.zip").exists() and (out / "figures" / "05_examples.pdf").exists()
    status = subprocess.run([sys.executable, "-m", "order_effect", "status", "--profile", "fixture", "--root",
                             str(root)], cwd=src, env=env, capture_output=True, text=True, check=True)
    assert "24/24 shards complete" in status.stdout
