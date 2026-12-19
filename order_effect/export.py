"""Source archive, replay bundle, offline replay and final export."""
from __future__ import annotations

import hashlib
import json
import shutil
import stat
import tempfile
import zipfile
from pathlib import Path, PurePosixPath

import numpy as np

from .cache import sha256_file
from .config import REPO_ROOT

SOURCE_ALLOWLIST = ["README.md", "EXPERIMENTS.md", "requirements.txt", "pyproject.toml", ".gitignore", "configs/*.json",
                    "order_effect/*.py", "notebooks/*.ipynb", "tests/*.py"]
REQUIRED_SOURCE = ["README.md", "requirements.txt", "pyproject.toml", "configs/study.json",
                   "order_effect/__main__.py", "notebooks/Order_Effect_Colab.ipynb", "tests/conftest.py"]
BUNDLE_FORMAT = "order-effect-replay-v1"
FIGURE_NAMES = ["01_orders", "02_position", "03_cost", "04_stability", "05_examples"]
_FIXED_TIME = (1980, 1, 1, 0, 0, 0)


class UnsafeArchiveError(ValueError):
    """An archive member would escape the extraction directory."""


def source_hash(repo: Path = REPO_ROOT) -> str:
    """SHA-256 over the package code and configuration (path + bytes)."""
    h = hashlib.sha256()
    for path in sorted([*Path(repo).glob("order_effect/*.py"), *Path(repo).glob("configs/*.json")]):
        h.update(path.relative_to(repo).as_posix().encode() + b"\0" + path.read_bytes() + b"\0")
    return h.hexdigest()


def _write_zip(dest: Path, files: dict[str, Path]) -> None:
    """Deterministic ZIP: sorted names, fixed timestamps and permissions."""
    with zipfile.ZipFile(dest, "w", zipfile.ZIP_DEFLATED) as zf:
        for name in sorted(files):
            info = zipfile.ZipInfo(name, date_time=_FIXED_TIME)
            info.external_attr = 0o644 << 16
            info.compress_type = zipfile.ZIP_DEFLATED
            zf.writestr(info, files[name].read_bytes())


def package_source(output: Path, repo: Path = REPO_ROOT) -> Path:
    """Zip the allowlisted source files. The archive never includes itself."""
    output = Path(output).resolve()
    if output.suffix != ".zip":
        raise ValueError("--output must end in .zip")
    files = {}
    for pattern in SOURCE_ALLOWLIST:
        for path in sorted(Path(repo).glob(pattern)):
            rel = path.relative_to(repo).as_posix()
            hidden = path.name.startswith(".") and rel != pattern  # e.g. macOS ._* files; .gitignore is listed by name
            if path.is_file() and path.resolve() != output and not hidden:
                files[rel] = path
    missing = [f for f in REQUIRED_SOURCE if f not in files]
    if missing:
        raise FileNotFoundError(f"source archive would miss required files: {missing}")
    output.parent.mkdir(parents=True, exist_ok=True)
    _write_zip(output, files)
    return output


def safe_extract(archive: Path, dest: Path) -> list[str]:
    """Extract after rejecting absolute paths, '..', backslashes and symlinks."""
    dest = Path(dest).resolve()
    with zipfile.ZipFile(archive) as zf:
        names = []
        for info in zf.infolist():
            name = info.filename
            parts = PurePosixPath(name).parts
            if (name.startswith(("/", "\\")) or "\\" in name or ".." in parts or (parts and ":" in parts[0])
                    or stat.S_ISLNK(info.external_attr >> 16)):
                raise UnsafeArchiveError(f"unsafe archive member {name!r}")
            target = (dest / name).resolve()
            if dest != target and dest not in target.parents:
                raise UnsafeArchiveError(f"archive member escapes destination: {name!r}")
            names.append(name)
        dest.mkdir(parents=True, exist_ok=True)
        zf.extractall(dest)
    return names


def write_sums(folder: Path, names: list[str]) -> None:
    (Path(folder) / "SHA256SUMS").write_text(
        "".join(f"{sha256_file(Path(folder) / n)}  {n}\n" for n in sorted(names)), encoding="utf-8")


def verify_sums(folder: Path) -> None:
    """Raise ValueError unless every file listed in SHA256SUMS matches."""
    folder = Path(folder)
    sums = folder / "SHA256SUMS"
    if not sums.exists():
        raise ValueError(f"{folder} has no SHA256SUMS")
    for line in sums.read_text(encoding="utf-8").splitlines():
        digest, name = line.split("  ", 1)
        path = folder / name
        if not path.is_file() or sha256_file(path) != digest:
            raise ValueError(f"checksum failure for {name} in {folder}")


def build_replay_bundle(path: Path, groups: list[dict], settings: dict, scope: dict, analysis_dir: Path,
                        figure_dpi: int) -> Path:
    """Compact scores, truth, metadata, version lock and checksums. No review text."""
    from .experiment import environment_report

    query_ids = list(groups[0]["query_ids"])
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        arrays = {"query_ids": np.array(query_ids)}
        for k, g in enumerate(groups):
            if list(g["query_ids"]) != query_ids:
                raise ValueError("all groups must share the same query IDs")
            arrays[f"g{k}_Z"] = np.asarray(g["Z"], np.float64)
            arrays[f"g{k}_b"] = np.asarray(g["b"], np.float64)
        np.savez_compressed(tmp / "scores.npz", **arrays)
        y = np.asarray(groups[0]["y"])
        (tmp / "truth.csv").write_text("query_id,label\n" + "".join(f"{q},{int(v)}\n" for q, v in zip(query_ids, y)),
                                       encoding="utf-8")
        meta = [{k: g[k] for k in ("model", "model_revision", "precision", "demo_seed", "demo_index", "demos",
                                   "fingerprint")} for g in groups]
        (tmp / "groups.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
        (tmp / "config.json").write_text(json.dumps({"format": BUNDLE_FORMAT, "settings": settings, "scope": scope,
                                                     "figure_dpi": figure_dpi}, indent=1), encoding="utf-8")
        shutil.copyfile(Path(analysis_dir) / "manifest.json", tmp / "manifest.json")
        (tmp / "versions.txt").write_text(environment_report(), encoding="utf-8")
        (tmp / "schema.json").write_text(json.dumps({
            "scores.npz": {"query_ids": "[N] review IDs '<split>-<idx>'",
                           "g{k}_Z": "[24, N] log p(' positive') - log p(' negative'); row = order in "
                                     "itertools.permutations('ABCD') order",
                           "g{k}_b": "[24] log odds of the content-free query per order"},
            "truth.csv": "query_id,label (0 negative, 1 positive)",
            "groups.json": "group k metadata: model, revision, precision, demo seed and demo IDs/hashes",
        }, indent=1), encoding="utf-8")
        (tmp / "README.txt").write_text(
            f"Order Effect replay bundle ({scope['label']}).\nRegenerate every table and figure on CPU:\n"
            "  python -m order_effect replay --bundle replay.zip --output ./recreated\n", encoding="utf-8")
        names = [p.name for p in tmp.iterdir()]
        write_sums(tmp, names)
        _write_zip(Path(path), {n: tmp / n for n in names + ["SHA256SUMS"]})
    return Path(path)


def load_bundle(folder: Path) -> tuple[list[dict], dict, dict]:
    """Groups (with Z, b, y), bundle config and run manifest from an extracted bundle."""
    folder = Path(folder)
    verify_sums(folder)
    config = json.loads((folder / "config.json").read_text(encoding="utf-8"))
    if config.get("format") != BUNDLE_FORMAT:
        raise ValueError(f"unsupported bundle format {config.get('format')!r}")
    with np.load(folder / "scores.npz", allow_pickle=False) as npz:
        arrays = {k: npz[k] for k in npz.files}
    query_ids = [str(q) for q in arrays["query_ids"]]
    truth = dict(line.split(",") for line in (folder / "truth.csv").read_text(encoding="utf-8").splitlines()[1:])
    y = np.array([int(truth[q]) for q in query_ids])
    meta = json.loads((folder / "groups.json").read_text(encoding="utf-8"))
    groups = [{**m, "query_ids": query_ids, "y": y, "Z": arrays[f"g{k}_Z"], "b": arrays[f"g{k}_b"]}
              for k, m in enumerate(meta)]
    manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    return groups, config, manifest


def replay(bundle: Path, output: Path) -> Path:
    """Regenerate all tables and figures from a bundle: no GPU, model or dataset access."""
    from .analysis import write_analysis, write_checksums

    with tempfile.TemporaryDirectory() as tmp:
        safe_extract(bundle, tmp)
        groups, config, manifest = load_bundle(Path(tmp))
    manifest = {k: v for k, v in manifest.items() if k not in ("scope", "analysis_settings", "created_at")}
    manifest["replayed_from_sha256"] = sha256_file(Path(bundle))
    write_analysis(Path(output), groups, config["settings"], config["scope"], manifest, config["figure_dpi"])
    write_checksums(Path(output))
    return Path(output)


def export_final(analysis_dir: Path, dest_root: Path) -> Path:
    """Copy a complete, verified core/full analysis into exports/ and zip it for download."""
    analysis_dir = Path(analysis_dir)
    verify_sums(analysis_dir)
    manifest = json.loads((analysis_dir / "manifest.json").read_text(encoding="utf-8"))
    scope = manifest["scope"]
    if scope["synthetic"] or not scope["final"]:
        raise ValueError(f"refusing to export {scope['label']} results as final")
    completeness = json.loads((analysis_dir / "completeness.json").read_text(encoding="utf-8"))
    if not completeness.get("complete"):
        raise ValueError("analysis is incomplete")
    dest = Path(dest_root) / analysis_dir.name
    if dest.exists():
        shutil.rmtree(dest)
    shutil.copytree(analysis_dir, dest, ignore=shutil.ignore_patterns("private"))
    archive = Path(dest_root) / f"order-effect-results-{scope['prefix']}{scope['profile']}.zip"
    _write_zip(archive, {p.relative_to(dest).as_posix(): p for p in sorted(dest.rglob("*")) if p.is_file()})
    return archive
