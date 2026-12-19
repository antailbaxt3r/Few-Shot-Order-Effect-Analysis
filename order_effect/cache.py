"""Validated score shards: one per model x demonstration set x order.

A shard is ``<ORDER>.npz`` (compressed arrays, loaded with allow_pickle=False)
plus ``<ORDER>.json`` (sidecar). Write protocol:

1. write the NPZ to a unique local temporary file, close it, re-read and validate;
2. copy it to persistent storage under a unique ``.partial-*`` name, verify the
   SHA-256, then atomically rename it into place;
3. publish the sidecar (with the checksum) last.

On restart only shards whose sidecar, checksum and contents all validate are
accepted. Anything else is moved to ``invalid/`` and recomputed. Leftover
``.partial-*`` files are ignored.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import tempfile
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from .methods import stable_sigmoid

CALIBRATION_ID = "__calibration__"
FIELDS = ("query_id", "kind", "log_odds", "p_positive", "token_count")
_KINDS = {"query_id": "U", "kind": "U", "log_odds": "f", "p_positive": "f", "token_count": "i"}


class ShardError(ValueError):
    """A shard failed validation."""


class IncompleteRunError(RuntimeError):
    """Analysis was requested before every expected shard validated."""


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _check_arrays(arrays: dict, query_ids: list[str]) -> None:
    """Raise ShardError unless ``arrays`` is a complete, consistent shard."""
    if set(arrays) != set(FIELDS):
        raise ShardError(f"fields {sorted(arrays)} != {sorted(FIELDS)}")
    n = {len(arrays[f]) for f in FIELDS}
    if len(n) != 1:
        raise ShardError("arrays have different lengths")
    for f, kind in _KINDS.items():
        if arrays[f].dtype.kind != kind:
            raise ShardError(f"{f} has dtype {arrays[f].dtype}")
    ids = [str(i) for i in arrays["query_id"]]
    kinds = [str(k) for k in arrays["kind"]]
    if len(ids) != len(set(ids)):
        raise ShardError("duplicate query IDs")
    calib = [i for i, k in zip(ids, kinds) if k == "calibration"]
    if calib != [CALIBRATION_ID]:
        raise ShardError(f"expected exactly one calibration record, found {calib}")
    if set(kinds) - {"query", "calibration"}:
        raise ShardError(f"unknown kinds {set(kinds)}")
    got = {i for i, k in zip(ids, kinds) if k == "query"}
    if got != set(query_ids):
        raise ShardError(f"query IDs differ from plan: {len(got - set(query_ids))} unexpected, "
                         f"{len(set(query_ids) - got)} missing")
    z, p = arrays["log_odds"].astype(np.float64), arrays["p_positive"].astype(np.float64)
    if not np.all(np.isfinite(z)):
        raise ShardError("non-finite log odds")
    if np.any((p < 0) | (p > 1)) or not np.all(np.isfinite(p)):
        raise ShardError("probability outside [0, 1]")
    if np.max(np.abs(stable_sigmoid(z) - p)) > 1e-9:
        raise ShardError("p_positive is not sigmoid(log_odds)")
    if np.any(arrays["token_count"] <= 0):
        raise ShardError("non-positive token counts")


def _load_npz(path: Path) -> dict:
    with np.load(path, allow_pickle=False) as npz:
        return {k: npz[k] for k in npz.files}


def write_shard(folder: Path, order: str, arrays: dict, meta: dict, query_ids: list[str]) -> Path:
    """Validate and publish one shard. Returns the NPZ path."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    _check_arrays(arrays, query_ids)
    with tempfile.TemporaryDirectory(prefix="order-effect-") as tmp:
        local = Path(tmp) / f"{order}.npz"
        np.savez_compressed(local, **arrays)
        _check_arrays(_load_npz(local), query_ids)
        digest = sha256_file(local)
        partial = folder / f".{order}.npz.partial-{uuid.uuid4().hex}"
        shutil.copyfile(local, partial)
        if sha256_file(partial) != digest:
            partial.unlink(missing_ok=True)
            raise OSError(f"checksum changed while copying {order} to {folder}")
        os.replace(partial, folder / f"{order}.npz")
    sidecar = {**meta, "order": order, "count": int(len(arrays["query_id"])), "sha256": digest,
               "completed_at": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    tmp_json = folder / f".{order}.json.partial-{uuid.uuid4().hex}"
    tmp_json.write_text(json.dumps(sidecar, indent=1, sort_keys=True), encoding="utf-8")
    os.replace(tmp_json, folder / f"{order}.json")
    return folder / f"{order}.npz"


def validate_shard(folder: Path, order: str, fingerprint: str, query_ids: list[str]) -> dict:
    """Return the shard's arrays if it is complete and matches the plan, else raise ShardError."""
    folder = Path(folder)
    npz_path, json_path = folder / f"{order}.npz", folder / f"{order}.json"
    if not json_path.exists():
        raise ShardError("no completion sidecar" + (" (scores without sidecar)" if npz_path.exists() else ""))
    if not npz_path.exists():
        raise ShardError("sidecar without scores")
    try:
        meta = json.loads(json_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as e:
        raise ShardError(f"unreadable sidecar: {e}") from e
    if meta.get("fingerprint") != fingerprint:
        raise ShardError("fingerprint mismatch (model, prompt, data or precision changed)")
    if meta.get("order") != order or meta.get("count") != len(query_ids) + 1:
        raise ShardError("sidecar order/count mismatch")
    if sha256_file(npz_path) != meta.get("sha256"):
        raise ShardError("checksum mismatch")
    try:
        arrays = _load_npz(npz_path)
    except Exception as e:  # corrupt zip, pickled object, truncated file
        raise ShardError(f"unreadable scores: {e}") from e
    _check_arrays(arrays, query_ids)
    return arrays


def shard_exists(folder: Path, order: str) -> bool:
    folder = Path(folder)
    return (folder / f"{order}.npz").exists() or (folder / f"{order}.json").exists()


def isolate(folder: Path, order: str, reason: str) -> Path:
    """Move an invalid shard's files into ``invalid/`` with the reason."""
    folder = Path(folder)
    dest = folder / "invalid" / f"{order}-{time.strftime('%Y%m%dT%H%M%S')}-{uuid.uuid4().hex[:6]}"
    dest.mkdir(parents=True)
    for suffix in (".npz", ".json"):
        src = folder / f"{order}{suffix}"
        if src.exists():
            shutil.move(str(src), dest / src.name)
    (dest / "REASON.txt").write_text(reason + "\n", encoding="utf-8")
    return dest


def scan(folder: Path, orders: list[str], fingerprint: str, query_ids: list[str],
         isolate_invalid: bool) -> dict[str, str]:
    """Status per order: 'complete', 'missing' or 'invalid: <reason>'."""
    status = {}
    for order in orders:
        if not shard_exists(folder, order):
            status[order] = "missing"
            continue
        try:
            validate_shard(folder, order, fingerprint, query_ids)
            status[order] = "complete"
        except ShardError as e:
            status[order] = f"invalid: {e}"
            if isolate_invalid:
                isolate(folder, order, str(e))
                status[order] = "missing"
    return status


def aligned_scores(arrays: dict, query_ids: list[str]) -> tuple[np.ndarray, float, np.ndarray]:
    """(query log odds ordered as ``query_ids``, calibration log odds, token counts)."""
    ids = [str(i) for i in arrays["query_id"]]
    pos = {i: k for k, i in enumerate(ids)}
    idx = np.array([pos[q] for q in query_ids])
    z = arrays["log_odds"].astype(np.float64)
    return z[idx], float(z[pos[CALIBRATION_ID]]), arrays["token_count"][idx]
