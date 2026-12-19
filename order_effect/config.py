"""Load configs/study.json, apply a profile's overrides, validate, and hash.

Every setting lives in one JSON file. A profile (fixture, pilot, core, full)
overrides a few keys. Hashes use canonical JSON (sorted keys, no whitespace)
so the same settings always give the same fingerprint.

Other datasets use a small config that ``extends`` study.json and adds a
``task`` (files, text column, class names, prompt field names). The base file
has no ``task``, which keeps the SST-2 fingerprints unchanged.
"""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG = REPO_ROOT / "configs" / "study.json"
PROFILES = ("fixture", "pilot", "core", "full", "deep", "wide")
REAL_PROFILES = ("pilot", "core", "full", "deep", "wide")
FINAL_PROFILES = ("core", "full", "deep", "wide")
QUERY_SPLITS = ("pilot", "development", "evaluation")
PRECISIONS = ("auto", "bfloat16", "float16", "float32")

_BASE_KEYS = {
    "dataset": str, "models": list, "data_seed": int, "demo_seeds": list,
    "bootstrap_seed": int, "pool_size": int, "development_size": int,
    "evaluation_size": int, "shots": int, "labels": list, "calibration_text": str,
    "batch_size": int, "max_prompt_tokens": int, "bootstrap_replicates": int,
    "tie_label": int, "schema_version": int, "pilot_size": int,
    "demo_min_words": int, "demo_max_words": int, "precision": str,
    "figure_dpi": int, "profiles": dict,
}
_PROFILE_KEYS = {"source", "models", "demo_sets", "query_split", "pool_size",
                 "development_size", "evaluation_size", "pilot_size",
                 "bootstrap_replicates", "batch_size", "precision", "demo_seeds"}
_TASK_KEYS = {"tag": str, "files": dict, "text_column": str, "label_names": list, "fields": list}


class ConfigError(ValueError):
    """Raised for an unknown profile or an invalid setting."""


def canonical_json(obj: Any) -> str:
    """Deterministic JSON text: sorted keys, compact separators, UTF-8 kept."""
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def fingerprint(obj: Any) -> str:
    """SHA-256 of the canonical JSON of ``obj``."""
    return sha256_text(canonical_json(obj))


def _positive_int(cfg: dict, key: str) -> None:
    value = cfg[key]
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ConfigError(f"{key} must be a positive integer, got {value!r}")


def validate(cfg: dict) -> None:
    """Raise ConfigError if the resolved configuration is inconsistent."""
    for key in ("pool_size", "development_size", "evaluation_size", "pilot_size",
                "batch_size", "max_prompt_tokens", "bootstrap_replicates",
                "demo_sets", "figure_dpi", "demo_min_words", "demo_max_words"):
        _positive_int(cfg, key)
    for key in ("pool_size", "development_size", "evaluation_size", "pilot_size"):
        if cfg[key] % 2:
            raise ConfigError(f"{key} must be even so both classes are balanced")
    if cfg["shots"] not in (4, 8, 16):
        raise ConfigError("shots must be 4, 8 or 16: the design permutes four equal same-class blocks ABCD")
    if cfg["pilot_size"] > cfg["development_size"]:
        raise ConfigError("pilot_size cannot exceed development_size")
    if cfg["demo_min_words"] > cfg["demo_max_words"]:
        raise ConfigError("demo_min_words exceeds demo_max_words")
    labels = cfg["labels"]
    if len(labels) != 2 or len(set(labels)) != 2 or not all(isinstance(x, str) and x for x in labels):
        raise ConfigError("labels must be two distinct non-empty strings")
    if cfg["tie_label"] not in (0, 1):
        raise ConfigError("tie_label must be 0 or 1")
    if cfg["tie_label"] != 0:
        raise ConfigError("this study fixes the tie rule: predict positive only when p > 0.5")
    seeds = cfg["demo_seeds"]
    if not seeds or len(set(seeds)) != len(seeds) or not all(isinstance(s, int) for s in seeds):
        raise ConfigError("demo_seeds must be distinct integers")
    if cfg["demo_sets"] > len(seeds):
        raise ConfigError(f"demo_sets={cfg['demo_sets']} but only {len(seeds)} demo_seeds")
    if not cfg["models"] or not all(isinstance(m, str) for m in cfg["models"]):
        raise ConfigError("models must be a non-empty list of names")
    if cfg["query_split"] not in QUERY_SPLITS:
        raise ConfigError(f"query_split must be one of {QUERY_SPLITS}")
    if cfg["precision"] not in PRECISIONS:
        raise ConfigError(f"precision must be one of {PRECISIONS}")
    if cfg["source"] not in ("hub", "synthetic"):
        raise ConfigError("source must be 'hub' or 'synthetic'")
    if (cfg["source"] == "synthetic") != (cfg["profile"] == "fixture"):
        raise ConfigError("only the fixture profile may (and must) use synthetic data")


def load_config(profile: str, path: Path | str | None = None, shots: int | None = None) -> dict:
    """Return the base settings merged with ``profile``'s overrides, validated.

    ``shots`` replaces the base value; with more than 4 the prompt limit grows too.
    """
    if profile not in PROFILES:
        raise ConfigError(f"unknown profile {profile!r}; choose from {PROFILES}")
    path = Path(path) if path else DEFAULT_CONFIG
    raw = json.loads(path.read_text(encoding="utf-8"))
    if "extends" in raw:
        base = path.parent / raw.pop("extends")
        raw = {**json.loads(base.read_text(encoding="utf-8")), **raw}
    task = raw.pop("task", None)
    unknown = set(raw) - set(_BASE_KEYS)
    missing = set(_BASE_KEYS) - set(raw)
    if unknown or missing:
        raise ConfigError(f"config keys: unknown={sorted(unknown)} missing={sorted(missing)}")
    for key, typ in _BASE_KEYS.items():
        if not isinstance(raw[key], typ) or (typ is int and isinstance(raw[key], bool)):
            raise ConfigError(f"{key} must be of type {typ.__name__}")
    overrides = raw["profiles"].get(profile)
    if overrides is None:
        raise ConfigError(f"profile {profile!r} missing from {path}")
    bad = set(overrides) - _PROFILE_KEYS
    if bad:
        raise ConfigError(f"profile {profile!r} has unknown keys {sorted(bad)}")
    cfg = copy.deepcopy({k: v for k, v in raw.items() if k != "profiles"})
    cfg.update({"source": "hub", "demo_sets": len(cfg["demo_seeds"]), "query_split": "evaluation"})
    cfg.update(copy.deepcopy(overrides))
    cfg["profile"] = profile
    if task is not None:
        if set(task) != set(_TASK_KEYS) or not all(isinstance(task[k], t) for k, t in _TASK_KEYS.items()):
            raise ConfigError(f"task must have exactly the keys {sorted(_TASK_KEYS)}")
        if not task["tag"].isalnum() or len(task["label_names"]) != 2 or len(task["fields"]) != 2 \
                or set(task["files"]) != {"train", "validation"}:
            raise ConfigError("task needs an alphanumeric tag, two label_names, two fields and train/validation files")
        if cfg["source"] == "synthetic":
            raise ConfigError("the fixture profile only supports the base config")
        cfg["task"] = task
    if shots is not None:
        cfg["shots"] = shots
        if shots > 4:
            cfg["max_prompt_tokens"] = max(cfg["max_prompt_tokens"], 2048)
    cfg["synthetic"] = cfg["source"] == "synthetic"
    validate(cfg)
    return cfg


def data_settings(cfg: dict) -> dict:
    """Settings that determine the sampled data (independent of profile name)."""
    keys = ("dataset", "source", "data_seed", "demo_seeds", "pool_size", "development_size",
            "evaluation_size", "pilot_size", "shots", "demo_min_words", "demo_max_words")
    settings = {k: cfg[k] for k in keys}
    if "task" in cfg:
        settings["task"] = {k: cfg["task"][k] for k in ("files", "text_column", "label_names")}
    return settings


def analysis_settings(cfg: dict) -> dict:
    """Settings that change analysis numbers. Plot styling is deliberately excluded."""
    from . import ANALYSIS_VERSION
    return {"bootstrap_seed": cfg["bootstrap_seed"], "bootstrap_replicates": cfg["bootstrap_replicates"],
            "tie_label": cfg["tie_label"], "analysis_version": ANALYSIS_VERSION}
