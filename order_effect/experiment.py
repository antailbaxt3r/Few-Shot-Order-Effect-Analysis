"""Pins, the deterministic work plan, inference with progress and resource logs.

Persistent layout under ROOT (keys never include the profile name, so the
1.5B shards produced by ``core`` are reused by ``full``):

    pins.json                 Hub commit hashes and the precision chosen on first run
    data/<data fp>/           public.json, private_text.json, truth.csv
    shards/<group fp>/        group.json, <ORDER>.npz, <ORDER>.json, invalid/
    logs/timing.csv           one row per shard written
    logs/environment-*.txt    package versions and hardware per run
    analysis/<scope>-<fp>/    tables, figures, report tables, replay.zip
"""
from __future__ import annotations

import csv
import json
import platform
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from . import SCORER_VERSION, __version__
from .cache import CALIBRATION_ID, IncompleteRunError, aligned_scores, scan, validate_shard, write_shard
from .config import fingerprint
from .data import SYNTHETIC_REVISION, Data, prepare_data
from .methods import stable_sigmoid
from .prompts import ORDERS, TEMPLATE_ID, demos_in_order, prompt_format, render
from .scoring import FIXTURE_MODEL, FixtureScorer

TIMING_FIELDS = ["timestamp", "model", "precision", "demo_seed", "order", "fingerprint", "n_prompts",
                 "elapsed_s", "prompts_per_s", "prompt_tokens", "tokens_per_s", "max_vram_gb", "retries",
                 "batch_size", "gpu", "self_check_max_abs_dp"]


def log(msg: str) -> None:
    print(msg, flush=True)


def load_pins(root: Path) -> dict:
    path = Path(root) / "pins.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {"dataset": {}, "models": {}}


def save_pins(root: Path, pins: dict) -> None:
    Path(root).mkdir(parents=True, exist_ok=True)
    tmp = Path(root) / "pins.json.tmp"
    tmp.write_text(json.dumps(pins, indent=1, sort_keys=True), encoding="utf-8")
    tmp.replace(Path(root) / "pins.json")


def ensure_pins(root: Path, cfg: dict, resolve_precision_now: bool) -> dict:
    """Resolve Hub commit hashes once and reuse them. Pin precision on first real run."""
    pins = load_pins(root)
    if cfg["synthetic"]:
        pins["dataset"]["synthetic"] = SYNTHETIC_REVISION
        pins["models"][FIXTURE_MODEL] = FixtureScorer.revision
    else:
        from huggingface_hub import HfApi  # lazy: network boundary

        api = HfApi()
        if cfg["dataset"] not in pins["dataset"]:
            pins["dataset"][cfg["dataset"]] = api.dataset_info(cfg["dataset"]).sha
        for model in cfg["models"]:
            if model not in pins["models"]:
                pins["models"][model] = api.model_info(model).sha
        if resolve_precision_now:
            from .scoring import resolve_precision

            if cfg["precision"] != "auto":
                pins["precision"] = resolve_precision(cfg["precision"])
            elif "precision" not in pins:
                pins["precision"] = resolve_precision("auto")
            else:
                resolve_precision(pins["precision"])  # raises if this GPU cannot run it
    save_pins(root, pins)
    return pins


def dataset_revision(cfg: dict, pins: dict) -> str | None:
    return pins["dataset"].get("synthetic" if cfg["synthetic"] else cfg["dataset"])


def run_precision(cfg: dict, pins: dict) -> str | None:
    if cfg["synthetic"]:
        return FixtureScorer.precision
    return cfg["precision"] if cfg["precision"] != "auto" else pins.get("precision")


@dataclass
class Group:
    """All 24 orders for one model and one demonstration set."""
    model: str
    model_revision: str
    precision: str
    demo_index: int
    demo_set: dict
    query_split: str
    queries: list[tuple[str, str]]
    fingerprint: str
    folder: Path
    orders: list[str] = field(default_factory=lambda: list(ORDERS))

    @property
    def query_ids(self) -> list[str]:
        return [q for q, _ in self.queries]

    @property
    def seed(self) -> int:
        return self.demo_set["seed"]

    def describe(self) -> dict:
        return {"fingerprint": self.fingerprint, "model": self.model, "model_revision": self.model_revision,
                "precision": self.precision, "demo_seed": self.seed, "demo_index": self.demo_index,
                "query_split": self.query_split, "n_queries": len(self.queries),
                "demos": {L: {k: v[k] for k in ("id", "label", "text_sha256")}
                          for L, v in self.demo_set["demos"].items()}}


def inference_fingerprint(cfg: dict, data: Data, model: str, revision: str, precision: str,
                          demo_set: dict, split: str) -> str:
    """Everything that can change a stored score; nothing that cannot."""
    p = data.public
    template = TEMPLATE_ID + (f"|fields={cfg['task']['fields']}" if "task" in cfg else "")
    if cfg["shots"] != 4:
        template += f"|shots={cfg['shots']},mirrored blocks"
    return fingerprint({
        "schema_version": cfg["schema_version"], "scorer_version": SCORER_VERSION,
        "model": model, "model_revision": revision, "tokenizer_revision": revision, "precision": precision,
        "template": template, "labels": cfg["labels"], "calibration_text": cfg["calibration_text"],
        "dataset": p["dataset"], "dataset_revision": p["dataset_revision"], "query_split": split,
        "queries": [[q, p["text_sha256"][q]] for q in p["splits"][split]],
        "demos": {L: [v["id"], v["label"], v["text_sha256"]] for L, v in demo_set["demos"].items()},
    })


def build_plan(root: Path, cfg: dict, data: Data, pins: dict) -> list[Group]:
    precision = run_precision(cfg, pins)
    if precision is None:
        raise RuntimeError("precision is not pinned yet: run inference on a GPU first")
    split = cfg["query_split"]
    queries = data.queries(split)
    groups = []
    for model in cfg["models"]:
        revision = pins["models"][model]
        for k in range(cfg["demo_sets"]):
            demo_set = data.demo_set(k)
            fp = inference_fingerprint(cfg, data, model, revision, precision, demo_set, split)
            groups.append(Group(model, revision, precision, k, demo_set, split, queries, fp,
                                Path(root) / "shards" / fp[:20]))
    return groups


def prepare(root: Path, cfg: dict, resolve_precision_now: bool = False) -> tuple[Data, dict]:
    """Pins plus prepared data (downloads on first use)."""
    pins = ensure_pins(root, cfg, resolve_precision_now)
    return prepare_data(root, cfg, dataset_revision(cfg, pins)), pins


def prompts_for(group: Group, order: str, cfg: dict) -> tuple[list[str], list[str]]:
    """Prompts for one order: every query, then the content-free calibration query.
    The same demonstration permutation is used for every review."""
    demos = demos_in_order(group.demo_set, order)
    fmt = prompt_format(cfg)
    prompts = [render(demos, text, **fmt) for text in [t for _, t in group.queries] + [cfg["calibration_text"]]]
    return prompts, group.query_ids + [CALIBRATION_ID]


def environment_report(extra: dict | None = None) -> str:
    """Package versions and hardware (no secrets, no personal paths)."""
    import importlib

    lines = [f"order_effect {__version__}", f"python {sys.version.split()[0]}", f"platform {platform.platform()}"]
    for name in ("numpy", "pandas", "matplotlib", "torch", "transformers", "datasets",
                 "huggingface_hub", "safetensors", "tokenizers"):
        try:
            lines.append(f"{name} {importlib.import_module(name).__version__}")
        except Exception:
            lines.append(f"{name} not installed")
    for k, v in (extra or {}).items():
        lines.append(f"{k} {v}")
    return "\n".join(lines) + "\n"


def _append_timing(root: Path, row: dict) -> None:
    path = Path(root) / "logs" / "timing.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    new = not path.exists()
    with open(path, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=TIMING_FIELDS)
        if new:
            writer.writeheader()
        writer.writerow(row)


def default_scorer_factory(cfg: dict) -> Callable:
    def factory(model: str, revision: str, precision: str):
        if model == FIXTURE_MODEL:
            return FixtureScorer()
        from .scoring import CausalLMScorer

        return CausalLMScorer.from_pretrained(model, revision, cfg["labels"], cfg["batch_size"],
                                              cfg["max_prompt_tokens"], precision)
    return factory


def run_inference(root: Path, cfg: dict, groups: list[Group], scorer_factory: Callable | None = None,
                  after_shard: Callable[[], object] | None = None) -> None:
    """Score every missing shard, one model loaded at a time. Complete shards are never rescored."""
    scorer_factory = scorer_factory or default_scorer_factory(cfg)
    todo = []
    for g in groups:
        g.folder.mkdir(parents=True, exist_ok=True)
        (g.folder / "group.json").write_text(json.dumps(g.describe(), indent=1), encoding="utf-8")
        status = scan(g.folder, g.orders, g.fingerprint, g.query_ids, isolate_invalid=True)
        todo += [(g, o) for o in g.orders if status[o] != "complete"]
    total = 24 * len(groups)
    done = total - len(todo)
    log(f"shards complete: {done}/{total}; to score: {len(todo)}")
    gpu = _gpu_name()
    env_extra = {"gpu": gpu}
    logs = Path(root) / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%dT%H%M%S")
    (logs / f"environment-{stamp}.txt").write_text(environment_report(env_extra), encoding="utf-8")

    seconds: list[float] = []
    for model in dict.fromkeys(g.model for g, _ in todo):
        work = [(g, o) for g, o in todo if g.model == model]
        g0 = work[0][0]
        log(f"loading {model} @ {g0.model_revision[:12]} ({g0.precision})")
        scorer = scorer_factory(model, g0.model_revision, g0.precision)
        try:
            warm_prompts, warm_ids = prompts_for(g0, work[0][1], cfg)
            scorer.score(warm_prompts[:2], warm_ids[:2])  # warmup, not timed
            for g, order in work:
                prompts, ids = prompts_for(g, order, cfg)
                _reset_peak()
                scorer.sync()
                t0 = time.perf_counter()
                log_odds, tokens = scorer.score(prompts, ids)
                scorer.sync()
                elapsed = time.perf_counter() - t0
                discrepancy = scorer.self_check(prompts, ids, log_odds)
                if discrepancy > 0.05:
                    raise RuntimeError(f"batched vs unpadded probability differ by {discrepancy:.4f} "
                                       f"for {model} seed {g.seed} order {order}: padding bug suspected")
                if discrepancy > 0.01:
                    log(f"  warning: batched vs unpadded |dp| = {discrepancy:.4f} (low precision)")
                arrays = {"query_id": np.array(ids), "kind": np.array(["query"] * (len(ids) - 1) + ["calibration"]),
                          "log_odds": log_odds, "p_positive": stable_sigmoid(log_odds), "token_count": tokens}
                meta = {"fingerprint": g.fingerprint, "model": model, "model_revision": g.model_revision,
                        "precision": g.precision, "demo_seed": g.seed, "query_split": g.query_split,
                        "elapsed_s": round(elapsed, 4), "schema_version": cfg["schema_version"],
                        "synthetic": cfg["synthetic"]}
                write_shard(g.folder, order, arrays, meta, g.query_ids)
                vram = _peak_vram_gb()
                _append_timing(root, {
                    "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"), "model": model,
                    "precision": g.precision, "demo_seed": g.seed, "order": order, "fingerprint": g.fingerprint,
                    "n_prompts": len(prompts), "elapsed_s": round(elapsed, 4),
                    "prompts_per_s": round(len(prompts) / elapsed, 3), "prompt_tokens": int(tokens.sum()),
                    "tokens_per_s": round(tokens.sum() / elapsed, 1), "max_vram_gb": vram,
                    "retries": scorer.retries, "batch_size": scorer.batch_size, "gpu": gpu,
                    "self_check_max_abs_dp": f"{discrepancy:.2e}"})
                done += 1
                seconds.append(elapsed)
                if after_shard is not None:
                    after_shard()  # e.g. throttled push of ROOT to the Hugging Face Hub
                eta = (total - done) * float(np.mean(seconds))
                log(f"[{done}/{total}] {model} seed {g.seed} {order}: {len(prompts) / elapsed:.1f} prompts/s, "
                    f"{tokens.sum() / elapsed:.0f} tok/s, ETA {_fmt_seconds(eta)}")
        finally:
            scorer.close()  # release model memory before the next model or CPU analysis


def _gpu_name() -> str:
    try:
        import torch

        return torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    except ImportError:
        return "cpu"


def _reset_peak() -> None:
    if "torch" in sys.modules:
        import torch

        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()


def _peak_vram_gb() -> float:
    if "torch" in sys.modules:
        import torch

        if torch.cuda.is_available():
            return round(torch.cuda.max_memory_allocated() / 2**30, 3)
    return 0.0


def _fmt_seconds(s: float) -> str:
    s = int(round(s))
    return f"{s // 3600}h{s % 3600 // 60:02d}m{s % 60:02d}s"


def group_status(groups: list[Group]) -> list[dict]:
    """Read-only per-group completion counts."""
    rows = []
    for g in groups:
        st = scan(g.folder, g.orders, g.fingerprint, g.query_ids, isolate_invalid=False)
        rows.append({"model": g.model, "demo_seed": g.seed, "fingerprint": g.fingerprint[:20],
                     "complete": sum(v == "complete" for v in st.values()), "expected": len(g.orders),
                     "invalid": {o: v for o, v in st.items() if v.startswith("invalid")},
                     "scores": sum(v == "complete" for v in st.values()) * (len(g.queries) + 1)})
    return rows


def status_report(root: Path, cfg: dict, sync=None) -> dict:
    """Completed/expected shards with an ETA range from the timing log. Downloads nothing but
    this run's own shards, and only when ``sync`` (a HubSync) is given."""
    pins = load_pins(root)
    expected = 24 * cfg["demo_sets"] * len(cfg["models"])
    n_queries = {"pilot": cfg["pilot_size"], "development": cfg["development_size"],
                 "evaluation": cfg["evaluation_size"]}[cfg["query_split"]]
    report = {"profile": cfg["profile"], "expected_shards": expected,
              "expected_scores": expected * (n_queries + 1), "complete_shards": 0, "scores": 0,
              "groups": [], "note": ""}
    rev = dataset_revision(cfg, pins)
    precision = run_precision(cfg, pins)
    missing_models = [m for m in cfg["models"] if m not in pins["models"]]
    if rev is None or precision is None or missing_models:
        report["note"] = "not started: pins (dataset/model revision or precision) not recorded yet"
        return report
    from .data import data_fingerprint

    folder = Path(root) / "data" / data_fingerprint(cfg, rev)[:16]
    if not (folder / "public.json").exists():
        report["note"] = "data not prepared yet"
        return report
    groups = build_plan(root, cfg, Data.load(folder), pins)
    if sync is not None:
        sync.pull_shards([g.folder.name for g in groups])
    report["groups"] = group_status(groups)
    report["complete_shards"] = sum(r["complete"] for r in report["groups"])
    report["scores"] = sum(r["scores"] for r in report["groups"])
    remaining = expected - report["complete_shards"]
    timing = _timing_rows(root, {g.fingerprint for g in groups})
    if remaining and timing:
        secs = np.array([float(r["elapsed_s"]) for r in timing])
        report["eta"] = {"remaining_shards": remaining, "low": _fmt_seconds(remaining * np.percentile(secs, 10)),
                         "median": _fmt_seconds(remaining * np.median(secs)),
                         "high": _fmt_seconds(remaining * np.percentile(secs, 90)),
                         "based_on_shards": len(secs)}
    return report


def _timing_rows(root: Path, fingerprints: set[str]) -> list[dict]:
    path = Path(root) / "logs" / "timing.csv"
    if not path.exists():
        return []
    with open(path, encoding="utf-8") as f:
        return [r for r in csv.DictReader(f) if r["fingerprint"] in fingerprints]


def load_score_groups(groups: list[Group], data: Data) -> list[dict]:
    """Validated, ID-aligned arrays for analysis. Refuses an incomplete run."""
    missing = []
    out = []
    for g in groups:
        Z = np.empty((24, len(g.queries)))
        b = np.empty(24)
        tokens = np.empty((24, len(g.queries)), dtype=np.int64)
        for k, order in enumerate(g.orders):
            try:
                arrays = validate_shard(g.folder, order, g.fingerprint, g.query_ids)
            except Exception as e:
                missing.append(f"{g.model} seed {g.seed} {order}: {e}")
                continue
            Z[k], b[k], tokens[k] = aligned_scores(arrays, g.query_ids)
        out.append({**g.describe(), "query_ids": g.query_ids, "Z": Z, "b": b, "tokens": tokens,
                    "y": data.labels(g.query_ids)})
    if missing:
        raise IncompleteRunError(f"{len(missing)} shard(s) missing or invalid; analysis refused. "
                                 f"First: {missing[:5]}")
    return out
