"""Dataset access (SST-2 by default), deduplication, seeded balanced sampling and data manifests.

Pipeline (every count is recorded in the manifest's ``exclusions``):

1. Read train and validation. IDs are ``"<split>-<idx>"``. Labels must be 0/1.
2. Deduplicate on a normalization key (Unicode NFKC, casefold, collapsed
   whitespace). A group whose copies disagree on the label is removed
   entirely. Otherwise one copy survives, preferring validation over train,
   then the lowest idx.
3. Draw with independent RNGs, one per draw, from candidate IDs sorted by
   idx: a balanced training pool (demonstration candidates with 5-40 words),
   a balanced development split and a disjoint balanced evaluation split from
   validation, a balanced pilot subset of development, and for each demo seed
   two negative (A, B) and two positive (C, D) pool reviews not used before.
"""
from __future__ import annotations

import csv
import json
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from .config import data_settings, fingerprint, sha256_text

LETTERS = "ABCD"
LABEL_NAMES = ("negative", "positive")
SYNTHETIC_REVISION = "synthetic-v1"
DATA_CODE_VERSION = "data-v1"

# Stream IDs give every draw its own independent random generator.
_STREAMS = {"pool": 1, "development": 2, "evaluation": 3, "pilot": 4,
            "shuffle_pool": 11, "shuffle_development": 12, "shuffle_evaluation": 13,
            "shuffle_pilot": 14, "demos": 100, "extra_demos": 200}


class InsufficientDataError(RuntimeError):
    """A quota cannot be met. Samples are never replaced silently."""


def render_text(text: str) -> str:
    """Text used inside prompts: whitespace runs collapsed to single spaces."""
    return " ".join(text.split())


def normalize_key(text: str) -> str:
    """Deduplication key: NFKC, casefolded, whitespace-normalized."""
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def text_hash(text: str) -> str:
    return sha256_text(render_text(text))


def word_count(text: str) -> int:
    return len(render_text(text).split())


def rng_for(seed: int, *stream: int) -> np.random.Generator:
    """Independent deterministic generator for one draw."""
    return np.random.default_rng(np.random.SeedSequence([seed, *stream]))


def records_from_rows(split: str, rows: list[dict], label_names: list[str] | None,
                      expected: tuple[str, ...] | list[str] = LABEL_NAMES) -> list[dict]:
    """Validate raw dataset rows and convert them to records."""
    if label_names is not None and list(label_names) != list(expected):
        raise ValueError(f"{split}: expected label names {list(expected)}, got {label_names}")
    records = []
    for row in rows:
        missing = {"sentence", "label", "idx"} - set(row)
        if missing:
            raise ValueError(f"{split}: missing columns {sorted(missing)}")
        label = row["label"]
        if label not in (0, 1):
            raise ValueError(f"{split}-{row['idx']}: unexpected label {label!r}")
        records.append({"id": f"{split}-{int(row['idx'])}", "split": split, "idx": int(row["idx"]),
                        "text": str(row["sentence"]), "label": int(label)})
    ids = [r["id"] for r in records]
    if len(ids) != len(set(ids)):
        raise ValueError(f"{split}: duplicate idx values")
    return records


def fetch(cfg: dict, revision: str) -> list[dict]:
    """Download only the train and validation files at a pinned Hub commit.

    Split-size verification is off because the test split is deliberately not
    downloaded; columns, label names and label values are checked here instead.
    """
    from datasets import load_dataset  # lazy: not needed for CPU replay

    dataset, task = cfg["dataset"], cfg.get("task")
    if task is None:
        files = {split: f"data/{split}-00000-of-00001.parquet" for split in ("train", "validation")}
        text, expected = "sentence", LABEL_NAMES
    else:
        files, text, expected = task["files"], task["text_column"], task["label_names"]
    splits = load_dataset(dataset, revision=revision, data_files=files, verification_mode="no_checks")
    records = []
    for split in ("train", "validation"):
        ds = splits[split]
        columns = set(ds.column_names)
        if not {text, "label"} <= columns or (task is None and "idx" not in columns):
            raise ValueError(f"{dataset}/{split}: unexpected columns {sorted(columns)}")
        rows = ds.to_list()
        names = getattr(ds.features["label"], "names", None)
        if names is None and "label_text" in columns:  # plain integer labels with a text column
            pairs = sorted({(r["label"], r["label_text"]) for r in rows})
            names = [name for _, name in pairs]
        rows = [{"sentence": r[text], "label": r["label"], "idx": r.get("idx", i)} for i, r in enumerate(rows)]
        records += records_from_rows(split, rows, names, expected)
    return records


def synthetic_records(seed: int = 7) -> list[dict]:
    """Small SST-2-shaped synthetic corpus for the CPU fixture. Not real data.

    Includes deliberate exact duplicates, a cross-split overlap, a label
    conflict and short fragments so every exclusion path is exercised.
    """
    rng = np.random.default_rng(seed)
    subjects = ["the film", "this movie", "the plot", "its cast", "the script", "the ending",
                "the director's vision", "the soundtrack", "every scene", "the story"]
    good = ["delightful", "moving", "sharp", "funny", "warm", "brilliant", "charming", "gripping"]
    bad = ["dull", "tedious", "clumsy", "bland", "messy", "lifeless", "boring", "shallow"]
    fillers = ["", "honestly", "from start to finish", "for most of its running time", "at times"]

    def sentence(label: int) -> str:
        words, other = (good, bad) if label else (bad, good)
        a, b = rng.choice(words, 2, replace=False)
        form = rng.integers(4)
        subj, fill = rng.choice(subjects), rng.choice(fillers)
        if form == 0:
            s = f"{subj} is {a} and {b} {fill}"
        elif form == 1:
            s = f"{subj} feels {a} , though a little {rng.choice(other)} {fill}"
        elif form == 2:
            s = f"{subj} is not {rng.choice(other)} ; it is {a} {fill}"
        else:
            s = f"i found {subj} {a} , {b} and {a} again {fill}"
        return render_text(s)

    rows: dict[str, list[dict]] = {"train": [], "validation": []}
    for split, n in (("train", 160), ("validation", 48)):
        for i in range(n):
            label = i % 2
            rows[split].append({"idx": i, "sentence": sentence(label), "label": label})
    # Deliberate edge cases.
    rows["train"].append({"idx": 1000, "sentence": rows["train"][0]["sentence"], "label": rows["train"][0]["label"]})
    rows["train"].append({"idx": 1001, "sentence": "  " + rows["validation"][3]["sentence"].upper() + " ",
                          "label": rows["validation"][3]["label"]})
    rows["train"].append({"idx": 1002, "sentence": "a mixed bag , really", "label": 0})
    rows["train"].append({"idx": 1003, "sentence": "A  mixed bag ,   really", "label": 1})
    for j, frag in enumerate(["dull", "so warm", "not bad at all"]):
        rows["train"].append({"idx": 1100 + j, "sentence": frag, "label": int(j != 0)})
    return records_from_rows("train", rows["train"], None) + records_from_rows("validation", rows["validation"], None)


def deduplicate(records: list[dict]) -> tuple[list[dict], dict]:
    """Remove empty texts, conflicting duplicate groups and redundant copies."""
    counts = Counter()
    groups: dict[str, list[dict]] = defaultdict(list)
    for r in records:
        key = normalize_key(r["text"])
        if not key:
            counts[f"empty_{r['split']}"] += 1
            continue
        groups[key].append(r)
    kept = []
    for group in groups.values():
        if len({r["label"] for r in group}) > 1:
            counts["conflicting_duplicates_removed"] += len(group)
            continue
        val = [r for r in group if r["split"] == "validation"]
        keep = min(val or group, key=lambda r: r["idx"])
        kept.append(keep)
        for r in group:
            if r is keep:
                continue
            if r["split"] == "train" and keep["split"] == "validation":
                counts["train_removed_overlapping_validation"] += 1
            else:
                counts[f"duplicates_removed_within_{r['split']}"] += 1
    kept.sort(key=lambda r: (r["split"], r["idx"]))
    return kept, dict(sorted(counts.items()))


def _choose(ids: list[str], k: int, rng: np.random.Generator, what: str) -> list[str]:
    if len(ids) < k:
        raise InsufficientDataError(f"{what}: need {k}, only {len(ids)} available")
    picks = rng.choice(len(ids), size=k, replace=False)
    return [ids[i] for i in picks]


def _shuffled(ids: list[str], rng: np.random.Generator) -> list[str]:
    return [ids[i] for i in rng.permutation(len(ids))]


def sample(records: list[dict], settings: dict) -> dict:
    """Deterministic balanced sampling. Returns the in-memory data description."""
    kept, exclusions = deduplicate(records)
    by_id = {r["id"]: r for r in kept}
    seed = settings["data_seed"]

    def sorted_ids(rows):
        return [r["id"] for r in sorted(rows, key=lambda r: r["idx"])]

    train = [r for r in kept if r["split"] == "train"]
    lo, hi = settings["demo_min_words"], settings["demo_max_words"]
    exclusions["demo_candidates_too_short"] = sum(word_count(r["text"]) < lo for r in train)
    exclusions["demo_candidates_too_long"] = sum(word_count(r["text"]) > hi for r in train)
    candidates = [r for r in train if lo <= word_count(r["text"]) <= hi]

    pool: list[str] = []
    for label in (0, 1):
        ids = sorted_ids(r for r in candidates if r["label"] == label)
        pool += _choose(ids, settings["pool_size"] // 2, rng_for(seed, _STREAMS["pool"], label),
                        f"pool {LABEL_NAMES[label]}")
    pool = _shuffled(sorted(pool, key=lambda i: by_id[i]["idx"]), rng_for(seed, _STREAMS["shuffle_pool"]))

    validation = [r for r in kept if r["split"] == "validation"]
    splits = {"development": [], "evaluation": [], "pilot": []}
    for label in (0, 1):
        ids = sorted_ids(r for r in validation if r["label"] == label)
        dev = _choose(ids, settings["development_size"] // 2, rng_for(seed, _STREAMS["development"], label),
                      f"development {LABEL_NAMES[label]}")
        taken = set(dev)
        rest = [i for i in ids if i not in taken]
        ev = _choose(rest, settings["evaluation_size"] // 2, rng_for(seed, _STREAMS["evaluation"], label),
                     f"evaluation {LABEL_NAMES[label]}")
        dev_sorted = sorted(dev, key=lambda i: by_id[i]["idx"])
        pilot = _choose(dev_sorted, settings["pilot_size"] // 2, rng_for(seed, _STREAMS["pilot"], label),
                        f"pilot {LABEL_NAMES[label]}")
        splits["development"] += dev
        splits["evaluation"] += ev
        splits["pilot"] += pilot
    for name in splits:
        ordered = sorted(splits[name], key=lambda i: by_id[i]["idx"])
        splits[name] = _shuffled(ordered, rng_for(seed, _STREAMS[f"shuffle_{name}"]))

    used: set[str] = set()
    demo_sets = []
    for demo_seed in settings["demo_seeds"]:
        rng = rng_for(seed, _STREAMS["demos"], demo_seed)
        letters = {}
        for label, names in ((0, "AB"), (1, "CD")):
            ids = sorted([i for i in pool if by_id[i]["label"] == label and i not in used],
                         key=lambda i: by_id[i]["idx"])
            chosen = _choose(ids, 2, rng, f"demo seed {demo_seed} {LABEL_NAMES[label]}")
            letters.update(zip(names, chosen))
            used.update(chosen)
        demo_sets.append({"seed": demo_seed, "letters": letters})
    # More than 4 shots: each letter becomes a block (A, A2, ...) that contains the 4-shot demonstration.
    for d in demo_sets:
        rng = rng_for(seed, _STREAMS["extra_demos"], d["seed"])
        for m in range(2, settings["shots"] // 4 + 1):
            for label, names in ((0, "AB"), (1, "CD")):
                ids = sorted([i for i in pool if by_id[i]["label"] == label and i not in used],
                             key=lambda i: by_id[i]["idx"])
                chosen = _choose(ids, 2, rng, f"extra demos seed {d['seed']} {LABEL_NAMES[label]}")
                d["letters"].update((f"{n}{m}", i) for n, i in zip(names, chosen))
                used.update(chosen)

    _check_disjoint(splits, demo_sets, by_id)
    label_counts = {name: dict(Counter(LABEL_NAMES[by_id[i]["label"]] for i in ids))
                    for name, ids in {"pool": pool, **splits}.items()}
    return {"by_id": by_id, "pool": pool, "splits": splits, "demo_sets": demo_sets,
            "exclusions": exclusions, "label_counts": label_counts,
            "source_counts": dict(Counter(r["split"] for r in records))}


def _check_disjoint(splits: dict, demo_sets: list[dict], by_id: dict) -> None:
    """No ID or normalized text may appear in two of dev / eval / demonstrations."""
    demos = [i for d in demo_sets for i in d["letters"].values()]
    groups = {"development": splits["development"], "evaluation": splits["evaluation"], "demos": demos}
    if not set(splits["pilot"]) <= set(splits["development"]):
        raise AssertionError("pilot must be a subset of development")
    seen: dict[str, str] = {}
    for name, ids in groups.items():
        if len(ids) != len(set(ids)):
            raise AssertionError(f"duplicate IDs inside {name}")
        for i in ids:
            key = normalize_key(by_id[i]["text"])
            if key in seen and seen[key] != name:
                raise AssertionError(f"normalized text of {i} appears in both {seen[key]} and {name}")
            seen[key] = name


def data_fingerprint(cfg: dict, dataset_revision: str) -> str:
    return fingerprint({"settings": data_settings(cfg), "dataset_revision": dataset_revision,
                        "code": DATA_CODE_VERSION})


def _public_manifest(sampled: dict, cfg: dict, revision: str, fp: str) -> dict:
    by_id = sampled["by_id"]
    used = set(sampled["pool"]) | {i for ids in sampled["splits"].values() for i in ids}
    body = {
        "data_fingerprint": fp, "dataset": cfg["dataset"], "dataset_revision": revision,
        "synthetic": cfg["source"] == "synthetic", "settings": data_settings(cfg),
        "splits": sampled["splits"], "pool": sampled["pool"],
        "pool_labels": {i: by_id[i]["label"] for i in sampled["pool"]},
        "text_sha256": {i: text_hash(by_id[i]["text"]) for i in sorted(used)},
        "demo_sets": [{"seed": d["seed"],
                       "demos": {L: {"id": i, "label": by_id[i]["label"], "text_sha256": text_hash(by_id[i]["text"])}
                                 for L, i in d["letters"].items()}} for d in sampled["demo_sets"]],
        "exclusions": sampled["exclusions"], "label_counts": sampled["label_counts"],
        "source_counts": sampled["source_counts"],
    }
    body["split_checksum"] = fingerprint(body)
    return body


def prepare_data(root: Path, cfg: dict, dataset_revision: str, records: list[dict] | None = None) -> Data:
    """Load prepared data for these settings, or fetch, sample and persist it."""
    fp = data_fingerprint(cfg, dataset_revision)
    folder = Path(root) / "data" / fp[:16]
    if (folder / "public.json").exists():
        return Data.load(folder)
    if records is None:
        records = synthetic_records() if cfg["source"] == "synthetic" else fetch(cfg, dataset_revision)
    sampled = sample(records, data_settings(cfg))
    public = _public_manifest(sampled, cfg, dataset_revision, fp)
    by_id = sampled["by_id"]
    needed = {i for name in ("development", "evaluation", "pilot") for i in sampled["splits"][name]}
    needed |= {i for d in sampled["demo_sets"] for i in d["letters"].values()}
    private = {i: render_text(by_id[i]["text"]) for i in sorted(needed)}
    truth = sorted({(i, by_id[i]["label"]) for name in ("development", "evaluation") for i in sampled["splits"][name]})
    folder.mkdir(parents=True, exist_ok=True)
    _write_atomic(folder / "private_text.json", json.dumps(private, ensure_ascii=False, indent=0))
    _write_atomic(folder / "truth.csv", "query_id,label\n" + "".join(f"{i},{y}\n" for i, y in truth))
    _write_atomic(folder / "public.json", json.dumps(public, ensure_ascii=False, indent=1))  # last = complete
    return Data.load(folder)


def _write_atomic(path: Path, text: str) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)


class Data:
    """Prepared, checksum-verified data for one data fingerprint."""

    def __init__(self, public: dict, text: dict[str, str], truth: dict[str, int], folder: Path):
        self.public, self.text, self.truth, self.folder = public, text, truth, folder

    @classmethod
    def load(cls, folder: Path) -> Data:
        folder = Path(folder)
        public = json.loads((folder / "public.json").read_text(encoding="utf-8"))
        body = {k: v for k, v in public.items() if k != "split_checksum"}
        if fingerprint(body) != public["split_checksum"]:
            raise ValueError(f"{folder}/public.json failed its split checksum")
        text = json.loads((folder / "private_text.json").read_text(encoding="utf-8"))
        for i, t in text.items():
            if text_hash(t) != public["text_sha256"][i]:
                raise ValueError(f"text hash mismatch for {i}")
        with open(folder / "truth.csv", encoding="utf-8") as f:
            truth = {row["query_id"]: int(row["label"]) for row in csv.DictReader(f)}
        return cls(public, text, truth, folder)

    @property
    def fingerprint(self) -> str:
        return self.public["data_fingerprint"]

    def queries(self, split: str) -> list[tuple[str, str]]:
        """(query_id, text) pairs in the frozen shuffled order. No labels."""
        return [(i, self.text[i]) for i in self.public["splits"][split]]

    def demo_set(self, k: int) -> dict:
        """Demo set k: seed plus letter -> (id, text, label, text_sha256)."""
        d = self.public["demo_sets"][k]
        return {"seed": d["seed"],
                "demos": {L: {**v, "text": self.text[v["id"]]} for L, v in d["demos"].items()}}

    def labels(self, ids: list[str]) -> np.ndarray:
        return np.array([self.truth[i] for i in ids], dtype=np.int64)

    def summary(self) -> str:
        p = self.public
        lines = [f"dataset {p['dataset']} @ {p['dataset_revision']}" + ("  [SYNTHETIC]" if p["synthetic"] else ""),
                 f"source rows: {p['source_counts']}", f"exclusions: {p['exclusions']}"]
        lines += [f"{name}: {sum(c.values())} {c}" for name, c in p["label_counts"].items()]
        lines.append(f"split checksum: {p['split_checksum'][:16]}")
        return "\n".join(lines)
