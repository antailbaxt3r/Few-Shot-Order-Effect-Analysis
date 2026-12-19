import json
from collections import Counter

import pytest

from order_effect.config import data_settings, load_config
from order_effect.data import (
    Data,
    InsufficientDataError,
    deduplicate,
    normalize_key,
    prepare_data,
    records_from_rows,
    sample,
    synthetic_records,
)


@pytest.fixture
def settings():
    return data_settings(load_config("fixture"))


def _labels(sampled, ids):
    return Counter(sampled["by_id"][i]["label"] for i in ids)


def test_seeded_repeatability(settings):
    a, b = sample(synthetic_records(), settings), sample(synthetic_records(), settings)
    assert a["splits"] == b["splits"] and a["pool"] == b["pool"] and a["demo_sets"] == b["demo_sets"]


def test_exact_balanced_quotas(settings):
    s = sample(synthetic_records(), settings)
    assert _labels(s, s["pool"]) == {0: 20, 1: 20}
    assert _labels(s, s["splits"]["development"]) == {0: 4, 1: 4}
    assert _labels(s, s["splits"]["evaluation"]) == {0: 4, 1: 4}
    assert _labels(s, s["splits"]["pilot"]) == {0: 2, 1: 2}
    assert all(s["by_id"][i]["split"] == "train" for i in s["pool"])
    assert all(s["by_id"][i]["split"] == "validation" for i in s["splits"]["evaluation"])


def test_different_seeds_differ(settings):
    a = sample(synthetic_records(), settings)
    b = sample(synthetic_records(), {**settings, "data_seed": settings["data_seed"] + 1})
    assert a["pool"] != b["pool"] or a["splits"]["evaluation"] != b["splits"]["evaluation"]


def test_duplicate_and_conflict_exclusion():
    records = synthetic_records()
    kept, counts = deduplicate(records)
    ids = {r["id"] for r in kept}
    assert "train-0" in ids and "train-1000" not in ids          # exact duplicate, lowest idx kept
    assert "validation-3" in ids and "train-1001" not in ids     # validation wins on overlap
    assert "train-1002" not in ids and "train-1003" not in ids   # conflicting labels removed
    assert counts["conflicting_duplicates_removed"] >= 2
    assert counts["train_removed_overlapping_validation"] >= 1
    assert counts["duplicates_removed_within_train"] >= 1
    keys = [normalize_key(r["text"]) for r in kept]
    assert len(keys) == len(set(keys))


def test_disjoint_ids_and_normalized_texts(settings):
    s = sample(synthetic_records(), settings)
    dev, ev = s["splits"]["development"], s["splits"]["evaluation"]
    demos = [i for d in s["demo_sets"] for i in d["letters"].values()]
    assert not set(dev) & set(ev)
    texts = [normalize_key(s["by_id"][i]["text"]) for i in dev + ev + demos]
    assert len(texts) == len(set(texts))


def test_demo_letters_and_exclusion_of_previous(settings):
    s = sample(synthetic_records(), {**settings, "demo_seeds": [17, 42, 91]})
    used = []
    for d in s["demo_sets"]:
        assert [s["by_id"][d["letters"][L]]["label"] for L in "ABCD"] == [0, 0, 1, 1]
        used += d["letters"].values()
    assert len(used) == len(set(used)) == 12
    # the first set does not depend on how many sets follow (pilot reuses core's first set)
    single = sample(synthetic_records(), {**settings, "demo_seeds": [17]})
    assert single["demo_sets"][0] == s["demo_sets"][0]


def test_demo_word_filter(settings):
    s = sample(synthetic_records(), settings)
    for i in s["pool"]:
        n = len(s["by_id"][i]["text"].split())
        assert settings["demo_min_words"] <= n <= settings["demo_max_words"]
    assert s["exclusions"]["demo_candidates_too_short"] >= 3


def test_insufficient_data_raises(settings):
    with pytest.raises(InsufficientDataError, match="pool"):
        sample(synthetic_records(), {**settings, "pool_size": 10_000})
    with pytest.raises(InsufficientDataError, match="evaluation"):
        sample(synthetic_records(), {**settings, "evaluation_size": 60})


def test_pilot_subset(settings):
    s = sample(synthetic_records(), settings)
    assert set(s["splits"]["pilot"]) <= set(s["splits"]["development"])
    assert len(s["splits"]["pilot"]) == settings["pilot_size"]


def test_row_validation():
    with pytest.raises(ValueError, match="unexpected label"):
        records_from_rows("train", [{"sentence": "x", "label": 2, "idx": 0}], ["negative", "positive"])
    with pytest.raises(ValueError, match="label names"):
        records_from_rows("train", [], ["positive", "negative"])
    with pytest.raises(ValueError, match="missing columns"):
        records_from_rows("train", [{"text": "x", "label": 0, "idx": 0}], None)


def test_prepare_persists_and_verifies(tmp_path):
    cfg = load_config("fixture")
    a = prepare_data(tmp_path, cfg, "synthetic-v1")
    b = prepare_data(tmp_path, cfg, "synthetic-v1", records=[])  # loads from disk, ignores records
    assert a.public == b.public
    assert set(a.truth) == set(a.public["splits"]["development"]) | set(a.public["splits"]["evaluation"])
    queries = a.queries("evaluation")
    assert all(isinstance(t, str) for _, t in queries)  # scoring gets ID + text, no label
    text = json.loads((a.folder / "private_text.json").read_text())
    first = next(iter(text))
    text[first] = text[first] + " tampered"
    (a.folder / "private_text.json").write_text(json.dumps(text))
    with pytest.raises(ValueError, match="hash mismatch"):
        Data.load(a.folder)
