from collections import Counter

import pytest

from order_effect.prompts import ORDERS, continuation_ids, demos_in_order, order_metadata, pattern, render

DEMO_SET = {"seed": 0, "demos": {"A": {"text": "dull film", "label": 0}, "B": {"text": "flat and slow", "label": 0},
                                 "C": {"text": "a joy", "label": 1}, "D": {"text": "warm and sharp", "label": 1}}}


def test_golden_prompt():
    got = render([("bad plot .", 0), ("great cast !", 1)], "it works")
    assert got == ("Review: bad plot .\nSentiment: negative\n\n"
                   "Review: great cast !\nSentiment: positive\n\n"
                   "Review: it works\nSentiment:")


def test_no_query_label_and_no_trailing_space():
    prompt = render(demos_in_order(DEMO_SET, "ABCD"), "a query")
    assert prompt.endswith("Review: a query\nSentiment:")
    assert prompt.count("Sentiment:") == 5
    assert prompt.count("Sentiment: ") == 4  # only the four demonstrations carry a label


def test_same_examples_across_orders():
    blocks = {frozenset(render(demos_in_order(DEMO_SET, o), "q").split("\n\n")[:-1]) for o in ORDERS}
    assert len(blocks) == 1


def test_orders_and_patterns():
    assert len(ORDERS) == len(set(ORDERS)) == 24
    patterns = Counter(pattern(o) for o in ORDERS)
    assert len(patterns) == 6 and set(patterns.values()) == {4}
    last = Counter(order_metadata(o)["last_class"] for o in ORDERS)
    assert last == {0: 12, 1: 12}
    m = order_metadata("CADB")
    assert m == {"order": "CADB", "reverse": "BDAC", "pattern": "PNPN", "first_class": 1, "last_class": 0,
                 "same_endpoints": False}


def test_demo_label_mismatch_rejected():
    bad = {"seed": 0, "demos": {**DEMO_SET["demos"], "A": {"text": "x", "label": 1}}}
    with pytest.raises(ValueError):
        demos_in_order(bad, "ABCD")


def test_no_truncation_of_long_review():
    long = " ".join(["word"] * 2000)
    assert long in render(demos_in_order(DEMO_SET, "ABCD"), long)


def test_label_continuation(tokenizer):
    prompt = render(demos_in_order(DEMO_SET, "ABCD"), "q")
    assert continuation_ids(tokenizer, prompt, " positive") == [tokenizer.token_id(" positive")]
    assert continuation_ids(tokenizer, prompt, " very positive") == [tokenizer.token_id(" very"),
                                                                     tokenizer.token_id(" positive")]


def test_token_boundary_rejected(tokenizer):
    with pytest.raises(ValueError, match="boundary"):
        continuation_ids(tokenizer, "Review: x\nSentiment", "al")  # merges into "Sentimental"
