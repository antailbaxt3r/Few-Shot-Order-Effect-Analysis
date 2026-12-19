"""Prompt rendering, the 24 demonstration orders and label-continuation checks.

Letters A, B are always the two negative demonstrations and C, D the two
positive ones, so an order such as "CADB" has label pattern "PNPN".
"""
from __future__ import annotations

from collections.abc import Sequence
from itertools import permutations
from typing import Protocol

LETTERS = "ABCD"
LETTER_CLASS = {"A": 0, "B": 0, "C": 1, "D": 1}
CLASS_CHAR = "NP"
ORDERS: tuple[str, ...] = tuple("".join(p) for p in permutations(LETTERS))
# Recorded in the inference fingerprint; change it whenever render() changes.
TEMPLATE_ID = "review-sentiment-v1|Review: {text}\\nSentiment: {label}|sep=\\n\\n|query suffix='Sentiment:'"


def render(demos: Sequence[tuple[str, int]], query: str, fields: Sequence[str] = ("Review", "Sentiment"),
           labels: Sequence[str] = (" negative", " positive")) -> str:
    """Raw completion prompt. No instruction, no trailing space after the last colon.

    ``labels`` are the scored continuations, so each starts with its own space.
    """
    text_field, label_field = fields
    blocks = [f"{text_field}: {text}\n{label_field}:{labels[label]}" for text, label in demos]
    blocks.append(f"{text_field}: {query}\n{label_field}:")
    return "\n\n".join(blocks)


def prompt_format(cfg: dict) -> dict:
    """render() keyword arguments for a config: empty for the base SST-2 task."""
    return {"fields": cfg["task"]["fields"], "labels": cfg["labels"]} if "task" in cfg else {}


def pattern(order: str) -> str:
    """Label pattern of an order, e.g. 'ACBD' -> 'NPNP'."""
    return "".join(CLASS_CHAR[LETTER_CLASS[c]] for c in order)


def order_metadata(order: str) -> dict:
    """Reverse order, endpoint classes and label pattern for one order."""
    return {"order": order, "reverse": order[::-1], "pattern": pattern(order),
            "first_class": LETTER_CLASS[order[0]], "last_class": LETTER_CLASS[order[-1]],
            "same_endpoints": LETTER_CLASS[order[0]] == LETTER_CLASS[order[-1]]}


def demos_in_order(demo_set: dict, order: str) -> list[tuple[str, int]]:
    """(text, label) pairs for ``order`` from a demo set's letter mapping.

    Above 4 shots a letter is a block (A, A2, ...). Blocks run forwards in the
    lexicographically smaller order of each reverse pair and backwards in the
    other, so the two prompts are exact reversals of each other.
    """
    demos = demo_set["demos"]
    for key, d in demos.items():
        if d["label"] != LETTER_CLASS[key[0]]:
            raise ValueError(f"demo {key} must have label {LETTER_CLASS[key[0]]}")
    blocks = {c: sorted((k for k in demos if k[0] == c), key=lambda k: int(k[1:] or 1)) for c in LETTERS}
    step = 1 if order < order[::-1] else -1
    return [(demos[k]["text"], demos[k]["label"]) for c in order for k in blocks[c][::step]]


class Tokenizer(Protocol):
    def encode(self, text: str, add_special_tokens: bool = ...) -> list[int]: ...


def encode(tokenizer: Tokenizer, text: str) -> list[int]:
    return list(tokenizer.encode(text, add_special_tokens=False))


def continuation_ids(tokenizer: Tokenizer, prompt: str, label: str,
                     prompt_ids: list[int] | None = None) -> list[int]:
    """Tokens that ``label`` adds after ``prompt``.

    Raises ValueError when appending the label changes the prompt's own tokens
    (a tokenizer boundary merge), because the score would then not be a
    continuation probability of the prompt.
    """
    prompt_ids = encode(tokenizer, prompt) if prompt_ids is None else prompt_ids
    full = encode(tokenizer, prompt + label)
    if full[:len(prompt_ids)] != prompt_ids:
        raise ValueError(f"label {label!r} changes the prompt's tokenization at the boundary "
                         f"(prompt ends {prompt[-20:]!r})")
    cont = full[len(prompt_ids):]
    if not cont:
        raise ValueError(f"label {label!r} adds no tokens")
    return cont
