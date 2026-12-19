"""Shared test fixtures: toy data, a fake tokenizer, tiny/fake models, temp roots."""
from __future__ import annotations

import math
import re
import zlib
from types import SimpleNamespace

import pytest

from order_effect.config import load_config
from order_effect.experiment import build_plan, prepare, run_inference

TOKEN_RE = re.compile(r" ?[A-Za-z]+| ?\d+| ?[^\sA-Za-z\d]+|\s+(?!\S)|\s+")


class FakeTokenizer:
    """GPT-2-style pre-tokenizer (leading spaces attach to words) with hashed IDs."""

    def __init__(self, vocab_size: int = 512, pad: bool = True):
        self.vocab_size = vocab_size
        self.eos_token_id = 1
        self.pad_token_id = 0 if pad else None

    def token_id(self, token: str) -> int:
        return 2 + zlib.crc32(token.encode()) % (self.vocab_size - 2)

    def encode(self, text: str, add_special_tokens: bool = True) -> list[int]:
        assert add_special_tokens is False, "scorer must disable special tokens"
        return [self.token_id(t) for t in TOKEN_RE.findall(text)]


@pytest.fixture
def tokenizer():
    return FakeTokenizer()


@pytest.fixture(scope="session")
def tiny_model():
    """A randomly initialized 2-layer Qwen2 causal LM (no download)."""
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    torch.manual_seed(0)
    config = transformers.Qwen2Config(vocab_size=512, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                                      num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=2048)
    return transformers.Qwen2ForCausalLM(config).eval()


def make_fixed_logit_model(neg_id: int, pos_id: int, neg: float, pos: float, keep_param: bool = True):
    """Mock model whose last-position logits are ``neg`` / ``pos`` at the label IDs."""
    torch = pytest.importorskip("torch")

    class Fixed(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.dummy = torch.nn.Parameter(torch.zeros(1))
            self.seen = []

        def _logits(self, input_ids):
            B, L = input_ids.shape
            logits = torch.full((B, L, 512), -5.0)
            logits[:, :, neg_id] = neg
            logits[:, :, pos_id] = pos
            return logits

    if keep_param:
        class Model(Fixed):
            def forward(self, input_ids, attention_mask=None, position_ids=None, use_cache=None, logits_to_keep=0):
                self.seen.append({"logits_to_keep": logits_to_keep, "position_ids": position_ids,
                                  "attention_mask": attention_mask})
                out = self._logits(input_ids)
                return SimpleNamespace(logits=out[:, -logits_to_keep:] if logits_to_keep else out)
    else:
        class Model(Fixed):
            def forward(self, input_ids, attention_mask=None, position_ids=None, use_cache=None):
                return SimpleNamespace(logits=self._logits(input_ids))
    return Model()


LN3 = math.log(3)


@pytest.fixture
def fixture_cfg():
    return load_config("fixture")


class CountingFactory:
    """Scorer factory that counts loads and score calls; optional interruption."""

    def __init__(self, fail_after: int | None = None):
        from order_effect.scoring import FixtureScorer

        self.loads = 0
        self.scorer = FixtureScorer()
        self.fail_after = fail_after
        outer = self

        original = self.scorer.score

        def score(prompts, ids):
            if outer.fail_after is not None and outer.scorer.calls >= outer.fail_after:
                raise KeyboardInterrupt("simulated disconnect")
            return original(prompts, ids)

        self.scorer.score = score

    def __call__(self, model, revision, precision):
        self.loads += 1
        return self.scorer


def run_fixture(root, cfg=None, factory=None):
    """Prepare, plan and infer the fixture profile under ``root``."""
    cfg = cfg or load_config("fixture")
    data, pins = prepare(root, cfg)
    groups = build_plan(root, cfg, data, pins)
    run_inference(root, cfg, groups, factory)
    return cfg, data, pins, groups
