"""Score prompts with a causal LM: log p(" positive") - log p(" negative").

Fast path (both labels are one token): one forward pass per batch, reading the
logits of the last real position. The demonstrations shared by a shard are run
once and cached; self_check re-scores whole prompts without cache or padding. Because softmax normalization
cancels in a difference, logit difference = log-probability difference.

Reference path (always available, used when a label spans several tokens):
for prompt length L and a k-token continuation c, the sequence score is
    sum_{t=0}^{k-1} log softmax(logits[L-1+t])[c_t]
computed on one unpadded sequence. Normalizing the two sequence scores with a
softmax gives p(positive | answer is one of the two labels) = sigmoid(s+ - s-).

All torch/transformers imports are lazy so CPU replay never needs them.
"""
from __future__ import annotations

import gc
import hashlib
import inspect
import re

import numpy as np

from .methods import stable_sigmoid
from .prompts import continuation_ids, encode

FIXTURE_MODEL = "fixture/deterministic-scorer"


class OversizedPromptError(ValueError):
    """Prompts exceed max_prompt_tokens. Truncation is never applied."""


class FixtureScorer:
    """Deterministic fake scorer for CPU integration runs. Outputs are SYNTHETIC.

    Log odds = 1.1 * (positive words - negative words in the query, with "not"
    flipping the next word) + 0.9 * (last demo positive ? 1 : -1)
    + 0.35 * (first demo positive ? 1 : -1) + hash noise in [-0.6, 0.6].
    The recency term makes reverse pairing and calibration do something visible.
    """

    GOOD = {"delightful", "moving", "sharp", "funny", "warm", "brilliant", "charming", "gripping"}
    BAD = {"dull", "tedious", "clumsy", "bland", "messy", "lifeless", "boring", "shallow"}
    name, revision, precision = FIXTURE_MODEL, "fixture-v1", "float64"

    def __init__(self) -> None:
        self.calls = 0
        self.retries = 0
        self.batch_size = 0

    def _query_score(self, text: str) -> float:
        words = re.findall(r"[a-z']+", text.lower())
        score, flip = 0.0, 1.0
        for w in words:
            if w == "not":
                flip = -1.0
                continue
            score += flip * ((w in self.GOOD) - (w in self.BAD))
            flip = 1.0
        return score

    def score(self, prompts: list[str], ids: list[str]) -> tuple[np.ndarray, np.ndarray]:
        self.calls += 1
        out = []
        for prompt in prompts:
            blocks = prompt.split("\n\n")
            demo_labels = [b.rsplit("Sentiment: ", 1)[1] == "positive" for b in blocks[:-1]]
            query = blocks[-1][len("Review: "):-len("\nSentiment:")]
            noise = int(hashlib.sha256(prompt.encode()).hexdigest()[:8], 16) / 0xFFFFFFFF * 1.2 - 0.6
            z = 1.1 * self._query_score(query) + 0.9 * (2 * demo_labels[-1] - 1) \
                + 0.35 * (2 * demo_labels[0] - 1) + noise
            out.append(z)
        counts = np.array([len(p.split()) for p in prompts], dtype=np.int64)
        return np.array(out, dtype=np.float64), counts

    def self_check(self, prompts: list[str], ids: list[str], log_odds: np.ndarray) -> float:
        return 0.0

    def sync(self) -> None:
        pass

    def close(self) -> None:
        pass


def resolve_precision(requested: str) -> str:
    """bfloat16 on GPUs with native support (compute capability >= 8), else float16;
    float32 on CPU."""
    import torch

    if not torch.cuda.is_available():
        return "float32"
    major, _ = torch.cuda.get_device_capability()
    if requested == "auto":
        return "bfloat16" if major >= 8 else "float16"
    if requested == "bfloat16" and major < 8:
        raise RuntimeError(f"pinned precision bfloat16 needs compute capability >= 8; this GPU has {major}.x. "
                           "Use the same GPU type as the earlier run, or start new shards with another precision.")
    return requested


def device_info() -> dict:
    """GPU name, memory and capability (empty values on CPU)."""
    import torch

    info = {"torch": torch.__version__, "cuda_available": torch.cuda.is_available(),
            "cuda_version": torch.version.cuda or ""}
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        info.update(gpu=props.name, total_memory_gb=round(props.total_memory / 2**30, 2),
                    capability=f"{props.major}.{props.minor}",
                    bf16_native=props.major >= 8)
    else:
        info.update(gpu="none (CPU)", total_memory_gb=0.0, capability="", bf16_native=False)
    return info


class CausalLMScorer:
    """Batched causal-LM scorer with a reference path and OOM back-off."""

    def __init__(self, model, tokenizer, labels: list[str], batch_size: int, max_prompt_tokens: int,
                 name: str = "", revision: str = "", precision: str = "float32"):
        import torch

        self.model = model.eval()
        self.tokenizer = tokenizer
        self.labels = list(labels)
        self.batch_size = int(batch_size)
        self.max_prompt_tokens = int(max_prompt_tokens)
        self.name, self.revision, self.precision = name, revision, precision
        pad = getattr(tokenizer, "pad_token_id", None)
        self.pad_id = pad if pad is not None else tokenizer.eos_token_id  # left-pad with EOS if no pad
        if self.pad_id is None:
            raise ValueError("tokenizer has neither a pad nor an EOS token")
        self.device = next(model.parameters()).device
        self.supports_logits_to_keep = "logits_to_keep" in inspect.signature(model.forward).parameters
        # Label logits come from the final hidden state projected in float32: BF16/FP16 logits of
        # magnitude ~10-20 are rounded to steps of ~0.06-0.125, enough to move p by ~0.015.
        # This assumes head(hidden) is the whole logit computation, which holds for Qwen2 and Llama models.
        get_head = getattr(model, "get_output_embeddings", None)
        self.head = get_head() if callable(get_head) else None
        self.body = getattr(model, getattr(model, "base_model_prefix", ""), None)
        if not isinstance(self.head, torch.nn.Linear) or self.body is None:
            self.head = self.body = None
        self.continuations: list[list[int]] | None = None
        self.retries = 0
        self.calls = 0

    @classmethod
    def from_pretrained(cls, name: str, revision: str, labels: list[str], batch_size: int,
                        max_prompt_tokens: int, precision: str) -> CausalLMScorer:
        """Load tokenizer and model from the same pinned revision (safetensors only)."""
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        device = "cuda" if torch.cuda.is_available() else "cpu"
        tokenizer = AutoTokenizer.from_pretrained(name, revision=revision, trust_remote_code=False)
        model = AutoModelForCausalLM.from_pretrained(name, revision=revision, dtype=getattr(torch, precision),
                                                     trust_remote_code=False, use_safetensors=True)
        return cls(model.to(device), tokenizer, labels, batch_size, max_prompt_tokens, name, revision, precision)

    def prepare(self, prompts: list[str], ids: list[str]) -> list[list[int]]:
        """Tokenize, validate label continuations for every prompt, reject oversized."""
        all_ids, oversized = [], []
        for prompt, qid in zip(prompts, ids):
            p_ids = encode(self.tokenizer, prompt)
            conts = [continuation_ids(self.tokenizer, prompt, label, p_ids) for label in self.labels]
            if self.continuations is None:
                if conts[0] == conts[1]:
                    raise ValueError("the two labels tokenize identically")
                self.continuations = conts
            elif conts != self.continuations:
                raise ValueError(f"label continuation tokens changed for {qid}: {conts} vs {self.continuations}")
            if len(p_ids) + max(map(len, conts)) > self.max_prompt_tokens:
                oversized.append(f"{qid} ({len(p_ids)} tokens)")
            all_ids.append(p_ids)
        if oversized:
            raise OversizedPromptError(f"prompts exceed max_prompt_tokens={self.max_prompt_tokens}: {oversized}")
        return all_ids

    @property
    def single_token(self) -> bool:
        return self.continuations is not None and all(len(c) == 1 for c in self.continuations)

    def score(self, prompts: list[str], ids: list[str]) -> tuple[np.ndarray, np.ndarray]:
        """Log odds (float64) and prompt token counts, aligned with ``prompts``."""
        self.calls += 1
        token_ids = self.prepare(prompts, ids)
        if self.single_token:
            log_odds = self._fast_all(token_ids, ids)
        else:
            log_odds = np.array([self.reference_log_odds(t) for t in token_ids], dtype=np.float64)
        bad = [qid for qid, z in zip(ids, log_odds) if not np.isfinite(z)]
        if bad:
            raise FloatingPointError(f"non-finite log odds for {bad[:10]} (precision {self.precision})")
        return log_odds, np.array([len(t) for t in token_ids], dtype=np.int64)

    def _fast_all(self, token_ids: list[list[int]], ids: list[str]) -> np.ndarray:
        """Group by length (longest first), score in batches, restore input order.

        On CUDA out-of-memory the same uncommitted rows are retried with half
        the batch size, down to one.
        """
        import torch

        lengths = np.array([len(t) for t in token_ids])
        order = np.argsort(-lengths, kind="stable")
        out = np.full(len(token_ids), np.nan)
        prefix = self._cache_prefix(token_ids)
        start = 0
        while start < len(order):
            rows = order[start:start + self.batch_size]
            try:
                values = self._forward_last([token_ids[r] for r in rows], prefix)
            except torch.cuda.OutOfMemoryError:
                values = None
            if values is None:
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                if self.batch_size == 1:
                    raise RuntimeError(f"CUDA out of memory on a single prompt: {ids[rows[0]]} "
                                       f"with {lengths[rows[0]]} tokens; reduce max_prompt_tokens or use a larger GPU")
                self.batch_size //= 2
                self.retries += 1
                continue
            out[rows] = values
            start += len(rows)
        return out

    def _cache_prefix(self, token_ids: list[list[int]]):
        """(length, key/value cache) of the tokens shared by all prompts, or None if not worthwhile.

        Within a shard every prompt starts with the same demonstrations, so they are run once.
        """
        import torch

        if self.head is None or len(token_ids) < 2:
            return None
        first, last = min(token_ids), max(token_ids)  # their common prefix is shared by every prompt
        shared = next((i for i, (a, b) in enumerate(zip(first, last)) if a != b), min(len(first), len(last)))
        shared = min(shared, min(map(len, token_ids)) - 1)  # every prompt keeps at least one token to run
        if shared < 8:
            return None
        with torch.inference_mode():
            out = self.body(input_ids=torch.tensor([token_ids[0][:shared]], device=self.device), use_cache=True)
        return shared, out.past_key_values

    def _forward_suffixes(self, batch: list[list[int]], prefix) -> np.ndarray:
        """Log odds when the first ``shared`` tokens are cached. Suffixes are right-padded: padding
        comes after the position that is read, so causal attention never sees it."""
        import copy

        import torch

        shared, cache = prefix
        cache = copy.deepcopy(cache)  # the forward pass appends to it
        cache.batch_repeat_interleave(len(batch))
        ends = torch.tensor([len(ids) - shared - 1 for ids in batch], device=self.device)
        input_ids = torch.full((len(batch), int(ends.max()) + 1), self.pad_id, dtype=torch.long)
        mask = torch.zeros((len(batch), shared + input_ids.shape[1]), dtype=torch.long)
        for r, ids in enumerate(batch):
            input_ids[r, :len(ids) - shared] = torch.tensor(ids[shared:], dtype=torch.long)
            mask[r, :len(ids)] = 1
        with torch.inference_mode():
            hidden = self.body(input_ids=input_ids.to(self.device), attention_mask=mask.to(self.device),
                               past_key_values=cache, use_cache=True).last_hidden_state
            hidden = hidden[torch.arange(len(batch), device=self.device), ends]
            scores = self._fp32_logits(hidden, [self.continuations[0][0], self.continuations[1][0]])
            return (scores[:, 1] - scores[:, 0]).double().cpu().numpy()

    def _forward_last(self, batch: list[list[int]], prefix=None) -> np.ndarray:
        """Log odds for a left-padded batch. Each prompt ends at column -1."""
        import torch

        if prefix is not None:
            return self._forward_suffixes(batch, prefix)
        width = max(map(len, batch))
        input_ids = torch.full((len(batch), width), self.pad_id, dtype=torch.long)
        attention_mask = torch.zeros((len(batch), width), dtype=torch.long)
        for r, ids in enumerate(batch):
            input_ids[r, width - len(ids):] = torch.tensor(ids, dtype=torch.long)
            attention_mask[r, width - len(ids):] = 1
        input_ids, attention_mask = input_ids.to(self.device), attention_mask.to(self.device)
        position_ids = attention_mask.long().cumsum(-1) - 1
        position_ids.masked_fill_(attention_mask == 0, 0)
        kwargs = dict(input_ids=input_ids, attention_mask=attention_mask, position_ids=position_ids, use_cache=False)
        if self.supports_logits_to_keep:
            kwargs["logits_to_keep"] = 1
        neg, pos = self.continuations[0][0], self.continuations[1][0]
        with torch.inference_mode():
            if self.head is not None:
                kwargs.pop("logits_to_keep", None)
                hidden = self.body(**kwargs).last_hidden_state[:, -1, :]
                scores = self._fp32_logits(hidden, [neg, pos])
            else:
                scores = self.model(**kwargs).logits[:, -1, :].float()[:, [neg, pos]]
            log_odds = (scores[:, 1] - scores[:, 0]).double().cpu().numpy()
        del scores
        return log_odds

    def _fp32_logits(self, hidden, rows=None):
        """Output-head logits in float32 for ``hidden`` (..., d); all vocabulary rows by default."""
        import torch

        weight, bias = self.head.weight, self.head.bias
        if rows is not None:
            weight, bias = weight[rows], (bias[rows] if bias is not None else None)
        return torch.nn.functional.linear(hidden.float(), weight.float(),
                                          bias.float() if bias is not None else None)

    def reference_log_odds(self, prompt_ids: list[int]) -> float:
        """Teacher-forced sequence log-probability difference on one unpadded input."""
        import torch

        L = len(prompt_ids)
        totals = []
        for cont in self.continuations:
            full = torch.tensor([prompt_ids + cont], dtype=torch.long, device=self.device)
            with torch.inference_mode():
                if self.head is not None:
                    hidden = self.body(input_ids=full, use_cache=False).last_hidden_state[0, L - 1:L - 1 + len(cont)]
                    logits = self._fp32_logits(hidden)
                else:
                    logits = self.model(input_ids=full, use_cache=False).logits[0, L - 1:L - 1 + len(cont)].float()
                logp = torch.log_softmax(logits, dim=-1).double()
            totals.append(sum(float(logp[t, cont[t]]) for t in range(len(cont))))
        return totals[1] - totals[0]

    def self_check(self, prompts: list[str], ids: list[str], log_odds: np.ndarray) -> float:
        """Re-score the shortest and longest prompt alone (unpadded) and return the
        largest absolute probability difference from the batched result."""
        if not self.single_token:
            return 0.0
        token_ids = self.prepare(prompts, ids)
        lengths = [len(t) for t in token_ids]
        picks = sorted({int(np.argmin(lengths)), int(np.argmax(lengths))})
        alone = np.array([self._forward_last([token_ids[i]])[0] for i in picks])
        return float(np.max(np.abs(stable_sigmoid(alone) - stable_sigmoid(log_odds[picks]))))

    def sync(self) -> None:
        import torch

        if torch.cuda.is_available():
            torch.cuda.synchronize()

    def close(self) -> None:
        """Release model memory before CPU analysis or loading another model."""
        import torch

        self.model = self.body = self.head = None  # head and body are parts of the model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
