"""Opt-in real-model smoke checks. Run on Colab with:  python -m pytest -q -m gpu -s

Downloads Qwen2.5-0.5B and SST-2 at the revisions pinned in ORDER_EFFECT_ROOT
(default /content/drive/MyDrive/OrderEffect, else a temporary folder).
"""
import os
from pathlib import Path

import numpy as np
import pytest

from order_effect.config import load_config
from order_effect.methods import stable_sigmoid
from order_effect.prompts import demos_in_order, render

pytestmark = pytest.mark.gpu
torch = pytest.importorskip("torch")
if not torch.cuda.is_available():
    pytest.skip("CUDA GPU not available", allow_module_level=True)


@pytest.fixture(scope="module")
def setup(tmp_path_factory):
    from order_effect.experiment import prepare
    from order_effect.scoring import CausalLMScorer

    default = Path("/content/drive/MyDrive/OrderEffect")
    root = Path(os.environ.get("ORDER_EFFECT_ROOT", default if default.parent.exists() else
                               tmp_path_factory.mktemp("gpu-root")))
    cfg = load_config("pilot")
    data, pins = prepare(root, cfg, resolve_precision_now=True)
    model = cfg["models"][0]
    scorer = CausalLMScorer.from_pretrained(model, pins["models"][model], cfg["labels"], 8,
                                            cfg["max_prompt_tokens"], pins["precision"])
    demo_set = data.demo_set(0)
    queries = sorted(data.queries("development"), key=lambda q: len(q[1]))
    picks = [queries[int(i)] for i in np.linspace(0, len(queries) - 1, 5)]  # five mixed lengths
    prompts = [render(demos_in_order(demo_set, "ACBD"), text) for _, text in picks]
    ids = [q for q, _ in picks]
    yield scorer, prompts, ids
    scorer.close()


def test_labels_are_single_distinct_tokens(setup):
    scorer, prompts, ids = setup
    scorer.prepare(prompts, ids)
    assert scorer.single_token and scorer.continuations[0] != scorer.continuations[1]
    print("label continuation ids:", scorer.continuations)


def test_batched_vs_alone_vs_reference(setup):
    scorer, prompts, ids = setup
    batched, _ = scorer.score(prompts, ids)
    alone = np.array([scorer.score([p], [i])[0][0] for p, i in zip(prompts, ids)])
    token_ids = scorer.prepare(prompts, ids)
    reference = np.array([scorer.reference_log_odds(t) for t in token_ids])
    pb, pa, pr = (stable_sigmoid(x) for x in (batched, alone, reference))
    d_alone, d_ref = np.abs(pb - pa).max(), np.abs(pa - pr).max()
    print(f"precision {scorer.precision}: max |p batched - p alone| = {d_alone:.2e}, "
          f"max |p alone - p reference| = {d_ref:.2e}")
    assert d_alone <= 0.01 and d_ref <= 0.01
    away = np.abs(pa - 0.5) > 0.02
    assert np.array_equal((pb > 0.5)[away], (pa > 0.5)[away])
    assert np.array_equal((pr > 0.5)[away], (pa > 0.5)[away])


def test_same_logits_two_formulas(setup):
    """From one set of logits, sigmoid(difference) equals the two-way softmax."""
    scorer, prompts, ids = setup
    token_ids = scorer.prepare(prompts[:1], ids[:1])[0]
    with torch.inference_mode():
        logits = scorer.model(input_ids=torch.tensor([token_ids], device=scorer.device)).logits[0, -1].float()
    neg, pos = scorer.continuations[0][0], scorer.continuations[1][0]
    two_way = torch.softmax(logits[[neg, pos]], dim=-1)[1].item()
    assert abs(torch.sigmoid(logits[pos] - logits[neg]).item() - two_way) < 1e-5
