import numpy as np
import pytest
from conftest import LN3, FakeTokenizer, make_fixed_logit_model

from order_effect.methods import stable_sigmoid
from order_effect.prompts import render
from order_effect.scoring import CausalLMScorer, FixtureScorer, OversizedPromptError

torch = pytest.importorskip("torch")
LABELS = [" negative", " positive"]
DEMOS = [("dull and slow", 0), ("a real joy", 1), ("flat", 0), ("warm , sharp and funny", 1)]
QUERIES = ["fine", "it is not a good film at all , sadly", "great", "an odd , long and rather winding story here",
           "meh", "the cast is warm but the plot is thin"]


def _prompts():
    return [render(DEMOS, q) for q in QUERIES], [f"q{i}" for i in range(len(QUERIES))]


def _scorer(model, tok=None, batch=4, labels=LABELS, max_tokens=512):
    return CausalLMScorer(model, tok or FakeTokenizer(), labels, batch, max_tokens)


def test_mock_logits_give_three_quarters(tokenizer):
    neg, pos = tokenizer.token_id(" negative"), tokenizer.token_id(" positive")
    prompts, ids = _prompts()
    z, counts = _scorer(make_fixed_logit_model(neg, pos, 0.0, LN3)).score(prompts, ids)
    assert np.allclose(stable_sigmoid(z), 0.75, atol=1e-6)
    z, _ = _scorer(make_fixed_logit_model(neg, pos, LN3, 0.0)).score(prompts, ids)
    assert np.allclose(stable_sigmoid(z), 0.25, atol=1e-6)
    assert list(counts) == [len(tokenizer.encode(p, add_special_tokens=False)) for p in prompts]


def test_logits_to_keep_only_when_supported(tokenizer):
    neg, pos = tokenizer.token_id(" negative"), tokenizer.token_id(" positive")
    prompts, ids = _prompts()
    with_keep = make_fixed_logit_model(neg, pos, 0.0, LN3)
    _scorer(with_keep).score(prompts, ids)
    assert all(call["logits_to_keep"] == 1 for call in with_keep.seen)
    z, _ = _scorer(make_fixed_logit_model(neg, pos, 0.0, LN3, keep_param=False)).score(prompts, ids)
    assert np.allclose(stable_sigmoid(z), 0.75)


def test_left_padding_positions_and_mask(tokenizer):
    neg, pos = tokenizer.token_id(" negative"), tokenizer.token_id(" positive")
    model = make_fixed_logit_model(neg, pos, 0.0, 1.0)
    prompts, ids = _prompts()
    _scorer(model, batch=len(prompts)).score(prompts, ids)
    call = model.seen[0]
    mask, positions = call["attention_mask"], call["position_ids"]
    lengths = mask.sum(-1)
    assert (mask[:, -1] == 1).all()  # every real prompt ends at the last column
    for r in range(mask.shape[0]):
        L = int(lengths[r])
        assert positions[r, -L:].tolist() == list(range(L))
        assert (positions[r, :-L] == 0).all() and (mask[r, :-L] == 0).all()


def test_batched_matches_unpadded_and_reference(tiny_model):
    prompts, ids = _prompts()
    batched, _ = _scorer(tiny_model, batch=len(prompts)).score(prompts, ids)
    alone = np.array([_scorer(tiny_model, batch=1).score([p], [i])[0][0] for p, i in zip(prompts, ids)])
    s = _scorer(tiny_model)
    s.prepare(prompts, ids)
    reference = np.array([s.reference_log_odds(s.prepare([p], [i])[0]) for p, i in zip(prompts, ids)])
    assert np.max(np.abs(stable_sigmoid(batched) - stable_sigmoid(alone))) < 1e-5
    assert np.max(np.abs(stable_sigmoid(batched) - stable_sigmoid(reference))) < 1e-5
    assert s.self_check(prompts, ids, batched) < 1e-5


def test_pad_token_value_does_not_matter(tiny_model):
    prompts, ids = _prompts()
    a, _ = _scorer(tiny_model, tok=FakeTokenizer(pad=True), batch=6).score(prompts, ids)
    b, _ = _scorer(tiny_model, tok=FakeTokenizer(pad=False), batch=6).score(prompts, ids)  # EOS used as pad
    assert np.max(np.abs(a - b)) < 1e-4


def test_ids_restored_after_length_sorting(tiny_model):
    prompts, ids = _prompts()
    perm = [3, 0, 5, 1, 4, 2]
    full, _ = _scorer(tiny_model, batch=3).score(prompts, ids)
    shuffled, _ = _scorer(tiny_model, batch=3).score([prompts[i] for i in perm], [ids[i] for i in perm])
    assert np.allclose(shuffled, full[perm], atol=1e-5)


def test_multi_token_labels_use_teacher_forcing(tiny_model, tokenizer):
    labels = [" very negative", " very positive"]
    prompts, ids = _prompts()
    s = _scorer(tiny_model, labels=labels)
    z, _ = s.score(prompts[:2], ids[:2])
    assert not s.single_token
    for prompt, got in zip(prompts[:2], z):  # manual teacher forcing
        p_ids = tokenizer.encode(prompt, add_special_tokens=False)
        totals = []
        for label in labels:
            cont = tokenizer.encode(prompt + label, add_special_tokens=False)[len(p_ids):]
            with torch.no_grad():
                logp = torch.log_softmax(tiny_model(torch.tensor([p_ids + cont])).logits[0].double(), -1)
            totals.append(sum(logp[len(p_ids) - 1 + t, c].item() for t, c in enumerate(cont)))
        assert abs((totals[1] - totals[0]) - got) < 1e-5


def test_stable_extremes(tokenizer):
    neg, pos = tokenizer.token_id(" negative"), tokenizer.token_id(" positive")
    prompts, ids = _prompts()
    with np.errstate(over="raise", invalid="raise", divide="raise"):
        z, _ = _scorer(make_fixed_logit_model(neg, pos, -1000.0, 1000.0)).score(prompts, ids)
        p = stable_sigmoid(np.concatenate([z, -z]))
    assert np.all(np.isfinite(z)) and np.all(np.isfinite(p)) and p.max() == 1.0 and p.min() == 0.0


def test_oversized_prompt_rejected_with_ids(tiny_model):
    prompts, ids = _prompts()
    with pytest.raises(OversizedPromptError, match="q1"):
        _scorer(tiny_model, max_tokens=40).score(prompts, ids)


def test_label_tokens_must_differ_and_stay_constant(tiny_model):
    prompts, ids = _prompts()
    with pytest.raises(ValueError, match="identically"):
        _scorer(tiny_model, labels=[" positive", " positive"]).score(prompts, ids)


def test_oom_retry_halves_batch(tiny_model):
    class OOMOnLargeBatch(torch.nn.Module):
        def __init__(self, inner):
            super().__init__()
            self.inner = inner

        def forward(self, input_ids, attention_mask=None, position_ids=None, use_cache=None, logits_to_keep=0):
            if input_ids.shape[0] > 2:
                raise torch.cuda.OutOfMemoryError("simulated OOM")
            return self.inner(input_ids=input_ids, attention_mask=attention_mask, position_ids=position_ids,
                              use_cache=use_cache, logits_to_keep=logits_to_keep)

    prompts, ids = _prompts()
    expected, _ = _scorer(tiny_model, batch=6).score(prompts, ids)
    s = _scorer(OOMOnLargeBatch(tiny_model), batch=8)
    got, _ = s.score(prompts, ids)
    assert s.retries == 2 and s.batch_size == 2
    assert np.allclose(got, expected, atol=1e-5)


def test_oom_on_single_example_fails_clearly(tiny_model):
    class AlwaysOOM(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.p = torch.nn.Parameter(torch.zeros(1))

        def forward(self, input_ids, attention_mask=None, position_ids=None, use_cache=None, logits_to_keep=0):
            raise torch.cuda.OutOfMemoryError("simulated OOM")

    prompts, ids = _prompts()
    with pytest.raises(RuntimeError, match="single prompt"):
        _scorer(AlwaysOOM(), batch=4).score(prompts, ids)


def test_fixture_scorer_deterministic():
    prompts, ids = _prompts()
    a, _ = FixtureScorer().score(prompts, ids)
    b, _ = FixtureScorer().score(prompts, ids)
    assert np.array_equal(a, b) and np.all(np.isfinite(a))


def test_cached_prefix_matches_full_prompts(tiny_model, tokenizer, monkeypatch):
    """Shared demonstrations are run once; scores equal uncached, unpadded full prompts."""
    prompts, ids = _prompts()
    scorer = _scorer(tiny_model, batch=3)
    shared, _ = scorer._cache_prefix(scorer.prepare(prompts, ids))
    token_ids = scorer.prepare(prompts, ids)
    assert shared >= 8 and len({tuple(t[:shared]) for t in token_ids}) == 1
    cached, _ = scorer.score(prompts, ids)
    alone = np.array([scorer._forward_last([t])[0] for t in token_ids])
    assert np.allclose(cached, alone, atol=1e-5)
    assert np.allclose(cached, [scorer.reference_log_odds(t) for t in token_ids], atol=1e-5)
    assert scorer.self_check(prompts, ids, cached) < 1e-5
    monkeypatch.setattr(scorer, "_cache_prefix", lambda t: None)
    assert np.allclose(cached, scorer.score(prompts, ids)[0], atol=1e-5)


def test_close_releases_the_weights(tokenizer):
    """Regression: a 3B model stayed on the GPU while the next one loaded, because close() kept its layers."""
    import weakref

    from transformers import Qwen2Config, Qwen2ForCausalLM

    config = Qwen2Config(vocab_size=64, hidden_size=16, intermediate_size=32, num_hidden_layers=1,
                         num_attention_heads=2, num_key_value_heads=2)
    model = Qwen2ForCausalLM(config)
    scorer = _scorer(model, tokenizer)
    weights = [weakref.ref(model.lm_head), weakref.ref(model.model)]
    del model
    assert scorer.head is not None
    scorer.close()
    assert [w() for w in weights] == [None, None]
