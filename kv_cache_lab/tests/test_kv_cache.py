"""CPU FP32 contracts. Missing student TODOs deliberately fail, never skip."""

from copy import deepcopy

import pytest
import torch

from cs336_basics.transformer import TransformerLM
from kv_cache_lab.generate import compare_generations, generate_cached, generate_uncached
from kv_cache_lab.kv_cache import CacheTransformerLM, LabConfig, ShapeTrace, make_causal_mask, make_positions


@pytest.fixture(autouse=True, scope="module")
def cpu_inference():
    old_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    with torch.inference_mode():
        yield
    torch.set_num_threads(old_threads)


@pytest.fixture
def model():
    with torch.random.fork_rng():
        torch.manual_seed(42)
        return CacheTransformerLM(LabConfig()).cpu().float().eval()


@pytest.fixture
def tokens():
    return torch.tensor([[3, 7, 11, 2, 9, 4, 1, 8, 6], [8, 2, 6, 4, 1, 3, 9, 7, 5]])


def close(actual, expected):
    torch.testing.assert_close(actual, expected, rtol=1e-4, atol=1e-5)


def snapshot(cache):
    return tuple((k.clone(), v.clone()) for k, v in cache)


def assert_cache_shape(model, cache, batch, length):
    assert isinstance(cache, tuple)
    assert len(cache) == model.config.num_layers
    expected = (batch, model.config.num_heads, length, model.config.head_dim)
    for layer in cache:
        assert isinstance(layer, tuple) and len(layer) == 2
        for tensor in layer:
            assert tuple(tensor.shape) == expected
            assert tensor.dtype == torch.float32 and tensor.device.type == "cpu"
            assert not tensor.requires_grad


def test_reuse_existing_modules_and_uncached_logits():
    with torch.random.fork_rng():
        torch.manual_seed(3)
        config = LabConfig()
        original = TransformerLM(**config.transformer_kwargs()).eval()
        reference = deepcopy(original)
        lab = CacheTransformerLM(config, base=original).eval()
    assert lab.token_embedding is original.token_embedding
    assert lab.norm is original.norm and lab.lm_head is original.lm_head
    for wrapped, old in zip(lab.transformer_blocks, original.transformer_blocks, strict=True):
        assert wrapped.attn.base is old.attn
        assert wrapped.ffn is old.ffn
        assert wrapped.norm1 is old.norm1 and wrapped.norm2 is old.norm2
    ids = torch.tensor([[2, 8, 1, 6, 4]])
    logits, cache = lab(ids)
    close(logits, reference(ids))
    assert cache is None


def test_uncached_batch_shape(model, tokens):
    logits, cache = model(tokens)
    assert logits.shape == (2, 9, 100)
    assert torch.isfinite(logits).all()
    assert cache is None


def test_uncached_generation_prefix_and_step_logits(model, tokens):
    prompt = tokens[:, :5].clone()
    before = prompt.clone()
    observed = []
    handle = model.transformer_blocks[0].attn.base.qkv_proj.register_forward_pre_hook(
        lambda module, args: observed.append(args[0].shape[1])
    )
    try:
        result = generate_uncached(model, prompt, 4)
    finally:
        handle.remove()
    assert observed == [5, 6, 7, 8], "Each uncached step must process the full prefix"
    assert result.tokens.shape == (2, 9)
    assert result.tokens.dtype == torch.long
    assert torch.equal(prompt, before)
    assert torch.equal(result.tokens[:, :5], before)
    assert len(result.step_logits) == 4
    for step, logits in enumerate(result.step_logits):
        expected, _ = model(result.tokens[:, : 5 + step])
        close(logits, expected[:, -1])
        assert logits.shape == (2, 100) and not logits.requires_grad
        assert torch.equal(result.tokens[:, 5 + step], logits.argmax(dim=-1))


@pytest.mark.parametrize("generator", [generate_uncached, generate_cached])
def test_zero_new_tokens_is_noop(model, tokens, generator):
    result = generator(model, tokens, 0)
    assert torch.equal(result.tokens, tokens)
    assert len(result.step_logits) == 0


@pytest.mark.parametrize("batch", [1, 2])
def test_prefill_cache_shape_and_logits(model, tokens, batch):
    prompt = tokens[:batch, :5]
    expected, _ = model(prompt)
    actual, cache = model(prompt, use_cache=True)
    assert_cache_shape(model, cache, batch, 5)
    close(actual, expected)


def test_decode_grows_by_one_and_keeps_history(model, tokens):
    _, old_cache = model(tokens[:, :5], use_cache=True)
    saved = snapshot(old_cache)
    actual, new_cache = model(tokens[:, 5:6], old_cache, use_cache=True)
    assert_cache_shape(model, new_cache, 2, 6)
    expected, _ = model(tokens[:, :6])
    close(actual, expected[:, -1:])
    for old, new, frozen in zip(old_cache, new_cache, saved, strict=True):
        for old_tensor, new_tensor, frozen_tensor in zip(old, new, frozen, strict=True):
            torch.testing.assert_close(old_tensor, frozen_tensor, rtol=0, atol=0)
            torch.testing.assert_close(new_tensor[..., :5, :], frozen_tensor, rtol=0, atol=0)


def test_layers_own_distinct_caches(model, tokens):
    _, cache = model(tokens[:, :5], use_cache=True)
    assert len(cache) == 2
    assert cache[0][0].data_ptr() != cache[1][0].data_ptr()
    assert cache[0][1].data_ptr() != cache[1][1].data_ptr()
    assert not torch.allclose(cache[0][0], cache[1][0])
    assert not torch.allclose(cache[0][1], cache[1][1])


@pytest.mark.parametrize("past,new,expected", [(0, 5, [0, 1, 2, 3, 4]), (5, 1, [5]), (6, 2, [6, 7])])
def test_positions_absolute_offset(past, new, expected):
    positions = make_positions(past, new, device=torch.device("cpu"))
    assert positions.dtype == torch.long and positions.device.type == "cpu"
    assert positions.tolist() == expected


@pytest.mark.parametrize("past,new", [(-1, 1), (0, 0), (3, -1)])
def test_positions_reject_invalid_lengths(past, new):
    with pytest.raises(ValueError):
        make_positions(past, new, device=torch.device("cpu"))


@pytest.mark.parametrize(
    "past,new,expected",
    [
        (0, 3, [[True, False, False], [True, True, False], [True, True, True]]),
        (3, 2, [[True, True, True, True, False], [True, True, True, True, True]]),
        (5, 1, [[True, True, True, True, True, True]]),
    ],
)
def test_mask_absolute_query_positions(past, new, expected):
    mask = make_causal_mask(past, new, device=torch.device("cpu"))
    assert mask.dtype == torch.bool and mask.device.type == "cpu"
    assert mask.shape == (new, past + new)
    assert torch.equal(mask, torch.tensor(expected))


def test_rope_receives_only_new_absolute_positions(model, tokens):
    observations = []

    def observe(module, args, output):
        observations.append((tuple(args[0].shape), args[1].clone(), output.clone()))

    attention = model.transformer_blocks[0].attn
    handle = attention.base.rope.register_forward_hook(observe)
    try:
        x = model.token_embedding(tokens)
        _, cache = attention(x[:, :5], use_cache=True)
        assert len(observations) == 2, "One RoPE call for new Q, one for new K"
        # The stored K must be exactly one of the observed rotated outputs.
        assert any(torch.equal(cache[0], item[2]) for item in observations)
        _, cache = attention(x[:, 5:6], cache, use_cache=True)
        _, cache = attention(x[:, 6:8], cache, use_cache=True)
    finally:
        handle.remove()
    assert len(observations) == 6
    for segment, positions in zip(
        [observations[:2], observations[2:4], observations[4:]], [[0, 1, 2, 3, 4], [5], [6, 7]], strict=True
    ):
        for shape, actual_positions, _ in segment:
            assert shape == (2, 4, len(positions), 16)
            assert actual_positions.dtype == torch.long
            assert actual_positions.tolist() == positions


def test_history_key_is_not_rotated_again(model, tokens):
    _, cache = model(tokens[:, :5], use_cache=True)
    original = snapshot(cache)
    for start, stop in [(5, 6), (6, 8), (8, 9)]:
        _, cache = model(tokens[:, start:stop], cache, use_cache=True)
        for current, frozen in zip(cache, original, strict=True):
            for actual, expected in zip(current, frozen, strict=True):
                torch.testing.assert_close(actual[..., :5, :], expected, rtol=0, atol=0)


@pytest.mark.parametrize("chunks", [(5, 1, 1, 2), (2, 3, 4), (9,)])
def test_chunk_logits_match_full_sequence_at_every_position(model, tokens, chunks):
    expected, _ = model(tokens)
    cache = None
    offset = 0
    for length in chunks:
        actual, cache = model(tokens[:, offset : offset + length], cache, use_cache=True)
        close(actual, expected[:, offset : offset + length])
        offset += length
        assert_cache_shape(model, cache, 2, offset)
    assert offset == tokens.shape[1]


def test_chunk_mask_prevents_future_leakage(model, tokens):
    _, cache = model(tokens[:, :5], use_cache=True)
    chunk = tokens[:, 5:8].clone()
    changed = chunk.clone()
    changed[:, -1] = (changed[:, -1] + 17) % model.config.vocab_size
    before = snapshot(cache)
    first, _ = model(chunk, cache, use_cache=True)
    second, _ = model(changed, cache, use_cache=True)
    close(first[:, :-1], second[:, :-1])
    assert not torch.allclose(first[:, -1], second[:, -1]), "Perturbation must affect its own output"
    for old, frozen in zip(cache, before, strict=True):
        for actual, expected in zip(old, frozen, strict=True):
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_decode_projection_only_processes_new_tokens(model, tokens):
    seen = [[] for _ in model.transformer_blocks]
    handles = []
    for index, block in enumerate(model.transformer_blocks):

        def observe(module, args, index=index):
            seen[index].append(args[0].shape[1])

        handles.append(block.attn.base.qkv_proj.register_forward_pre_hook(observe))
    try:
        _, cache = model(tokens[:, :5], use_cache=True)
        _, cache = model(tokens[:, 5:6], cache, use_cache=True)
        model(tokens[:, 6:8], cache, use_cache=True)
    finally:
        for handle in handles:
            handle.remove()
    assert seen == [[5, 1, 2], [5, 1, 2]]


def test_multiple_decode_steps_match_uncached_final_logits(model, tokens):
    _, cache = model(tokens[:, :3], use_cache=True)
    for stop in range(4, 10):
        actual, cache = model(tokens[:, stop - 1 : stop], cache, use_cache=True)
        expected, _ = model(tokens[:, :stop])
        close(actual[:, -1], expected[:, -1])
    assert_cache_shape(model, cache, 2, 9)


def test_generated_step_logits_and_tokens_agree(model, tokens):
    prompt = tokens[:, :5].clone()
    before = prompt.clone()
    uncached = generate_uncached(model, prompt, 5)
    lengths = []
    handle = model.transformer_blocks[0].attn.base.qkv_proj.register_forward_pre_hook(
        lambda module, args: lengths.append(args[0].shape[1])
    )
    try:
        cached = generate_cached(model, prompt, 5)
    finally:
        handle.remove()
    assert lengths == [5, 1, 1, 1, 1]
    assert len(cached.step_logits) == 5
    assert cached.tokens.shape == (2, 10)
    assert torch.equal(prompt, before)
    compare_generations(uncached, cached)
    for step, logits in enumerate(cached.step_logits):
        expected, _ = model(cached.tokens[:, : 5 + step])
        close(logits, expected[:, -1])
        assert not logits.requires_grad


def test_new_request_does_not_inherit_previous_cache(model, tokens):
    model(tokens[:, :7], use_cache=True)
    actual, cache = model(tokens[:, 2:5], use_cache=True)
    expected, _ = model(tokens[:, 2:5])
    close(actual, expected)
    assert_cache_shape(model, cache, 2, 3)


def test_trace_records_prefill_and_incremental_shapes(model, tokens):
    trace = ShapeTrace(echo=False)
    _, cache = model(tokens[:, :5], use_cache=True, trace=trace)
    _, cache = model(tokens[:, 5:6], cache, use_cache=True, trace=trace)
    model(tokens[:, 6:8], cache, use_cache=True, trace=trace)
    assert len(trace.events) == 6
    for call, (past, new) in enumerate([(0, 5), (5, 1), (6, 2)]):
        for layer in range(2):
            event = trace.events[call * 2 + layer]
            assert event["layer"] == layer
            assert event["phase"] == ("prefill" if past == 0 else "decode")
            assert tuple(event["input_shape"]) == (2, new, 64)
            for key in ["q_shape", "k_new_shape", "v_new_shape"]:
                assert tuple(event[key]) == (2, 4, new, 16)
            for key in ["k_shape", "v_shape"]:
                assert tuple(event[key]) == (2, 4, past + new, 16)
            assert tuple(event["scores_shape"]) == (2, 4, new, past + new)
            assert event["cache_length"] == past + new
            assert event["positions"] == list(range(past, past + new))
            assert event["shape_source"] == "actual"


def test_context_boundary(model):
    prompt = torch.ones((1, 127), dtype=torch.long)
    _, cache = model(prompt, use_cache=True)
    actual, cache = model(prompt[:, :1], cache, use_cache=True)
    assert actual.shape == (1, 1, 100)
    assert_cache_shape(model, cache, 1, 128)
    with pytest.raises(ValueError):
        model(prompt[:, :1], cache, use_cache=True)


@pytest.mark.parametrize("kind", ["layer_count", "length", "batch", "heads", "head_dim", "dtype", "kv_length"])
def test_malformed_cache_rejected(model, tokens, kind):
    _, cache = model(tokens[:, :5], use_cache=True)
    broken = list(snapshot(cache))
    k, v = broken[0]
    if kind == "layer_count":
        broken.pop()
    elif kind == "length":
        broken[0] = (k[..., :-1, :], v[..., :-1, :])
    elif kind == "batch":
        broken[0] = (k[:1], v[:1])
    elif kind == "heads":
        broken[0] = (k[:, :2], v[:, :2])
    elif kind == "head_dim":
        broken[0] = (k[..., :8], v[..., :8])
    elif kind == "dtype":
        broken[0] = (k.double(), v.double())
    else:
        broken[0] = (k, v[..., :-1, :])
    with pytest.raises(ValueError):
        model(tokens[:, 5:6], tuple(broken), use_cache=True)


def test_empty_model_input_rejected(model, tokens):
    with pytest.raises(ValueError):
        model(tokens[:, :0], use_cache=True)
