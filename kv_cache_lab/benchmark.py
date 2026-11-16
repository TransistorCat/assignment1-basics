"""Provided CPU timing harness; calls the student's two generation functions."""

import argparse
import json
import platform
from dataclasses import dataclass
from statistics import median
from time import perf_counter

import torch

from .generate import compare_generations, generate_cached, generate_uncached
from .kv_cache import CacheTransformerLM, LabConfig, ModelCache


def cache_nbytes(cache: ModelCache | None) -> int:
    """Logical bytes of live final K/V tensors, excluding allocator and peak copies."""
    if cache is None:
        return 0
    return sum(tensor.numel() * tensor.element_size() for layer in cache for tensor in layer)


@dataclass
class Sample:
    total_ms: float
    forward_ms: list[float]
    cache_bytes: int


@torch.inference_mode()
def measure_once(model: CacheTransformerLM, prompt: torch.Tensor, new_tokens: int, *, cached: bool) -> Sample:
    """Instrument top-level Forward; never implement a second generation loop here."""
    forward_ms = []
    started = 0.0
    final_cache = None

    def before(module, args):
        nonlocal started
        started = perf_counter()

    def after(module, args, output):
        nonlocal final_cache
        stopped = perf_counter()
        forward_ms.append((stopped - started) * 1000)
        final_cache = output[1]

    pre_hook = model.register_forward_pre_hook(before)
    post_hook = model.register_forward_hook(after)
    generator = generate_cached if cached else generate_uncached
    try:
        start = perf_counter()
        result = generator(model, prompt, new_tokens)
        elapsed_ms = (perf_counter() - start) * 1000
    finally:
        pre_hook.remove()
        post_hook.remove()
    assert len(result.step_logits) == new_tokens
    assert len(forward_ms) == new_tokens, "Expected one Forward per selected token"
    return Sample(elapsed_ms, forward_ms, cache_nbytes(final_cache))


def summarize(samples: list[Sample], *, cached: bool) -> dict:
    steps = len(samples[0].forward_ms)
    decode_means = [sum(s.forward_ms[1:]) / (steps - 1) for s in samples] if steps > 1 else []
    return {
        "total_ms_median": median(s.total_ms for s in samples),
        "prefill_forward_ms_median": median(s.forward_ms[0] for s in samples) if cached else None,
        "decode_forward_mean_ms_median": median(decode_means) if cached and decode_means else None,
        "forward_step_ms_medians": [median(s.forward_ms[i] for s in samples) for i in range(steps)],
        "cache_bytes": samples[-1].cache_bytes,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prompt-lengths", type=int, nargs="+", default=[16, 32, 64, 128])
    parser.add_argument("--new-tokens", type=int, default=16)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--repeats", type=int, default=10)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if min(*args.prompt_lengths, args.new_tokens, args.repeats, args.threads) <= 0 or args.warmup < 0:
        parser.error("prompt lengths, new-tokens, repeats and threads must be positive; warmup may be zero")
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    context = max(args.prompt_lengths) + args.new_tokens
    model = CacheTransformerLM(LabConfig(max_seq_len=context)).cpu().float().eval()
    print(
        json.dumps(
            {
                "environment": {
                    "torch": torch.__version__,
                    "platform": platform.platform(),
                    "processor": platform.processor(),
                    "device": "cpu",
                    "dtype": "float32",
                    "threads": args.threads,
                    "seed": args.seed,
                    "context_length": context,
                    "warmup": args.warmup,
                    "repeats": args.repeats,
                    "new_tokens": args.new_tokens,
                },
                "timing": "perf_counter; Forward hooks; median of repeats; trace disabled",
            },
            ensure_ascii=False,
        )
    )
    for length in args.prompt_lengths:
        prompt = torch.randint(model.config.vocab_size, (1, length))
        compare_generations(
            generate_uncached(model, prompt, args.new_tokens), generate_cached(model, prompt, args.new_tokens)
        )
        for _ in range(args.warmup):
            measure_once(model, prompt, args.new_tokens, cached=False)
            measure_once(model, prompt, args.new_tokens, cached=True)
        samples = {False: [], True: []}
        for repeat in range(args.repeats):
            for cached in [False, True] if repeat % 2 == 0 else [True, False]:
                samples[cached].append(measure_once(model, prompt, args.new_tokens, cached=cached))
        print(
            json.dumps(
                {
                    "prompt_length": length,
                    "generated_tokens": args.new_tokens,
                    "cached_forward_calls": {"prefill": 1, "decode": args.new_tokens - 1},
                    "uncached": summarize(samples[False], cached=False),
                    "cached": summarize(samples[True], cached=True),
                },
                ensure_ascii=False,
            )
        )


if __name__ == "__main__":
    main()
