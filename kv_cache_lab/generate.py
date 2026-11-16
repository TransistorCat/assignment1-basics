"""Student generation TODOs and a provided CPU FP32 comparison entry point."""

import argparse
from dataclasses import dataclass

import torch

from .kv_cache import CacheTransformerLM, LabConfig, ShapeTrace


@dataclass
class GenerationResult:
    tokens: torch.Tensor
    step_logits: tuple[torch.Tensor, ...]


def validate_generation(model: CacheTransformerLM, prompt: torch.Tensor, max_new_tokens: int) -> None:
    """Shared CLI bounds. Conservative budget also leaves room for final token."""
    if prompt.ndim != 2 or prompt.shape[0] == 0 or prompt.shape[1] == 0:
        raise ValueError("prompt must be a nonempty [B,P] tensor")
    if prompt.dtype != torch.long:
        raise ValueError("prompt must have dtype torch.long")
    if max_new_tokens < 0:
        raise ValueError("max_new_tokens must be nonnegative")
    if prompt.shape[1] + max_new_tokens > model.config.max_seq_len:
        raise ValueError("prompt plus generation budget exceeds context length")


@torch.inference_mode()
def generate_uncached(
    model: CacheTransformerLM,
    prompt: torch.Tensor,
    max_new_tokens: int,
    *,
    trace: ShapeTrace | None = None,
) -> GenerationResult:
    """Greedy full-prefix generation. Logits: one [B,Vocab] tensor per choice."""
    validate_generation(model, prompt, max_new_tokens)
    # TODO P1: start here. Requirements and zero-step behavior: assignment.md, Part 1.
    step_logits = ()
    for _ in range(max_new_tokens):
        # 得到模型的输出logits,有B个样本，每个样本有T个token，每个token有Vocab个类别的logits
        logits,_=model(prompt, use_cache=False, trace=trace)  # (B,T,Vocab)
        # 选择最后一个位置的 logits
        last_logits = torch.select(logits, 1, -1) # (B,Vocab)
        # 选择最大概率的 token ID
        next_token_ids = torch.argmax(last_logits, dim=-1, keepdim=True) # (B,1)
        # 拼接新tokenID 
        prompt = torch.cat((prompt, next_token_ids), dim=1) # (B,T+1) 

        step_logits = step_logits + (last_logits,)
        

    
    return GenerationResult(tokens=prompt, step_logits=step_logits)


@torch.inference_mode()
def generate_cached(
    model: CacheTransformerLM,
    prompt: torch.Tensor,
    max_new_tokens: int,
    *,
    trace: ShapeTrace | None = None,
) -> GenerationResult:
    """Same result contract; explicit local cache, one prefill then incremental input."""
    validate_generation(model, prompt, max_new_tokens)
    # TODO P2-generation: implement after the model's cache path is available.
    raise NotImplementedError("P2-generation: implement generate_cached")


def compare_generations(first: GenerationResult, second: GenerationResult, *, verbose: bool = False) -> None:
    """Check every step's logits before checking IDs. This is test infrastructure."""
    assert len(first.step_logits) == len(second.step_logits), "different generation step counts"
    for index, (left, right) in enumerate(zip(first.step_logits, second.step_logits, strict=True)):
        torch.testing.assert_close(left, right, rtol=1e-4, atol=1e-5, msg=f"logits at step {index}")
        if verbose:
            print(f"step={index} max_abs_logit_error={(left - right).abs().max().item():.8g}")
    torch.testing.assert_close(first.tokens, second.tokens, rtol=0, atol=0)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["uncached", "cached", "compare"], default="compare")
    parser.add_argument("--prompt-length", type=int, default=5)
    parser.add_argument("--new-tokens", type=int, default=4)
    parser.add_argument("--max-seq-len", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--trace", action="store_true")
    args = parser.parse_args()
    if min(args.prompt_length, args.batch_size, args.threads, args.max_seq_len) <= 0 or args.new_tokens < 0:
        parser.error("lengths, batch size and threads must be positive; new-tokens may be zero")
    if args.prompt_length + args.new_tokens > args.max_seq_len:
        parser.error("prompt plus new-tokens exceeds max-seq-len")
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    model = CacheTransformerLM(LabConfig(max_seq_len=args.max_seq_len)).cpu().float().eval()
    prompt = torch.randint(model.config.vocab_size, (args.batch_size, args.prompt_length))
    trace = ShapeTrace() if args.trace else None
    if args.mode == "uncached":
        result = generate_uncached(model, prompt, args.new_tokens, trace=trace)
    elif args.mode == "cached":
        result = generate_cached(model, prompt, args.new_tokens, trace=trace)
    else:
        uncached = generate_uncached(model, prompt, args.new_tokens, trace=trace)
        result = generate_cached(model, prompt, args.new_tokens, trace=trace)
        compare_generations(uncached, result, verbose=True)
        print("All per-step logits and generated IDs agree.")
    print("tokens:", result.tokens.tolist())


if __name__ == "__main__":
    main()
