"""Reuse the student's modules. Implement only the marked cache-path TODOs."""

import json
from dataclasses import dataclass
from typing import Any

from einops import rearrange
import torch
from torch import nn

from cs336_basics.MHA import MultiHeadSelfAttention, scaled_dot_product_attention
from cs336_basics.transformer import TransformerBlock, TransformerLM

# Reuse cs336_basics.MHA.scaled_dot_product_attention in your implementation.
KVCache = tuple[torch.Tensor, torch.Tensor]
ModelCache = tuple[KVCache, ...]


@dataclass(frozen=True)
class LabConfig:
    d_model: int = 64
    num_heads: int = 4
    num_layers: int = 2
    vocab_size: int = 100
    max_seq_len: int = 128
    d_ff: int = 128
    rope_theta: float = 10000.0

    @property
    def head_dim(self) -> int:
        return self.d_model // self.num_heads

    def transformer_kwargs(self) -> dict[str, int | float]:
        return {
            "d_model": self.d_model,
            "num_heads": self.num_heads,
            "num_layers": self.num_layers,
            "vocab_size": self.vocab_size,
            "context_length": self.max_seq_len,
            "d_ff": self.d_ff,
            "rope_theta": self.rope_theta,
        }


class ShapeTrace:
    """Small observer; timing runs must not attach it. Field contract: assignment.md."""

    def __init__(self, *, echo: bool = True):
        self.echo = echo
        self.events: list[dict[str, Any]] = []

    def record(self, **event: Any) -> None:
        self.events.append(event)
        if self.echo:
            print(json.dumps(event, ensure_ascii=False))

# 本次输入的每个 Token 在完整序列中处于哪个位置。
def make_positions(past_length: int, new_length: int, *, device: torch.device) -> torch.Tensor:
    """Return shared absolute positions, long [T]. Reject P<0 and T<=0."""
    # TODO P3-position: see Part 3; no RoPE formula needs to be rewritten.
    if past_length < 0 or new_length <= 0:
        raise ValueError("past_length must be nonnegative and new_length must be positive")
    positions = torch.arange(past_length ,past_length+new_length, dtype=torch.long, device=device)
    return positions


def make_causal_mask(past_length: int, new_length: int, *, device: torch.device) -> torch.Tensor:
    """Return bool [T,P+T]; True means visible. Reject P<0 and T<=0."""
    # TODO P3-mask: support both single-token and multi-token incremental input.
    if past_length < 0 or new_length <= 0:
        raise ValueError("past_length must be nonnegative and new_length must be positive")
    # 生成一个下三角矩阵，表示每个新token可以看到的位置
    mask = torch.tril(torch.ones(new_length, past_length + new_length, dtype=torch.bool, device=device),diagonal=past_length)
    return mask     



class CacheAttention(nn.Module):
    """Adapter owning the existing MHA, including its projection weights and RoPE."""

    def __init__(self, base: MultiHeadSelfAttention):
        super().__init__()
        self.base = base

    def forward(
        self,
        x: torch.Tensor,
        past_key_value: KVCache | None = None,
        *,
        use_cache: bool = False,
        trace: ShapeTrace | None = None,
        layer_index: int = 0,
    ) -> tuple[torch.Tensor, KVCache | None]:
        """x [B,T,d_model] -> output [B,T,d_model], optional present (K,V)."""
        if not use_cache:
            if past_key_value is not None:
                raise ValueError("past_key_value requires use_cache=True")
            # Shared 1-D positions avoid the existing RoPE batch/head broadcast issue.
            positions = torch.arange(x.shape[1], device=x.device)
            handle = None
            if trace is not None:

                def observe_projection(module, args, packed):
                    # Observe the real projection. Internal logical shapes follow the
                    # unchanged baseline implementation; do not recompute attention.
                    batch, length, _ = packed.shape
                    shape = (batch, self.base.num_heads, length, self.base.d_k)
                    trace.record(
                        layer=layer_index,
                        phase="uncached",
                        input_shape=tuple(x.shape),
                        q_shape=shape,
                        k_new_shape=shape,
                        v_new_shape=shape,
                        k_shape=shape,
                        v_shape=shape,
                        scores_shape=(batch, self.base.num_heads, length, length),
                        cache_length=0,
                        positions=positions.tolist(),
                        shape_source="baseline_contract",
                    )

                handle = self.base.qkv_proj.register_forward_hook(observe_projection)
            try:
                return self.base(x, token_positions=positions), None
            finally:
                if handle is not None:
                    handle.remove()

        # TODO P2-attention: cached attention using the existing modules.
        q_proj, k_proj, v_proj = torch.chunk(self.base.qkv_proj(x), 3, dim=-1) 
        # 根据 self.num_heads 将 q_proj, k_proj, v_proj 重新排列为 (batch_size, num_heads, seq_len, d_k)
        range_q = rearrange(q_proj, 'b s (h d) -> b h s d', h=self.base.num_heads)
        range_k = rearrange(k_proj, 'b s (h d) -> b h s d', h=self.base.num_heads)
        range_v = rearrange(v_proj, 'b s (h d) -> b h s d', h=self.base.num_heads)

        # 计算 RoPE
        token_positions = make_positions(past_length=past_key_value[0].shape[2] if past_key_value is not None else 0, new_length=x.shape[1], device=x.device)
        if token_positions is None:
            token_positions = torch.arange(x.size(1), device=x.device).unsqueeze(0).expand(x.size(0), -1)  # (batch_size, seq_len)
        
        if hasattr(self.base, 'rope'):
            rope_q = self.base.rope(range_q, token_positions)
            rope_k = self.base.rope(range_k, token_positions)
        else:
            rope_q = range_q
            rope_k = range_k

        past_k = past_key_value[0] if past_key_value is not None else torch.empty(0, device=x.device)
        past_v = past_key_value[1] if past_key_value is not None else torch.empty(0, device=x.device)
        present_k = torch.cat((past_k, rope_k), dim=2)  # (B,H,P+T,D)
        present_v = torch.cat((past_v, range_v), dim=2)  # (B,H,P+T,D)
        present = (present_k, present_v)

        mask = make_causal_mask(past_length=past_k.shape[2] if past_key_value is not None else 0, new_length=x.shape[1], device=x.device)  # (T,P+T)
        # 计算缩放点积注意力
        attn_output = scaled_dot_product_attention(rope_q, present_k, present_v, mask=mask)  # (batch_size, num_heads, seq_len, d_k)

        range_attn_output = rearrange(attn_output, 'b h s d -> b s (h d)')  # (batch_size, seq_len, d_model)

        out = self.base.out_proj(range_attn_output)  # (batch_size, seq_len, d_model)
        # Contract and trace fields: assignment.md, Parts 2 and 3, experiment B.


        return out, present


class CacheBlock(nn.Module):
    """Same modules and pre-norm residual structure as the existing Block."""

    def __init__(self, base: TransformerBlock):
        super().__init__()
        self.attn = CacheAttention(base.attn)
        self.norm1 = base.norm1
        self.norm2 = base.norm2
        self.ffn = base.ffn

    def forward(
        self,
        x: torch.Tensor,
        past_key_value: KVCache | None = None,
        *,
        use_cache: bool = False,
        trace: ShapeTrace | None = None,
        layer_index: int = 0,
    ) -> tuple[torch.Tensor, KVCache | None]:
        if not use_cache:
            if past_key_value is not None:
                raise ValueError("past_key_value requires use_cache=True")
            attention, _ = self.attn(self.norm1(x), trace=trace, layer_index=layer_index)
            x = x + attention
            return x + self.ffn(self.norm2(x)), None

        # TODO P2-block: preserve the existing Block's computation and return its cache.

        raise NotImplementedError("P2-block: implement cached CacheBlock.forward")


class CacheTransformerLM(nn.Module):
    """Thin adapter; receives existing modules, never reinitializes their weights."""

    def __init__(self, config: LabConfig, *, base: TransformerLM | None = None):
        super().__init__()
        self.config = config
        if base is None:
            base = TransformerLM(**config.transformer_kwargs())
        self.token_embedding = base.token_embedding
        self.transformer_blocks = nn.ModuleList([CacheBlock(block) for block in base.transformer_blocks])
        self.norm = base.norm
        self.lm_head = base.lm_head

    def forward(
        self,
        tokens: torch.Tensor,
        past_key_values: ModelCache | None = None,
        *,
        use_cache: bool = False,
        trace: ShapeTrace | None = None,
    ) -> tuple[torch.Tensor, ModelCache | None]:
        """[B,T] -> logits for these T positions, plus per-layer state if requested."""
        if tokens.ndim != 2 or tokens.shape[0] == 0 or tokens.shape[1] == 0:
            raise ValueError("tokens must be a nonempty [B,T] tensor")
        if tokens.dtype != torch.long:
            raise ValueError("tokens must have dtype torch.long")
        if not use_cache:
            if past_key_values is not None:
                raise ValueError("past_key_values requires use_cache=True")
            if tokens.shape[1] > self.config.max_seq_len:
                raise ValueError("context length exceeded")
            x = self.token_embedding(tokens)
            for index, block in enumerate(self.transformer_blocks):
                x, _ = block(x, trace=trace, layer_index=index)
            return self.lm_head(self.norm(x)), None

        # TODO P2-model: validate and route each layer's cache. See interface contract.
        raise NotImplementedError("P2-model: implement cached CacheTransformerLM.forward")
