"""GPT-2-style decoder with RMSNorm, SwiGLU, rotary position embeddings, and GQA."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass(frozen=True)
class GPTConfig:
    """Defaults use GPT-2 small dimensions; smaller configurations are supported for tests."""

    vocab_size: int = 50257
    d_model: int = 768
    n_heads: int = 12
    n_layers: int = 12
    max_seq_len: int = 1024
    embd_dropout: float = 0.1
    attn_dropout: float = 0.1
    resid_dropout: float = 0.1
    layer_norm_epsilon: float = 1e-5
    rope_base: float = 10000.0
    n_kv_heads: int = 4

    def __post_init__(self) -> None:
        for name in ("vocab_size", "d_model", "n_heads", "n_layers", "max_seq_len", "n_kv_heads"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"{name} must be a positive integer, got {value!r}")
        if self.d_model % self.n_heads != 0:
            raise ValueError("d_model must be divisible by n_heads")
        if self.n_heads % self.n_kv_heads != 0:
            raise ValueError("n_heads must be divisible by n_kv_heads")
        if (self.d_model // self.n_heads) % 2:
            raise ValueError("Each attention head must have an even dimension for RoPE")
        for name in ("embd_dropout", "attn_dropout", "resid_dropout"):
            value = getattr(self, name)
            if not isinstance(value, (int, float)) or not 0 <= value < 1:
                raise ValueError(f"{name} must be in [0, 1)")
        if not math.isfinite(self.layer_norm_epsilon) or self.layer_norm_epsilon <= 0:
            raise ValueError("layer_norm_epsilon must be finite and positive")
        if isinstance(self.rope_base, bool) or not math.isfinite(self.rope_base) or self.rope_base <= 0:
            raise ValueError("rope_base must be finite and positive")

    def to_dict(self) -> dict:
        return asdict(self)


class LayerNorm(nn.Module):
    """Normalize the last dimension with population variance, matching GPT-2 LayerNorm."""

    def __init__(self, d_model: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(d_model))
        self.bias = nn.Parameter(torch.zeros(d_model))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        mean = x.mean(dim=-1, keepdim=True)
        variance = x.var(dim=-1, keepdim=True, unbiased=False)
        return (x - mean) * torch.rsqrt(variance + self.eps) * self.weight + self.bias


class RMSNorm(nn.Module):
    """Normalize the last dimension by its RMS, with scale but no bias."""

    def __init__(self, d_model: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(d_model))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Compute statistics in float32 for low-precision inputs to avoid overflow.
        values = x.float() if x.dtype in (torch.float16, torch.bfloat16) else x
        mean_sq = values.square().mean(dim=-1, keepdim=True)
        normalized = values * torch.rsqrt(mean_sq + self.eps)
        return normalized.to(x.dtype) * self.weight


class NewGELU(nn.Module):
    """GPT-2 tanh GELU approximation, called gelu_new in Hugging Face."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return 0.5 * x * (
            1.0 + torch.tanh(math.sqrt(2.0 / math.pi) * (x + 0.044715 * x.pow(3)))
        )


def precompute_rope(
    head_dim: int, max_len: int, base: float = 10000.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Precompute float32 cosine/sine tables of shape [max_len, head_dim / 2]."""
    if isinstance(head_dim, bool) or not isinstance(head_dim, int) or head_dim <= 0 or head_dim % 2:
        raise ValueError("head_dim must be a positive even integer")
    if isinstance(max_len, bool) or not isinstance(max_len, int) or max_len <= 0:
        raise ValueError("max_len must be a positive integer")
    if isinstance(base, bool) or not math.isfinite(base) or base <= 0:
        raise ValueError("base must be finite and positive")
    indices = torch.arange(0, head_dim, 2, dtype=torch.float32)
    frequencies = 1.0 / (base ** (indices / head_dim))
    positions = torch.arange(max_len, dtype=torch.float32)
    angles = torch.outer(positions, frequencies)
    return torch.cos(angles), torch.sin(angles)


def apply_rope_half(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Rotate [B, H, T, D] using the half-split pairing used by Hugging Face LLaMA."""
    if x.ndim != 4 or x.shape[-1] % 2:
        raise ValueError("RoPE input must have shape [B, H, T, D] with even D")
    seq_len, half = x.shape[-2], x.shape[-1] // 2
    if cos.ndim != 2 or sin.shape != cos.shape or cos.shape[1] != half or seq_len > cos.shape[0]:
        raise ValueError("RoPE tables must cover the input sequence and half of the head dimension")
    cos = cos[:seq_len].to(dtype=x.dtype)
    sin = sin[:seq_len].to(dtype=x.dtype)
    first, second = x[..., :half], x[..., half:]
    return torch.cat((first * cos - second * sin, first * sin + second * cos), dim=-1)


class RotaryEmbedding(nn.Module):
    """Share one precomputed, nontrainable RoPE cache across all attention layers."""

    def __init__(self, config: GPTConfig) -> None:
        super().__init__()
        cos, sin = precompute_rope(config.d_model // config.n_heads, config.max_seq_len, config.rope_base)
        # Buffers follow model device/dtype changes and are rebuilt from the saved config.
        self.register_buffer("cos", cos, persistent=False)
        self.register_buffer("sin", sin, persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return apply_rope_half(x, self.cos, self.sin)


def repeat_kv(x: torch.Tensor, n_rep: int) -> torch.Tensor:
    """Repeat each KV head consecutively: [B, Hkv, T, D] -> [B, Hkv * n_rep, T, D]."""
    if x.ndim != 4:
        raise ValueError("KV input must have shape [B, Hkv, T, D]")
    if isinstance(n_rep, bool) or not isinstance(n_rep, int) or n_rep <= 0:
        raise ValueError("n_rep must be a positive integer")
    if n_rep == 1:
        return x
    batch_size, kv_heads, seq_len, head_dim = x.shape
    expanded = x[:, :, None, :, :].expand(batch_size, kv_heads, n_rep, seq_len, head_dim)
    return expanded.reshape(batch_size, kv_heads * n_rep, seq_len, head_dim)


class MultiHeadAttention(nn.Module):
    """Causal GQA with fused Q/K/V projections, retaining the existing attention interface."""

    def __init__(self, config: GPTConfig, rope: RotaryEmbedding | None = None) -> None:
        super().__init__()
        self.d_model = config.d_model
        self.num_heads = config.n_heads
        self.n_kv_heads = config.n_kv_heads
        self.d_k = config.d_model // config.n_heads
        self.kv_dim = self.n_kv_heads * self.d_k
        self.n_rep = self.num_heads // self.n_kv_heads
        self.rope = rope if rope is not None else RotaryEmbedding(config)
        # Q retains all query heads; K and V each project to fewer shared heads.
        self.qkv_proj = nn.Linear(config.d_model, config.d_model + 2 * self.kv_dim, bias=True)
        self.out_proj = nn.Linear(config.d_model, config.d_model, bias=True)
        self.attn_dropout = nn.Dropout(config.attn_dropout)
        self.resid_dropout = nn.Dropout(config.resid_dropout)
        # True means visible; each position can attend only to itself and earlier tokens.
        self.register_buffer(
            "causal_mask",
            torch.tril(torch.ones(config.max_seq_len, config.max_seq_len, dtype=torch.bool))
            .view(1, 1, config.max_seq_len, config.max_seq_len),
            persistent=False,
        )

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        batch_size, seq_len, _ = x.shape
        q, k, v = self.qkv_proj(x).split((self.d_model, self.kv_dim, self.kv_dim), dim=-1)
        # Keep K/V compact until after rotary position encoding.
        q = q.view(batch_size, seq_len, self.num_heads, self.d_k).transpose(1, 2)
        k = k.view(batch_size, seq_len, self.n_kv_heads, self.d_k).transpose(1, 2)
        v = v.view(batch_size, seq_len, self.n_kv_heads, self.d_k).transpose(1, 2)
        q = self.rope(q)
        k = self.rope(k)
        k = repeat_kv(k, self.n_rep)
        v = repeat_kv(v, self.n_rep)
        scores = (q @ k.transpose(-2, -1)) / math.sqrt(self.d_k)
        mask = self.causal_mask[:, :, :seq_len, :seq_len]
        scores = scores.masked_fill(~mask, torch.finfo(scores.dtype).min)
        attention = F.softmax(scores, dim=-1)
        attention = self.attn_dropout(attention)
        output = attention @ v
        output = output.transpose(1, 2).contiguous().view(batch_size, seq_len, self.d_model)
        return self.resid_dropout(self.out_proj(output)), attention


class SwiGLUFFN(nn.Module):
    """Bias-free SwiGLU with dropout after the output projection."""

    def __init__(self, d_model: int, hidden_dim: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.w_gate = nn.Linear(d_model, hidden_dim, bias=False)
        self.w_up = nn.Linear(d_model, hidden_dim, bias=False)
        self.w_down = nn.Linear(hidden_dim, d_model, bias=False)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate = F.silu(self.w_gate(x))
        up = self.w_up(x)
        return self.dropout(self.w_down(gate * up))


class FeedForward(SwiGLUFFN):
    """Configure SwiGLU through the existing FeedForward(config) interface."""

    def __init__(self, config: GPTConfig) -> None:
        # Three D x H matrices match the original 8D^2 weight budget at H = 8D/3.
        hidden_dim = 8 * config.d_model // 3
        super().__init__(config.d_model, hidden_dim, config.resid_dropout)


class TransformerBlock(nn.Module):
    """Pre-RMSNorm Transformer block with two residual connections."""

    def __init__(self, config: GPTConfig, rope: RotaryEmbedding | None = None) -> None:
        super().__init__()
        self.ln1 = RMSNorm(config.d_model, config.layer_norm_epsilon)
        self.attn = MultiHeadAttention(config, rope=rope)
        self.ln2 = RMSNorm(config.d_model, config.layer_norm_epsilon)
        self.ffn = FeedForward(config)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        attn_out, _ = self.attn(self.ln1(x))
        x = x + attn_out
        return x + self.ffn(self.ln2(x))


class GPT(nn.Module):
    """Handwritten GPT-2; forward returns raw logits at all positions without softmax."""

    def __init__(self, config: GPTConfig | None = None) -> None:
        super().__init__()
        self.config = config if config is not None else GPTConfig()
        cfg = self.config
        self.token_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.embd_dropout = nn.Dropout(cfg.embd_dropout)
        rope = RotaryEmbedding(cfg)
        self.blocks = nn.ModuleList(TransformerBlock(cfg, rope=rope) for _ in range(cfg.n_layers))
        self.ln_f = RMSNorm(cfg.d_model, cfg.layer_norm_epsilon)
        self.head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        self.apply(self._init_weights)
        # The input embedding and output projection share one Parameter.
        self.head.weight = self.token_emb.weight
        # Use a smaller initialization scale for deep residual projections.
        residual_std = 0.02 / math.sqrt(2 * cfg.n_layers)
        for block in self.blocks:
            nn.init.normal_(block.attn.out_proj.weight, mean=0.0, std=residual_std)
            nn.init.normal_(block.ffn.w_down.weight, mean=0.0, std=residual_std)

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if isinstance(module, nn.Linear) and module.bias is not None:
                nn.init.zeros_(module.bias)

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        if idx.ndim != 2:
            raise ValueError("input_ids must be a two-dimensional [batch_size, seq_len] tensor")
        if idx.dtype not in (torch.int32, torch.int64):
            raise ValueError("input_ids must use torch.int32 or torch.int64")
        batch_size, seq_len = idx.shape
        if batch_size == 0 or seq_len == 0:
            raise ValueError("input_ids batch_size and seq_len must both be positive")
        if seq_len > self.config.max_seq_len:
            raise ValueError(
                f"Input length {seq_len} exceeds context window {self.config.max_seq_len}；"
                "truncate the input first; generation uses a sliding window automatically"
            )
        if idx.device != self.token_emb.weight.device:
            raise ValueError("input_ids and the model must be on the same device")
        if torch.any(idx < 0) or torch.any(idx >= self.config.vocab_size):
            raise ValueError(f"token ID must be in [0, {self.config.vocab_size})")

        x = self.embd_dropout(self.token_emb(idx))
        for block in self.blocks:
            x = block(x)
        return self.head(self.ln_f(x))

    def num_parameters(self, non_embedding: bool = False) -> int:
        """Count unique parameters without counting the tied output matrix twice.

        The legacy non_embedding option only excluded learned position embeddings;
        with RoPE there are no position parameters to subtract.
        """
        total = sum(parameter.numel() for parameter in self.parameters())
        return total
