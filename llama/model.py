"""Handwritten LLaMA with Hugging Face parameter names and an independent LM head."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import torch
from torch import nn
from torch.nn import functional as F


@dataclass(frozen=True)
class LlamaConfig:
    """Small experimental defaults; pretrained dimensions must come from config.json."""

    vocab_size: int = 50257
    hidden_size: int = 768
    intermediate_size: int = 2048
    num_hidden_layers: int = 12
    num_attention_heads: int = 12
    num_key_value_heads: int = 4
    max_position_embeddings: int = 1024
    rms_norm_eps: float = 1e-5
    rope_theta: float = 10000.0
    attention_dropout: float = 0.0
    initializer_range: float = 0.02

    def __post_init__(self) -> None:
        for name in ("vocab_size", "hidden_size", "intermediate_size", "num_hidden_layers",
                     "num_attention_heads", "num_key_value_heads", "max_position_embeddings"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        if self.hidden_size % self.num_attention_heads:
            raise ValueError("hidden_size must be divisible by num_attention_heads")
        if self.num_attention_heads % self.num_key_value_heads:
            raise ValueError("num_attention_heads must be divisible by num_key_value_heads")
        if self.head_dim % 2:
            raise ValueError("head_dim must be even for rotary position embeddings")
        for name in ("rms_norm_eps", "rope_theta", "initializer_range"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive")
        if not isinstance(self.attention_dropout, (int, float)) or not 0 <= self.attention_dropout < 1:
            raise ValueError("attention_dropout must be in [0, 1)")

    @property
    def head_dim(self) -> int:
        return self.hidden_size // self.num_attention_heads

    @property
    def max_seq_len(self) -> int:
        """Expose the context limit expected by the existing autoregressive sampler."""
        return self.max_position_embeddings

    def to_dict(self) -> dict:
        return asdict(self)


class RMSNorm(nn.Module):
    """Use float32 RMS statistics and scale only, matching Hugging Face LLaMA."""

    def __init__(self, hidden_size: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.variance_epsilon = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        values = x.float()
        variance = values.square().mean(dim=-1, keepdim=True)
        normalized = values * torch.rsqrt(variance + self.variance_epsilon)
        return self.weight * normalized.to(x.dtype)


def precompute_rope(
    head_dim: int, max_len: int, base: float = 10000.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute full-width half-split RoPE tables once, without trainable parameters."""
    if isinstance(head_dim, bool) or not isinstance(head_dim, int) or head_dim <= 0 or head_dim % 2:
        raise ValueError("head_dim must be a positive even integer")
    if isinstance(max_len, bool) or not isinstance(max_len, int) or max_len <= 0:
        raise ValueError("max_len must be a positive integer")
    if isinstance(base, bool) or not math.isfinite(base) or base <= 0:
        raise ValueError("base must be finite and positive")
    indices = torch.arange(0, head_dim, 2, dtype=torch.float32)
    inv_freq = 1.0 / (base ** (indices / head_dim))
    positions = torch.arange(max_len, dtype=torch.float32)
    angles = torch.outer(positions, inv_freq)
    angles = torch.cat((angles, angles), dim=-1)
    return angles.cos(), angles.sin()


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    """Pair the first and second halves, as required by HF-converted LLaMA weights."""
    if x.shape[-1] % 2:
        raise ValueError("The rotary dimension must be even")
    first, second = x.chunk(2, dim=-1)
    return torch.cat((-second, first), dim=-1)


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Rotate [B, H, T, D] tensors using precomputed [max_len, D] tables."""
    if x.ndim != 4 or cos.ndim != 2 or sin.shape != cos.shape or cos.shape[-1] != x.shape[-1]:
        raise ValueError("RoPE requires [B, H, T, D] inputs and matching [max_len, D] tables")
    seq_len = x.shape[-2]
    if seq_len > cos.shape[0]:
        raise ValueError("Input sequence exceeds the precomputed RoPE table")
    cos, sin = cos[:seq_len].to(x.dtype), sin[:seq_len].to(x.dtype)
    return x * cos + rotate_half(x) * sin


def repeat_kv(x: torch.Tensor, n_rep: int) -> torch.Tensor:
    """Expand KV heads in contiguous groups: kv0, kv0, kv1, kv1, ... ."""
    if x.ndim != 4 or isinstance(n_rep, bool) or not isinstance(n_rep, int) or n_rep <= 0:
        raise ValueError("repeat_kv requires [B, Hkv, T, D] and a positive integer n_rep")
    if n_rep == 1:
        return x
    batch_size, kv_heads, seq_len, head_dim = x.shape
    return x[:, :, None].expand(batch_size, kv_heads, n_rep, seq_len, head_dim).reshape(
        batch_size, kv_heads * n_rep, seq_len, head_dim
    )


class LlamaRotaryEmbedding(nn.Module):
    """Store one shared RoPE table; buffers move with the model and are not weights."""

    def __init__(self, config: LlamaConfig) -> None:
        super().__init__()
        cos, sin = precompute_rope(config.head_dim, config.max_position_embeddings, config.rope_theta)
        self.register_buffer("cos", cos, persistent=False)
        self.register_buffer("sin", sin, persistent=False)


class LlamaAttention(nn.Module):
    """Bias-free grouped query attention with independent HF-named projections."""

    def __init__(self, config: LlamaConfig) -> None:
        super().__init__()
        self.num_heads = config.num_attention_heads
        self.num_key_value_heads = config.num_key_value_heads
        self.head_dim = config.head_dim
        self.n_rep = self.num_heads // self.num_key_value_heads
        self.scaling = self.head_dim ** -0.5
        self.attention_dropout = config.attention_dropout
        self.q_proj = nn.Linear(config.hidden_size, self.num_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(config.hidden_size, self.num_key_value_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(config.hidden_size, self.num_key_value_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(self.num_heads * self.head_dim, config.hidden_size, bias=False)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor,
                causal_mask: torch.Tensor) -> torch.Tensor:
        batch_size, seq_len, _ = x.shape
        q = self.q_proj(x).view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(batch_size, seq_len, self.num_key_value_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(batch_size, seq_len, self.num_key_value_heads, self.head_dim).transpose(1, 2)
        q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
        k, v = repeat_kv(k, self.n_rep), repeat_kv(v, self.n_rep)
        scores = (q @ k.transpose(-2, -1)) * self.scaling
        scores = scores.masked_fill(causal_mask, torch.finfo(scores.dtype).min)
        weights = F.softmax(scores, dim=-1, dtype=torch.float32).to(q.dtype)
        weights = F.dropout(weights, p=self.attention_dropout, training=self.training)
        output = (weights @ v).transpose(1, 2).contiguous().view(batch_size, seq_len, -1)
        return self.o_proj(output)


class LlamaMLP(nn.Module):
    """SwiGLU with the checkpoint's explicit intermediate width."""

    def __init__(self, config: LlamaConfig) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(config.hidden_size, config.intermediate_size, bias=False)
        self.up_proj = nn.Linear(config.hidden_size, config.intermediate_size, bias=False)
        self.down_proj = nn.Linear(config.intermediate_size, config.hidden_size, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class LlamaDecoderLayer(nn.Module):
    """Pre-normalized attention and SwiGLU with the original two residual paths."""

    def __init__(self, config: LlamaConfig) -> None:
        super().__init__()
        self.input_layernorm = RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.self_attn = LlamaAttention(config)
        self.post_attention_layernorm = RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.mlp = LlamaMLP(config)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor,
                causal_mask: torch.Tensor) -> torch.Tensor:
        x = x + self.self_attn(self.input_layernorm(x), cos, sin, causal_mask)
        return x + self.mlp(self.post_attention_layernorm(x))


class LlamaModel(nn.Module):
    """LLaMA backbone; the outer model supplies the required model.* key prefix."""

    def __init__(self, config: LlamaConfig) -> None:
        super().__init__()
        self.config = config
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        self.layers = nn.ModuleList(LlamaDecoderLayer(config) for _ in range(config.num_hidden_layers))
        self.norm = RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.rotary_emb = LlamaRotaryEmbedding(config)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        if input_ids.ndim != 2 or input_ids.shape[0] == 0 or input_ids.shape[1] == 0:
            raise ValueError("input_ids must be a nonempty [batch, sequence] tensor")
        if input_ids.dtype not in (torch.int32, torch.int64):
            raise ValueError("input_ids must use torch.int32 or torch.int64")
        seq_len = input_ids.shape[1]
        if seq_len > self.config.max_position_embeddings:
            raise ValueError("Input sequence exceeds max_position_embeddings")
        if input_ids.device != self.embed_tokens.weight.device:
            raise ValueError("input_ids and the model must be on the same device")
        if torch.any(input_ids < 0) or torch.any(input_ids >= self.config.vocab_size):
            raise ValueError("input_ids contains a token outside the vocabulary")
        # Build one causal mask per call, shared by every layer, for the actual input length.
        causal_mask = torch.ones(seq_len, seq_len, dtype=torch.bool, device=input_ids.device).triu(1)
        x = self.embed_tokens(input_ids)
        for layer in self.layers:
            x = layer(x, self.rotary_emb.cos, self.rotary_emb.sin, causal_mask)
        return self.norm(x)


class LlamaForCausalLM(nn.Module):
    """Return raw logits; names and matrix layouts match untied HF LLaMA checkpoints."""

    def __init__(self, config: LlamaConfig | None = None) -> None:
        super().__init__()
        self.config = config if config is not None else LlamaConfig()
        self.model = LlamaModel(self.config)
        self.lm_head = nn.Linear(self.config.hidden_size, self.config.vocab_size, bias=False)
        self.apply(self._init_weights)

    def _init_weights(self, module: nn.Module) -> None:
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, mean=0.0, std=self.config.initializer_range)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.lm_head(self.model(input_ids))

    def num_parameters(self) -> int:
        return sum(parameter.numel() for parameter in self.parameters())
