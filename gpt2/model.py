"""GPT-2 from scratch without using the Transformers model implementation."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass(frozen=True)
class GPTConfig:
    """Defaults match original GPT-2 small; smaller configurations are supported for tests."""

    vocab_size: int = 50257
    d_model: int = 768
    n_heads: int = 12
    n_layers: int = 12
    max_seq_len: int = 1024
    embd_dropout: float = 0.1
    attn_dropout: float = 0.1
    resid_dropout: float = 0.1
    layer_norm_epsilon: float = 1e-5

    def __post_init__(self) -> None:
        for name in ("vocab_size", "d_model", "n_heads", "n_layers", "max_seq_len"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"{name} must be a positive integer, got {value!r}")
        if self.d_model % self.n_heads != 0:
            raise ValueError("d_model must be divisible by n_heads")
        for name in ("embd_dropout", "attn_dropout", "resid_dropout"):
            value = getattr(self, name)
            if not isinstance(value, (int, float)) or not 0 <= value < 1:
                raise ValueError(f"{name} must be in [0, 1)")
        if not math.isfinite(self.layer_norm_epsilon) or self.layer_norm_epsilon <= 0:
            raise ValueError("layer_norm_epsilon must be finite and positive")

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


class NewGELU(nn.Module):
    """GPT-2 tanh GELU approximation, called gelu_new in Hugging Face."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return 0.5 * x * (
            1.0 + torch.tanh(math.sqrt(2.0 / math.pi) * (x + 0.044715 * x.pow(3)))
        )


class MultiHeadAttention(nn.Module):
    """Causal multi-head self-attention with a combined Q/K/V linear projection."""

    def __init__(self, config: GPTConfig) -> None:
        super().__init__()
        self.d_model = config.d_model
        self.num_heads = config.n_heads
        self.d_k = config.d_model // config.n_heads
        self.qkv_proj = nn.Linear(config.d_model, 3 * config.d_model, bias=True)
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
        q, k, v = self.qkv_proj(x).split(self.d_model, dim=-1)
        # [B, T, D] -> [B, H, T, D/H]; compute attention independently per head.
        q = q.view(batch_size, seq_len, self.num_heads, self.d_k).transpose(1, 2)
        k = k.view(batch_size, seq_len, self.num_heads, self.d_k).transpose(1, 2)
        v = v.view(batch_size, seq_len, self.num_heads, self.d_k).transpose(1, 2)
        scores = (q @ k.transpose(-2, -1)) / math.sqrt(self.d_k)
        mask = self.causal_mask[:, :, :seq_len, :seq_len]
        scores = scores.masked_fill(~mask, torch.finfo(scores.dtype).min)
        attention = F.softmax(scores, dim=-1)
        attention = self.attn_dropout(attention)
        output = attention @ v
        output = output.transpose(1, 2).contiguous().view(batch_size, seq_len, self.d_model)
        return self.resid_dropout(self.out_proj(output)), attention


class FeedForward(nn.Module):
    """Position-wise feed-forward network: D -> 4D -> D."""

    def __init__(self, config: GPTConfig) -> None:
        super().__init__()
        self.fc1 = nn.Linear(config.d_model, 4 * config.d_model, bias=True)
        self.activation = NewGELU()
        self.fc2 = nn.Linear(4 * config.d_model, config.d_model, bias=True)
        self.dropout = nn.Dropout(config.resid_dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.dropout(self.fc2(self.activation(self.fc1(x))))


class TransformerBlock(nn.Module):
    """Pre-LN Transformer block with two residual connections."""

    def __init__(self, config: GPTConfig) -> None:
        super().__init__()
        self.ln1 = LayerNorm(config.d_model, config.layer_norm_epsilon)
        self.attn = MultiHeadAttention(config)
        self.ln2 = LayerNorm(config.d_model, config.layer_norm_epsilon)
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
        self.pos_emb = nn.Embedding(cfg.max_seq_len, cfg.d_model)
        self.embd_dropout = nn.Dropout(cfg.embd_dropout)
        self.blocks = nn.ModuleList(TransformerBlock(cfg) for _ in range(cfg.n_layers))
        self.ln_f = LayerNorm(cfg.d_model, cfg.layer_norm_epsilon)
        self.head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        self.apply(self._init_weights)
        # The input embedding and output projection share one Parameter.
        self.head.weight = self.token_emb.weight
        # Use a smaller initialization scale for deep residual projections.
        residual_std = 0.02 / math.sqrt(2 * cfg.n_layers)
        for block in self.blocks:
            nn.init.normal_(block.attn.out_proj.weight, mean=0.0, std=residual_std)
            nn.init.normal_(block.ffn.fc2.weight, mean=0.0, std=residual_std)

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

        pos = torch.arange(seq_len, device=idx.device)
        x = self.embd_dropout(self.token_emb(idx) + self.pos_emb(pos))
        for block in self.blocks:
            x = block(x)
        return self.head(self.ln_f(x))

    def num_parameters(self, non_embedding: bool = False) -> int:
        """Count unique parameters without counting the tied output matrix twice."""
        total = sum(parameter.numel() for parameter in self.parameters())
        if non_embedding:
            total -= self.pos_emb.weight.numel()
        return total
