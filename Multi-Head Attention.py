"""Runnable causal multi-head attention example; see gpt2/model.py."""

import torch

from gpt2.model import GPTConfig, MultiHeadAttention


def main():
    torch.manual_seed(42)
    config = GPTConfig(vocab_size=3, d_model=8, n_heads=2, n_kv_heads=1, n_layers=1, max_seq_len=3)
    embedding = torch.nn.Embedding(3, 8)
    attention = MultiHeadAttention(config).eval()
    with torch.no_grad():
        output, weights = attention(embedding(torch.tensor([[0, 1, 2]])))
    assert torch.count_nonzero(torch.triu(weights, diagonal=1)) == 0
    print("output:", tuple(output.shape), "attention:", tuple(weights.shape))
    print("First head (zeros above the diagonal prevent looking ahead):\n", weights[0, 0])


if __name__ == "__main__":
    main()
