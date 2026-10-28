"""Learning example; shared definitions in gpt2/model.py prevent implementation drift."""

import argparse

import torch

from gpt2.model import GPT, GPTConfig, FeedForward, LayerNorm, MultiHeadAttention, NewGELU, TransformerBlock


def main():
    parser = argparse.ArgumentParser(description="Handwritten Transformer Block + Stack shape demonstration")
    parser.add_argument("--tiny", action="store_true")
    args = parser.parse_args()
    cfg = GPTConfig(d_model=64, n_heads=4, n_layers=2, max_seq_len=128) if args.tiny else GPTConfig()
    model = GPT(cfg).eval()
    with torch.no_grad():
        logits = model(torch.tensor([[464, 3797, 25365]]))
    print(f"layers={cfg.n_layers}, parameters={model.num_parameters():,}, logits={tuple(logits.shape)}")
    print("This shape demonstration uses random parameters; run Loading pretrained weights.py for real weights.")


if __name__ == "__main__":
    main()
