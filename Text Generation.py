"""Text generation entry point; the sampling loop lives in gpt2/generation.py."""

from gpt2.generation import generate, top_k_filter
from generate import main


if __name__ == "__main__":
    main()
