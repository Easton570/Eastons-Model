"""Exercise the LLaMA CLI with local HF weights and their own tokenizer/EOS IDs."""

import os
from pathlib import Path
import subprocess
import sys

import torch
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast


def test_local_llama_cli_matches_hf_greedy_completion(tmp_path):
    torch.manual_seed(45)
    config = LlamaConfig(vocab_size=4, hidden_size=8, intermediate_size=16,
                         num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=1,
                         max_position_embeddings=16, tie_word_embeddings=False,
                         bos_token_id=None, eos_token_id=1, pad_token_id=1)
    config._attn_implementation = 'eager'
    reference = LlamaForCausalLM(config).eval()
    reference.save_pretrained(tmp_path, safe_serialization=True)
    backend = Tokenizer(WordLevel({'<unk>': 0, '<eos>': 1, 'Hello': 2, 'world': 3}, unk_token='<unk>'))
    backend.pre_tokenizer = Whitespace()
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend, unk_token='<unk>', eos_token='<eos>')
    tokenizer.save_pretrained(tmp_path)
    inputs = tokenizer('Hello world', return_tensors='pt')['input_ids']
    with torch.no_grad():
        output = reference.generate(inputs, max_new_tokens=3, do_sample=False, eos_token_id=1, pad_token_id=1)
    expected = tokenizer.decode(output[0, inputs.shape[1]:].tolist(), skip_special_tokens=True)
    result = subprocess.run(
        [sys.executable, 'generate_llama.py', '--model', str(tmp_path), '--offline', '--device', 'cpu',
         '--prompt', 'Hello world', '--greedy', '--max-new-tokens', '3'],
        cwd=Path(__file__).resolve().parents[1], capture_output=True, text=True, timeout=60,
        env={**os.environ, 'OMP_NUM_THREADS': '1', 'MKL_NUM_THREADS': '1', 'HF_HUB_OFFLINE': '1'},
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == expected
