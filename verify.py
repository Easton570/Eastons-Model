"""Independent numerical verification of official GPT-2; Transformers is used only as a reference."""

import argparse
import hashlib
import json
from dataclasses import asdict
from pathlib import Path

import torch

from chat import reply
from gpt2.generation import generate
from gpt2.pretrained import DEFAULT_MODEL_ID, DEFAULT_REVISION, from_pretrained, resolve_pretrained_path
from gpt2.runtime import ROOT, default_model
from gpt2.tokenizer import GPT2Tokenizer


OFFICIAL_SHA256 = "248dfc3911869ec493c76e65bf2fcf7f615828b0254c12b473182f0f81d3a707"


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


@torch.no_grad()
def main():
    import transformers
    from transformers import GPT2LMHeadModel, GPT2Tokenizer as HFTokenizer

    parser = argparse.ArgumentParser(description="Verify pinned official GPT-2 small weights and computation")
    parser.add_argument("--model", default=default_model())
    parser.add_argument("--cache-dir", default=str(ROOT / ".cache" / "huggingface"))
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--output", type=Path, default=ROOT / "reports" / "verification.json")
    args = parser.parse_args()
    torch.manual_seed(42)
    torch.set_num_threads(min(4, torch.get_num_threads()))
    path = resolve_pretrained_path(args.model, cache_dir=args.cache_dir, local_files_only=args.offline)
    checksum = sha256_file(path / "model.safetensors")
    if checksum != OFFICIAL_SHA256:
        raise AssertionError("Verification requires pinned official GPT-2 small; file SHA-256 mismatch")
    print("Official checkpoint SHA-256: PASS", flush=True)
    model = from_pretrained(path)
    reference = GPT2LMHeadModel.from_pretrained(path, local_files_only=True, attn_implementation="eager").float().eval()
    tokenizer = GPT2Tokenizer.from_pretrained(path)
    hf_tokenizer = HFTokenizer.from_pretrained(path, local_files_only=True)
    tokenizer_cases = [
        "Hello, world!", "I'm a language model,", "We're testing GPT-2. IT'S OK.",
        "你好，世界！日本語🙂", "  spaces\n\n\tand trailing  ", "# ## ###", "",
    ]
    for text in tokenizer_cases:
        actual = tokenizer.encode(text)
        assert actual == hf_tokenizer.encode(text, add_special_tokens=False)
        assert tokenizer.decode(actual) == text
    assert tokenizer.encode(tokenizer.eos_token, allow_special=True) == [50256]
    assert tokenizer.decode(tokenizer.encode(tokenizer.eos_token)) == tokenizer.eos_token
    comparisons = []
    for text in ["Hello, I'm a language model,", "The capital of France is", "The quick brown fox jumps over the lazy dog.", "你好，GPT-2。"]:
        ids = torch.tensor([tokenizer.encode(text)], dtype=torch.long)
        actual, expected = model(ids), reference(ids).logits
        max_error = (actual - expected).abs().max().item()
        torch.testing.assert_close(actual, expected, rtol=2e-4, atol=2e-4)
        assert actual.argmax(-1).equal(expected.argmax(-1))
        comparisons.append({"prompt": text, "tokens": ids.size(1), "max_abs_error": max_error})
        print(f"Logits: PASS | max error {max_error:.8g} | {text}", flush=True)
    prompt = "The capital of France is"
    ids = torch.tensor([tokenizer.encode(prompt)], dtype=torch.long)
    actual_ids = generate(model, ids, 20, do_sample=False)
    expected_ids = ids.clone()
    for _ in range(20):
        next_id = reference(expected_ids[:, -1024:]).logits[:, -1].argmax(-1, keepdim=True)
        expected_ids = torch.cat((expected_ids, next_id), dim=1)
        if next_id.item() == tokenizer.eos_token_id:
            break
    assert actual_ids.equal(expected_ids)
    continuation = tokenizer.decode(actual_ids[0].tolist(), skip_special_tokens=True)
    sampled = generate(model, ids, 20, .8, 50, generator=torch.Generator().manual_seed(42))
    history = []
    conversation = []
    for message in ("Hello! What is your name?", "What can you help me with?"):
        answer, history = reply(model, tokenizer, history, message, max_new_tokens=32, do_sample=False)
        conversation.append({"user": message, "assistant": answer})
    report = {
        "status": "PASS", "model_id": DEFAULT_MODEL_ID, "revision": DEFAULT_REVISION,
        "weights_sha256": checksum, "downloaded_weights_bytes": (path / "model.safetensors").stat().st_size,
        "parameter_count": model.num_parameters(), "config": asdict(model.config),
        "runtime": {"torch": str(torch.__version__), "transformers": transformers.__version__, "device": "cpu", "dtype": "float32"},
        "tokenizer_parity_cases": len(tokenizer_cases), "full_logits_comparisons": comparisons,
        "all_position_argmax_match": True, "greedy_sequence_match": True,
        "greedy_continuation": continuation,
        "sampled_continuation_seed42": tokenizer.decode(sampled[0].tolist(), skip_special_tokens=True),
        "two_turn_chat_smoke": conversation,
        "note": "PASS verifies weights and implementation, not modern instruction-following ability.",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("Greedy sequence and two-turn conversation: PASS")
    print(continuation)
    print(f"Report: {args.output}")


if __name__ == "__main__":
    main()
