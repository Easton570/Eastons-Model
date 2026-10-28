"""Handwritten GPT-2 byte-level BPE using the pretrained vocabulary and merge order."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from pathlib import Path

import regex

from .pretrained import DEFAULT_MODEL_ID, resolve_pretrained_path


def bytes_to_unicode() -> dict[int, str]:
    """Reversibly map all 256 bytes to Unicode characters to keep control bytes out of BPE."""
    byte_values = list(range(ord("!"), ord("~") + 1))
    byte_values += list(range(ord("¡"), ord("¬") + 1))
    byte_values += list(range(ord("®"), ord("ÿ") + 1))
    codepoints = byte_values.copy()
    extra = 0
    for value in range(256):
        if value not in byte_values:
            byte_values.append(value)
            codepoints.append(256 + extra)
            extra += 1
    return dict(zip(byte_values, map(chr, codepoints)))


class GPT2Tokenizer:
    """Encode and decode text without calling the Transformers tokenizer."""

    eos_token = "<|endoftext|>"
    bos_token = eos_token

    def __init__(
        self,
        vocab_file: str | Path | Mapping[str, int],
        merges_file: str | Path | Sequence[tuple[str, str]],
    ) -> None:
        if isinstance(vocab_file, Mapping):
            self.encoder = dict(vocab_file)
        else:
            with Path(vocab_file).open(encoding="utf-8") as stream:
                self.encoder = json.load(stream)
        if not self.encoder or any(not isinstance(k, str) or not isinstance(v, int) or v < 0 for k, v in self.encoder.items()):
            raise ValueError("Vocabulary must map tokens to nonnegative integer IDs")
        if len(set(self.encoder.values())) != len(self.encoder):
            raise ValueError("Vocabulary token IDs must be unique")
        if self.eos_token not in self.encoder:
            raise ValueError("GPT-2 vocabulary is missing the end-of-text token")
        self.decoder = {value: key for key, value in self.encoder.items()}
        self.vocab_size = len(self.encoder)
        self.eos_token_id = self.encoder[self.eos_token]
        self.bos_token_id = self.eos_token_id
        self.byte_encoder = bytes_to_unicode()
        self.byte_decoder = {value: key for key, value in self.byte_encoder.items()}

        if isinstance(merges_file, (str, Path)):
            with Path(merges_file).open(encoding="utf-8") as stream:
                lines = stream.read().splitlines()
            # Skip only the version header; "# #" is a real merge, not a comment.
            merges = [tuple(line.split()) for line in lines if line and not line.startswith("#version:")]
        else:
            merges = [tuple(pair) for pair in merges_file]
        if any(len(pair) != 2 for pair in merges):
            raise ValueError("Each BPE merge must contain exactly two tokens")
        self.bpe_ranks = {pair: rank for rank, pair in enumerate(merges)}
        self.cache: dict[str, str] = {}
        # Original GPT-2 splitting rules; contraction matching is case-sensitive.
        self.pattern = regex.compile(
            r"'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"
        )

    @classmethod
    def from_pretrained(
        cls,
        model_id: str | Path = DEFAULT_MODEL_ID,
        *,
        cache_dir: str | Path | None = None,
        local_files_only: bool = False,
        revision: str | None = None,
    ) -> GPT2Tokenizer:
        path = resolve_pretrained_path(
            model_id,
            cache_dir=cache_dir,
            local_files_only=local_files_only,
            revision=revision,
            filenames=("vocab.json", "merges.txt"),
        )
        return cls(path / "vocab.json", path / "merges.txt")

    def bpe(self, token: str) -> str:
        if token in self.cache:
            return self.cache[token]
        word = tuple(token)
        if len(word) < 2:
            return token
        while len(word) > 1:
            pairs = set(zip(word, word[1:]))
            best = min(pairs, key=lambda pair: self.bpe_ranks.get(pair, float("inf")))
            if best not in self.bpe_ranks:
                break
            first, second = best
            merged = []
            i = 0
            while i < len(word):
                if i + 1 < len(word) and word[i] == first and word[i + 1] == second:
                    merged.append(first + second)
                    i += 2
                else:
                    merged.append(word[i])
                    i += 1
            word = tuple(merged)
        result = " ".join(word)
        self.cache[token] = result
        return result

    def encode(self, text: str, *, allow_special: bool = False) -> list[int]:
        """Treat literal EOS text as ordinary input unless explicitly enabled for training."""
        if not isinstance(text, str):
            raise TypeError("text must be a string")
        if allow_special and self.eos_token in text:
            chunks = text.split(self.eos_token)
            ids = []
            for i, chunk in enumerate(chunks):
                if i:
                    ids.append(self.eos_token_id)
                ids.extend(self.encode(chunk))
            return ids
        ids = []
        for piece in self.pattern.findall(text):
            encoded = "".join(self.byte_encoder[b] for b in piece.encode("utf-8"))
            ids.extend(self.encoder[token] for token in self.bpe(encoded).split(" "))
        return ids

    def decode(self, ids: Sequence[int], *, skip_special_tokens: bool = False) -> str:
        tokens = []
        for token_id in ids:
            token_id = int(token_id)
            if skip_special_tokens and token_id == self.eos_token_id:
                continue
            if token_id not in self.decoder:
                raise ValueError(f"Unknown vocabulary token ID {token_id}")
            tokens.append(self.decoder[token_id])
        text = "".join(tokens)
        return bytes(self.byte_decoder[char] for char in text).decode("utf-8", errors="replace")

    def __len__(self) -> int:
        return self.vocab_size
