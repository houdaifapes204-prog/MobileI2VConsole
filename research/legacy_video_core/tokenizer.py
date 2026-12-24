"""Project-owned multilingual byte-level BPE tokenizer (no external tokenizer assets)."""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Iterable

PAD_ID = 0
BOS_ID = 1
EOS_ID = 2
BYTE_OFFSET = 3
BASE_VOCAB_SIZE = 259


class ByteBPETokenizer:
    def __init__(self, merges: list[tuple[int, int]] | None = None):
        self.merges = merges or []
        self.ranks = {pair: rank for rank, pair in enumerate(self.merges)}
        self.merge_ids = {pair: BASE_VOCAB_SIZE + rank for rank, pair in enumerate(self.merges)}
        self.vocab_size = BASE_VOCAB_SIZE + len(self.merges)

    @classmethod
    def train(cls, texts: Iterable[str], vocab_size: int = 8192,
              min_frequency: int = 2) -> "ByteBPETokenizer":
        if vocab_size < BASE_VOCAB_SIZE:
            raise ValueError(f"vocab_size must be at least {BASE_VOCAB_SIZE}")
        sequences = [list(text.encode("utf-8")) for text in texts if text]
        sequences = [[byte + BYTE_OFFSET for byte in seq] for seq in sequences]
        merges: list[tuple[int, int]] = []
        while BASE_VOCAB_SIZE + len(merges) < vocab_size:
            counts: Counter[tuple[int, int]] = Counter()
            for seq in sequences:
                counts.update(zip(seq, seq[1:]))
            if not counts:
                break
            pair, frequency = counts.most_common(1)[0]
            if frequency < min_frequency:
                break
            new_id = BASE_VOCAB_SIZE + len(merges)
            merges.append(pair)
            updated = []
            for seq in sequences:
                out, index = [], 0
                while index < len(seq):
                    if index + 1 < len(seq) and (seq[index], seq[index + 1]) == pair:
                        out.append(new_id)
                        index += 2
                    else:
                        out.append(seq[index])
                        index += 1
                updated.append(out)
            sequences = updated
        return cls(merges)

    def encode(self, text: str, max_tokens: int = 128) -> list[int]:
        if max_tokens < 2:
            raise ValueError("max_tokens must leave room for BOS and EOS")
        tokens = [byte + BYTE_OFFSET for byte in text.encode("utf-8")]
        for rank, pair in enumerate(self.merges):
            new_id = BASE_VOCAB_SIZE + rank
            out, index = [], 0
            while index < len(tokens):
                if index + 1 < len(tokens) and (tokens[index], tokens[index + 1]) == pair:
                    out.append(new_id)
                    index += 2
                else:
                    out.append(tokens[index])
                    index += 1
            tokens = out
            if len(tokens) <= max_tokens - 2:
                break
        tokens = tokens[: max_tokens - 2]
        return [BOS_ID, *tokens, EOS_ID]

    def decode(self, token_ids: Iterable[int]) -> str:
        expanded: list[int] = []
        for token in token_ids:
            if token in (PAD_ID, BOS_ID, EOS_ID):
                continue
            expanded.extend(self._expand(int(token)))
        return bytes(max(0, min(255, item - BYTE_OFFSET)) for item in expanded).decode(
            "utf-8", errors="replace"
        )

    def _expand(self, token: int) -> list[int]:
        if token < BASE_VOCAB_SIZE:
            return [token]
        rank = token - BASE_VOCAB_SIZE
        if rank < 0 or rank >= len(self.merges):
            return []
        left, right = self.merges[rank]
        return self._expand(left) + self._expand(right)

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps({
            "format": "legacy-byte-bpe-v1",
            "base_vocab_size": BASE_VOCAB_SIZE,
            "merges": self.merges,
        }, ensure_ascii=False, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "ByteBPETokenizer":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        if data.get("format") != "legacy-byte-bpe-v1":
            raise ValueError("Unsupported tokenizer format")
        return cls([tuple(map(int, pair)) for pair in data["merges"]])
