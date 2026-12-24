"""Train the project's byte-level BPE tokenizer from JSONL captions."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
from tokenizer import ByteBPETokenizer


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("legacy-tokenizer.json"))
    parser.add_argument("--vocab-size", type=int, default=8192)
    args = parser.parse_args()
    captions = []
    for line in args.manifest.read_text(encoding="utf-8").splitlines():
        if line.strip():
            captions.append(json.loads(line)["caption"])
    tokenizer = ByteBPETokenizer.train(captions, vocab_size=args.vocab_size)
    tokenizer.save(args.output)
    print(f"saved {args.output}; vocab_size={tokenizer.vocab_size}; captions={len(captions)}")


if __name__ == "__main__":
    main()
