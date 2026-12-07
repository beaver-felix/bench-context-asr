#!/usr/bin/env python3
"""Generate character vocabulary table from JSONL splits."""

import sys

try:
    import orjson

    def loads_line(raw: bytes) -> dict:
        return orjson.loads(raw)
except ImportError as exc:
    import json

    sys.stderr.write(f"[generate_char_vocab] orjson unavailable ({exc}); falling back to stdlib json\n")

    def loads_line(raw: bytes) -> dict:
        return json.loads(raw.decode("utf-8"))


def read_jsonl(file_name: str) -> list[dict]:
    with open(file_name, "rb") as f:
        return [loads_line(line) for line in f if line.strip()]


def generate_char_vocab(dict_lsts: list[dict]) -> dict[str, int]:
    char_vocab: dict[str, int] = {"<blank>": 0, "<unk>": 1}
    for dict_lst in dict_lsts:
        for char in dict_lst["txt"]:
            if char not in char_vocab:
                char_vocab[char] = len(char_vocab)
    char_vocab["<sos/eos>"] = len(char_vocab)
    return char_vocab


def write_vocab(char_vocab: dict[str, int], file_name: str) -> None:
    with open(file_name, "w", encoding="utf-8") as f:
        for char, idx in char_vocab.items():
            f.write(f"{char} {idx}\n")


if __name__ == "__main__":
    data: list[dict] = []
    data += read_jsonl("/public/home/gongchen18/slzhou/speech_help_ner/asr_help_ner/data/multi/train.jsonl")
    data += read_jsonl("/public/home/gongchen18/slzhou/speech_help_ner/asr_help_ner/data/multi/dev.jsonl")
    char_vocab = generate_char_vocab(data)
    write_vocab(char_vocab, "/public/home/gongchen18/slzhou/speech_help_ner/asr_help_ner/data/multi/char.vocab")
