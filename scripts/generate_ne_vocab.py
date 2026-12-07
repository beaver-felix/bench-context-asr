#!/usr/bin/env python3
"""Generate named-entity vocabulary JSON from annotated JSONL splits."""

import sys

try:
    import orjson

    def loads_line(raw: bytes) -> dict:
        return orjson.loads(raw)

    def dumps_obj(obj: dict) -> bytes:
        return orjson.dumps(obj)
except ImportError as exc:
    import json

    sys.stderr.write(f"[generate_ne_vocab] orjson unavailable ({exc}); falling back to stdlib json\n")

    def loads_line(raw: bytes) -> dict:
        return json.loads(raw.decode("utf-8"))

    def dumps_obj(obj: dict) -> bytes:
        return json.dumps(obj, ensure_ascii=False).encode("utf-8")


def read_jsonl(file_path: str) -> list[dict]:
    with open(file_path, "rb") as f:
        return [loads_line(line) for line in f if line.strip()]


def generate_ne_vocab(data: list[dict], filename: str) -> None:
    ne_vocab: dict[str, int] = {}
    for dic in data:
        sent = dic["txt"]
        for ne in dic["ne_lst"]:
            s = sent[ne[1] : ne[2] + 1]
            if s not in ne_vocab and len(s) > 1:
                ne_vocab[s] = len(ne_vocab)
    with open(filename, "wb") as f:
        f.write(dumps_obj(ne_vocab))


if __name__ == "__main__":
    train = read_jsonl("data/multi/train_pred_normal.jsonl")
    dev = read_jsonl("data/multi/dev_plus_aishell1dev.jsonl")
    generate_ne_vocab(train, "data/multi/train_ne.vocab")
    generate_ne_vocab(dev, "data/multi/dev_ne.vocab")
