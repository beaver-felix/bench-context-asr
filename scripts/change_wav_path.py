#!/usr/bin/env python3
"""Rewrite WAV paths in CopyNE-format JSONL dataset files."""

import os
import sys

try:
    import orjson

    def loads_line(raw: bytes) -> dict:
        return orjson.loads(raw)

    def dumps_line(obj: dict) -> bytes:
        return orjson.dumps(obj) + b"\n"
except ImportError as exc:
    import json

    sys.stderr.write(f"[change_wav_path] orjson unavailable ({exc}); falling back to stdlib json\n")

    def loads_line(raw: bytes) -> dict:
        return json.loads(raw.decode("utf-8"))

    def dumps_line(obj: dict) -> bytes:
        return (json.dumps(obj, ensure_ascii=False) + "\n").encode("utf-8")


def get_abs_path(path: str) -> str:
    return os.path.abspath(os.path.expanduser(path))


def change_wav_path(jsonl_file: str, father_abs_path: str) -> None:
    data = []
    with open(jsonl_file, "rb") as f:
        for line in f:
            stripped = line.strip()
            if stripped:
                data.append(loads_line(stripped))
    for item in data:
        raw_wav_path = item["wav"]
        wav_path_lst = raw_wav_path.split("/")[-5:]
        item["wav"] = os.path.join(father_abs_path, *wav_path_lst)
    with open(jsonl_file, "wb") as f:
        for item in data:
            f.write(dumps_line(item))


if __name__ == "__main__":
    jsonl_file = sys.argv[1]
    father_dir_path = sys.argv[2]
    father_abs_path = get_abs_path(father_dir_path)
    change_wav_path(jsonl_file, father_abs_path)
