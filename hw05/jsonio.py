"""Strict JSON/JSONL writers: never overwrite existing files ('x' mode)."""
import json
from pathlib import Path


def dump(path, obj):
    with Path(path).open('x', encoding='utf8') as f:
        json.dump(obj, f, indent=2, allow_nan=False, ensure_ascii=False,
                  default=lambda x: x.tolist())


def dump_jsonl(path, rows):
    with Path(path).open('x', encoding='utf8') as f:
        for row in rows:
            f.write(json.dumps(row, allow_nan=False, ensure_ascii=False,
                               default=lambda x: x.tolist()) + '\n')


def read_json(path):
    return json.loads(Path(path).read_text('utf8'))


def read_jsonl(path):
    return [json.loads(s) for s in Path(path).read_text('utf8').splitlines() if s.strip()]
