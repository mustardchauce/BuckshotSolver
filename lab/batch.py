"""Only the JSON helpers used by V4 inference and local builds."""
import json
from pathlib import Path

def read(path):
    return json.loads(Path(path).read_bytes())

def dump(obj):
    return json.dumps(obj, sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(',', ':'))

def write(path, obj):
    Path(path).write_text(dump(obj) + "\n", encoding='utf8')
