import json
from pathlib import Path

def append_jsonl(path, obj):
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, 'a', encoding='utf8') as f:
        f.write(json.dumps(obj) + '\n')
