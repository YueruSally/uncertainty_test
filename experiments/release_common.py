"""Release-only IO. Source experiments are always read-only."""
import csv
import hashlib
import json
from pathlib import Path

ALPHA = .8
SIZES = (100, 1000, 5000)
TAGS = tuple('fresh_'+str(n) for n in SIZES)
STANDARD = 'NSGA2_STANDARD'
SHARED = 'ICM_SHARED_SUPERVISED'
TOLERANCE = .01
LABELS = {'BASE': 'Adapted NSGA-II', SHARED: 'ICM Transformer (shared SL)',
          'ICM_TERMINAL_PPO': 'ICM Transformer (shared SL + PPO)',
          'ICM_INDEPENDENT': 'ICM Transformer (independent SL)',
          'ICM_HEURISTIC': 'ICM (rules)', 'ICM_RANDOM_RATE_CONTROLLED': 'ICM (random replacement)',
          'ICM_SHARED_ZERO_THRESHOLD': 'ICM Transformer (shared SL, threshold = 0)',
          STANDARD: 'Standard NSGA-II'}
for c, name in zip('ICM', ('Directed', 'Simple', 'Balanced')):
    LABELS[c+'_RULE'] = c+' ('+name+')'
    LABELS[c+'_LEARN'] = c+' Transformer (SL)'


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024*1024), b''):
            h.update(block)
    return h.hexdigest()


def canonical(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'),
                                    allow_nan=False).encode()).hexdigest()


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x', encoding='utf-8') as f:
        json.dump(value, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write('\n')


def csv_write(path, rows):
    require(bool(rows), 'Empty table: '+str(path))
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with path.open('x', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def relative(a, b):
    return 100*(a-b)/b if b > 0 else None


def wtl(a, b):
    return 'W' if a-b > TOLERANCE else 'L' if a-b < -TOLERANCE else 'T'
