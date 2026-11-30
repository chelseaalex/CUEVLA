import hashlib
import json
import os
from pathlib import Path
from ..paths import CONFIGS

TASKS = (CONFIGS/'robotwin_tasks.txt').read_text().split()
assert len(TASKS) == len(set(TASKS)) == 50
VARIANTS = ['Clean', 'Randomized']
HORIZON = 50
CLIP = 32
HISTORY = 8
STEPS = 3000


def atomic(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix+'.'+str(os.getpid())+'.tmp')
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False)+'\n')
    temporary.replace(path)


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(8 << 20), b''):
            digest.update(block)
    return digest.hexdigest()
