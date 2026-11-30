"""RoboTwin LeRobot trajectories, causal history windows and the sparse-query curriculum."""

import json
from pathlib import Path
import numpy as np
import torch
from ..paths import WORK
from .config import CLIP, HISTORY, HORIZON, TASKS, VARIANTS
from .executor import ORDER, normalize

CAMERAS = ['observation.images.cam_high', 'observation.images.cam_left_wrist', 'observation.images.cam_right_wrist']
GAPS, GAP_PROBABILITIES = [1, 2, 4, 8], [.10, .15, .25, .50]
EXTRA_QUERY = .08
GRIPPER_GUARD = 4


def load_episode(root, path):
    import pandas as pd
    root = Path(root)
    info = json.loads((root/'meta/info.json').read_text())
    for key in ['observation.state', 'action']:
        if info['features'][key]['shape'] != [14]:
            raise ValueError('Expected the bimanual 14D embodiment')
    table = pd.read_parquet(path)
    states = np.stack(table['observation.state'].to_numpy()).astype(np.float32)
    actions = np.stack(table['action'].to_numpy()).astype(np.float32)
    tasks = {int(r['task_index']): r['task'] for r in map(json.loads, (root/'meta/tasks.jsonl').read_text().splitlines())}
    instructions = {str(tasks[i]) for i in table['task_index'].to_numpy().astype(int)}
    if len(instructions) != 1:
        raise ValueError('One instruction per demonstration is expected')
    return dict(states=normalize(states[:, ORDER], 'state'), actions=normalize(actions[:, ORDER], 'action'),
                instruction=instructions.pop(), frames=len(states))


def history(states, actions, t):
    """H*_t = {[s_i; a*_{i-1}; (i-t)/7]}_{i=t-7..t}; entries before the episode start are zero."""
    rows = []
    for k in range(t-HISTORY+1, t+1):
        if k < 0:
            rows.append(np.zeros(29, np.float32))
        else:
            previous = np.zeros(14, np.float32) if k == 0 else actions[k-1]
            rows.append(np.r_[states[k], previous, np.float32((k-t)/(HISTORY-1))].astype(np.float32))
    return np.stack(rows)


def query_mask(states, start, n, gap, rng=None):
    """Sparse replay mask: initial query, gap, gripper guard and (training only) extra random refreshes."""
    last, guard, mask = 0, -1, []
    for j in range(CLIP):
        t = min(start+j, n-1)
        if j and np.any((states[t, 12:] > .49) != (states[max(0, t-1), 12:] > .49)):
            guard = j+GRIPPER_GUARD
        due = j == 0 or j-last >= gap or j <= guard
        if rng is not None and not due:
            due = rng.random() < EXTRA_QUERY
        mask.append(due)
        if due:
            last = j
    return mask


def curriculum(step):
    return 1 if step < 100 else 2 if step < 200 else 4 if step < 300 else 8


class Dataset:
    def __init__(self, root=WORK):
        index = json.loads((Path(root)/'features/index.json').read_text())
        self.entries = index['entries']
        self.pool = {s: {(t, v): [] for t in TASKS for v in VARIANTS} for s in ['fit', 'validation']}
        self.cache = {}
        for i, e in enumerate(self.entries):
            self.pool[e['split']][e['task'], e['variant']].append(i)

    def get(self, i):
        if i not in self.cache:
            if len(self.cache) > 128:
                self.cache.pop(next(iter(self.cache)))
            self.cache[i] = torch.load(self.entries[i]['path'], map_location='cpu', weights_only=False, mmap=True)
        return self.cache[i]

    def sample(self, step):
        """One clip per task; Clean:Randomized = 1:10."""
        rng = np.random.default_rng(np.random.SeedSequence([61, step]))
        result = [int(rng.choice(self.pool['fit'][task, 'Randomized' if rng.random() < 10/11 else 'Clean'])) for task in TASKS]
        rng.shuffle(result)
        return result

    def batch(self, episodes, step, training=True):
        rng = np.random.default_rng(np.random.SeedSequence([71, step]))
        out = {k: [] for k in ['visual', 'state', 'history', 'target', 'mask', 'valid_query', 'query_mask']}
        instructions = []
        for ep in episodes:
            d = self.get(ep)
            states, actions, start = d['states'].numpy(), d['actions'].numpy(), d['start']
            n = len(states)
            if training:
                gap = min(int(rng.choice(GAPS, p=GAP_PROBABILITIES)), curriculum(step))
                queries = query_mask(states, start, n, gap, rng)
            else:
                queries = query_mask(states, start, n, 8)
            for j in range(CLIP):
                t = min(start+j, n-1)
                h = history(states, actions, t)
                if training and rng.random() < .5:
                    # Perturb only past entries: truncation and Gaussian noise (sigma 0.002).
                    keep = int(rng.integers(1, HISTORY+1))
                    h[:HISTORY-keep] = 0
                    noise = rng.normal(0, .002, (HISTORY, 12)).astype(np.float32)
                    active = np.abs(h).sum(-1) != 0
                    h[:, 14:26] += noise*active[:, None]
                    h[:-1, :12] += noise[:-1]*active[:-1, None]
                times = start+j+np.arange(HORIZON)
                out['visual'].append(d['visual'][j])
                out['state'].append(torch.from_numpy(states[t].copy()))
                out['history'].append(torch.from_numpy(h))
                out['target'].append(torch.from_numpy(actions[np.minimum(times, n-1)].copy()))
                out['mask'].append(torch.from_numpy(times < n))
                out['valid_query'].append(torch.tensor(start+j < n))
                instructions.append(d['instruction'])
            out['query_mask'].extend(torch.tensor(queries).unbind())
        result = {k: torch.stack(v) for k, v in out.items()}
        result['instructions'] = instructions
        return result


def gpu(batch, ids=None):
    if ids is None:
        ids = list(range(len(batch['state'])))
    return {k: [v[i] for i in ids] if isinstance(v, list) else v[ids].cuda(non_blocking=True) for k, v in batch.items()}
