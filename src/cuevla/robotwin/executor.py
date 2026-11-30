"""Action conventions and the timestamped cosine-ensemble executor (Eq. 6).

The executor is shared by deployment, training replay and gate supervision.
"""

import json
from collections import deque
import numpy as np
from ..paths import STATISTICS
from .config import HORIZON

STATS = json.loads(STATISTICS.read_text())['new_embodiment']
# RoboTwin interleaves the two grippers (indices 6 and 13); the policy orders 12 joints, then 2 grippers.
ORDER = np.array([0, 1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 12, 6, 13])
INVERSE = np.array([0, 1, 2, 3, 4, 5, 12, 6, 7, 8, 9, 10, 11, 13])
JOINTS = 12


def _mask(stats):
    return np.asarray(stats.get('mask', [True]*JOINTS+[False]*2), bool)


def normalize(values, which):
    stats = STATS[which]
    low, high, mask = np.asarray(stats['min']), np.asarray(stats['max']), _mask(stats)
    values = np.asarray(values, np.float32)
    valid = mask & (high != low)
    result = np.where(valid, 2*(values-low)/np.where(valid, high-low, 1)-1, values)
    return np.where(mask, result, (result > .49).astype(np.float32)).astype(np.float32)


def unnormalize(values, which='action'):
    stats = STATS[which]
    low, high, mask = np.asarray(stats['min']), np.asarray(stats['max']), _mask(stats)
    values = np.clip(values, -1, 1)
    return np.where(mask, .5*(values+1)*(high-low)+low, (values > .49).astype(values.dtype))


class TimestampEnsembler:
    """Bank of committed (timestamp, chunk) pairs; skipped steps add no entries."""

    def __init__(self, horizon=HORIZON, alpha=.1):
        self.horizon, self.alpha = int(horizon), float(alpha)
        self.reset()

    def reset(self):
        self.bank = deque(maxlen=self.horizon)

    def copy(self):
        other = TimestampEnsembler(self.horizon, self.alpha)
        other.bank = deque(self.bank, maxlen=self.horizon)
        return other

    def add(self, step, chunk):
        step, chunk = int(step), np.asarray(chunk)
        if chunk.shape != (self.horizon, 14) or not np.isfinite(chunk).all():
            raise ValueError('Expected a finite complete action chunk')
        if self.bank and step <= self.bank[-1][0]:
            raise ValueError('Query timestamps must strictly increase')
        self.bank.append((step, chunk.copy()))

    def predictions(self, step):
        step = int(step)
        return [chunk[step-anchor] for anchor, chunk in self.bank if 0 <= step-anchor < self.horizon]

    def supports(self, step):
        return bool(self.predictions(step))

    def command(self, step):
        predictions = self.predictions(step)
        if not predictions:
            raise ValueError('No unexpired chunk; a policy query is required')
        values = np.stack(predictions)
        reference = values[-1]
        cosine = values@reference/(np.linalg.norm(values, axis=1)*np.linalg.norm(reference)+1e-7)
        weights = np.exp(self.alpha*cosine)
        weights = weights/weights.sum()
        command = weights@values
        mask = _mask(STATS['action'])
        return np.where(mask, command, (command >= .5).astype(command.dtype))
