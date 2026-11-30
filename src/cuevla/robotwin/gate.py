"""Event-triggered neural query gate (Eq. 1 and Appendix D).

A full policy query is forced at a cold start or instruction change, when the bank has no unexpired
chunk for the current step, or when the reuse gap reaches K. Cheap control events (gripper transitions,
command-tracking deviation, plan curvature, thumbnail change) also trigger a refresh and are part of the
context xi_t. Otherwise the refresh decision is q_t = 1[sigmoid(g_w(x_t)) >= theta], with
x_t = [T(I_t); T(I_tau); xi_t].
"""

from dataclasses import dataclass
import numpy as np
import torch
from torch import nn
from .config import HORIZON
from .executor import normalize

THUMBNAIL = 16
CAMERAS = 3
MAX_GAP = 8
CONTEXT = 78


@dataclass(frozen=True)
class EventRules:
    tracking: float = .04
    curvature: float = .04
    image_mean: float = .12
    image_top: float = .30
    lookahead: int = 4
    gripper_guard: int = 4


def thumbnails(images):
    import cv2
    return np.stack([cv2.resize(image, (THUMBNAIL, THUMBNAIL), interpolation=cv2.INTER_AREA)
                     for image in images]).astype(np.float32)/255


class Context:
    """Anchor bookkeeping and the context vector xi_t (normalized action/state coordinates)."""

    def __init__(self, rules=EventRules(), maximum_gap=MAX_GAP):
        self.rules, self.maximum_gap = rules, maximum_gap
        self.reset()

    def reset(self):
        self.anchor_step = self.anchor_state = self.anchor_thumbnail = self.anchor_command = self.plan = None
        self.last_gripper, self.guard_until = None, -1

    def observe(self, step, state):
        grip = np.asarray(state)[12:] > .49
        if self.last_gripper is not None and np.any(grip != self.last_gripper):
            self.guard_until = int(step)+self.rules.gripper_guard
        self.last_gripper = grip.copy()

    def commit(self, step, state, thumbnail, chunk):
        self.anchor_step, self.anchor_state = int(step), np.asarray(state, np.float32).copy()
        self.anchor_thumbnail = np.asarray(thumbnail, np.float32).copy()
        self.plan = np.clip(np.asarray(chunk, np.float32), -1, 1)
        self.plan[:, 12:] = self.plan[:, 12:] > .49
        self.anchor_command = None

    def issued(self, step, command):
        if int(step) == self.anchor_step:
            self.anchor_command = np.asarray(command, np.float32).copy()

    def cues(self, step, state, thumbnail, previous):
        age = int(step)-self.anchor_step
        tracking = float(np.max(np.abs(state[:12]-previous[:12])))
        upcoming = self.plan[max(0, age-1):min(len(self.plan), age+self.rules.lookahead+1)]
        gripper_event = float(np.any(upcoming[:, 12:] != upcoming[0, 12:]))
        curvature = float(np.max(np.abs(np.diff(upcoming[:, :12], n=2, axis=0)))) if len(upcoming) >= 3 else 0.
        change = np.abs(thumbnail-self.anchor_thumbnail).mean(-1).reshape(len(thumbnail), -1)
        top = max(1, int(np.ceil(change.shape[1]*.1)))
        image_mean = float(change.mean(1).max())
        image_top = float(np.partition(change, -top, axis=1)[:, -top:].mean(1).max())
        r = self.rules
        triggered = (int(step) <= self.guard_until or gripper_event or tracking > r.tracking or curvature > r.curvature
                     or image_mean > r.image_mean or image_top > r.image_top)
        return np.array([tracking, curvature, image_mean, image_top], np.float32), bool(triggered)

    def features(self, step, state, previous, bank, cues):
        predictions = [normalize(x, 'action') for x in bank.predictions(step)]
        values = np.stack(predictions)
        candidate = normalize(bank.command(step), 'action')
        anchor_command = previous if self.anchor_command is None else self.anchor_command
        bank_summary = np.array([(int(step)-self.anchor_step)/self.maximum_gap, len(predictions)/self.maximum_gap,
                                 float(values[:, :12].std(0).mean()), float(np.max(np.abs(values[-1, :12]-candidate[:12])))], np.float32)
        return np.concatenate([state-self.anchor_state, state-previous, previous-anchor_command,
                               candidate, candidate-previous, bank_summary, cues]).astype(np.float32)


class QueryGate(nn.Module):
    """g_w: shared per-camera encoder over [T(I_t), T(I_tau), |T(I_t)-T(I_tau)|] plus an MLP over xi_t."""

    def __init__(self, context=CONTEXT, hidden=128):
        super().__init__()
        self.visual = nn.Sequential(nn.Conv2d(9, 16, 3, 2, 1), nn.GELU(), nn.Conv2d(16, 32, 3, 2, 1), nn.GELU(),
                                    nn.AdaptiveAvgPool2d(1), nn.Flatten())
        self.context = nn.Sequential(nn.Linear(context, hidden), nn.GELU())
        self.head = nn.Sequential(nn.Linear(32*CAMERAS+hidden, hidden), nn.GELU(), nn.Linear(hidden, 1))
        self.register_buffer('mean', torch.zeros(context))
        self.register_buffer('scale', torch.ones(context))
        self.register_buffer('threshold', torch.tensor(.5))

    def forward(self, current, anchor, xi):
        b, c = current.shape[:2]
        x = torch.cat([current, anchor, (current-anchor).abs()], -1).permute(0, 1, 4, 2, 3).reshape(b*c, 9, THUMBNAIL, THUMBNAIL)
        visual = self.visual(x).reshape(b, -1)
        return self.head(torch.cat([visual, self.context((xi-self.mean)/self.scale)], -1)).squeeze(-1)

    @torch.no_grad()
    def probability(self, current, anchor, xi):
        tensor = lambda x: torch.as_tensor(x, dtype=torch.float32)[None]
        return float(torch.sigmoid(self(tensor(current), tensor(anchor), tensor(xi)))[0])


def load_gate(path):
    gate = QueryGate()
    gate.load_state_dict(torch.load(path, map_location='cpu', weights_only=True))
    return gate.eval()


class QueryScheduler:
    """Online refresh-or-reuse decision. Without a fitted gate only the forced and event rules apply."""

    def __init__(self, gate=None, maximum_gap=MAX_GAP, rules=EventRules(), threshold=None):
        self.gate, self.maximum_gap = gate, maximum_gap
        self.threshold = float(gate.threshold) if threshold is None and gate is not None else threshold
        self.context = Context(rules, maximum_gap)
        self.reset()

    def reset(self):
        self.context.reset()
        self.instruction = None

    def decide(self, step, state, thumbnail, instruction, previous, bank):
        state, thumbnail = np.asarray(state, np.float32), np.asarray(thumbnail, np.float32)
        self.context.observe(step, state)
        if self.context.anchor_step is None or instruction != self.instruction:
            return True, 'instruction'
        if not np.isfinite(state).all() or not np.isfinite(thumbnail).all() or previous is None:
            return True, 'invalid'
        if int(step)-self.context.anchor_step >= self.maximum_gap or not bank.supports(step):
            return True, 'maximum_gap'
        cues, triggered = self.context.cues(step, state, thumbnail, previous)
        if triggered:
            return True, 'event'
        if self.gate is None:
            return False, 'reuse'
        xi = self.context.features(step, state, previous, bank, cues)
        probability = self.gate.probability(thumbnail, self.context.anchor_thumbnail, xi)
        return probability >= self.threshold, 'gate' if probability >= self.threshold else 'reuse'

    def gate_input(self, step, state, thumbnail, previous, bank):
        """x_t for steps where the learned decision applies; None if a forced or event refresh is due."""
        state, thumbnail = np.asarray(state, np.float32), np.asarray(thumbnail, np.float32)
        if int(step)-self.context.anchor_step >= self.maximum_gap or not bank.supports(step):
            return None
        cues, triggered = self.context.cues(step, state, thumbnail, previous)
        if triggered:
            return None
        return thumbnail, self.context.anchor_thumbnail, self.context.features(step, state, previous, bank, cues)

    def commit(self, step, state, thumbnail, instruction, chunk):
        chunk = np.asarray(chunk, np.float32)
        if chunk.shape != (HORIZON, 14) or not np.isfinite(chunk).all():
            raise ValueError('Invalid policy action chunk')
        self.instruction = instruction
        self.context.commit(step, state, thumbnail, chunk)

    def issued(self, step, command):
        self.context.issued(step, command)
