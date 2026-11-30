"""Semantic binding, geometry-structured latent plan and bounded residual refinement (Sec. 3.2)."""

import math
import torch
from torch import nn
from torch.nn import functional as F
from .backbone import restore_cache
from .config import HORIZON

ROLES = ('target', 'reference')
ARMS = 2
JOINTS_PER_ARM = 6


def _sinusoid(count, dim):
    position = torch.arange(count, dtype=torch.float32)[:, None]
    frequency = torch.exp(torch.arange(0, dim, 2, dtype=torch.float32)*(-math.log(10000.)/dim))
    table = torch.zeros(count, dim)
    table[:, 0::2] = torch.sin(position*frequency)
    table[:, 1::2] = torch.cos(position*frequency)
    return table


class Adapter(nn.Module):
    """Trainable refinement on top of a frozen base chunk A^0 (2,961,594 parameters)."""

    def __init__(self, dim=256, state_dim=14, history_dim=29, horizon=HORIZON, arms=ARMS):
        super().__init__()
        self.dim, self.horizon, self.arms = dim, horizon, arms
        self.joints = arms*JOINTS_PER_ARM
        # Eq. (2): role extraction from instruction tokens and binding to visual tokens.
        self.role_queries = nn.Parameter(torch.randn(1, len(ROLES), dim)*.02)
        self.language = nn.MultiheadAttention(dim, 4, batch_first=True)
        self.role_key = nn.Linear(dim, dim)
        self.visual_key = nn.Linear(dim, dim)
        self.visual_value = nn.Linear(dim, dim)
        self.role_norm = nn.LayerNorm(dim)
        # Learned 3D role anchors; a scalar gate modulates the reference anchor.
        self.anchor = nn.Linear(dim, 3)
        self.reference_gate = nn.Linear(2*dim, 1)
        # Causal history (Eq. 7): GRU re-encodes the 8-step window from a zero state on every call.
        self.history = nn.GRU(history_dim, 128, batch_first=True)
        self.history_projection = nn.Linear(128, dim)
        self.state_projection = nn.Linear(state_dim, dim)
        # Plan decoder with time and arm queries.
        self.time_queries = nn.Parameter(torch.randn(horizon, dim)*.02)
        self.arm_queries = nn.Parameter(torch.randn(arms, dim)*.02)
        layer = nn.TransformerDecoderLayer(dim, 4, 1024, dropout=0., batch_first=True, norm_first=True)
        self.plan = nn.TransformerDecoder(layer, 2)
        # Eq. (3): [p (3); r6 (6); g (1)] -> f_pose, plus slot embeddings e_h + e_b.
        self.local_pose = nn.Linear(dim, 9)
        with torch.no_grad():
            self.local_pose.bias[3:] = torch.tensor([1., 0., 0., 0., 1., 0.])
        self.anchor_weights = nn.Linear(dim, len(ROLES))
        self.interaction = nn.Linear(dim, 1)
        self.pose_projection = nn.Sequential(nn.Linear(10, dim), nn.GELU(), nn.Linear(dim, dim))
        slots = _sinusoid(horizon+arms, dim)
        self.register_buffer('slot_time', slots[:horizon].clone(), persistent=False)
        self.register_buffer('slot_arm', slots[horizon:].clone(), persistent=False)
        # Eq. (4): bounded residual on the joint channels; grippers keep the base prediction.
        width = arms*dim+dim+state_dim
        self.residual_state = nn.Sequential(nn.Linear(state_dim, dim), nn.GELU())
        self.correction = nn.Sequential(nn.Linear(width, dim), nn.GELU(), nn.Linear(dim, self.joints))
        self.gate = nn.Linear(width, arms)
        self.bound = .02
        nn.init.zeros_(self.correction[-1].weight)
        nn.init.zeros_(self.correction[-1].bias)
        nn.init.zeros_(self.gate.weight)
        nn.init.constant_(self.gate.bias, -2.)

    def bind(self, visual, text, padding):
        roles, _ = self.language(self.role_queries.expand(len(text), -1, -1), text, text,
                                 key_padding_mask=padding, need_weights=False)
        scores = self.role_key(roles)@self.visual_key(visual).transpose(-1, -2)/math.sqrt(self.dim)
        return roles, self.role_norm(scores.softmax(-1)@self.visual_value(visual)+roles)

    def forward(self, visual, text, padding, state, history, base):
        batch = len(state)
        visual, text, state, history, base = visual.float(), text.float(), state.float(), history.float(), base.float()
        with torch.autocast('cuda', enabled=False):
            roles, bound = self.bind(visual, text, padding)
            gate = torch.sigmoid(self.reference_gate(roles.flatten(1)))
            anchors = self.anchor(bound)*torch.cat([torch.ones_like(gate), gate], -1)[..., None]
            _, h = self.history(history)
            memory = torch.cat([bound, self.history_projection(h[-1])[:, None], self.state_projection(state)[:, None]], 1)
            queries = (self.time_queries[:, None]+self.arm_queries[None]).flatten(0, 1)
            hidden = self.plan(queries[None].expand(batch, -1, -1), memory).reshape(batch, self.horizon, self.arms, self.dim)
            local = self.local_pose(hidden)
            weights = self.anchor_weights(hidden).softmax(-1)
            position = local[..., :3]+torch.einsum('bhar,brd->bhad', weights, anchors)
            x = F.normalize(local[..., 3:6], dim=-1, eps=1e-6)
            y = local[..., 6:9]-(x*local[..., 6:9]).sum(-1, keepdim=True)*x
            y = F.normalize(y, dim=-1, eps=1e-6)
            interaction = torch.sigmoid(self.interaction(hidden))
            plan = self.pose_projection(torch.cat([position, x, y, interaction], -1))
            plan = plan+self.slot_time[None, :, None]+self.slot_arm[None, None]
            features = torch.cat([plan.flatten(2), self.residual_state(state)[:, None].expand(-1, self.horizon, -1), base], -1)
            amplitude = torch.sigmoid(self.gate(features)).repeat_interleave(JOINTS_PER_ARM, -1)
            delta = self.bound*amplitude*torch.tanh(self.correction(features))
            joints = (base[..., :self.joints]+delta).clamp(-1, 1)
            return torch.cat([joints, base[..., self.joints:]], -1)


class Runner:
    """Frozen base + adapter. Instruction (BERT) features are computed once per instruction and cached."""

    def __init__(self, policy, adapter=None):
        self.policy, self.core = policy, policy.model
        self.adapter = Adapter().cuda() if adapter is None else adapter
        self.text_cache = {}

    def reset_text(self):
        self.text_cache.clear()

    def text(self, instructions):
        output = []
        for instruction in instructions:
            if instruction not in self.text_cache:
                with torch.inference_mode(False), torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
                    result = self.core.text_encoder([instruction], device='cuda')
                    self.text_cache[instruction] = tuple(None if x is None else x.detach().clone() for x in result)
            output.append(self.text_cache[instruction])
        length = max(x[0].shape[1] for x in output)
        tokens = output[0][0].new_zeros((len(output), length, 256))
        padding = torch.ones(len(output), length, device='cuda', dtype=torch.bool)
        mask = torch.eye(length, device='cuda', dtype=torch.bool)[None].expand(len(output), -1, -1).clone()
        for i, (t, p, a) in enumerate(output):
            n = t.shape[1]
            tokens[i, :n] = t[0]
            padding[i, :n] = p[0]
            if a is not None:
                mask[i, :n, :n] = a[0]
        return tokens, padding, mask

    def forward(self, visual, instructions, state, history, enabled=True, cached=False):
        with torch.no_grad():
            if cached:
                visual = restore_cache(self.core, visual)
            text, padding, attention = self.text(instructions)
            base = torch.empty(len(state), HORIZON, 14, device='cuda')
            # The ACT decoder has no padding mask, so instructions are grouped by token length.
            groups = {}
            for i, instruction in enumerate(instructions):
                groups.setdefault(self.text_cache[instruction][0].shape[1], []).append(i)
            for length, indices in groups.items():
                ids = torch.tensor(indices, device='cuda')
                with torch.autocast('cuda', dtype=torch.bfloat16):
                    fused, words = self.core.vision_language_interaction(
                        visual[ids], text[ids, :length], padding[ids, :length], attention[ids, :length, :length])
                    memory = torch.cat([fused, words], 1)
                    base[ids] = self.core.action_head(memory.to(torch.bfloat16), state[ids].to(torch.bfloat16)).float()
        if not enabled:
            return base, base
        actions = self.adapter(visual, text, padding, state, history, base)
        return actions, base

    @torch.inference_mode()
    def predict(self, images, instruction, state, history):
        _, samples, _ = self.policy._model_inputs([dict(image=list(images), lang=instruction, state=state)])
        with torch.autocast('cuda', dtype=torch.bfloat16):
            visual = self.core.encode_vision(samples['dinov3'])
        actions, _ = self.forward(visual, [instruction], torch.as_tensor(state[None], device='cuda'),
                                  torch.as_tensor(history[None], device='cuda'))
        return actions[0].float().cpu().numpy()
