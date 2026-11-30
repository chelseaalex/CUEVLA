"""Execution-aligned five-term adapter objective (Eqs. 8-11)."""

import torch
from .config import CLIP, HORIZON
from .executor import STATS

LAMBDA_EXEC, LAMBDA_REGRET, LAMBDA_SHRINK, LAMBDA_XREG = .5, .5, .1, .25


def commands(chunks, query_mask):
    """Differentiable timestamped cosine ensemble over a clip; only current/earlier accepted chunks are used.

    Ensembling runs in action units; commands are returned in normalized joint coordinates.
    """
    low = chunks.new_tensor(STATS['action']['min'])
    high = chunks.new_tensor(STATS['action']['max'])
    values = torch.cat([.5*(chunks[..., :12].clamp(-1, 1)+1)*(high[:12]-low[:12])+low[:12],
                        (chunks[..., 12:] > .49).float()], -1)
    values = values.reshape(-1, CLIP, HORIZON, 14)
    present = query_mask.reshape(-1, CLIP)
    outputs = []
    for t in range(CLIP):
        aligned = torch.stack([values[:, s, t-s] for s in range(t+1)], 1)
        active = present[:, :t+1]
        latest = (active.long()*torch.arange(1, t+2, device=chunks.device)[None]).argmax(1)
        reference = aligned[torch.arange(len(values), device=chunks.device), latest][:, None]
        cosine = (aligned*reference).sum(-1)/(aligned.norm(dim=-1)*reference.norm(dim=-1)+1e-7)
        weights = (.1*cosine).masked_fill(~active, -torch.inf).softmax(1)
        command = (aligned*weights[..., None]).sum(1)[..., :12]
        outputs.append(2*(command-low[:12])/(high[:12]-low[:12])-1)
    return torch.stack(outputs, 1).flatten(0, 1)


def loss(actions, base, batch):
    mask, valid = batch['mask'].float(), batch['valid_query'].float()

    def clipmean(row):
        numerator = (row*valid).reshape(-1, CLIP).sum(-1)
        return (numerator/valid.reshape(-1, CLIP).sum(-1).clamp_min(1)).mean()

    def chunkmean(values):
        return clipmean((values*mask).sum(-1)/mask.sum(-1).clamp_min(1))

    target = batch['target'][..., :12]
    error = (actions[..., :12]-target).abs().mean(-1)
    error0 = (base[..., :12]-target).abs().mean(-1)
    dense_mask = torch.ones_like(batch['query_mask'], dtype=torch.bool)
    labels = target[:, 0]
    dense = (commands(actions, dense_mask)-labels).abs().mean(-1)
    sparse = (commands(actions, batch['query_mask'])-labels).abs().mean(-1)
    reference = (commands(base.detach(), dense_mask)-labels).abs().mean(-1)

    bc = chunkmean(error)
    executed = clipmean(.5*(dense+sparse))
    regret = chunkmean((error-error0).relu())
    shrink = chunkmean((actions[..., :12]-base[..., :12]).abs().mean(-1))
    xreg = clipmean((dense-reference).relu()+(sparse-reference).relu())
    total = bc+LAMBDA_EXEC*executed+LAMBDA_REGRET*regret+LAMBDA_SHRINK*shrink+LAMBDA_XREG*xreg
    return total, dict(bc=float(bc), dense_execution=float(clipmean(dense)), sparse_execution=float(clipmean(sparse)),
                       regret=float(regret), shrink=float(shrink), xreg=float(xreg))
