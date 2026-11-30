"""Fit the neural query gate after the adapter is fixed (Appendix D).

Labels are policy-matched: at a step where the learned decision applies, the reuse branch keeps the bank
B_t^- and the query branch appends the fresh corrected chunk; both run the timestamped executor without
further queries until the next forced refresh. y = 1 if the 12 joint commands deviate by more than the
tolerance or a binary gripper command differs. Teacher chunks never enter the student's bank on skipped
steps. theta is calibrated on held-out clips along each threshold's own causal trajectory.
"""

import argparse
from pathlib import Path
import numpy as np
import torch
from ..paths import WORK
from .backbone import load_policy
from .config import CLIP, TASKS, VARIANTS, atomic
from .data import Dataset, gpu
from .executor import TimestampEnsembler, normalize, unnormalize
from .gate import MAX_GAP, QueryGate, QueryScheduler
from .model import Runner


@torch.inference_mode()
def rollout_inputs(runner, data, episode):
    b = gpu(data.batch([episode], 0, training=False))
    actions, _ = runner.forward(b['visual'], b['instructions'], b['state'], b['history'], cached=True)
    d = data.get(episode)
    return dict(chunks=actions.float().cpu().numpy(), states=b['state'].float().cpu().numpy(),
                thumbnails=d['thumbnails'].numpy().astype(np.float32)/255, valid=b['valid_query'].cpu().numpy())


def disagreement(bank, step, chunk, anchor, tolerance, end):
    query = bank.copy()
    query.add(step, chunk)
    for t in range(step, min(end, anchor+MAX_GAP)):
        if not bank.supports(t):
            break
        reuse, fresh = normalize(bank.command(t), 'action'), normalize(query.command(t), 'action')
        if np.max(np.abs(reuse[:12]-fresh[:12])) > tolerance or np.any(reuse[12:] != fresh[12:]):
            return 1.
    return 0.


def unroll(clip, decide, tolerance):
    """Causal schedule on one clip. Returns gate samples and the number of policy queries."""
    bank, scheduler = TimestampEnsembler(), QueryScheduler()
    end = int(clip['valid'].sum())
    previous, samples, queries = None, [], 0
    for j in range(end):
        state, thumbnail, chunk = clip['states'][j], clip['thumbnails'][j], clip['chunks'][j]
        scheduler.context.observe(j, state)
        x = None if j == 0 else scheduler.gate_input(j, state, thumbnail, previous, bank)
        if x is None:
            query = True
        else:
            label = disagreement(bank, j, unnormalize(chunk), scheduler.context.anchor_step, tolerance, end)
            query = decide(x)
            samples.append((x, label, query))
        if query:
            bank.add(j, unnormalize(chunk))
            scheduler.commit(j, state, thumbnail, '', chunk)
            queries += 1
        previous = normalize(bank.command(j), 'action')
        scheduler.issued(j, previous)
    return samples, queries, end


def stack(samples):
    current, anchor, xi = (torch.as_tensor(np.stack([s[0][k] for s in samples])) for k in range(3))
    return current, anchor, xi, torch.as_tensor([s[1] for s in samples], dtype=torch.float32)


def fit(samples, epochs, seed):
    current, anchor, xi, labels = stack(samples)
    gate = QueryGate()
    gate.mean.copy_(xi.mean(0))
    gate.scale.copy_(xi.std(0).clamp_min(1e-4))
    positive = labels.mean().clamp(1e-3, 1-1e-3)
    criterion = torch.nn.BCEWithLogitsLoss(pos_weight=(1-positive)/positive)
    optimizer = torch.optim.AdamW(gate.parameters(), lr=1e-3, weight_decay=1e-4)
    generator = torch.Generator().manual_seed(seed)
    for epoch in range(epochs):
        order, total = torch.randperm(len(labels), generator=generator), 0.
        for ids in order.split(512):
            loss = criterion(gate(current[ids], anchor[ids], xi[ids]), labels[ids])
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            total += float(loss)*len(ids)
        print(dict(epoch=epoch, bce=total/len(labels), positive_rate=float(positive)), flush=True)
    return gate.eval()


def calibrate(gate, clips, tolerance, max_miss, grid):
    results = []
    for threshold in grid:
        decide = lambda x: gate.probability(*x) >= threshold
        positives = misses = queries = steps = 0
        for clip in clips:
            samples, q, n = unroll(clip, decide, tolerance)
            positives += sum(s[1] for s in samples)
            misses += sum(s[1] and not s[2] for s in samples)
            queries, steps = queries+q, steps+n
        results.append(dict(threshold=float(threshold), miss_rate=misses/max(positives, 1), query_rate=queries/max(steps, 1)))
        print(results[-1], flush=True)
    admissible = [r for r in results if r['miss_rate'] <= max_miss]
    chosen = max(admissible, key=lambda r: r['threshold']) if admissible else min(results, key=lambda r: r['threshold'])
    return chosen, results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--work', type=Path, default=WORK)
    parser.add_argument('--adapter', type=Path, default=None)
    parser.add_argument('--fit-clips', type=int, default=10, help='per task and variant')
    parser.add_argument('--validation-clips', type=int, default=4, help='per task and variant')
    parser.add_argument('--passes', type=int, default=2)
    parser.add_argument('--explore', type=float, default=.25, help='query probability of the label-collection schedule')
    parser.add_argument('--tolerance', type=float, default=.02, help='normalized joint-command tolerance')
    parser.add_argument('--max-miss', type=float, default=.05)
    parser.add_argument('--epochs', type=int, default=20)
    args = parser.parse_args()
    data = Dataset(args.work)
    runner = Runner(load_policy())
    adapter = args.adapter or args.work/'training/adapter.pt'
    runner.adapter.load_state_dict(torch.load(adapter, map_location='cpu', weights_only=False)['adapter'])
    runner.adapter.eval()

    def clips(split, count):
        return [rollout_inputs(runner, data, ep) for t in TASKS for v in VARIANTS for ep in data.pool[split][t, v][:count]]

    fit_clips = clips('fit', args.fit_clips)
    rng = np.random.default_rng(13)
    samples = []
    for _ in range(args.passes):
        for clip in fit_clips:
            samples += unroll(clip, lambda x: rng.random() < args.explore, args.tolerance)[0]
    gate = fit(samples, args.epochs, 13)
    chosen, results = calibrate(gate, clips('validation', args.validation_clips), args.tolerance, args.max_miss,
                                np.round(np.linspace(.05, .95, 19), 2))
    gate.threshold.fill_(chosen['threshold'])
    output = args.work/'gate'
    output.mkdir(parents=True, exist_ok=True)
    torch.save(gate.state_dict(), output/'gate.pt')
    atomic(output/'calibration.json', dict(chosen=chosen, thresholds=results, samples=len(samples),
                                           tolerance=args.tolerance, max_miss=args.max_miss))


if __name__ == '__main__':
    main()
