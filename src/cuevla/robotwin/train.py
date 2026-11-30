"""Adapter training on the frozen base with dense/sparse execution replay."""

import argparse
import copy
import gc
import json
import math
import time
from pathlib import Path
import numpy as np
import torch
from ..paths import WORK
from .backbone import load_policy
from .config import CLIP, STEPS, TASKS, VARIANTS, atomic
from .data import Dataset, gpu
from .model import Runner
from .objective import commands, loss

LR, LR_FINAL, WARMUP, EMA = 3e-5, 3e-6, 100, .995
VALIDATION_CLIPS = 4  # per task and variant: 400 held-out clips


def save(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix('.partial.pt')
    torch.save(payload, temporary)
    temporary.replace(path)


@torch.inference_mode()
def validate(runner, data):
    runner.adapter.eval()
    by_task = {t: [] for t in TASKS}
    for task in TASKS:
        for variant in VARIANTS:
            for ep in data.pool['validation'][task, variant][:VALIDATION_CLIPS]:
                b = gpu(data.batch([ep], 0, training=False))
                actions, base = runner.forward(b['visual'], b['instructions'], b['state'], b['history'], cached=True)
                valid, target = b['valid_query'], b['target'][:, 0, :12]
                dense_mask = torch.ones_like(b['query_mask'], dtype=torch.bool)
                outputs = [actions[:, 0, :12], base[:, 0, :12], commands(actions, dense_mask), commands(base, dense_mask),
                           commands(actions, b['query_mask']), commands(base, b['query_mask'])]
                by_task[task].append([(x-target).abs().mean(-1)[valid].mean().item() for x in outputs])
    names = ['first', 'base_first', 'dense', 'base_dense', 'sparse', 'base_sparse']
    records = {t: dict(zip(names, np.mean(v, axis=0).tolist())) for t, v in by_task.items()}
    macro = {k: float(np.mean([r[k] for r in records.values()])) for k in names}
    worst = max(r['first']-r['base_first'] for r in records.values())
    regret = float(np.mean([max(0., r['first']-r['base_first']) for r in records.values()]))
    runner.adapter.train()
    return dict(macro=macro, tasks=records, regret=regret, worst_task_first_regression=worst,
                feasible=bool(macro['first'] <= macro['base_first']+.0005 and worst <= .0015))


def rank(validation):
    """Feasible checkpoints are ranked by first-step error, sparse command error, then base-relative regret."""
    m = validation['macro']
    return (m['first'], m['sparse'], validation['regret'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--work', type=Path, default=WORK)
    parser.add_argument('--steps', type=int, default=STEPS)
    args = parser.parse_args()
    torch.manual_seed(61)
    np.random.seed(61)
    data = Dataset(args.work)
    policy = load_policy()
    runner = Runner(policy)
    runner.adapter.train()
    ema = copy.deepcopy(runner.adapter)
    optimizer = torch.optim.AdamW(runner.adapter.parameters(), lr=LR, betas=(.9, .95), weight_decay=1e-4)
    folder = args.work/'training'
    folder.mkdir(parents=True, exist_ok=True)
    micro, best, start = 50*CLIP, None, 0
    resume = folder/'resume.pt'
    if resume.exists():
        state = torch.load(resume, map_location='cpu', weights_only=False)
        runner.adapter.load_state_dict(state['adapter'])
        ema.load_state_dict(state['ema'])
        optimizer.load_state_dict(state['optimizer'])
        start, best, micro = state['step']+1, state['best'], state['microbatch']
    started = time.time()
    for step in range(start, args.steps+1):
        if step:
            batch = data.batch(data.sample(step), step, training=True)
            n = len(batch['state'])
            while True:
                optimizer.zero_grad(set_to_none=True)
                metrics = {}
                try:
                    for begin in range(0, n, micro):
                        end = min(n, begin+micro)
                        b = gpu(batch, list(range(begin, end)))
                        actions, base = runner.forward(b['visual'], b['instructions'], b['state'], b['history'], cached=True)
                        objective, values = loss(actions, base, b)
                        weight = (end-begin)/n
                        (objective*weight).backward()
                        for k, v in values.items():
                            metrics[k] = metrics.get(k, 0)+v*weight
                        del actions, base, b, objective
                    break
                except torch.cuda.OutOfMemoryError:
                    actions = base = b = objective = None
                    optimizer.zero_grad(set_to_none=True)
                    gc.collect()
                    torch.cuda.empty_cache()
                    if micro <= CLIP:
                        raise
                    micro = max(CLIP, (micro//2//CLIP)*CLIP)
            torch.nn.utils.clip_grad_norm_(runner.adapter.parameters(), 1., error_if_nonfinite=True)
            lr = LR_FINAL+.5*(LR-LR_FINAL)*(1+math.cos(math.pi*step/args.steps))
            for group in optimizer.param_groups:
                group['lr'] = lr*min(1., step/WARMUP)
            optimizer.step()
            with torch.no_grad():
                for dst, src in zip(ema.parameters(), runner.adapter.parameters()):
                    dst.lerp_(src, 1-EMA)
            if step % 10 == 0:
                record = dict(step=step, lr=lr, **metrics, elapsed_s=time.time()-started)
                with (folder/'history.jsonl').open('a') as f:
                    f.write(json.dumps(record)+'\n')
                print(record, flush=True)
        if step % 250 == 0 or step == args.steps:
            for name, adapter in [('raw', runner.adapter), ('ema', ema)]:
                original, runner.adapter = runner.adapter, adapter
                result = validate(runner, data)
                runner.adapter = original
                if result['feasible'] and (best is None or rank(result) < tuple(best)):
                    best = list(rank(result))
                    save(folder/'adapter.pt', dict(step=step, weights=name, adapter=adapter.state_dict(), validation=result))
                atomic(folder/f'validation_{name}_{step:05d}.json', result)
            save(resume, dict(step=step, adapter=runner.adapter.state_dict(), ema=ema.state_dict(),
                              optimizer=optimizer.state_dict(), best=best, microbatch=micro))


if __name__ == '__main__':
    main()
