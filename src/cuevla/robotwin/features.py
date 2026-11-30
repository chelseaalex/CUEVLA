"""Cache frozen visual features (and gate thumbnails) for one fixed 32-step clip per trajectory.

Expected layout: <data>/<Clean|Randomized>/<task>/ as LeRobot datasets
(meta/info.json, meta/tasks.jsonl, data/**/*.parquet, videos/chunk-000/<camera>/episode_XXXXXX.mp4).
"""

import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import torch
from ..paths import DATA, WORK
from .backbone import encode_cache, load_policy
from .config import CLIP, TASKS, VARIANTS, atomic
from .data import CAMERAS, load_episode
from .gate import THUMBNAIL


def frames(root, episode, start, count):
    import av
    import cv2
    full, small = [], []
    for camera in CAMERAS:
        images = []
        with av.open(str(root/'videos/chunk-000'/camera/f'episode_{episode:06d}.mp4')) as video:
            for i, frame in enumerate(video.decode(video=0)):
                if i >= start:
                    images.append(frame.to_ndarray(format='rgb24'))
                if len(images) == count:
                    break
        if len(images) != count:
            raise ValueError('Video shorter than the aligned state/action sequence')
        full.append(np.stack([cv2.resize(x, (224, 224), interpolation=cv2.INTER_AREA) for x in images]))
        small.append(np.stack([cv2.resize(x, (THUMBNAIL, THUMBNAIL), interpolation=cv2.INTER_AREA) for x in images]))
    return np.stack(full, 1), np.stack(small, 1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=DATA)
    parser.add_argument('--output', type=Path, default=WORK)
    parser.add_argument('--batch', type=int, default=CLIP)
    args = parser.parse_args()
    policy = load_policy()
    entries = []
    for variant in VARIANTS:
        for task in TASKS:
            root = args.data/variant/task
            for path in sorted((root/'data').glob('**/*.parquet')):
                number = int(path.stem.rsplit('_', 1)[1])
                target = args.output/'features'/variant/task/(path.stem+'.pt')
                marker = target.with_suffix('.json')
                if marker.exists():
                    entries.append(json.loads(marker.read_text()))
                    continue
                d = load_episode(root, path)
                n = d['frames']
                seed = int(hashlib.sha256(f'{variant}/{task}/{number}/clip61'.encode()).hexdigest()[:12], 16)
                start = seed % max(1, n-CLIP+1)
                count = min(CLIP, n-start)
                rgb, thumbnails = frames(root, number, start, count)
                visual = []
                for offset in range(0, count, args.batch):
                    items = [dict(image=list(x), lang=d['instruction'], state=d['states'][min(start+offset+i, n-1)])
                             for i, x in enumerate(rgb[offset:offset+args.batch])]
                    with torch.inference_mode(), torch.autocast('cuda', dtype=torch.bfloat16):
                        _, samples, _ = policy._model_inputs(items)
                        visual.append(encode_cache(policy, samples['dinov3']).cpu())
                visual = torch.cat(visual)
                thumbnails = torch.from_numpy(thumbnails)
                if count < CLIP:
                    visual = torch.cat([visual, visual[-1:].expand(CLIP-count, -1, -1)])
                    thumbnails = torch.cat([thumbnails, thumbnails[-1:].expand(CLIP-count, -1, -1, -1, -1)])
                payload = dict(visual=visual.contiguous(), thumbnails=thumbnails.contiguous(), states=torch.from_numpy(d['states']),
                               actions=torch.from_numpy(d['actions']), start=start, instruction=d['instruction'])
                target.parent.mkdir(parents=True, exist_ok=True)
                temporary = target.with_suffix('.partial.pt')
                torch.save(payload, temporary)
                temporary.replace(target)
                # 9:1 episode-grouped split; paired Clean/Randomized episode ids fall on the same side.
                entry = dict(task=task, variant=variant, episode=number, split='validation' if number % 10 == 0 else 'fit',
                             path=str(target), frames=n, start=start, instruction=d['instruction'])
                atomic(marker, entry)
                entries.append(entry)
                if len(entries) % 100 == 0:
                    print(dict(episodes=len(entries), task=task, variant=variant), flush=True)
    atomic(args.output/'features/index.json', dict(entries=entries, episodes=len(entries)))


if __name__ == '__main__':
    main()
