"""Filesystem locations. Every external location can be overridden by an environment variable."""

import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
CONFIGS = REPO/'configs'
BACKBONE = REPO/'src/cuevla/backbones/turbovla'


def _path(name, default):
    return Path(os.environ.get(name, default)).expanduser()


WEIGHTS = _path('CUEVLA_WEIGHTS', REPO/'external/pretrained')
FOUNDATION = _path('CUEVLA_FOUNDATION', WEIGHTS/'TurboVLA/checkpoints/robotwin/steps_150000_ema_pytorch_model.pt')
FOUNDATION_SHA256 = '5fae4c5a51fae4ffd1aa1d41474b24eea39a95a7111d23c7173f012ac542fdff'
BERT = _path('CUEVLA_BERT', WEIGHTS/'bert-base-uncased')
DINOV3 = _path('CUEVLA_DINOV3', CONFIGS/'model/dinov3')
POLICY_CONFIG = CONFIGS/'model/config.yaml'
STATISTICS = CONFIGS/'model/dataset_statistics.json'
DATA = _path('CUEVLA_DATA', REPO/'data/robotwin')
WORK = _path('CUEVLA_WORK', REPO/'runs/robotwin')


def add_backbone_to_path():
    for path in [BACKBONE/'third_party/starvla_runtime', BACKBONE]:
        value = str(path)
        if value in sys.path:
            sys.path.remove(value)
        sys.path.insert(0, value)
