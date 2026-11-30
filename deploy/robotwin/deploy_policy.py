"""RoboTwin 2.0 policy entry point. Copy this folder to <RoboTwin>/policy/CUEVLA and set CUEVLA_ROOT."""

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(os.environ.get('CUEVLA_ROOT', Path(__file__).resolve().parents[2]))/'src'))

from cuevla.robotwin.client import eval, get_model, reset_model  # noqa: E402,F401
