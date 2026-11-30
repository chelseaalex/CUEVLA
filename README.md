# CUE-VLA

Execution-aware refinement and selective query reuse for a frozen TurboVLA policy.

> Anonymous code release for review. No model weights, datasets, or trained checkpoints are included.

## Method

| Component | Location |
| --- | --- |
| Frozen TurboVLA base (BERT + DINOv3 + fusion + ACT) with cached instruction features | `src/cuevla/robotwin/backbone.py`, `model.py` |
| Semantic role binding, geometry-structured latent plan, bounded residual | `src/cuevla/robotwin/model.py` |
| Timestamped cosine-ensemble executor | `src/cuevla/robotwin/executor.py` |
| Adapter objective (BC, dense/sparse execution, regret, shrink, execution regret) | `src/cuevla/robotwin/objective.py` |
| Causal history and sparse-query replay | `src/cuevla/robotwin/data.py` |
| Neural query gate with event rules, calibrated threshold, and max reuse interval K=8 | `src/cuevla/robotwin/gate.py`, `gate_train.py` |
| RoboTwin policy server / client | `src/cuevla/robotwin/server.py`, `client.py`, `deploy/robotwin/` |

The query scheduler first applies forced refreshes (cold start, instruction change, empty bank, age ≥ K) and cheap control events, then uses the learned gate `q_t = 1[σ(g_ω(x_t)) ≥ θ]` on 16×16 thumbnails and execution context.

## Setup

```bash
conda env create -f environments/policy.yml
conda activate cuevla-policy
export PYTHONPATH=$PWD/src
python scripts/download_weights.py robotwin
```

Override paths with `CUEVLA_WEIGHTS`, `CUEVLA_FOUNDATION`, `CUEVLA_DATA`, and `CUEVLA_WORK` (`src/cuevla/paths.py`).
Install RoboTwin 2.0 separately following upstream instructions.

## Training

Expect RoboTwin LeRobot demonstrations at `$CUEVLA_DATA/<Clean|Randomized>/<task>/`.

```bash
python -m cuevla.robotwin.features
python -m cuevla.robotwin.train
python -m cuevla.robotwin.gate_train
```

## Deployment

```bash
python -m cuevla.robotwin.server --adapter runs/robotwin/training/adapter.pt --port 8765
```

Copy `deploy/robotwin/` to `<RoboTwin>/policy/CUEVLA/`, set `CUEVLA_ROOT` to this repository, and run the standard RoboTwin evaluation entry with `deploy_policy.yml`.

## License

Original code: Apache-2.0 (`LICENSE`). Third-party notices: `THIRD_PARTY_NOTICES.md`, `licenses/`.
