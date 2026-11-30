# Environments

The policy environment uses Python 3.10, PyTorch 2.6 (CUDA 12.4), Transformers 4.57 and NumPy 1.26.

```bash
conda env create -f environments/policy.yml
```

RoboTwin 2.0 (SAPIEN) uses its own simulator environment; follow the upstream installation. The RoboTwin client
additionally needs `torch`, `opencv-python` and `websockets` in that environment.
