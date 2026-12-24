#!/usr/bin/env bash
# Cloud/Render: ONNX MiniLM via fastembed — do not install CUDA/CPU torch.
set -euo pipefail
pip install --upgrade pip
pip install -e .
pip install fastembed
