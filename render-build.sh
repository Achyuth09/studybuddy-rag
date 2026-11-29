#!/usr/bin/env bash
# CPU torch only — CUDA wheels OOM / never bind port on Render free tier.
set -euo pipefail
pip install --upgrade pip
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -e .
