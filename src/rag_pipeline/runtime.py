"""Host runtime knobs (Render free = 512MB)."""

from __future__ import annotations

import os

from rag_pipeline.env import load_env

_configured = False


def low_memory_mode() -> bool:
    """True on small hosts — skip OCR + cross-encoder, smaller embed batches.

    Default on when PORT is set (Render/Railway) or STUDYBUDDY_STORAGE=cloud.
    Override with STUDYBUDDY_LOW_MEMORY=0|1.
    """
    load_env()
    flag = os.getenv("STUDYBUDDY_LOW_MEMORY", "").strip().lower()
    if flag in {"0", "false", "no", "off"}:
        return False
    if flag in {"1", "true", "yes", "on"}:
        return True
    if os.getenv("PORT", "").strip():
        return True
    mode = os.getenv("STUDYBUDDY_STORAGE", "").strip().lower()
    return mode == "cloud"


def configure_process() -> None:
    """Call once before heavy ML to cut peak RAM on free tiers."""
    global _configured
    if _configured:
        return
    _configured = True
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    # Importing torch on Render free is enough to OOM; ONNX path never needs it.
    if low_memory_mode():
        return
    try:
        import torch

        torch.set_num_threads(1)
        torch.set_num_interop_threads(1)
    except Exception:
        pass
