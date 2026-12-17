"""Shared CPU inference settings and pinned default model revisions."""

import os
import platform

EMBEDDING_REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
RERANKER_REVISION = "233902d25c440f23af6f7d6e94d2946bac0bee0a"


def configure_cpu(model):
    import torch
    # Local validation found float32 CPU matrix operations returning NaN and
    # crashing on macOS with this Torch release. Select float64 before inference
    # there; a post-inference retry cannot recover from a native-process crash.
    default = "float64" if platform.system() == "Darwin" else "float32"
    precision = os.environ.get("CODEQA_INFERENCE_DTYPE", default)
    if precision not in {"float32", "float64"}:
        raise ValueError("CODEQA_INFERENCE_DTYPE must be float32 or float64")
    model.to(dtype=getattr(torch, precision))
    return model
