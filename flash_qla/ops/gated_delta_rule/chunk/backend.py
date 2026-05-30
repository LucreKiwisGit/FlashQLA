# Copyright (c) 2026 The Qwen team, Alibaba Group.
# Licensed under The MIT License [see LICENSE for details]

from __future__ import annotations

import tilelang


def _target_compute_version() -> str:
    return tilelang.contrib.nvcc.get_target_compute_version()


def _select_backend_name() -> str:
    compute_version = _target_compute_version()
    if compute_version == "9.0":
        return "hopper"
    if compute_version in {"8.0", "8.6"}:
        return "ampere"
    raise ValueError(
        "FlashQLA supports sm90 Hopper and sm80/sm86 Ampere backends only. "
        f"Detected compute capability: {compute_version}."
    )


BACKEND_NAME = _select_backend_name()

if BACKEND_NAME == "hopper":
    from .hopper import (
        correct_initial_states,
        fused_gdr_bwd,
        fused_gdr_fwd,
        fused_gdr_h,
        get_warmup_chunks,
        kkt_solve,
    )
elif BACKEND_NAME == "ampere":
    from .ampere import (
        correct_initial_states,
        fused_gdr_bwd,
        fused_gdr_fwd,
        fused_gdr_h,
        get_warmup_chunks,
        kkt_solve,
    )


__all__ = [
    "BACKEND_NAME",
    "correct_initial_states",
    "fused_gdr_bwd",
    "fused_gdr_fwd",
    "fused_gdr_h",
    "get_warmup_chunks",
    "kkt_solve",
]
