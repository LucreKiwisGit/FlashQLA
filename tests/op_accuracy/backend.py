import os


OP_BACKEND = os.environ.get("FLASH_QLA_OP_BACKEND", "hopper").lower()

if OP_BACKEND == "hopper":
    from flash_qla.ops.gated_delta_rule.chunk.hopper import (
        correct_initial_states,
        fused_gdr_bwd,
        fused_gdr_fwd,
        fused_gdr_h,
        get_warmup_chunks,
        kkt_solve,
    )
elif OP_BACKEND == "ampere":
    from flash_qla.ops.gated_delta_rule.chunk.ampere import (
        correct_initial_states,
        fused_gdr_bwd,
        fused_gdr_fwd,
        fused_gdr_h,
        get_warmup_chunks,
        kkt_solve,
    )
else:
    raise ValueError(
        "FLASH_QLA_OP_BACKEND must be 'hopper' or 'ampere'. "
        f"Got: {OP_BACKEND!r}."
    )


__all__ = [
    "OP_BACKEND",
    "correct_initial_states",
    "fused_gdr_bwd",
    "fused_gdr_fwd",
    "fused_gdr_h",
    "get_warmup_chunks",
    "kkt_solve",
]
