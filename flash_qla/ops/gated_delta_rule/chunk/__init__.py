# Copyright (c) 2026 The Qwen team, Alibaba Group.
# Licensed under The MIT License [see LICENSE for details]

import torch

from flash_qla.utils import l2norm
from flash_qla.ops.utils import chunk_local_cumsum, group_reduce_vector

from .backend import BACKEND_NAME, fused_gdr_fwd, fused_gdr_bwd, fused_gdr_h, kkt_solve
from .cp_context import intra_card_cp_preprocess


def chunk_gated_delta_rule_fwd(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    scale: float | None = None,
    initial_state: torch.Tensor | None = None,
    cu_seqlens: torch.LongTensor | None = None,
    output_final_state: bool = True,
    output_h: bool = False,
    auto_cp: bool = True,
    chunk_size: int = 64,
):
    """Run the decomposed forward path for chunked gated delta rule.

    Args:
        q: Query tensor with shape `[B, T, Hg, K]`.
        k: Key tensor with shape `[B, T, Hg, K]`.
        v: Value tensor with shape `[B, T, H, V]`.
        g: Gate logits with shape `[B, T, H]`; this wrapper replaces it with
            the chunk-local cumulative gate used by fused kernels.
        beta: Delta-rule beta tensor with shape `[B, T, H]`.
        scale: Optional query/key scale. Defaults to `K ** -0.5` in the fused
            kernel when omitted.
        initial_state: Optional initial recurrent state with shape
            `[real_B, H, K, V]`.
        cu_seqlens: Optional flattened-varlen offsets. Varlen inputs use
            `B == 1` and packed token tensors.
        output_final_state: Whether to return the final recurrent state.
        output_h: Whether to return per-chunk hidden states.
        auto_cp: Whether to run intra-card context-parallel preprocessing when
            the input shape triggers it.
        chunk_size: Number of tokens per chunk. Ampere migration tests support
            64 and 16.

    Returns:
        Tuple `(g, A, o, h, final_state)`, where `g` is the cumulative gate,
        `A` is the solved chunk-local KKT tensor, `o` is the forward output,
        `h` is optional per-chunk state, and `final_state` is optional final
        recurrent state.
    """
    g = chunk_local_cumsum(g, chunk_size=chunk_size, cu_seqlens=cu_seqlens)
    A = kkt_solve(
        k=k,
        b=beta,
        cu_seqlens=cu_seqlens,
        chunk_size=chunk_size,
    )
    if auto_cp:
        initial_state, cu_seqlens, cp_seq_map, raw_cu_seqlens = (
            intra_card_cp_preprocess(
                k=k,
                v=v,
                a=A,
                g=g,
                b=beta,
                raw_h0=initial_state,
                raw_cu_seqlens=cu_seqlens,
            )
        )
    else:
        cp_seq_map = None
        raw_cu_seqlens = None
    o, h, final_state = fused_gdr_fwd(
        q=q,
        k=k,
        v=v,
        a=A,
        g=g,
        b=beta,
        scale=scale,
        initial_state=initial_state,
        output_final_state=output_final_state,
        output_h=output_h,
        output_o=True,
        cu_seqlens=cu_seqlens,
        cp_seq_map=cp_seq_map,
        raw_cu_seqlens=raw_cu_seqlens,
        chunk_size=chunk_size,
    )
    return g, A, o, h, final_state


def chunk_gated_delta_rule_bwd(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    A: torch.Tensor,
    do: torch.Tensor,
    dht: torch.Tensor | None = None,
    scale: float | None = None,
    initial_state: torch.Tensor | None = None,
    cu_seqlens: torch.LongTensor | None = None,
    chunk_size: int = 64,
):
    """Run the decomposed backward path for chunked gated delta rule.

    Args:
        q: Query tensor saved from forward, shape `[B, T, Hg, K]`.
        k: Key tensor saved from forward, shape `[B, T, Hg, K]`.
        v: Value tensor saved from forward, shape `[B, T, H, V]`.
        g: Chunk-local cumulative gate from forward, shape `[B, T, H]`.
        beta: Forward beta tensor, shape `[B, T, H]`.
        A: Solved chunk-local KKT tensor from forward, shape
            `[B, T, H, chunk_size]`.
        do: Output gradient with shape `[B, T, H, V]`.
        dht: Optional final-state gradient with shape `[real_B, H, K, V]`.
        scale: Optional query/key scale. Defaults to `K ** -0.5`.
        initial_state: Optional initial recurrent state from forward.
        cu_seqlens: Optional flattened-varlen offsets.
        chunk_size: Number of tokens per chunk. Ampere migration tests support
            64 and 16.

    Returns:
        Tuple `(dq, dk, dv, db, dg, dh0)`. When `H > Hg`, `dq` and `dk` are
        reduced from value/state-head space back to q/k-head space.
    """
    h, _, _ = fused_gdr_h(
        k=k,
        v=v,
        a=A,
        g=g,
        b=beta,
        initial_state=initial_state,
        output_final_state=False,
        output_h=True,
        cu_seqlens=cu_seqlens,
        chunk_size=chunk_size,
    )
    dq, dk, dv, dg, db, dh0 = fused_gdr_bwd(
        q=q,
        k=k,
        v=v,
        a=A,
        g=g,
        b=beta,
        do=do,
        dht=dht,
        h=h,
        scale=scale,
        cu_seqlens=cu_seqlens,
        chunk_size=chunk_size,
    )
    Hg, H = k.shape[-2], v.shape[-2]
    if Hg < H:
        dq = group_reduce_vector(dq, Hg)
        dk = group_reduce_vector(dk, Hg)
    assert dg.dtype == torch.float32, "dg should be fp32"
    dg = chunk_local_cumsum(
        dg,
        chunk_size=chunk_size,
        reverse=True,
        cu_seqlens=cu_seqlens,
    )
    return dq, dk, dv, db, dg, dh0


class ChunkGatedDeltaRuleFunction(torch.autograd.Function):
    @staticmethod
    @torch.amp.custom_fwd(device_type="cuda")
    def forward(
        ctx,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        g: torch.Tensor,
        beta: torch.Tensor,
        scale: float | None = None,
        initial_state: torch.Tensor | None = None,
        output_final_state: bool = False,
        cu_seqlens: torch.LongTensor | None = None,
    ):
        q_orig = q
        k_orig = k

        g, A, o, _, final_state = chunk_gated_delta_rule_fwd(
            q=q,
            k=k,
            v=v,
            g=g,
            beta=beta,
            scale=scale,
            initial_state=initial_state,
            output_final_state=output_final_state,
            output_h=False,
            cu_seqlens=cu_seqlens,
        )

        ctx.save_for_backward(q_orig, k_orig, v, g, beta, A, initial_state, cu_seqlens)
        ctx.scale = scale
        return o.to(q.dtype), final_state

    @staticmethod
    @torch.amp.custom_bwd(device_type="cuda")
    def backward(ctx, do: torch.Tensor, dht: torch.Tensor):
        q_orig, k_orig, v, g, beta, A, initial_state, cu_seqlens = ctx.saved_tensors

        dq, dk, dv, db, dg, dh0 = chunk_gated_delta_rule_bwd(
            q=q_orig,
            k=k_orig,
            v=v,
            g=g,
            beta=beta,
            A=A,
            do=do,
            dht=dht,
            scale=ctx.scale,
            initial_state=initial_state,
            cu_seqlens=cu_seqlens,
        )

        return (
            dq.to(q_orig),
            dk.to(k_orig),
            dv.to(v),
            dg.to(g),
            db.to(beta),
            None,
            dh0,
            None,
            None,
        )


@torch.compiler.disable
def chunk_gated_delta_rule(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    scale: float = None,
    initial_state: torch.Tensor = None,
    output_final_state: bool = False,
    use_qk_l2norm_in_kernel: bool = False,
    cu_seqlens: torch.LongTensor | None = None,
    head_first: bool = False,
):
    """Public autograd API for chunked gated delta rule.

    Args:
        q: Query tensor with shape `[B, T, Hg, K]`.
        k: Key tensor with shape `[B, T, Hg, K]`.
        v: Value tensor with shape `[B, T, H, V]`.
        g: Gate logits with shape `[B, T, H]`.
        beta: Delta-rule beta tensor with shape `[B, T, H]`.
        scale: Optional query/key scale. Defaults to `K ** -0.5`.
        initial_state: Optional initial recurrent state with shape
            `[real_B, H, K, V]`.
        output_final_state: Whether to return the final recurrent state.
        use_qk_l2norm_in_kernel: If true, normalize q and k before launching
            kernels.
        cu_seqlens: Optional flattened-varlen offsets. Varlen mode requires
            packed token tensors with `B == 1`.
        head_first: Unsupported; this implementation expects batch-first
            layout.

    Returns:
        Tuple `(o, final_state)`, where `o` has shape `[B, T, H, V]` and
        `final_state` is returned only when requested by `output_final_state`.

    Notes:
        The current implementation is SM90-only, rejects float32 q/k/v inputs,
        assumes fused kernels with `K == V == 128`, and uses chunk size 64.
    """
    assert q.dtype == k.dtype == v.dtype
    assert q.dtype != torch.float32, (
        "ChunkGatedDeltaRuleFunction does not support float32. Please use bfloat16 or float16."
    )
    assert not head_first, "head_first=True is not supported."
    assert v.shape[2] % k.shape[2] == 0, (
        "num_qk_heads must be divisible to num_v_heads."
    )

    if cu_seqlens is not None:
        if q.shape[0] != 1:
            raise ValueError(
                f"The batch size is expected to be 1 rather than {q.shape[0]} when using `cu_seqlens`."
                f"Please flatten variable-length inputs before processing."
            )
        if initial_state is not None and initial_state.shape[0] != len(cu_seqlens) - 1:
            raise ValueError(
                f"The number of initial states is expected to be equal to the number of input sequences, "
                f"i.e., {len(cu_seqlens) - 1} rather than {initial_state.shape[0]}."
            )

    if scale is None:
        scale = k.shape[-1] ** -0.5

    if use_qk_l2norm_in_kernel:
        q = l2norm(q)
        k = l2norm(k)

    o, final_state = ChunkGatedDeltaRuleFunction.apply(
        q,
        k,
        v,
        g,
        beta,
        scale,
        initial_state,
        output_final_state,
        cu_seqlens,
    )

    return o, final_state
