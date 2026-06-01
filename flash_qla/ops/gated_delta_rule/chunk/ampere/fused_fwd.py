# Copyright (c) 2026 The Qwen team, Alibaba Group.
# Licensed under The MIT License [see LICENSE for details]

import torch
import tilelang
import tilelang.language as T

from flash_qla.utils import prepare_chunk_offsets


MULTI_PROCESSOR_COUNT = torch.cuda.get_device_properties().multi_processor_count
TARGET_NUM_CTAS = int(MULTI_PROCESSOR_COUNT * 0.7)


@tilelang.jit(
    # out_idx=[-3, -2, -1],
    pass_configs={
        tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: True,
        # tilelang.PassConfigKey.TL_DISABLE_THREAD_STORAGE_SYNC: True,
    },
)
def tilelang_fused_chunk_gdr_fwd(
    H,
    Hg,
    DK,
    DV,
    chunk_size,
    scale,
    accum_dtype,
    qkva_dtype,
    g_dtype,
    b_dtype,
    h0_dtype,
    ht_dtype,
    h_dtype,
    o_dtype,
    seqlen_dtype,
    use_initial_state,
    store_final_state,
    store_h,
    store_o,
    is_varlen,
    is_cp,
    block_DV=128,
):
    batch_size = T.dynamic("batch_size")
    num_tokens = T.dynamic("num_tokens")
    num_chunks = T.dynamic("num_chunks")
    raw_batch_size = T.dynamic("raw_batch_size")
    block_S = chunk_size

    if is_varlen:
        q_shape = (1, num_tokens, Hg, DK)
        k_shape = (1, num_tokens, Hg, DK)
        v_shape = (1, num_tokens, H, DV)
        o_shape = (1, num_tokens, H, DV)
        a_shape = (1, num_tokens, H, chunk_size)
        g_shape = (1, num_tokens, H)
        b_shape = (1, num_tokens, H)
        h_shape = (1, num_chunks, H, DK, DV)
    else:
        q_shape = (batch_size, num_tokens, Hg, DK)
        k_shape = (batch_size, num_tokens, Hg, DK)
        v_shape = (batch_size, num_tokens, H, DV)
        o_shape = (batch_size, num_tokens, H, DV)
        a_shape = (batch_size, num_tokens, H, chunk_size)
        g_shape = (batch_size, num_tokens, H)
        b_shape = (batch_size, num_tokens, H)
        h_shape = (batch_size, num_chunks, H, DK, DV)
    h0_shape = (batch_size, H, DK, DV)
    ht_shape = (raw_batch_size, H, DK, DV)
    num_threads = 32 if chunk_size == 16 else 256

    @T.prim_func
    def tilelang_fused_chunk_gdr_fwd_kernel(
        q: T.Tensor(q_shape, dtype=qkva_dtype),
        k: T.Tensor(k_shape, dtype=qkva_dtype),
        v: T.Tensor(v_shape, dtype=qkva_dtype),
        a: T.Tensor(a_shape, dtype=qkva_dtype),
        g: T.Tensor(g_shape, dtype=g_dtype),
        b: T.Tensor(b_shape, dtype=b_dtype),
        h0: T.Tensor(h0_shape, dtype=h0_dtype),
        cu_seqlens: T.Tensor([batch_size + 1], dtype=seqlen_dtype),
        chunk_offsets: T.Tensor([batch_size + 1], dtype=seqlen_dtype),
        cp_seq_map: T.Tensor([batch_size], dtype=seqlen_dtype),
        raw_cu_seqlens: T.Tensor([raw_batch_size + 1], dtype=seqlen_dtype),
        o: T.Tensor(o_shape, dtype=o_dtype),
        h: T.Tensor(h_shape, dtype=h_dtype),
        ht: T.Tensor(ht_shape, dtype=ht_dtype),
    ):
        with T.Kernel(
            T.ceildiv(DV, block_DV) * batch_size * H, threads=num_threads
        ) as (bbhv,):
            bbh, bv = bbhv // T.ceildiv(DV, block_DV), bbhv % T.ceildiv(DV, block_DV)
            bb, bh = bbh // H, bbh % H
            bhg = bh // (H // Hg)

            batch_idx = T.alloc_var("int32")
            seq_start_idx = T.alloc_var("int32")
            seq_end_idx = T.alloc_var("int32")
            chunk_start_idx = T.alloc_var("int32")
            raw_batch_idx = T.alloc_var("int32")
            raw_seq_end_idx = T.alloc_var("int32")
            need_store_final_state = T.alloc_var("bool")
            num_iters = T.alloc_var("int32")

            batch_idx = 0 if is_varlen else bb
            seq_start_idx = cu_seqlens[bb] if is_varlen else 0
            seq_end_idx = cu_seqlens[bb + 1] if is_varlen else num_tokens
            chunk_start_idx = chunk_offsets[bb] if is_varlen else 0

            raw_batch_idx = cp_seq_map[bb] if is_cp else bb
            raw_seq_end_idx = raw_cu_seqlens[raw_batch_idx + 1] if is_cp else seq_end_idx
            need_store_final_state = store_final_state & (raw_seq_end_idx == seq_end_idx)
            num_iters = T.ceildiv(seq_end_idx - seq_start_idx, block_S)

            q_shared = T.alloc_shared((block_S, DK), dtype=qkva_dtype)
            k_shared = T.alloc_shared((block_S, DK), dtype=qkva_dtype)
            v_shared = T.alloc_shared((block_S, block_DV), dtype=qkva_dtype)
            a_shared = T.alloc_shared((block_S, block_S), dtype=qkva_dtype)
            g_shared = T.alloc_shared((block_S), dtype=accum_dtype, scope="shared")
            b_shared = T.alloc_shared((block_S), dtype=accum_dtype, scope="shared")

            h_shared = T.alloc_shared((DK, block_DV), dtype=qkva_dtype)
            vd_shared = T.alloc_shared((block_S, block_DV), dtype=qkva_dtype)
            vn_shared = T.alloc_shared((block_S, block_DV), dtype=qkva_dtype)
            p_shared = T.alloc_shared((block_S, block_S), dtype=qkva_dtype)
            g_exp_shared = T.alloc_shared((block_S), dtype=accum_dtype, scope="shared")
            g_rev_exp_shared = T.alloc_shared((block_S), dtype=accum_dtype, scope="shared")

            h_fragment = T.alloc_fragment((DK, block_DV), dtype=accum_dtype)
            o_fragment = T.alloc_fragment((block_S, block_DV), dtype=accum_dtype)
            v_fragment = T.alloc_fragment((block_S, block_DV), dtype=accum_dtype)
            u_fragment = T.alloc_fragment((block_S, block_DV), dtype=accum_dtype)
            p_fragment = T.alloc_fragment((block_S, block_S), dtype=accum_dtype)
            a_fragment = T.alloc_fragment((block_S, block_S), dtype=accum_dtype)
            g_fragment = T.alloc_fragment((block_S, block_S), dtype=accum_dtype)
            g_last_local = T.alloc_local((1), dtype=accum_dtype)

            T.use_swizzle(10)

            if use_initial_state:
                T.copy(
                    h0[bb, bh, 0:DK, bv * block_DV : (bv + 1) * block_DV],
                    h_fragment,
                )
            else:
                T.clear(h_fragment)

            for i_s in T.serial(num_iters):
                left = seq_start_idx + i_s * block_S
                right = left + block_S

                # Load Q/K/V/A/g/b cooperatively. Tail positions are zero-filled
                # so the final partial chunk is safe for varlen inputs.
                for j_s, j_d in T.Parallel(block_S, DK):
                    if left + j_s < seq_end_idx:
                        q_shared[j_s, j_d] = q[batch_idx, left + j_s, bhg, j_d]
                        k_shared[j_s, j_d] = k[batch_idx, left + j_s, bhg, j_d]
                    else:
                        q_shared[j_s, j_d] = 0
                        k_shared[j_s, j_d] = 0

                for j_s, j_v in T.Parallel(block_S, block_DV):
                    if left + j_s < seq_end_idx:
                        v_shared[j_s, j_v] = v[batch_idx, left + j_s, bh, bv * block_DV + j_v]
                    else:
                        v_shared[j_s, j_v] = 0

                for j_s, j_t in T.Parallel(block_S, block_S):
                    if left + j_s < seq_end_idx:
                        a_shared[j_s, j_t] = a[batch_idx, left + j_s, bh, j_t]
                    else:
                        a_shared[j_s, j_t] = 0

                for j_s in T.Parallel(block_S):
                    if left + j_s < seq_end_idx:
                        g_shared[j_s] = g[batch_idx, left + j_s, bh]
                        b_shared[j_s] = b[batch_idx, left + j_s, bh]
                    else:
                        # Keep gamma tail equal to the last valid token, matching the
                        # original Hopper tail convention. Beta tail is zero.
                        g_shared[j_s] = g[batch_idx, seq_end_idx - 1, bh]
                        b_shared[j_s] = 0

                T.sync_threads()

                # Exponentials derived from chunk-local cumulative gamma.
                for j_s in T.Parallel(block_S):
                    g_exp_shared[j_s] = T.exp2(g_shared[j_s] * 1.442695)
                for j_s in T.Parallel(block_S):
                    g_rev_exp_shared[j_s] = T.if_then_else(
                        left + j_s < seq_end_idx,
                        T.exp2((g_shared[block_S - 1] - g_shared[j_s]) * 1.442695),
                        0.0,
                    )

                # Expose current recurrent state S to shared memory before it is updated.
                T.copy(h_fragment, h_shared)
                T.sync_threads()

                # Optional per-chunk state output stores S before processing this chunk.
                if store_h:
                    T.copy(
                        h_shared,
                        h[
                            batch_idx,
                            chunk_start_idx + i_s,
                            bh,
                            0:DK,
                            bv * block_DV : (bv + 1) * block_DV,
                        ],
                    )

                # U = K @ S
                T.gemm_v1(k_shared, h_shared, u_fragment, clear_accum=True)

                # W = V - exp(g) * U; reuse v_shared as W.
                for j_s, j_v in T.Parallel(block_S, block_DV):
                    u_fragment[j_s, j_v] *= -g_exp_shared[j_s]
                for j_s, j_v in T.Parallel(block_S, block_DV):
                    u_fragment[j_s, j_v] += v_shared[j_s, j_v]
                for j_s, j_v in T.Parallel(block_S, block_DV):
                    v_shared[j_s, j_v] = u_fragment[j_s, j_v]

                # P = Q @ K^T
                T.gemm_v1(q_shared, k_shared, p_fragment, transpose_B=True, clear_accum=True)

                # G = lower(exp(g_i - g_j)), Ag = G * A * beta_j.
                for j_s, j_t in T.Parallel(block_S, block_S):
                    g_fragment[j_s, j_t] = g_shared[j_s] - g_shared[j_t]
                for j_s, j_t in T.Parallel(block_S, block_S):
                    if j_s >= j_t:
                        g_fragment[j_s, j_t] = T.exp2(g_fragment[j_s, j_t] * 1.442695)
                    else:
                        g_fragment[j_s, j_t] = 0
                for j_s, j_t in T.Parallel(block_S, block_S):
                    a_fragment[j_s, j_t] = a_shared[j_s, j_t] * g_fragment[j_s, j_t] * b_shared[j_t]
                for j_s, j_t in T.Parallel(block_S, block_S):
                    a_shared[j_s, j_t] = a_fragment[j_s, j_t]

                T.sync_threads()

                # Vd = Ag @ W.
                T.gemm_v1(a_shared, v_shared, v_fragment, clear_accum=True)
                T.copy(v_fragment, vd_shared)

                # Vn = g_last / g * Vd.
                for j_s, j_v in T.Parallel(block_S, block_DV):
                    v_fragment[j_s, j_v] *= g_rev_exp_shared[j_s]
                T.copy(v_fragment, vn_shared)

                # O = scale * exp(g) * (Q @ S) + scale * (G * P) @ Vd.
                T.gemm_v1(q_shared, h_shared, o_fragment, clear_accum=True)
                for j_s, j_t in T.Parallel(block_S, block_S):
                    p_fragment[j_s, j_t] *= scale * g_fragment[j_s, j_t]
                T.copy(p_fragment, p_shared)
                for j_s, j_v in T.Parallel(block_S, block_DV):
                    o_fragment[j_s, j_v] *= scale * g_exp_shared[j_s]

                T.sync_threads()
                T.gemm_v1(p_shared, vd_shared, o_fragment, clear_accum=False)

                if store_o:
                    for j_s, j_v in T.Parallel(block_S, block_DV):
                        if left + j_s < seq_end_idx:
                            o[batch_idx, left + j_s, bh, bv * block_DV + j_v] = o_fragment[j_s, j_v]

                # S = g_last * S + K^T @ Vn.
                g_last_local[0] = g_exp_shared[block_S - 1]
                for j_k, j_v in T.Parallel(DK, block_DV):
                    h_fragment[j_k, j_v] *= g_last_local[0]

                T.sync_threads()
                T.gemm_v1(k_shared, vn_shared, h_fragment, transpose_A=True, clear_accum=False)
                T.sync_threads()

            if need_store_final_state:
                T.copy(
                    h_fragment,
                    ht[raw_batch_idx, bh, 0:DK, bv * block_DV : (bv + 1) * block_DV],
                )

    return tilelang_fused_chunk_gdr_fwd_kernel


def fused_gdr_fwd(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    a: torch.Tensor,
    g: torch.Tensor,
    b: torch.Tensor,
    scale: float | None = None,
    initial_state: torch.Tensor | None = None,
    output_final_state: bool = True,
    output_h: bool = False,
    output_o: bool = True,
    cu_seqlens: torch.LongTensor | None = None,
    cp_seq_map: torch.LongTensor | None = None,
    raw_cu_seqlens: torch.LongTensor | None = None,
    chunk_size: int = 64,
):
    """Run the Ampere fused forward kernel for chunked gated delta rule.

    Args:
        q: Query tensor with shape `[B, T, Hg, K]`.
        k: Key tensor with shape `[B, T, Hg, K]`.
        v: Value tensor with shape `[B, T, H, V]`.
        a: Solved KKT tensor with shape `[B, T, H, chunk_size]`.
        g: Chunk-local cumulative gate tensor with shape `[B, T, H]`.
        b: Beta tensor with shape `[B, T, H]`.
        scale: Optional query/key scale. Defaults to `K ** -0.5`.
        initial_state: Optional initial recurrent state with shape
            `[real_B, H, K, V]`.
        output_final_state: Whether to return the final recurrent state.
        output_h: Whether to return per-chunk hidden states.
        output_o: Whether to return the attention output.
        cu_seqlens: Optional flattened-varlen or CP offsets.
        cp_seq_map: Optional CP segment-to-raw-sequence map. Passing this
            enables the CP output final-state path.
        raw_cu_seqlens: Optional raw sequence offsets used with CP final-state
            output.
        chunk_size: Number of tokens per chunk. Ampere backend currently
            supports 64 and 16 for isolated migration tests.

    Returns:
        Tuple `(o, h, final_state)`. `o` has shape `[B, T, H, V]` when
        requested, `h` has shape `[B, num_chunks, H, K, V]` when requested, and
        `final_state` has shape `[real_B, H, K, V]` or raw CP batch shape.
    """
    batch_size, num_tokens, Hg, K = k.shape
    _, _, H, V = v.shape
    scale = scale or K ** (-0.5)
    assert K == V == 128
    assert chunk_size in (16, 64)

    if cu_seqlens is None:
        real_batch_size = batch_size
        num_chunks = tilelang.cdiv(num_tokens, chunk_size) if output_h else 0
        cu_seqlens = torch.empty((batch_size + 1), dtype=torch.int32, device=k.device)
        chunk_offsets = torch.empty(
            (batch_size + 1), dtype=torch.int32, device=k.device
        )
        seqlen_dtype = torch.int32
        is_varlen = False
    else:
        real_batch_size = len(cu_seqlens) - 1
        chunk_offsets, num_chunks = prepare_chunk_offsets(cu_seqlens, chunk_size)
        chunk_offsets = chunk_offsets.to(cu_seqlens.dtype)
        num_chunks = num_chunks if output_h else 0
        seqlen_dtype = cu_seqlens.dtype
        is_varlen = True

    if cp_seq_map is None:
        cp_seq_map = torch.empty(
            (real_batch_size,), dtype=seqlen_dtype, device=k.device
        )
        is_cp = False
    else:
        is_cp = True

    use_initial_state = initial_state is not None
    if initial_state is None:
        initial_state = torch.empty(
            (real_batch_size, H, K, V), dtype=torch.float32, device=k.device
        )
    h = torch.empty((batch_size, num_chunks, H, K, V), dtype=k.dtype, device=k.device)
    if raw_cu_seqlens is None:
        raw_cu_seqlens = torch.empty(
            (real_batch_size + 1,), dtype=seqlen_dtype, device=k.device
        )
        final_state = torch.empty(
            (real_batch_size, H, K, V), dtype=torch.float32, device=k.device
        )
    else:
        final_state = torch.empty(
            (raw_cu_seqlens.shape[0] - 1, H, K, V), dtype=torch.float32, device=k.device
        )
    o = torch.empty_like(v)

    grid_size = real_batch_size * H
    if grid_size >= TARGET_NUM_CTAS:
        block_DV = 128
    elif grid_size * 2 >= TARGET_NUM_CTAS:
        block_DV = 64
    else:
        block_DV = 32

    tilelang_fused_chunk_gdr_fwd_kernel = tilelang_fused_chunk_gdr_fwd(
        H,
        Hg,
        K,
        V,
        chunk_size,
        scale,
        qkva_dtype=q.dtype,
        g_dtype=g.dtype,
        b_dtype=b.dtype,
        h0_dtype=initial_state.dtype,
        ht_dtype=final_state.dtype,
        h_dtype=h.dtype,
        o_dtype=o.dtype,
        seqlen_dtype=seqlen_dtype,
        accum_dtype="float32",
        use_initial_state=use_initial_state,
        store_final_state=output_final_state,
        store_h=output_h,
        store_o=output_o,
        is_varlen=is_varlen,
        is_cp=is_cp,
        block_DV=block_DV,
    )
    tilelang_fused_chunk_gdr_fwd_kernel(
        q,
        k,
        v,
        a,
        g,
        b,
        initial_state,
        cu_seqlens,
        chunk_offsets,
        cp_seq_map,
        raw_cu_seqlens,
        o,
        h,
        final_state,
    )

    if not output_final_state:
        final_state = None
    if not output_h:
        h = None
    if not output_o:
        o = None

    return o, h, final_state
