# Copyright (c) 2026 The Qwen team, Alibaba Group.
# Licensed under The MIT License [see LICENSE for details]

import torch
import tilelang
import tilelang.language as T

from flash_qla.utils import prepare_chunk_offsets


@tilelang.jit(
    pass_configs={
        tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: True,
    },
)
def tilelang_prepare_h(
    H,
    Hg,
    DK,
    DV,
    chunk_size,
    accum_dtype,
    qkva_dtype,
    g_dtype,
    b_dtype,
    h0_dtype,
    ht_dtype,
    h_dtype,
    seqlen_dtype,
    use_initial_state,
    store_final_state,
    store_h,
    is_varlen,
    is_cp,
    num_stages=2,
):
    """Ampere-compatible version.

    The public function name and signature are intentionally unchanged.
    This version removes Hopper-style warp specialization, mbarrier based
    producer/consumer pipelining and per-warp-group register budgeting.
    """
    batch_size = T.dynamic("batch_size")
    num_tokens = T.dynamic("num_tokens")
    num_chunks = T.dynamic("num_chunks")
    block_S = chunk_size

    if is_varlen:
        k_shape = (1, num_tokens, Hg, DK)
        v_shape = (1, num_tokens, H, DV)
        a_shape = (1, num_tokens, H, chunk_size)
        g_shape = (1, num_tokens, H)
        b_shape = (1, num_tokens, H)
        h_shape = (1, num_chunks, H, DK, DV)
    else:
        k_shape = (batch_size, num_tokens, Hg, DK)
        v_shape = (batch_size, num_tokens, H, DV)
        a_shape = (batch_size, num_tokens, H, chunk_size)
        g_shape = (batch_size, num_tokens, H)
        b_shape = (batch_size, num_tokens, H)
        h_shape = (batch_size, num_chunks, H, DK, DV)
    h0_shape = (batch_size, H, DK, DV)
    ht_shape = (batch_size, H, DK, DV)
    m_shape = (batch_size, H, DK, DK)
    @T.prim_func
    def tilelang_prepare_h_kernel(
        k: T.Tensor(k_shape, dtype=qkva_dtype),
        v: T.Tensor(v_shape, dtype=qkva_dtype),
        a: T.Tensor(a_shape, dtype=qkva_dtype),
        g: T.Tensor(g_shape, dtype=g_dtype),
        b: T.Tensor(b_shape, dtype=b_dtype),
        h0: T.Tensor(h0_shape, dtype=h0_dtype),
        cu_seqlens: T.Tensor([batch_size + 1], dtype=seqlen_dtype),
        chunk_offsets: T.Tensor([batch_size + 1], dtype=seqlen_dtype),
        num_warmup_chunks: T.Tensor([batch_size, H], dtype=seqlen_dtype),
        h: T.Tensor(h_shape, dtype=h_dtype),
        ht: T.Tensor(ht_shape, dtype=ht_dtype),
        mt: T.Tensor(m_shape, dtype=ht_dtype),
    ):
        # Ampere path: a single CTA executes all load/compute/store phases
        # synchronously. 256 threads keeps the generated PrimFunc stable across
        # chunk-size specializations while chunk_size controls the time tile.
        with T.Kernel(batch_size * H, threads=256) as (bbh,):
            bb, bh = bbh // H, bbh % H
            bhg = bh // (H // Hg)

            batch_idx = T.alloc_var("int32")
            seq_start_idx = T.alloc_var("int32")
            seq_end_idx = T.alloc_var("int32")
            chunk_start_idx = T.alloc_var("int32")

            batch_idx = 0 if is_varlen else bb
            seq_start_idx = cu_seqlens[bb] if is_varlen else 0
            seq_end_idx = cu_seqlens[bb + 1] if is_varlen else num_tokens
            chunk_start_idx = chunk_offsets[bb] if is_varlen else 0

            num_iters = T.alloc_var("int32")
            num_iters = (
                num_warmup_chunks[bb, bh]
                if is_cp
                else T.ceildiv(seq_end_idx - seq_start_idx, block_S)
            )

            calc_mt = T.alloc_var("bool")
            calc_mt = is_cp and num_iters >= T.ceildiv(
                seq_end_idx - seq_start_idx, block_S
            )
            seq_start_idx = (
                seq_end_idx - num_iters * block_S if is_cp else seq_start_idx
            )

            # Single-stage shared buffers. The original num_stages pipeline is
            # removed for Ampere compatibility.
            k_shared = T.alloc_shared((block_S, DK), dtype=qkva_dtype)
            v_shared = T.alloc_shared((block_S, DV), dtype=qkva_dtype)
            a_shared = T.alloc_shared((block_S, block_S), dtype=qkva_dtype)
            g_shared = T.alloc_shared((block_S), dtype=accum_dtype, scope="shared")
            b_shared = T.alloc_shared((block_S), dtype=accum_dtype, scope="shared")

            h_shared = T.alloc_shared((DK, DV), dtype=qkva_dtype)
            x_shared = T.alloc_shared((block_S, DK), dtype=qkva_dtype)

            # Explicit shared-memory reuse:
            # - v_shared is reused as y_shared after V is consumed.
            # - b_shared is reused as g_rev_exp_shared after beta is consumed.
            # - h_shared[:, :DK // 2] is reused as the CP M staging buffer after K @ S.
            # - a_shared is reused as the CP Z staging buffer after X = A^T @ K
            #   only when the chunk tile is wide enough for DK // 2 columns.
            # This avoids relying on TVM/TileLang storage planning, which otherwise
            # statically sums all T.alloc_shared buffers.
            y_shared = v_shared
            g_rev_exp_shared = b_shared
            m_shared_R = h_shared[:, 0 : DK // 2]
            m_shared_L = h_shared[:, 0 : DK // 2]
            if chunk_size >= DK // 2:
                z_shared_R = a_shared
                z_shared_L = a_shared
            else:
                z_shared = T.alloc_shared((block_S, DK // 2), dtype=qkva_dtype)
                z_shared_R = z_shared
                z_shared_L = z_shared

            h_fragment = T.alloc_fragment((DK, DV), dtype=accum_dtype)
            x_fragment = T.alloc_fragment((block_S, DK), dtype=accum_dtype)
            y_fragment = T.alloc_fragment((block_S, DV), dtype=accum_dtype)
            m_fragment_L = T.alloc_fragment((DK, DK // 2), dtype=accum_dtype)
            m_fragment_R = T.alloc_fragment((DK, DK // 2), dtype=accum_dtype)
            z_fragment_L = T.alloc_fragment((block_S, DK // 2), dtype=accum_dtype)
            z_fragment_R = T.alloc_fragment((block_S, DK // 2), dtype=accum_dtype)

            g_last_local_S = T.alloc_local((1), dtype=accum_dtype)
            g_last_local_Y = T.alloc_local((1), dtype=accum_dtype)
            g_prod_X = T.alloc_fragment((1), dtype=accum_dtype)
            g_prod_Y = T.alloc_fragment((1), dtype=accum_dtype)

            T.use_swizzle(10)

            # Initialize recurrent state S.
            if use_initial_state:
                T.copy(h0[bb, bh, 0:DK, 0:DV], h_fragment)
            else:
                T.clear(h_fragment)

            # Initialize CP correction matrices when needed.
            if calc_mt:
                for j_k, j_v in T.Parallel(DK, DK // 2):
                    if j_k == j_v:
                        m_fragment_L[j_k, j_v] = 1
                    else:
                        m_fragment_L[j_k, j_v] = 0
                for j_k, j_v in T.Parallel(DK, DK // 2):
                    if j_k == j_v + DK // 2:
                        m_fragment_R[j_k, j_v] = 1
                    else:
                        m_fragment_R[j_k, j_v] = 0
                g_prod_X[0] = 0
                g_prod_Y[0] = 0

            for i_s in T.serial(num_iters):
                left = seq_start_idx + i_s * block_S
                right = left + block_S

                # -----------------------------------------------------------------
                # Stage 1: global -> shared loads.
                # -----------------------------------------------------------------
                T.copy(k[batch_idx, left:right, bhg, 0:DK], k_shared)
                T.copy(v[batch_idx, left:right, bh, 0:DV], v_shared)
                # Keep the original behavior: A is copied as a full chunk. The
                # original code also had a TODO for masking A on the last chunk.
                T.copy(a[batch_idx, left:right, bh, 0:block_S], a_shared)

                if right <= seq_end_idx:
                    for j_s in T.Parallel(block_S):
                        g_shared[j_s] = g[batch_idx, left + j_s, bh]
                    for j_s in T.Parallel(block_S):
                        b_shared[j_s] = b[batch_idx, left + j_s, bh]
                else:
                    for j_s in T.Parallel(block_S):
                        if left + j_s < seq_end_idx:
                            g_shared[j_s] = g[batch_idx, left + j_s, bh]
                        else:
                            g_shared[j_s] = g[batch_idx, seq_end_idx - 1, bh]
                    for j_s in T.Parallel(block_S):
                        if left + j_s < seq_end_idx:
                            b_shared[j_s] = b[batch_idx, left + j_s, bh]
                        else:
                            b_shared[j_s] = 0
                T.sync_threads()

                # -----------------------------------------------------------------
                # Stage 2: expose current S and optionally store per-chunk H.
                # h stores the state before consuming the current chunk, matching
                # the original pipeline path which copies h_shared after S -> smem.
                # -----------------------------------------------------------------
                T.copy(h_fragment, h_shared)
                T.sync_threads()

                if store_h:
                    T.copy(h_shared, h[batch_idx, chunk_start_idx + i_s, bh, 0:DK, 0:DV])
                T.sync_threads()

                # -----------------------------------------------------------------
                # Stage 3: X = -beta * (A^T @ K).
                # -----------------------------------------------------------------
                T.gemm_v1(
                    a_shared,
                    k_shared,
                    x_fragment,
                    transpose_A=True,
                    clear_accum=True,
                )
                for j_s, j_k in T.Parallel(block_S, DK):
                    x_fragment[j_s, j_k] *= -b_shared[j_s]
                T.copy(x_fragment, x_shared)
                T.sync_threads()

                # -----------------------------------------------------------------
                # Stage 4: Y = exp(g_last) * (K @ S) - exp(g_last - g) * V.
                # -----------------------------------------------------------------
                g_last_local_Y[0] = g_shared[block_S - 1]
                for j_s in T.Parallel(block_S):
                    g_rev_exp_shared[j_s] = T.exp2(
                        (g_last_local_Y[0] - g_shared[j_s]) * 1.442695
                    )
                g_last_local_Y[0] = T.exp2(g_last_local_Y[0] * 1.442695)
                T.sync_threads()

                T.gemm_v1(k_shared, h_shared, y_fragment, clear_accum=True)
                for j_s, j_v in T.Parallel(block_S, DV):
                    y_fragment[j_s, j_v] *= g_last_local_Y[0]
                for j_s, j_v in T.Parallel(block_S, DV):
                    y_fragment[j_s, j_v] -= v_shared[j_s, j_v] * g_rev_exp_shared[j_s]
                T.copy(y_fragment, y_shared)
                T.sync_threads()

                # -----------------------------------------------------------------
                # Stage 5: S = exp(g_last) * S + X^T @ Y.
                # -----------------------------------------------------------------
                g_last_local_S[0] = T.exp2(g_shared[block_S - 1] * 1.442695)
                for j_k, j_v in T.Parallel(DK, DV):
                    h_fragment[j_k, j_v] *= g_last_local_S[0]
                T.gemm_v1(
                    x_shared,
                    y_shared,
                    h_fragment,
                    transpose_A=True,
                    clear_accum=False,
                )
                T.sync_threads()

                # -----------------------------------------------------------------
                # Stage 6: optional CP final correction M.
                # Original logic updates two half-width M fragments independently.
                # -----------------------------------------------------------------
                if calc_mt:
                    g_prod_X[0] += g_shared[block_S - 1]
                    g_prod_Y[0] += g_shared[block_S - 1]

                    # CP right half. h_shared is dead after K @ S, so its
                    # left half is used as temporary M storage. a_shared is dead
                    # after X = A^T @ K, so it is used as temporary Z storage.
                    T.copy(m_fragment_R, m_shared_R)
                    T.sync_threads()
                    T.gemm_v1(
                        k_shared,
                        m_shared_R,
                        z_fragment_R,
                        clear_accum=True,
                    )
                    T.copy(z_fragment_R, z_shared_R)
                    T.sync_threads()
                    T.gemm_v1(
                        x_shared,
                        z_shared_R,
                        m_fragment_R,
                        transpose_A=True,
                        clear_accum=False,
                    )
                    T.sync_threads()

                    # CP left half reuses the same physical shared buffers.
                    T.copy(m_fragment_L, m_shared_L)
                    T.sync_threads()
                    T.gemm_v1(
                        k_shared,
                        m_shared_L,
                        z_fragment_L,
                        clear_accum=True,
                    )
                    T.copy(z_fragment_L, z_shared_L)
                    T.sync_threads()
                    T.gemm_v1(
                        x_shared,
                        z_shared_L,
                        m_fragment_L,
                        transpose_A=True,
                        clear_accum=False,
                    )
                    T.sync_threads()

            if store_final_state:
                T.copy(h_fragment, ht[bb, bh, 0:DK, 0:DV])

            if calc_mt:
                g_last_local_S[0] = T.exp2(g_prod_X[0] * 1.442695)
                for j_k, j_v in T.Parallel(DK, DK // 2):
                    m_fragment_R[j_k, j_v] *= g_last_local_S[0]
                T.copy(m_fragment_R, mt[bb, bh, 0:DK, DK // 2 :])

                g_last_local_S[0] = T.exp2(g_prod_Y[0] * 1.442695)
                for j_k, j_v in T.Parallel(DK, DK // 2):
                    m_fragment_L[j_k, j_v] *= g_last_local_S[0]
                T.copy(m_fragment_L, mt[bb, bh, 0:DK, : DK // 2])

    return tilelang_prepare_h_kernel


def fused_gdr_h(
    k: torch.Tensor,
    v: torch.Tensor,
    a: torch.Tensor,
    g: torch.Tensor,
    b: torch.Tensor,
    initial_state: torch.Tensor | None = None,
    output_final_state: bool = True,
    output_h: bool = True,
    chunk_size: int = 64,
    cu_seqlens: torch.LongTensor | None = None,
    num_warmup_chunks: torch.LongTensor | None = None,
):
    """Prepare per-chunk hidden states and optional final-state buffers.

    This wrapper keeps the original public name and call signature. The JIT
    kernel called underneath has been migrated to an Ampere-compatible CTA
    synchronization schedule.

    Args:
        k: Key tensor with shape `[B, T, Hg, K]`.
        v: Value tensor with shape `[B, T, H, V]`.
        a: Solved KKT tensor with shape `[B, T, H, chunk_size]`.
        g: Chunk-local cumulative gate tensor with shape `[B, T, H]`.
        b: Beta tensor with shape `[B, T, H]`.
        initial_state: Optional initial recurrent state with shape
            `[real_B, H, K, V]`.
        output_final_state: Whether to return the final recurrent state and
            correction buffer.
        output_h: Whether to return per-chunk hidden states.
        chunk_size: Number of tokens per chunk. Ampere backend currently
            supports 64 and 16 for isolated migration tests.
        cu_seqlens: Optional flattened-varlen offsets.
        num_warmup_chunks: Optional CP warmup metadata with shape
            `[real_B, H]`. Passing this enables the CP preparation path.

    Returns:
        Tuple `(h, final_state, final_correction)`. `h` has shape
        `[B, num_chunks, H, K, V]` when requested. `final_state` has shape
        `[real_B, H, K, V]` when requested. `final_correction` has shape
        `[real_B, H, K, K]` and is used by CP initial-state correction.
    """
    batch_size, num_tokens, Hg, K = k.shape
    _, _, H, V = v.shape
    assert K == V == 128
    assert chunk_size in (16, 64)

    if cu_seqlens is None:
        assert num_warmup_chunks is None
        real_batch_size = batch_size
        num_chunks = tilelang.cdiv(num_tokens, chunk_size) if output_h else 0
        cu_seqlens = torch.empty((batch_size + 1), dtype=torch.int32, device=k.device)
        chunk_offsets = torch.empty(
            (batch_size + 1), dtype=torch.int32, device=k.device
        )
        is_varlen = False
        is_cp = False
    else:
        real_batch_size = len(cu_seqlens) - 1
        chunk_offsets, num_chunks = prepare_chunk_offsets(cu_seqlens, chunk_size)
        chunk_offsets = chunk_offsets.to(cu_seqlens.dtype)
        num_chunks = num_chunks if output_h else 0
        is_varlen = True
        if num_warmup_chunks is None:
            num_warmup_chunks = torch.empty(
                (real_batch_size, H), dtype=cu_seqlens.dtype, device=k.device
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
    ht_dtype = k.dtype if is_cp else torch.float32
    final_state = torch.empty(
        (real_batch_size, H, K, V), dtype=ht_dtype, device=k.device
    )
    final_correction = torch.empty(
        (real_batch_size, H, K, K), dtype=ht_dtype, device=k.device
    )

    tilelang_prepare_h_kernel = tilelang_prepare_h(
        H,
        Hg,
        K,
        V,
        chunk_size,
        qkva_dtype=k.dtype,
        g_dtype=g.dtype,
        b_dtype=b.dtype,
        h0_dtype=initial_state.dtype,
        ht_dtype=final_state.dtype,
        h_dtype=h.dtype,
        seqlen_dtype=cu_seqlens.dtype,
        accum_dtype="float32",
        use_initial_state=use_initial_state,
        store_final_state=output_final_state,
        store_h=output_h,
        is_varlen=is_varlen,
        is_cp=is_cp,
    )
    tilelang_prepare_h_kernel(
        k,
        v,
        a,
        g,
        b,
        initial_state,
        cu_seqlens,
        chunk_offsets,
        num_warmup_chunks,
        h,
        final_state,
        final_correction,
    )

    if not output_final_state:
        final_state = None
        final_correction = None
    if not output_h:
        h = None

    return h, final_state, final_correction
