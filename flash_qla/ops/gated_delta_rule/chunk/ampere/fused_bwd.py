# Copyright (c) 2026 The Qwen team, Alibaba Group.
# Licensed under The MIT License [see LICENSE for details]

import torch
import tilelang
import tilelang.language as T

from flash_qla.utils import prepare_chunk_offsets


@tilelang.jit(
    pass_configs={
        tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: True,
        tilelang.PassConfigKey.TL_DISABLE_DATA_RACE_CHECK: True,
    },
)
def tilelang_fused_chunk_gdr_bwd(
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
    h_dtype,
    o_dtype,
    seqlen_dtype,
    is_varlen,
    use_dht,
):
    """Ampere-compatible backward kernel.

    Function name/signature are preserved. This version removes Hopper-only
    warp-specialized execution features: named/mbarrier pipeline,
    producer/consumer warp groups, and per-warp-group register budgeting.

    NOTE: shared-memory allocation is intentionally kept close to the original
    backward kernel; this pass focuses only on execution-model migration.
    """
    batch_size = T.dynamic("batch_size")
    num_tokens = T.dynamic("num_tokens")
    num_chunks = T.dynamic("num_chunks")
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
    ht_shape = (batch_size, H, DK, DV)

    @T.prim_func
    def tilelang_fused_chunk_gdr_bwd_kernel(
        do: T.Tensor(o_shape, dtype=o_dtype),
        dht: T.Tensor(ht_shape, dtype=accum_dtype),
        q: T.Tensor(q_shape, dtype=qkva_dtype),
        k: T.Tensor(k_shape, dtype=qkva_dtype),
        v: T.Tensor(v_shape, dtype=qkva_dtype),
        a: T.Tensor(a_shape, dtype=qkva_dtype),
        g: T.Tensor(g_shape, dtype=g_dtype),
        b: T.Tensor(b_shape, dtype=b_dtype),
        h: T.Tensor(h_shape, dtype=h_dtype),
        cu_seqlens: T.Tensor([batch_size + 1], dtype=seqlen_dtype),
        chunk_offsets: T.Tensor([batch_size + 1], dtype=seqlen_dtype),
        dq: T.Tensor(v_shape, dtype=qkva_dtype),
        dk: T.Tensor(v_shape, dtype=qkva_dtype),
        dv: T.Tensor(v_shape, dtype=qkva_dtype),
        dg: T.Tensor(g_shape, dtype=g_dtype),
        db: T.Tensor(b_shape, dtype=b_dtype),
        dh0: T.Tensor(h0_shape, dtype=accum_dtype),
    ):
        # Ampere bring-up path: one CTA runs the whole chunk pipeline
        # synchronously. 256 threads avoids the original 512-thread
        # producer/consumer warp-group schedule.
        with T.Kernel(batch_size * H, threads=256) as (bbh,):
            bb, bh = bbh // H, bbh % H
            bhg = bh // (H // Hg)

            batch_idx = T.alloc_var("int32")
            seq_start_idx = T.alloc_var("int32")
            seq_end_idx = T.alloc_var("int32")
            chunk_start_idx = T.alloc_var("int32")
            chunk_idx = T.alloc_var("int32")
            left = T.alloc_var("int32")
            right = T.alloc_var("int32")

            batch_idx = 0 if is_varlen else bb
            seq_start_idx = cu_seqlens[bb] if is_varlen else 0
            seq_end_idx = cu_seqlens[bb + 1] if is_varlen else num_tokens
            chunk_start_idx = chunk_offsets[bb] if is_varlen else 0

            num_iters = T.alloc_var("int32")
            num_iters = T.ceildiv(seq_end_idx - seq_start_idx, block_S)

            # Keep the original shared-memory set. Do not optimize/reuse smem in
            # this migration pass.
            do_shared = T.alloc_shared((block_S, DV), dtype=o_dtype)
            q_shared = T.alloc_shared((block_S, DK), dtype=qkva_dtype)
            k_shared = T.alloc_shared((block_S, DK), dtype=qkva_dtype)
            v_shared = T.alloc_shared((block_S, DV), dtype=qkva_dtype)
            a_shared = T.alloc_shared((block_S, block_S), dtype=qkva_dtype)
            h_shared = T.alloc_shared((DK, DV), dtype=h_dtype)
            g_shared = T.alloc_shared((block_S), dtype=accum_dtype, scope="shared")
            g_exp_shared = T.alloc_shared((block_S), dtype=accum_dtype, scope="shared")
            g_rev_exp_shared = T.alloc_shared((block_S), dtype=accum_dtype, scope="shared")
            b_shared = T.alloc_shared((block_S), dtype=accum_dtype, scope="shared")

            dqkv_shared = T.alloc_shared((block_S, DK), dtype=qkva_dtype)
            dg_shared = T.alloc_shared((block_S), dtype=accum_dtype, scope="shared")
            db_shared = T.alloc_shared((block_S), dtype=accum_dtype, scope="shared")

            tmp_shared_1_1 = T.alloc_shared((block_S, block_S), dtype=qkva_dtype)
            tmp_shared_1_2 = T.alloc_shared((block_S, block_S), dtype=qkva_dtype)
            tmp_shared_1_3 = T.alloc_shared((block_S, block_S), dtype=qkva_dtype)
            tmp_shared_2_1 = T.alloc_shared((block_S, DK), dtype=qkva_dtype)
            tmp_shared_2_2 = T.alloc_shared((block_S, DK), dtype=qkva_dtype)
            tmp_shared_2_3 = T.alloc_shared((block_S, DK), dtype=qkva_dtype)
            tmp_shared_4_1 = T.alloc_shared((DK, DV), dtype=qkva_dtype)

            dk_fragment = T.alloc_fragment((block_S, DK), dtype=accum_dtype)
            dv_fragment = T.alloc_fragment((block_S, DV), dtype=accum_dtype)
            odot_fragment_1 = T.alloc_fragment((block_S, DK), dtype=accum_dtype)
            dg_fragment_1 = T.alloc_fragment((block_S), dtype=accum_dtype)
            dg_last_local_1 = T.alloc_fragment((1), dtype=accum_dtype)

            mask_fragment = T.alloc_fragment((block_S, block_S), dtype=accum_dtype)
            p_fragment = T.alloc_fragment((block_S, block_S), dtype=accum_dtype)
            a_fragment = T.alloc_fragment((block_S, block_S), dtype=accum_dtype)
            dp_fragment = T.alloc_fragment((block_S, block_S), dtype=accum_dtype)
            da_fragment = T.alloc_fragment((block_S, block_S), dtype=accum_dtype)
            u_fragment = T.alloc_fragment((block_S, DV), dtype=accum_dtype)
            dq_fragment = T.alloc_fragment((block_S, DK), dtype=accum_dtype)
            db_fragment = T.alloc_fragment((block_S), dtype=accum_dtype)
            odot_fragment_2 = T.alloc_fragment((block_S, DK), dtype=accum_dtype)
            dg_fragment_2 = T.alloc_fragment((block_S), dtype=accum_dtype)

            dh_fragment = T.alloc_fragment((DK, DV), dtype=accum_dtype)
            reduce_fragment = T.alloc_fragment((128, 2), dtype=accum_dtype)
            dg_last_local_3 = T.alloc_fragment((1), dtype=accum_dtype)
            g_last_local_3 = T.alloc_local((1), dtype=accum_dtype)

            T.annotate_layout(
                {
                    do_shared: tilelang.layout.make_swizzled_layout(do_shared),
                    q_shared: tilelang.layout.make_swizzled_layout(q_shared),
                    k_shared: tilelang.layout.make_swizzled_layout(k_shared),
                    v_shared: tilelang.layout.make_swizzled_layout(v_shared),
                    a_shared: tilelang.layout.make_swizzled_layout(a_shared),
                    h_shared: tilelang.layout.make_swizzled_layout(h_shared),
                    dqkv_shared: tilelang.layout.make_swizzled_layout(dqkv_shared),
                    tmp_shared_1_1: tilelang.layout.make_swizzled_layout(tmp_shared_1_1),
                    tmp_shared_1_2: tilelang.layout.make_swizzled_layout(tmp_shared_1_2),
                    tmp_shared_1_3: tilelang.layout.make_swizzled_layout(tmp_shared_1_3),
                    tmp_shared_2_1: tilelang.layout.make_swizzled_layout(tmp_shared_2_1),
                    tmp_shared_2_2: tilelang.layout.make_swizzled_layout(tmp_shared_2_2),
                    tmp_shared_2_3: tilelang.layout.make_swizzled_layout(tmp_shared_2_3),
                    tmp_shared_4_1: tilelang.layout.make_swizzled_layout(tmp_shared_4_1),
                }
            )

            if use_dht:
                T.copy(dht[bb, bh, 0:DK, 0:DV], dh_fragment)
            else:
                T.clear(dh_fragment)

            # Reverse over chunks. This replaces the original Hopper
            # producer/consumer pipeline with a strictly ordered CTA schedule.
            for i_s in T.serial(num_iters):
                chunk_idx = num_iters - i_s - 1
                left = seq_start_idx + chunk_idx * block_S
                right = left + block_S

                # -------------------------------------------------------------
                # Load current chunk.
                # -------------------------------------------------------------
                T.copy(h[batch_idx, chunk_start_idx + chunk_idx, bh, 0:DK, 0:DV], h_shared)
                T.copy(dh_fragment, tmp_shared_4_1)

                for j_s, j_k in T.Parallel(block_S, DK):
                    if left + j_s < seq_end_idx:
                        q_shared[j_s, j_k] = q[batch_idx, left + j_s, bhg, j_k]
                    else:
                        q_shared[j_s, j_k] = 0
                for j_s, j_k in T.Parallel(block_S, DK):
                    if left + j_s < seq_end_idx:
                        k_shared[j_s, j_k] = k[batch_idx, left + j_s, bhg, j_k]
                    else:
                        k_shared[j_s, j_k] = 0
                for j_s, j_v in T.Parallel(block_S, DV):
                    if left + j_s < seq_end_idx:
                        v_shared[j_s, j_v] = v[batch_idx, left + j_s, bh, j_v]
                    else:
                        v_shared[j_s, j_v] = 0
                for j_s, j_t in T.Parallel(block_S, block_S):
                    if left + j_s < seq_end_idx:
                        a_shared[j_s, j_t] = a[batch_idx, left + j_s, bh, j_t]
                    else:
                        a_shared[j_s, j_t] = 0
                for j_s, j_v in T.Parallel(block_S, DV):
                    if left + j_s < seq_end_idx:
                        do_shared[j_s, j_v] = do[batch_idx, left + j_s, bh, j_v]
                    else:
                        do_shared[j_s, j_v] = 0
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

                # -------------------------------------------------------------
                # 00: common gate terms, P = Q @ K^T.
                # -------------------------------------------------------------
                for j_s in T.Parallel(block_S):
                    g_exp_shared[j_s] = T.exp2(g_shared[j_s] * 1.442695)
                    g_rev_exp_shared[j_s] = T.exp2(
                        (g_shared[block_S - 1] - g_shared[j_s]) * 1.442695
                    )
                T.gemm_v1(q_shared, k_shared, p_fragment, transpose_B=True, clear_accum=True)
                T.sync_threads()

                # -------------------------------------------------------------
                # 01: dS0 = g_last*dSt; dV' = K@dSt; mask/G/Pg.
                # -------------------------------------------------------------
                g_last_local_3[0] = g_exp_shared[block_S - 1]
                for j_k, j_v in T.Parallel(DK, DV):
                    dh_fragment[j_k, j_v] *= g_last_local_3[0]

                T.gemm_v1(k_shared, tmp_shared_4_1, dv_fragment, clear_accum=True)
                for j_s, j_v in T.Parallel(block_S, DV):
                    dv_fragment[j_s, j_v] *= g_rev_exp_shared[j_s]

                for j_s, j_t in T.Parallel(block_S, block_S):
                    mask_fragment[j_s, j_t] = g_shared[j_s] - g_shared[j_t]
                for j_s, j_t in T.Parallel(block_S, block_S):
                    if j_s >= j_t:
                        mask_fragment[j_s, j_t] = T.exp2(mask_fragment[j_s, j_t] * 1.442695)
                    else:
                        mask_fragment[j_s, j_t] = 0
                for j_s, j_t in T.Parallel(block_S, block_S):
                    p_fragment[j_s, j_t] *= mask_fragment[j_s, j_t] * scale
                T.copy(p_fragment, tmp_shared_1_1)  # Pg
                T.sync_threads()

                # -------------------------------------------------------------
                # 02/03: dV' += Pg^T@dO; Ag = G*(A*b); U = K@S0.
                # -------------------------------------------------------------
                T.gemm_v1(tmp_shared_1_1, do_shared, dv_fragment, transpose_A=True, clear_accum=False)
                T.copy(dv_fragment, tmp_shared_2_1)  # dV'

                T.copy(a_shared, a_fragment)
                for j_s, j_t in T.Parallel(block_S, block_S):
                    a_fragment[j_s, j_t] *= b_shared[j_t]
                for j_s, j_t in T.Parallel(block_S, block_S):
                    a_fragment[j_s, j_t] *= mask_fragment[j_s, j_t]
                T.copy(a_fragment, tmp_shared_1_2)  # Ag

                T.gemm_v1(k_shared, h_shared, u_fragment, clear_accum=True)
                T.copy(u_fragment, tmp_shared_2_3)  # U
                T.sync_threads()

                # -------------------------------------------------------------
                # 04/05: W, dV, dVg, dg from dVg*U, dAg, V'.
                # -------------------------------------------------------------
                for j_s, j_v in T.Parallel(block_S, DV):
                    u_fragment[j_s, j_v] *= -g_exp_shared[j_s]
                for j_s, j_v in T.Parallel(block_S, DV):
                    u_fragment[j_s, j_v] += v_shared[j_s, j_v]
                T.copy(u_fragment, tmp_shared_2_2)  # W
                T.sync_threads()

                T.gemm_v1(tmp_shared_1_2, tmp_shared_2_1, dv_fragment, transpose_A=True, clear_accum=True)
                T.copy(dv_fragment, dqkv_shared)  # dV for store
                for j_s, j_v in T.Parallel(block_S, DV):
                    if left + j_s < seq_end_idx:
                        dv[batch_idx, left + j_s, bh, j_v] = dv_fragment[j_s, j_v]

                for j_s, j_v in T.Parallel(block_S, DV):
                    dv_fragment[j_s, j_v] = -dv_fragment[j_s, j_v] * g_exp_shared[j_s]
                T.copy(tmp_shared_2_3, odot_fragment_1)  # U
                for j_s, j_v in T.Parallel(block_S, DV):
                    odot_fragment_1[j_s, j_v] *= dv_fragment[j_s, j_v]
                T.reduce_sum(odot_fragment_1, dg_fragment_1, dim=1, clear=True)
                T.copy(dg_fragment_1, dg_shared)
                T.copy(dv_fragment, tmp_shared_2_3)  # dVg

                T.gemm_v1(tmp_shared_2_1, tmp_shared_2_2, da_fragment, transpose_B=True, clear_accum=True)
                T.gemm_v1(tmp_shared_1_2, tmp_shared_2_2, u_fragment, clear_accum=True)
                T.copy(u_fragment, tmp_shared_2_1)  # V'
                T.sync_threads()

                # -------------------------------------------------------------
                # 06/07: dPg, dK base, dAb/dP/dg from P branch.
                # -------------------------------------------------------------
                T.copy(k_shared, odot_fragment_1)
                T.copy(odot_fragment_1, tmp_shared_2_2)  # K
                T.sync_threads()

                T.gemm_v1(do_shared, tmp_shared_2_1, dp_fragment, transpose_B=True, clear_accum=True)
                T.gemm_v1(tmp_shared_2_1, tmp_shared_4_1, dk_fragment, transpose_B=True, clear_accum=True)

                for j_s, j_t in T.Parallel(block_S, block_S):
                    da_fragment[j_s, j_t] *= mask_fragment[j_s, j_t]

                T.copy(tmp_shared_1_1, p_fragment)  # Pg
                for j_s, j_t in T.Parallel(block_S, block_S):
                    p_fragment[j_s, j_t] *= dp_fragment[j_s, j_t]
                T.copy(p_fragment, tmp_shared_1_1)
                for j_s, j_t in T.Parallel(block_S, block_S):
                    p_fragment[j_s, j_t] -= tmp_shared_1_1[j_t, j_s]
                T.reduce_sum(p_fragment, dg_fragment_2, dim=1, clear=True)

                for j_s, j_t in T.Parallel(block_S, block_S):
                    dp_fragment[j_s, j_t] *= mask_fragment[j_s, j_t] * scale
                T.copy(dp_fragment, tmp_shared_1_1)  # dP
                T.sync_threads()

                # -------------------------------------------------------------
                # 08/09: scale dK, dg from K branch, dQ base, dK += dVg@S^T,
                #        dQ scale and dg from Q branch.
                # -------------------------------------------------------------
                for j_s, j_k in T.Parallel(block_S, DK):
                    dk_fragment[j_s, j_k] *= g_rev_exp_shared[j_s]
                for j_s, j_k in T.Parallel(block_S, DK):
                    odot_fragment_1[j_s, j_k] *= -dk_fragment[j_s, j_k]
                T.reduce_sum(odot_fragment_1, dg_fragment_1, dim=1, clear=True)
                for j_s in T.Parallel(block_S):
                    dg_shared[j_s] += dg_fragment_1[j_s]
                T.reduce_sum(dg_fragment_1, dg_last_local_1, dim=0, clear=True)
                dg_shared[block_S - 1] -= dg_last_local_1[0]

                T.gemm_v1(tmp_shared_2_3, h_shared, dk_fragment, transpose_B=True, clear_accum=False)

                T.gemm_v1(do_shared, h_shared, dq_fragment, transpose_B=True, clear_accum=True)
                for j_s, j_k in T.Parallel(block_S, DK):
                    dq_fragment[j_s, j_k] *= g_exp_shared[j_s] * scale
                T.copy(q_shared, odot_fragment_2)
                T.copy(odot_fragment_2, tmp_shared_2_1)  # Q
                for j_s, j_k in T.Parallel(block_S, DK):
                    odot_fragment_2[j_s, j_k] *= dq_fragment[j_s, j_k]
                T.reduce_sum(odot_fragment_2, dg_fragment_2, dim=1, clear=False)
                T.sync_threads()

                # -------------------------------------------------------------
                # 10/11: dg_last from S branch, dQ += dP@K, dS += K^T@dVg,
                #        dAb/db/dAr branch.
                # -------------------------------------------------------------
                T.clear(reduce_fragment)
                for j_k, j_v in T.Parallel(DK, DV):
                    reduce_fragment[
                        j_k % 64 // 16 * 32 + j_k % 8 * 4 + j_v % 8 // 2,
                        j_v % 2,
                    ] += dh_fragment[j_k, j_v] * h_shared[j_k, j_v]
                T.reduce_sum(T.reshape(reduce_fragment, (128 * 2,)), dg_last_local_3, dim=0, clear=True)
                dg_shared[block_S - 1] += dg_last_local_3[0]

                T.gemm_v1(tmp_shared_1_1, tmp_shared_2_2, dq_fragment, clear_accum=False)
                T.copy(dq_fragment, dqkv_shared)

                T.gemm_v1(tmp_shared_2_2, tmp_shared_2_3, dh_fragment, transpose_A=True, clear_accum=False)

                T.copy(a_shared, a_fragment)
                for j_s, j_t in T.Parallel(block_S, block_S):
                    a_fragment[j_s, j_t] *= da_fragment[j_s, j_t]
                T.copy(a_fragment, tmp_shared_1_3)
                for j_s, j_t in T.Parallel(block_S, block_S):
                    a_fragment[j_s, j_t] *= b_shared[j_t]
                T.copy(a_fragment, tmp_shared_1_2)
                for j_s, j_t in T.Parallel(block_S, block_S):
                    a_fragment[j_s, j_t] -= tmp_shared_1_2[j_t, j_s]
                T.reduce_sum(a_fragment, dg_fragment_2, dim=1, clear=False)
                for j_s in T.Parallel(block_S):
                    dg_shared[j_s] += dg_fragment_2[j_s]
                for j_s, j_t in T.Parallel(block_S, block_S):
                    a_fragment[j_s, j_t] = tmp_shared_1_3[j_t, j_s]
                T.reduce_sum(a_fragment, db_fragment, dim=1, clear=True)
                for j_s, j_t in T.Parallel(block_S, block_S):
                    da_fragment[j_s, j_t] *= b_shared[j_t]
                T.copy(da_fragment, tmp_shared_1_2)  # dAr
                T.sync_threads()

                # -------------------------------------------------------------
                # 12/13/14/15: dK += dP^T@Q, dOg/Q^T branch, dA/db/dAs,
                #              final dK and stores.
                # -------------------------------------------------------------
                T.gemm_v1(tmp_shared_1_1, tmp_shared_2_1, dk_fragment, transpose_A=True, clear_accum=False)

                for j_s, j_v in T.Parallel(block_S, DV):
                    tmp_shared_2_3[j_s, j_v] = scale * do_shared[j_s, j_v] * g_exp_shared[j_s]
                T.sync_threads()
                T.gemm_v1(tmp_shared_2_1, tmp_shared_2_3, dh_fragment, transpose_A=True, clear_accum=False)

                T.gemm_v1(a_shared, tmp_shared_1_2, da_fragment, transpose_A=True, clear_accum=True)
                T.copy(da_fragment, tmp_shared_1_2)
                T.gemm_v1(tmp_shared_1_2, a_shared, da_fragment, transpose_B=True, clear_accum=True)
                T.gemm_v1(tmp_shared_2_2, tmp_shared_2_2, a_fragment, transpose_B=True, clear_accum=True)

                for j_s, j_t in T.Parallel(block_S, block_S):
                    if j_s <= j_t:
                        da_fragment[j_s, j_t] = 0
                    else:
                        da_fragment[j_s, j_t] = -da_fragment[j_s, j_t]
                for j_s, j_t in T.Parallel(block_S, block_S):
                    a_fragment[j_s, j_t] *= da_fragment[j_s, j_t]
                T.reduce_sum(a_fragment, db_fragment, dim=1, clear=False)
                T.copy(db_fragment, db_shared)
                for j_s, j_t in T.Parallel(block_S, block_S):
                    da_fragment[j_s, j_t] *= b_shared[j_s]
                T.copy(da_fragment, tmp_shared_1_2)
                for j_s, j_t in T.Parallel(block_S, block_S):
                    da_fragment[j_s, j_t] += tmp_shared_1_2[j_t, j_s]
                T.copy(da_fragment, tmp_shared_1_2)  # dAs
                T.sync_threads()

                T.gemm_v1(tmp_shared_1_2, tmp_shared_2_2, dk_fragment, clear_accum=False)

                # Store current chunk. The original kernel used dqkv_shared as a
                # pipeline handoff; in the synchronous schedule each gradient can
                # be stored immediately after it is finalized.
                for j_s, j_k in T.Parallel(block_S, DK):
                    if left + j_s < seq_end_idx:
                        dq[batch_idx, left + j_s, bh, j_k] = dq_fragment[j_s, j_k]
                for j_s, j_k in T.Parallel(block_S, DK):
                    if left + j_s < seq_end_idx:
                        dk[batch_idx, left + j_s, bh, j_k] = dk_fragment[j_s, j_k]
                for j_s in T.Parallel(block_S):
                    if left + j_s < seq_end_idx:
                        dg[batch_idx, left + j_s, bh] = dg_shared[j_s]
                if i_s == 0 and (seq_end_idx - seq_start_idx) % block_S > 0:
                    dg[batch_idx, seq_end_idx - 1, bh] += dg_shared[block_S - 1]
                for j_s in T.Parallel(block_S):
                    if left + j_s < seq_end_idx:
                        db[batch_idx, left + j_s, bh] = db_shared[j_s]

                T.copy(dh_fragment, tmp_shared_4_1)
                T.sync_threads()

            if use_dht:
                T.copy(dh_fragment, dh0[bb, bh, 0:DK, 0:DV])

    return tilelang_fused_chunk_gdr_bwd_kernel


def fused_gdr_bwd(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    a: torch.Tensor,
    g: torch.Tensor,
    b: torch.Tensor,
    do: torch.Tensor,
    dht: torch.Tensor,
    h: torch.Tensor,
    scale: float | None = None,
    cu_seqlens: torch.LongTensor | None = None,
    chunk_size: int = 64,
):
    """Run the Hopper fused backward kernel for chunked gated delta rule.

    Args:
        q: Query tensor saved from forward, shape `[B, T, Hg, K]`.
        k: Key tensor saved from forward, shape `[B, T, Hg, K]`.
        v: Value tensor saved from forward, shape `[B, T, H, V]`.
        a: Solved KKT tensor from forward, shape `[B, T, H, 64]`.
        g: Chunk-local cumulative gate from forward, shape `[B, T, H]`.
        b: Beta tensor from forward, shape `[B, T, H]`.
        do: Output gradient with shape `[B, T, H, V]`.
        dht: Optional final-state gradient with shape `[real_B, H, K, V]`.
        h: Per-chunk hidden states with shape `[B, num_chunks, H, K, V]`.
        scale: Optional query/key scale. Defaults to `K ** -0.5`.
        cu_seqlens: Optional flattened-varlen offsets.
        chunk_size: Number of tokens per chunk. Current kernels require 64.

    Returns:
        Tuple `(dq, dk, dv, dg, db, dh0)`. Raw `dq` and `dk` are returned in
        value/state-head space `[B, T, H, K]`; the public backward wrapper
        reduces them to `[B, T, Hg, K]` when `H > Hg`.
    """
    batch_size, num_tokens, Hg, K = k.shape
    _, _, H, V = v.shape
    scale = scale or K ** (-0.5)
    assert K == V == 128
    assert chunk_size == 64

    if cu_seqlens is None:
        real_batch_size = batch_size
        cu_seqlens = torch.empty((batch_size + 1), dtype=torch.int32, device=k.device)
        chunk_offsets = torch.empty(
            (batch_size + 1), dtype=torch.int32, device=k.device
        )
        is_varlen = False
    else:
        real_batch_size = len(cu_seqlens) - 1
        chunk_offsets, _ = prepare_chunk_offsets(cu_seqlens, chunk_size)
        chunk_offsets = chunk_offsets.to(cu_seqlens.dtype)
        is_varlen = True

    use_dht = dht is not None
    if dht is None:
        dht = torch.empty(
            (real_batch_size, H, K, V), dtype=torch.float32, device=k.device
        )
    dq = torch.empty_like(v)
    dk = torch.empty_like(v)
    dv = torch.empty_like(v)
    dg = torch.empty_like(g)
    db = torch.empty_like(b)
    dh0 = torch.empty_like(dht)

    tilelang_fused_chunk_gdr_bwd_kernel = tilelang_fused_chunk_gdr_bwd(
        H,
        Hg,
        K,
        V,
        chunk_size,
        scale,
        qkva_dtype=q.dtype,
        g_dtype=g.dtype,
        b_dtype=b.dtype,
        h_dtype=h.dtype,
        o_dtype=do.dtype,
        seqlen_dtype=cu_seqlens.dtype,
        accum_dtype="float32",
        is_varlen=is_varlen,
        use_dht=use_dht,
    )
    tilelang_fused_chunk_gdr_bwd_kernel(
        do,
        dht,
        q,
        k,
        v,
        a,
        g,
        b,
        h,
        cu_seqlens,
        chunk_offsets,
        dq,
        dk,
        dv,
        dg,
        db,
        dh0,
    )

    if not use_dht:
        dh0 = None

    return dq, dk, dv, dg, db, dh0
