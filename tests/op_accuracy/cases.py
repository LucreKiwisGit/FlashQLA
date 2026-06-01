from __future__ import annotations

from dataclasses import dataclass

import torch

from flash_qla.utils import l2norm, pack


CHUNK_SIZE = 64
HEAD_DIM = 128


@dataclass(frozen=True)
class OpCase:
    name: str
    batch_size: int
    num_tokens: int
    num_k_heads: int
    num_v_heads: int
    varlen: bool = False
    use_h0: bool = False
    cu_seqlens: tuple[int, ...] | None = None
    seed: int = 42


FAST_CASES = [
    OpCase("fixed_single_token", 2, 1, 4, 4, varlen=False, use_h0=False, seed=10),
    OpCase("fixed_exact_chunk", 2, 64, 4, 4, varlen=False, use_h0=False, seed=15),
    OpCase("fixed_tail", 2, 97, 4, 4, varlen=False, use_h0=False, seed=11),
    OpCase("fixed_h0", 1, 128, 4, 4, varlen=False, use_h0=True, seed=12),
    OpCase("grouped_heads", 1, 129, 2, 4, varlen=False, use_h0=True, seed=13),
    OpCase("random_varlen_pack", 3, 96, 4, 4, varlen=True, use_h0=True, seed=16),
    OpCase("varlen_exact_no_h0", 1, 128, 4, 4, varlen=True, use_h0=False, cu_seqlens=(0, 64, 128), seed=17),
    OpCase("varlen_tail", 1, 193, 4, 4, varlen=True, use_h0=True, cu_seqlens=(0, 1, 64, 97, 193), seed=14),
]

STRONG_CASES = FAST_CASES + [
    OpCase("fixed_two_chunks_plus_one", 2, 130, 4, 4, varlen=False, use_h0=True, seed=18),
    OpCase("fixed_multi_batch_h0", 3, 65, 4, 4, varlen=False, use_h0=True, seed=19),
    OpCase("grouped_exact_chunk", 1, 64, 2, 4, varlen=False, use_h0=False, seed=20),
    OpCase("varlen_many_boundaries", 1, 130, 4, 4, varlen=True, use_h0=True, cu_seqlens=(0, 2, 63, 64, 65, 130), seed=23),
    OpCase("varlen_grouped_tail", 1, 191, 2, 4, varlen=True, use_h0=True, cu_seqlens=(0, 32, 95, 191), seed=24),
]

PRODUCT_CASES = STRONG_CASES + [
    OpCase("short_edge", 3, 33, 4, 4, varlen=False, use_h0=True, seed=21),
    OpCase("long_cp_shape", 1, 4096, 4, 4, varlen=True, use_h0=True, cu_seqlens=(0, 127, 512, 1024, 2048, 4096), seed=22),
]


def compact_tensor(tensor: torch.Tensor) -> torch.Tensor:
    out = torch.empty(tensor.shape, dtype=tensor.dtype, device=tensor.device)
    out.copy_(tensor)
    return out


def make_inputs(
    case: OpCase,
    *,
    device: str = "cuda",
    data_dtype: torch.dtype = torch.bfloat16,
) -> dict[str, torch.Tensor | float | None]:
    torch.manual_seed(case.seed)
    q = l2norm(
        torch.randn(
            (case.batch_size, case.num_tokens, case.num_k_heads, HEAD_DIM),
            device=device,
            dtype=data_dtype,
        )
    )
    k = l2norm(
        torch.randn(
            (case.batch_size, case.num_tokens, case.num_k_heads, HEAD_DIM),
            device=device,
            dtype=data_dtype,
        )
    )
    v = torch.randn(
        (case.batch_size, case.num_tokens, case.num_v_heads, HEAD_DIM),
        device=device,
        dtype=data_dtype,
    )
    g = torch.nn.functional.logsigmoid(
        torch.randn(
            (case.batch_size, case.num_tokens, case.num_v_heads),
            device=device,
            dtype=torch.float32,
        )
    ) / 16
    beta = torch.randn(
        (case.batch_size, case.num_tokens, case.num_v_heads),
        device=device,
        dtype=torch.float32,
    ).sigmoid()
    do = torch.randn_like(v)
    h0 = (
        torch.randn(
            (case.batch_size, case.num_v_heads, HEAD_DIM, HEAD_DIM),
            device=device,
            dtype=torch.float32,
        )
        if case.use_h0
        else None
    )
    dht = (
        torch.randn(
            (case.batch_size, case.num_v_heads, HEAD_DIM, HEAD_DIM),
            device=device,
            dtype=torch.float32,
        )
        / 8
        if case.use_h0
        else None
    )
    cu_seqlens = None
    if case.varlen:
        if case.cu_seqlens is None:
            lengths = torch.randint(
                1, case.num_tokens, (case.batch_size,), device=device, dtype=torch.int32
            )
            cu_seqlens = torch.nn.functional.pad(torch.cumsum(lengths, dim=0), (1, 0))
            q = pack(q, cu_seqlens)
            k = pack(k, cu_seqlens)
            v = pack(v, cu_seqlens)
            g = pack(g, cu_seqlens)
            beta = pack(beta, cu_seqlens)
            do = pack(do, cu_seqlens)
        else:
            assert case.batch_size == 1
            cu_seqlens = torch.tensor(case.cu_seqlens, device=device, dtype=torch.int32)
            assert cu_seqlens[0] == 0
            assert cu_seqlens[-1] == case.num_tokens
            assert (cu_seqlens[1:] - cu_seqlens[:-1]).min() > 0
            real_batch_size = cu_seqlens.numel() - 1
            if case.use_h0:
                h0 = torch.randn(
                    (real_batch_size, case.num_v_heads, HEAD_DIM, HEAD_DIM),
                    device=device,
                    dtype=torch.float32,
                )
                dht = torch.randn(
                    (real_batch_size, case.num_v_heads, HEAD_DIM, HEAD_DIM),
                    device=device,
                    dtype=torch.float32,
                ) / 8
    return {
        "q": q,
        "k": k,
        "v": v,
        "g": g,
        "beta": beta,
        "do": do,
        "h0": h0,
        "dht": dht,
        "cu_seqlens": cu_seqlens,
        "scale": HEAD_DIM ** -0.5,
    }


def fwd_intermediates(
    inputs: dict[str, torch.Tensor | float | None],
    chunk_size: int = CHUNK_SIZE,
):
    from ref_gdr import torch_cumsum, torch_kkt_fwd, torch_solve, torch_w_u_fwd

    q = inputs["q"]
    k = inputs["k"]
    v = inputs["v"]
    g_raw = inputs["g"]
    beta = inputs["beta"]
    cu_seqlens = inputs["cu_seqlens"]
    g = compact_tensor(
        torch_cumsum(
            g_raw.to(torch.float32),
            cu_seqlens=cu_seqlens,
            chunk_size=chunk_size,
        )
    )
    a_ref = torch_solve(
        torch_kkt_fwd(
            k.to(torch.float32),
            g,
            beta.to(torch.float32),
            cu_seqlens=cu_seqlens,
            chunk_size=chunk_size,
        ),
        cu_seqlens=cu_seqlens,
    )
    a_ref = compact_tensor(a_ref)
    a_qla = torch_solve(
        torch_kkt_fwd(
            k.to(torch.float32),
            None,
            beta.to(torch.float32),
            cu_seqlens=cu_seqlens,
            chunk_size=chunk_size,
        ),
        cu_seqlens=cu_seqlens,
    )
    a_qla = compact_tensor(a_qla)
    w, u = torch_w_u_fwd(
        k=k.to(torch.float32),
        v=v.to(torch.float32),
        g=g,
        beta=beta.to(torch.float32),
        A=a_ref,
        cu_seqlens=cu_seqlens,
    )
    return g, a_ref, a_qla, w, u
