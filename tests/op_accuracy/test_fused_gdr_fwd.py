import pytest
import torch

from ref_gdr import (
    torch_chunk_gdr_fwd,
    torch_chunk_o_fwd,
    torch_cumsum,
    torch_kkt_fwd,
    torch_solve,
    torch_w_u_fwd,
)

from .backend import fused_gdr_fwd
from .cases import CHUNK_SIZE, STRONG_CASES, compact_tensor, make_inputs
from .compare import assert_allclose_dict


CHUNK_SIZES = [CHUNK_SIZE, 16]


@pytest.mark.cuda
@pytest.mark.parametrize("case", STRONG_CASES, ids=lambda c: c.name)
@pytest.mark.parametrize("chunk_size", CHUNK_SIZES, ids=lambda s: f"chunk{s}")
def test_fused_gdr_fwd(case, chunk_size):
    inputs = make_inputs(case)
    cu_seqlens = inputs["cu_seqlens"]
    g = compact_tensor(
        torch_cumsum(
            inputs["g"].to(torch.float32),
            cu_seqlens=cu_seqlens,
            chunk_size=chunk_size,
        )
    )
    a_ref = compact_tensor(
        torch_solve(
            torch_kkt_fwd(
                inputs["k"].to(torch.float32),
                g,
                inputs["beta"].to(torch.float32),
                cu_seqlens=cu_seqlens,
                chunk_size=chunk_size,
            ),
            cu_seqlens=cu_seqlens,
        )
    )
    a_qla = compact_tensor(
        torch_solve(
            torch_kkt_fwd(
                inputs["k"].to(torch.float32),
                None,
                inputs["beta"].to(torch.float32),
                cu_seqlens=cu_seqlens,
                chunk_size=chunk_size,
            ),
            cu_seqlens=cu_seqlens,
        )
    )
    w, u = torch_w_u_fwd(
        k=inputs["k"].to(torch.float32),
        v=inputs["v"].to(torch.float32),
        g=g,
        beta=inputs["beta"].to(torch.float32),
        A=a_ref,
        cu_seqlens=cu_seqlens,
    )
    h_ref, vn_ref, s_ref = torch_chunk_gdr_fwd(
        k=inputs["k"].to(torch.float32),
        w=w,
        u=u,
        g=g,
        initial_state=inputs["h0"],
        cu_seqlens=cu_seqlens,
        chunk_size=chunk_size,
    )
    o_ref = torch_chunk_o_fwd(
        q=inputs["q"].to(torch.float32),
        k=inputs["k"].to(torch.float32),
        v=vn_ref,
        h=h_ref,
        g=g,
        cu_seqlens=cu_seqlens,
        scale=inputs["scale"],
        chunk_size=chunk_size,
    )
    o, h, s = fused_gdr_fwd(
        q=inputs["q"],
        k=inputs["k"],
        v=inputs["v"],
        a=a_qla.to(inputs["q"].dtype),
        g=g,
        b=inputs["beta"],
        scale=inputs["scale"],
        initial_state=inputs["h0"],
        output_final_state=True,
        output_h=True,
        output_o=True,
        cu_seqlens=cu_seqlens,
        chunk_size=chunk_size,
    )
    assert_allclose_dict(
        {"o": o, "h": h, "final_state": s},
        {"o": o_ref.to(o.dtype), "h": h_ref.to(h.dtype), "final_state": s_ref},
        overrides={"h": (8e-3, 4e-3), "o": (3e-3, 8e-3), "final_state": (8e-3, 8e-3)},
    )
