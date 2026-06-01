import pytest

from ref_gdr import (
    torch_chunk_dqkwg_bwd,
    torch_chunk_dv_bwd,
    torch_chunk_gdr_bwd,
    torch_chunk_gdr_fwd,
    torch_chunk_wy_bwd,
)

from .backend import fused_gdr_bwd
from .cases import STRONG_CASES, fwd_intermediates, make_inputs
from .compare import assert_allclose_dict


# CHUNK_SIZES = [64, 16]
CHUNK_SIZES = [16]
NO_GROUP_CASES = [case for case in STRONG_CASES if case.num_k_heads == case.num_v_heads]


@pytest.mark.cuda
@pytest.mark.parametrize("case", NO_GROUP_CASES, ids=lambda c: c.name)
@pytest.mark.parametrize("chunk_size", CHUNK_SIZES, ids=lambda s: f"chunk{s}")
def test_fused_gdr_bwd(case, chunk_size):
    inputs = make_inputs(case)
    g, a_ref, a_qla, w, u = fwd_intermediates(inputs, chunk_size)
    cu_seqlens = inputs["cu_seqlens"]
    h, vn, _ = torch_chunk_gdr_fwd(
        k=inputs["k"].to(g.dtype),
        w=w,
        u=u,
        g=g,
        initial_state=inputs["h0"],
        cu_seqlens=cu_seqlens,
        chunk_size=chunk_size,
    )
    dv0 = torch_chunk_dv_bwd(
        q=inputs["q"].to(g.dtype),
        k=inputs["k"].to(g.dtype),
        g=g,
        do=inputs["do"].to(g.dtype),
        cu_seqlens=cu_seqlens,
        scale=inputs["scale"],
        chunk_size=chunk_size,
    )
    dh, dh0_ref, dv1 = torch_chunk_gdr_bwd(
        q=inputs["q"].to(g.dtype),
        k=inputs["k"].to(g.dtype),
        w=w,
        g=g,
        do=inputs["do"].to(g.dtype),
        dv=dv0,
        h0=inputs["h0"],
        dht=inputs["dht"],
        cu_seqlens=cu_seqlens,
        scale=inputs["scale"],
        chunk_size=chunk_size,
    )
    dq_ref, dk1, dw, dg1 = torch_chunk_dqkwg_bwd(
        q=inputs["q"].to(g.dtype),
        k=inputs["k"].to(g.dtype),
        v=vn,
        w=w,
        g=g,
        h=h,
        dv=dv1,
        do=inputs["do"].to(g.dtype),
        dh=dh,
        cu_seqlens=cu_seqlens,
        scale=inputs["scale"],
        chunk_size=chunk_size,
    )
    dk_ref, dv_ref, db_ref, dg_ref = torch_chunk_wy_bwd(
        k=inputs["k"].to(g.dtype),
        v=inputs["v"].to(g.dtype),
        beta=inputs["beta"].to(g.dtype),
        A=a_ref,
        g=g,
        dw=dw,
        du=dv1,
        dk1=dk1,
        dg1=dg1,
        cu_seqlens=cu_seqlens,
    )
    dq, dk, dv, dg, db, dh0 = fused_gdr_bwd(
        q=inputs["q"],
        k=inputs["k"],
        v=inputs["v"],
        a=a_qla.to(inputs["q"].dtype),
        g=g,
        b=inputs["beta"],
        do=inputs["do"],
        dht=inputs["dht"],
        h=h.to(inputs["q"].dtype),
        scale=inputs["scale"],
        cu_seqlens=cu_seqlens,
        chunk_size=chunk_size,
    )
    assert_allclose_dict(
        {"dq": dq, "dk": dk, "dv": dv, "dg": dg, "db": db, "dh0": dh0},
        {
            "dq": dq_ref.to(dq.dtype),
            "dk": dk_ref.to(dk.dtype),
            "dv": dv_ref.to(dv.dtype),
            "dg": dg_ref.to(dg.dtype),
            "db": db_ref.to(db.dtype),
            "dh0": None if dh0_ref is None else dh0_ref,
        },
        overrides={
            "dq": (1.5e-2, 8e-3),
            "dk": (2e-2, 8e-3),
            "dv": (1e-2, 8e-3),
            "dg": (5e-2, 1e-2),
            "db": (2e-2, 8e-3),
            "dh0": (2e-2, 8e-3),
        },
    )
