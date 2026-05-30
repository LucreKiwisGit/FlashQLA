import pytest

from flash_qla.ops.gated_delta_rule.chunk.hopper import fused_gdr_h
from ref_gdr import torch_chunk_gdr_fwd

from .cases import CHUNK_SIZE, STRONG_CASES, fwd_intermediates, make_inputs
from .compare import assert_allclose_dict


@pytest.mark.cuda
@pytest.mark.parametrize("case", STRONG_CASES, ids=lambda c: c.name)
def test_fused_gdr_h(case):
    inputs = make_inputs(case)
    g, a_ref, a_qla, w, u = fwd_intermediates(inputs)
    h_ref, _, s_ref = torch_chunk_gdr_fwd(
        k=inputs["k"].to(g.dtype),
        w=w,
        u=u,
        g=g,
        initial_state=inputs["h0"],
        cu_seqlens=inputs["cu_seqlens"],
        chunk_size=CHUNK_SIZE,
    )
    h, s, correction = fused_gdr_h(
        k=inputs["k"],
        v=inputs["v"],
        a=a_qla.to(inputs["k"].dtype),
        g=g,
        b=inputs["beta"],
        initial_state=inputs["h0"],
        output_final_state=True,
        output_h=True,
        chunk_size=CHUNK_SIZE,
        cu_seqlens=inputs["cu_seqlens"],
    )
    assert correction is not None
    assert_allclose_dict(
        {"h": h, "final_state": s},
        {"h": h_ref.to(h.dtype), "final_state": s_ref},
        overrides={"h": (8e-3, 4e-3), "final_state": (8e-3, 8e-3)},
    )
