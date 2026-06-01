import pytest

from ref_gdr import torch_chunk_gdr_fwd

from .backend import fused_gdr_h
from .cases import STRONG_CASES, fwd_intermediates, make_inputs
from .compare import assert_allclose_dict

CHUNK_SIZES = [64, 16]


@pytest.mark.cuda
@pytest.mark.parametrize("case", STRONG_CASES, ids=lambda c: c.name)
@pytest.mark.parametrize("chunk_size", CHUNK_SIZES, ids=lambda s: f"chunk{s}")
def test_fused_gdr_h(case, chunk_size):
    inputs = make_inputs(case)
    g, a_ref, a_qla, w, u = fwd_intermediates(inputs, chunk_size)
    cu_seqlens = inputs["cu_seqlens"]
    h_ref, _, _ = torch_chunk_gdr_fwd(
        k=inputs["k"].to(g.dtype),
        w=w,
        u=u,
        g=g,
        initial_state=inputs["h0"],
        cu_seqlens=cu_seqlens,
        chunk_size=chunk_size,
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
        chunk_size=chunk_size,
        cu_seqlens=cu_seqlens,
    )
    assert correction is not None
    # This operator is used by the production backward path to reconstruct
    # per-chunk `h`. `final_state` and `correction` are also produced here, but
    # they serve the CP preprocessing path and need a separate final-state/CP
    # contract test. Keep this base accuracy test focused on the backward
    # dependency instead of mixing in that unresolved contract.
    assert_allclose_dict(
        {"h": h},
        {"h": h_ref.to(h.dtype)},
        overrides={"h": (1e-3, 8e-3)},
    )
