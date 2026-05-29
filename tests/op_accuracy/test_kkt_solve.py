import pytest
import torch

from flash_qla.ops.gated_delta_rule.chunk.hopper import kkt_solve
from ref_gdr import torch_kkt_fwd, torch_solve

from .cases import CHUNK_SIZE, FAST_CASES, make_inputs
from .compare import assert_close


@pytest.mark.cuda
@pytest.mark.parametrize("case", FAST_CASES, ids=lambda c: c.name)
def test_kkt_solve(case):
    inputs = make_inputs(case)
    k = inputs["k"]
    beta = inputs["beta"]
    cu_seqlens = inputs["cu_seqlens"]
    g = inputs["g"].to(torch.float32)
    from ref_gdr import torch_cumsum

    g = torch_cumsum(g, chunk_size=CHUNK_SIZE, cu_seqlens=cu_seqlens)
    actual = kkt_solve(k, beta, chunk_size=CHUNK_SIZE, cu_seqlens=cu_seqlens)
    expected = torch_solve(
        torch_kkt_fwd(k.to(torch.float32), g, beta.to(torch.float32), cu_seqlens=cu_seqlens),
        cu_seqlens=cu_seqlens,
    )
    assert_close(actual, expected.to(actual.dtype), f"kkt_solve[{case.name}]", strict=True)
