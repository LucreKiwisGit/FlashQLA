import pytest
import torch

from ref_gdr import torch_kkt_fwd, torch_solve

from .backend import kkt_solve
from .cases import CHUNK_SIZE, STRONG_CASES, make_inputs
from .compare import assert_close


CHUNK_SIZES = [CHUNK_SIZE, 16]


@pytest.mark.cuda
@pytest.mark.parametrize("case", STRONG_CASES, ids=lambda c: c.name)
@pytest.mark.parametrize("chunk_size", CHUNK_SIZES, ids=lambda s: f"chunk{s}")
def test_kkt_solve(case, chunk_size):
    inputs = make_inputs(case)
    k = inputs["k"]
    beta = inputs["beta"]
    cu_seqlens = inputs["cu_seqlens"]

    actual = kkt_solve(k, beta, chunk_size=chunk_size, cu_seqlens=cu_seqlens)
    expected = torch_solve(
        torch_kkt_fwd(
            k.to(torch.float32),
            None,
            beta.to(torch.float32),
            cu_seqlens=cu_seqlens,
            chunk_size=chunk_size,
        ),
        cu_seqlens=cu_seqlens,
    )
    assert_close(
        actual,
        expected.to(actual.dtype),
        f"kkt_solve[{case.name}, chunk_size={chunk_size}]",
        strict=True,
    )
