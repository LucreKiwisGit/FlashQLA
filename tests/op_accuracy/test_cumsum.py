import pytest
import torch

from flash_qla.ops.utils import chunk_local_cumsum
from ref_gdr import torch_cumsum

from .cases import STRONG_CASES, make_inputs
from .compare import assert_close


CHUNK_SIZES = [64, 32, 16]


@pytest.mark.cuda
@pytest.mark.parametrize("case", STRONG_CASES, ids=lambda c: c.name)
@pytest.mark.parametrize("chunk_size", CHUNK_SIZES, ids=lambda s: f"chunk{s}")
@pytest.mark.parametrize("reverse", [False, True])
def test_chunk_local_cumsum(case, chunk_size, reverse):
    inputs = make_inputs(case)
    g = inputs["g"].to(torch.float32)
    cu_seqlens = inputs["cu_seqlens"]
    actual = chunk_local_cumsum(
        g,
        chunk_size=chunk_size,
        cu_seqlens=cu_seqlens,
        reverse=reverse,
    )
    expected = torch_cumsum(
        g,
        chunk_size=chunk_size,
        cu_seqlens=cu_seqlens,
        reverse=reverse,
    )
    assert_close(
        actual,
        expected,
        f"chunk_local_cumsum[{case.name}, chunk_size={chunk_size}, reverse={reverse}]",
        strict=True,
    )
