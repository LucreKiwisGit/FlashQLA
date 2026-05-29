import pytest
import torch

from flash_qla.ops.utils import chunk_local_cumsum
from ref_gdr import torch_cumsum

from .cases import CHUNK_SIZE, STRONG_CASES, make_inputs
from .compare import assert_close


@pytest.mark.cuda
@pytest.mark.parametrize("case", STRONG_CASES, ids=lambda c: c.name)
@pytest.mark.parametrize("reverse", [False, True])
def test_chunk_local_cumsum(case, reverse):
    inputs = make_inputs(case)
    g = inputs["g"].to(torch.float32)
    cu_seqlens = inputs["cu_seqlens"]
    actual = chunk_local_cumsum(g, chunk_size=CHUNK_SIZE, cu_seqlens=cu_seqlens, reverse=reverse)
    expected = torch_cumsum(g, chunk_size=CHUNK_SIZE, cu_seqlens=cu_seqlens, reverse=reverse)
    assert_close(actual, expected, f"chunk_local_cumsum[{case.name}, reverse={reverse}]", strict=True)
