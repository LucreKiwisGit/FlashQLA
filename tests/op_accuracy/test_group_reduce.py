import pytest
import torch

from flash_qla.ops.utils import group_reduce_vector

from .compare import assert_close


@pytest.mark.cuda
@pytest.mark.parametrize("batch_size,num_tokens,H,Hg,K", [(1, 17, 4, 4, 128), (2, 33, 8, 4, 128), (1, 65, 12, 3, 128)])
def test_group_reduce_vector(batch_size, num_tokens, H, Hg, K):
    torch.manual_seed(batch_size * 100 + num_tokens + H)
    buffer = torch.randn((batch_size, num_tokens, H, K), device="cuda", dtype=torch.bfloat16)
    actual = group_reduce_vector(buffer, Hg)
    expected = buffer.to(torch.float32).reshape(batch_size, num_tokens, Hg, H // Hg, K).sum(dim=3)
    assert_close(actual, expected.to(actual.dtype), f"group_reduce_vector[H={H}, Hg={Hg}, T={num_tokens}]", strict=True)
