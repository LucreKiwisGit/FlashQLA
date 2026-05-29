import pytest
import torch

from flash_qla.ops.gated_delta_rule.chunk.hopper import get_warmup_chunks

from .cases import CHUNK_SIZE
from .compare import assert_close


def warmup_ref(g, cu_seqlens, ht_mask, threshold):
    real_batch, num_heads = ht_mask.shape[0], g.shape[-1]
    num_warmup_chunks = torch.empty((real_batch, num_heads), device=g.device, dtype=cu_seqlens.dtype)
    fallback = torch.empty((real_batch, num_heads), device=g.device, dtype=ht_mask.dtype)
    for b in range(real_batch):
        if ht_mask[b]:
            num_warmup_chunks[b].zero_()
            fallback[b].fill_(True)
            continue
        start = int(cu_seqlens[b].item())
        end = int(cu_seqlens[b + 1].item())
        num_iters = (end - start) // CHUNK_SIZE
        acc = torch.zeros((num_heads,), device=g.device, dtype=torch.float32)
        n = torch.full((num_heads,), num_iters, device=g.device, dtype=cu_seqlens.dtype)
        f = torch.ones((num_heads,), device=g.device, dtype=ht_mask.dtype)
        for i in range(num_iters):
            acc += g[0, end - i * CHUNK_SIZE - 1].to(torch.float32)
            crossed = (acc < threshold) & (n == num_iters)
            n = torch.where(crossed, torch.full_like(n, i + 1), n)
            f = torch.where(crossed, torch.zeros_like(f), f)
        num_warmup_chunks[b] = n
        fallback[b] = f
    return num_warmup_chunks, fallback


@pytest.mark.cuda
@pytest.mark.parametrize("ht_values", [[True, True, True], [False, False, False], [True, False, True]])
def test_get_warmup_chunks(ht_values):
    torch.manual_seed(123)
    cu_seqlens = torch.tensor([0, 128, 320, 512], device="cuda", dtype=torch.int32)
    g = torch.nn.functional.logsigmoid(torch.randn((1, 512, 4), device="cuda", dtype=torch.float32)) / 2
    g[:, :, 0] = -0.01
    g[:, :, 1] = -3.0
    ht_mask = torch.tensor(ht_values, device="cuda", dtype=torch.bool)
    actual_n, actual_f = get_warmup_chunks(g, cu_seqlens, ht_mask, chunk_size=CHUNK_SIZE, threshold=-4.0)
    expected_n, expected_f = warmup_ref(g, cu_seqlens, ht_mask, threshold=-4.0)
    assert_close(actual_n, expected_n, "get_warmup_chunks.num_warmup_chunks", strict=True)
    assert_close(actual_f.to(torch.int32), expected_f.to(torch.int32), "get_warmup_chunks.fallback_mask", strict=True)
