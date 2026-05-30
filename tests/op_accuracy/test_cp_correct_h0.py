import pytest
import torch

from flash_qla.ops.gated_delta_rule.chunk.hopper import correct_initial_states

from .compare import assert_close


def correct_h0_ref(raw_h0, ht_buffer, mt_buffer, fallback_mask, seq_map_r2c):
    cp_batch_size, num_heads, K, V = ht_buffer.shape
    real_batch_size = seq_map_r2c.numel() - 1
    out = torch.empty((cp_batch_size, num_heads, K, V), device=ht_buffer.device, dtype=torch.float32 if raw_h0 is None else raw_h0.dtype)
    for b in range(real_batch_size):
        start = int(seq_map_r2c[b].item())
        end = int(seq_map_r2c[b + 1].item())
        for h in range(num_heads):
            state = torch.zeros((K, V), device=ht_buffer.device, dtype=out.dtype) if raw_h0 is None else raw_h0[b, h].to(out.dtype)
            out[start, h] = state
            for i in range(end - start - 1):
                prev = state
                state = ht_buffer[start + i, h].to(out.dtype)
                if fallback_mask[start + i, h]:
                    state = state + mt_buffer[start + i, h].to(out.dtype) @ prev
                out[start + i + 1, h] = state
    return out


CORRECT_H0_CASES = [
    ((0, 2, 5), [[False, True, False], [True, False, True], [False, False, True], [True, True, False], [False, True, True]]),
    ((0, 1, 2, 3), [[False, False, True], [True, False, False], [False, True, False]]),
    ((0, 3), [[False, True, False], [True, True, True], [False, False, False]]),
    ((0, 1, 4, 6), [[True, False, True], [False, False, False], [True, True, False], [False, True, True], [True, False, False], [False, False, True]]),
]


@pytest.mark.cuda
@pytest.mark.parametrize("use_raw_h0", [False, True])
@pytest.mark.parametrize("seq_map_values,fallback_values", CORRECT_H0_CASES)
def test_correct_initial_states(use_raw_h0, seq_map_values, fallback_values):
    torch.manual_seed(321 + int(use_raw_h0) + len(seq_map_values) * 10)
    seq_map_r2c = torch.tensor(seq_map_values, device="cuda", dtype=torch.int32)
    cp_batch_size = int(seq_map_r2c[-1].item())
    num_heads = 3
    K = V = 128
    ht = torch.randn((cp_batch_size, num_heads, K, V), device="cuda", dtype=torch.bfloat16) / 8
    mt = torch.randn((cp_batch_size, num_heads, K, K), device="cuda", dtype=torch.bfloat16) / 32
    fallback = torch.tensor(
        fallback_values,
        device="cuda",
        dtype=torch.bool,
    )
    raw_h0 = (
        torch.randn((seq_map_r2c.numel() - 1, num_heads, K, V), device="cuda", dtype=torch.float32) / 8
        if use_raw_h0
        else None
    )
    actual = correct_initial_states(raw_h0, ht, mt, fallback, seq_map_r2c)
    expected = correct_h0_ref(raw_h0, ht, mt, fallback, seq_map_r2c)
    assert_close(
        actual,
        expected,
        f"correct_initial_states[raw_h0={use_raw_h0}, seq_map={seq_map_values}]",
        atol=1e-4,
        rtol=1e-3,
    )
