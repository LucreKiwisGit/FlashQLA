from __future__ import annotations

import torch


DEFAULT_ATOL = {
    torch.float16: 4e-2,
    torch.bfloat16: 4e-2,
    torch.float32: 3e-2,
    torch.float64: 3e-2,
}
DEFAULT_RTOL = {
    torch.float16: 2e-2,
    torch.bfloat16: 2e-2,
    torch.float32: 1.5e-2,
    torch.float64: 1.5e-2,
}
STRICT_ATOL = {
    torch.float16: 2e-2,
    torch.bfloat16: 2e-2,
    torch.float32: 1e-2,
    torch.float64: 1e-2,
}
STRICT_RTOL = {
    torch.float16: 1e-2,
    torch.bfloat16: 1e-2,
    torch.float32: 6e-3,
    torch.float64: 6e-3,
}


def assert_close(
    actual: torch.Tensor,
    expected: torch.Tensor,
    name: str,
    *,
    atol: float | None = None,
    rtol: float | None = None,
    strict: bool = False,
) -> None:
    actual_f = actual.detach().to(torch.float64)
    expected_f = expected.detach().to(torch.float64)
    diff = (actual_f - expected_f).abs()
    max_abs = diff.max().item() if diff.numel() else 0.0
    mean_abs = diff.mean().item() if diff.numel() else 0.0
    ref_max = expected_f.abs().max().item() if expected_f.numel() else 0.0
    dtype = actual.dtype
    atol_map = STRICT_ATOL if strict else DEFAULT_ATOL
    rtol_map = STRICT_RTOL if strict else DEFAULT_RTOL
    atol = atol if atol is not None else atol_map.get(dtype, 3e-2)
    rtol = rtol if rtol is not None else rtol_map.get(dtype, 1.5e-2)
    limit = atol + rtol * ref_max
    if max_abs > limit:
        raise AssertionError(
            f"{name} mismatch: max_abs={max_abs:.6g}, mean_abs={mean_abs:.6g}, "
            f"ref_max={ref_max:.6g}, limit={limit:.6g}, "
            f"atol={atol:.6g}, rtol={rtol:.6g}, shape={tuple(actual.shape)}, "
            f"dtype={actual.dtype}"
        )


def assert_allclose_dict(
    actual: dict[str, torch.Tensor | None],
    expected: dict[str, torch.Tensor | None],
    *,
    strict: bool = False,
    overrides: dict[str, tuple[float, float]] | None = None,
) -> None:
    overrides = overrides or {}
    for name, expected_tensor in expected.items():
        actual_tensor = actual[name]
        if expected_tensor is None:
            assert actual_tensor is None, f"{name} expected None"
            continue
        assert actual_tensor is not None, f"{name} unexpectedly None"
        atol, rtol = overrides.get(name, (None, None))
        assert_close(actual_tensor, expected_tensor, name, atol=atol, rtol=rtol, strict=strict)
