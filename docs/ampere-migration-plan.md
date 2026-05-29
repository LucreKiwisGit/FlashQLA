# FlashQLA Ampere Migration Plan

This document describes a staged plan for porting the current Hopper-only
FlashQLA implementation to Ampere.

The central rule is: do not start optimizing an Ampere kernel until its
operator-level accuracy test exists and is treated as the migration standard.

## Goals

1. Split the current end-to-end Hopper behavior into operator-level accuracy
   checks.
2. Use those checks as the only correctness standard while implementing Ampere
   kernels one by one.
3. Keep the high-level FlashQLA API stable while adding architecture-specific
   implementations under the operator layer.

## Current Operator Surface

The current public interfaces are:

- `chunk_gated_delta_rule_fwd`
- `chunk_gated_delta_rule_bwd`
- `chunk_gated_delta_rule`

The current kernel and utility operator list is:

- `chunk_local_cumsum`
- `kkt_solve`
- `fused_gdr_fwd`
- `fused_gdr_h`
- `fused_gdr_bwd`
- `group_reduce_vector`
- `get_warmup_chunks`
- `correct_initial_states`

The PyTorch reference implementation in `tests/ref_gdr.py` exposes a finer
algorithmic decomposition:

- `torch_cumsum`
- `torch_kkt_fwd`
- `torch_solve`
- `torch_w_u_fwd`
- `torch_chunk_gdr_fwd`
- `torch_chunk_o_fwd`
- `torch_chunk_dv_bwd`
- `torch_chunk_gdr_bwd`
- `torch_chunk_dqkwg_bwd`
- `torch_chunk_wy_bwd`

The migration tests should use this decomposition to create stable correctness
targets, even when the production kernel remains fused.

## Stage 1: Build Operator Accuracy Standards

Create an operator-level test suite before writing Ampere kernels.

Recommended file layout:

```text
tests/op_accuracy/
├── conftest.py
├── cases.py
├── compare.py
├── test_cumsum.py
├── test_kkt_solve.py
├── test_fused_gdr_fwd.py
├── test_fused_gdr_h.py
├── test_fused_gdr_bwd.py
├── test_group_reduce.py
├── test_cp_warmup.py
└── test_cp_correct_h0.py
```

### Shared Test Utilities

`tests/op_accuracy/cases.py` should centralize shape generation. It should cover
the same scenario families as the existing test settings:

- normal batch inputs
- flattened varlen inputs with `cu_seqlens`
- `initial_state=None`
- `initial_state` present
- grouped head case where `num_v_heads > num_k_heads`
- short sequence edge cases
- non-multiple-of-64 tail chunks
- long sequence cases that trigger auto CP

Use a small default matrix for fast development and a larger product matrix for
release validation.

`tests/op_accuracy/compare.py` should centralize numerical checks:

- absolute max error
- relative max error against reference max absolute value
- optional mean absolute error
- dtype-specific tolerances
- deterministic seed handling

The current end-to-end test accepts output error up to roughly `2%` of reference
max value. Operator-level tests should use tighter thresholds where possible and
document any looser tolerance per operator.

### Accuracy Standard Per Operator

#### `chunk_local_cumsum`

Production operator:

- `flash_qla.ops.utils.chunk_local_cumsum`

Reference:

- `tests.ref_gdr.torch_cumsum`

Required cases:

- forward cumsum
- reverse cumsum
- fixed batch
- varlen
- tail chunk

#### `kkt_solve`

Production operator:

- `flash_qla.ops.gated_delta_rule.chunk.hopper.kkt_solve`

Reference chain:

```text
torch_kkt_fwd
  -> torch_solve
```

Required checks:

- compare final solved `A`
- fixed batch and varlen
- grouped q/k heads vs v heads
- tail chunk

This is a good first non-trivial Ampere target because it is self-contained and
does not require the full forward state transition.

#### `fused_gdr_fwd`

Production operator:

- `flash_qla.ops.gated_delta_rule.chunk.hopper.fused_gdr_fwd`

Reference chain:

```text
torch_w_u_fwd
  -> torch_chunk_gdr_fwd
  -> torch_chunk_o_fwd
```

Required checks:

- output `o`
- optional hidden states `h`
- optional final state
- with and without initial state
- fixed batch and varlen
- with CP metadata disabled

Keep CP-specific checks separate at first. The initial Ampere forward kernel
should pass non-CP fixed and varlen correctness before CP is introduced.

#### `fused_gdr_h`

Production operator:

- `flash_qla.ops.gated_delta_rule.chunk.hopper.fused_gdr_h`

Reference chain:

```text
torch_w_u_fwd
  -> torch_chunk_gdr_fwd
```

Required checks:

- hidden states `h`
- final state
- final correction buffer only when testing CP behavior
- fixed batch and varlen
- with and without initial state

This operator is a dependency of backward, so it must be validated before
`fused_gdr_bwd`.

#### `fused_gdr_bwd`

Production operator:

- `flash_qla.ops.gated_delta_rule.chunk.hopper.fused_gdr_bwd`

Reference chain:

```text
torch_chunk_dv_bwd
torch_chunk_gdr_bwd
torch_chunk_dqkwg_bwd
torch_chunk_wy_bwd
```

Required checks:

- `dq`
- `dk`
- `dv`
- `dg`
- `db`
- optional `dh0`
- with and without `dht`
- fixed batch and varlen

This should be migrated after `fused_gdr_h`, because backward consumes `h`.

#### `group_reduce_vector`

Production operator:

- `flash_qla.ops.utils.group_reduce_vector`

Reference:

- simple PyTorch reshape/sum over grouped heads

Required checks:

- `H == Hg`
- `H > Hg`
- multiple group sizes
- tail token blocks

#### `get_warmup_chunks`

Production operator:

- `flash_qla.ops.gated_delta_rule.chunk.hopper.get_warmup_chunks`

Reference:

- direct PyTorch loop over CP segments and heads

Required checks:

- all `ht_mask=True`
- all `ht_mask=False`
- mixed mask
- heads with no decay crossing threshold
- heads crossing threshold at different chunks

#### `correct_initial_states`

Production operator:

- `flash_qla.ops.gated_delta_rule.chunk.hopper.correct_initial_states`

Reference:

- direct PyTorch implementation using `ht_buffer`, `mt_buffer`,
  `fallback_mask`, and `seq_map_r2c`

Required checks:

- `raw_h0=None`
- `raw_h0` present
- one CP segment per raw sequence
- multiple CP segments per raw sequence
- fallback and non-fallback paths

## Stage 1 Exit Criteria

Stage 1 is complete only when:

- every operator above has a dedicated accuracy test file
- tests can run without relying on FLA as the reference
- each operator has clear tolerances in one shared compare helper
- the existing end-to-end tests still pass on Hopper
- each test can select the backend under test through a small dispatch layer

The backend dispatch layer should make it possible to run the same test against:

- Hopper implementation
- Ampere implementation
- optional pure PyTorch reference for debugging

## Stage 2: Add Ampere Backend Skeleton

Create an architecture-specific module layout parallel to `hopper`:

```text
flash_qla/ops/gated_delta_rule/chunk/
├── hopper/
└── ampere/
    ├── __init__.py
    ├── cumsum.py              # only if shared utility is not reused
    ├── kkt_solve.py
    ├── fused_fwd.py
    ├── prepare_h.py
    ├── fused_bwd.py
    └── cp_fwd.py
```

The existing import gate should be changed from a hard-coded SM90 check to a
backend selector:

```text
sm90+  -> hopper backend
sm80/86 -> ampere backend
else   -> explicit unsupported error
```

Keep the public API unchanged. Backend selection should happen under
`flash_qla.ops.gated_delta_rule.chunk`.

## Stage 3: Migrate Operators One by One

Recommended order:

1. `chunk_local_cumsum`
2. `group_reduce_vector`
3. `kkt_solve`
4. `fused_gdr_h`
5. `fused_gdr_fwd` without CP
6. `fused_gdr_bwd`
7. `get_warmup_chunks`
8. `correct_initial_states`
9. `fused_gdr_fwd` with CP
10. end-to-end `chunk_gated_delta_rule_fwd`
11. end-to-end `chunk_gated_delta_rule_bwd`
12. high-level autograd `chunk_gated_delta_rule`

This order moves from isolated utilities to stateful fused kernels. It also
keeps CP until the base forward and backward paths are already reliable.

For each operator:

1. Add or confirm the operator-level accuracy test.
2. Add the Ampere implementation stub.
3. Implement the simplest correct kernel.
4. Run only that operator's accuracy tests.
5. Run the dependent higher-level tests.
6. Only then optimize or proceed to the next operator.

## Ampere Implementation Notes

The Hopper kernels use SM90-specific assumptions and scheduling patterns. When
porting to Ampere, expect to revisit:

- warpgroup-specialized structure
- TMA-like data movement assumptions
- barrier usage and producer/consumer split
- register pressure and `set_max_nreg` choices
- Tensor Core instruction selection
- shared memory layout and swizzling
- `block_DV` selection heuristics

Do not preserve Hopper scheduling patterns mechanically. Preserve math and API
behavior first, then choose Ampere-appropriate scheduling.

## Validation Commands

Expected command groups after Stage 1:

```bash
python -m pytest tests/op_accuracy/test_cumsum.py
python -m pytest tests/op_accuracy/test_kkt_solve.py
python -m pytest tests/op_accuracy/test_fused_gdr_h.py
python -m pytest tests/op_accuracy/test_fused_gdr_fwd.py
python -m pytest tests/op_accuracy/test_fused_gdr_bwd.py
python -m pytest tests/op_accuracy/test_group_reduce.py
python -m pytest tests/op_accuracy/test_cp_warmup.py
python -m pytest tests/op_accuracy/test_cp_correct_h0.py
```

Expected end-to-end validation:

```bash
cd tests
python test_gdr.py --set develop
python test_gdr.py --set varlen --num-heads 32
python test_gdr.py --set product --ref-dtype float32 --num-heads 32
```

## Risks

- Existing Hopper tests are end-to-end heavy and do not isolate all kernel
  contracts.
- CP behavior depends on heuristics and state correction, so it needs dedicated
  tests before being ported.
- The current implementation assumes `K == V == 128` and `chunk_size == 64`.
  Ampere migration should keep these constraints initially.
- Performance optimizations should be delayed until each operator has stable
  accuracy coverage.

## Milestone Checklist

- [ ] Add operator-level shared test case generator.
- [ ] Add shared numerical comparison helper.
- [ ] Add accuracy tests for utility operators.
- [ ] Add accuracy tests for forward-path kernels.
- [ ] Add accuracy tests for backward-path kernels.
- [ ] Add accuracy tests for CP helper kernels.
- [ ] Add Ampere backend package skeleton.
- [ ] Add backend selector.
- [ ] Implement Ampere `chunk_local_cumsum`.
- [ ] Implement Ampere `group_reduce_vector`.
- [ ] Implement Ampere `kkt_solve`.
- [ ] Implement Ampere `fused_gdr_h`.
- [ ] Implement Ampere `fused_gdr_fwd` without CP.
- [ ] Implement Ampere `fused_gdr_bwd`.
- [ ] Implement Ampere CP helper kernels.
- [ ] Enable Ampere CP path.
- [ ] Pass end-to-end forward tests.
- [ ] Pass end-to-end backward tests.
- [ ] Run benchmark and begin performance tuning.

