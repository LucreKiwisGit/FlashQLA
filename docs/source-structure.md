# FlashQLA Source Structure

This document summarizes the main source layout and execution flow of FlashQLA.

## Overview

FlashQLA is a Python package built around TileLang kernels for Gated Delta Rule
chunked prefill. The public Python API is intentionally small, while most of the
implementation complexity lives in Hopper-specific TileLang kernels under
`flash_qla/ops/gated_delta_rule/chunk/hopper`.

At a high level:

- `flash_qla/__init__.py` exports the public API.
- `flash_qla/ops/gated_delta_rule/chunk/__init__.py` wires together forward,
  backward, autograd, preprocessing, and kernel calls.
- `flash_qla/ops/gated_delta_rule/chunk/hopper/` contains SM90 TileLang kernels.
- `flash_qla/ops/utils/` contains small TileLang utility kernels.
- `flash_qla/utils/` contains Python-side tensor/index/packing/profiling helpers.
- `tests/` contains a PyTorch reference implementation and correctness tests.
- `benchmark/` contains benchmark scripts against FLA and FlashInfer.

## Top-Level Layout

```text
FlashQLA/
├── flash_qla/
│   ├── __init__.py
│   ├── ops/
│   │   ├── gated_delta_rule/chunk/
│   │   │   ├── __init__.py
│   │   │   ├── cp_context.py
│   │   │   └── hopper/
│   │   │       ├── __init__.py
│   │   │       ├── cp_fwd.py
│   │   │       ├── fused_bwd.py
│   │   │       ├── fused_fwd.py
│   │   │       ├── kkt_solve.py
│   │   │       └── prepare_h.py
│   │   └── utils/
│   │       ├── cumsum.py
│   │       └── group_reduce.py
│   └── utils/
│       ├── index.py
│       ├── math.py
│       ├── pack.py
│       └── profiler.py
├── tests/
├── benchmark/
├── setup.py
└── README.md
```

## Public API

The package root exports three functions:

- `chunk_gated_delta_rule`
- `chunk_gated_delta_rule_fwd`
- `chunk_gated_delta_rule_bwd`

These are imported from `flash_qla.ops.gated_delta_rule.chunk`.

The high-level `chunk_gated_delta_rule` function wraps the fused kernels with a
custom `torch.autograd.Function`. The lower-level forward and backward functions
can be called directly by tests and benchmark scripts.

## Main Execution Flow

### Forward

```text
chunk_gated_delta_rule
  -> ChunkGatedDeltaRuleFunction.apply
    -> chunk_gated_delta_rule_fwd
      -> chunk_local_cumsum(g)
      -> kkt_solve(k, beta)
      -> intra_card_cp_preprocess(...)  # optional auto CP
      -> fused_gdr_fwd(...)
```

Forward preprocessing computes the chunk-local cumulative gate values and the
per-chunk `A` matrix. If `auto_cp` is enabled, long single-batch or varlen
inputs may be split for intra-card context parallelism before the fused forward
kernel is launched.

### Backward

```text
ChunkGatedDeltaRuleFunction.backward
  -> chunk_gated_delta_rule_bwd
    -> fused_gdr_h(...)
    -> fused_gdr_bwd(...)
    -> group_reduce_vector(...)      # when v heads exceed q/k heads
    -> chunk_local_cumsum(dg, reverse=True)
```

Backward first reconstructs the hidden states needed by the fused backward
kernel, then computes gradients. If q/k heads were grouped under more v heads,
`dq` and `dk` are reduced back to the q/k head count.

## Core Kernel Modules

### `hopper/kkt_solve.py`

Builds the chunk-local `A` tensor from `k` and `beta`. The wrapper asserts the
current specialized configuration:

- key dimension `K == 128`
- `chunk_size == 64`

It supports both regular batch layout and variable-length inputs via
`cu_seqlens`.

### `hopper/fused_fwd.py`

Contains the fused forward TileLang kernel. It computes:

- output `o`
- optional per-chunk hidden states `h`
- optional final state

The wrapper selects a `block_DV` based on effective grid size and the GPU SM
count. It also handles regular, varlen, and context-parallel execution metadata.

### `hopper/prepare_h.py`

Computes or reconstructs hidden states. It is used in two places:

- backward preprocessing, where `h` is needed by `fused_gdr_bwd`
- context-parallel preprocessing, where intermediate final states are needed to
  build corrected initial states for split sequences

### `hopper/fused_bwd.py`

Contains the fused backward TileLang kernel. It produces:

- `dq`
- `dk`
- `dv`
- `dg`
- `db`
- optional `dh0`

As with the forward path, the wrapper assumes `K == V == 128` and
`chunk_size == 64`.

### `hopper/cp_fwd.py`

Provides helper kernels for intra-card context parallelism:

- `get_warmup_chunks` determines how many chunks are needed before a split state
  can be trusted, based on the cumulative gate decay.
- `correct_initial_states` builds corrected initial states for split CP
  segments.

## Context Parallel Preprocessing

`cp_context.py` implements the auto-CP decision and preprocessing.

The flow is:

1. Build or reuse `cu_seqlens`.
2. Estimate a good local chunk count from sequence length, number of v heads,
   and GPU SM count.
3. Split long sequences into CP segments when the effective batch/head
   parallelism is low.
4. Run warmup-state preparation.
5. Correct the initial state for each split segment.
6. Pass CP metadata into `fused_gdr_fwd`.

The CP path is bypassed when:

- batch size is greater than 1 in non-varlen mode
- the heuristic decides natural occupancy is already sufficient
- `auto_cp=False`

## Utility Modules

### `flash_qla/ops/utils/cumsum.py`

Implements `chunk_local_cumsum`, a TileLang kernel for forward or reverse
chunk-local cumulative sums over the gate tensor `g`.

### `flash_qla/ops/utils/group_reduce.py`

Implements `group_reduce_vector`, which sums gradients from expanded v-head
groups back into q/k head groups.

### `flash_qla/utils/index.py`

Provides:

- `tensor_cache`, a small identity-based LRU cache
- `prepare_lens`
- `prepare_chunk_indices`
- `prepare_chunk_offsets`

These helpers are used heavily by varlen and chunked kernels.

### `flash_qla/utils/pack.py`

Provides utilities used mainly by tests and reference code:

- `pack`
- `unpack`
- `pad_and_reshape`
- `fill_last_chunk_of_g`

### `flash_qla/utils/math.py`

Provides `l2norm`, implemented through a compiled helper and used by tests,
benchmarks, and the optional high-level API normalization path.

### `flash_qla/utils/profiler.py`

Wraps `torch.profiler` and `tilelang.profiler.do_bench` to collect per-kernel
latency and total benchmark time.

## Tests

`tests/ref_gdr.py` contains a pure PyTorch reference implementation for forward
and backward Gated Delta Rule operations. This is the main correctness oracle.

`tests/test_gdr.py` generates random inputs, compares QLA against the PyTorch
reference and FLA, and can also print speed comparisons.

`tests/test_function_signature.py` statically parses the autograd class to make
sure the backward return tuple has the same number of entries as the forward
input list, excluding `ctx`. This test can run without importing CUDA kernels.

## Benchmarks

`benchmark/bench_gated_delta_rule.py` compares FlashQLA with FLA and, when
installed, FlashInfer. It defines representative model/head configurations and
sequence-length configurations for forward and backward timing.

The benchmark assumes CUDA execution and the project dependencies listed in
`README.md`.

## Important Constraints

The current implementation is specialized rather than fully general:

- SM90/Hopper only.
- CUDA 12.8 or newer is expected by the README.
- PyTorch 2.8 or newer is expected by the README.
- TileLang is pinned to `0.1.8` in `setup.py`.
- Main fused kernels assume `K == V == 128`.
- Chunk size is fixed at `64`.
- High-level API rejects `float32` input and expects fp16 or bf16.
- `head_first=True` is not supported.
- Varlen mode expects flattened inputs with batch size `1` plus `cu_seqlens`.

## Reading Guide

For API behavior, start with:

1. `flash_qla/__init__.py`
2. `flash_qla/ops/gated_delta_rule/chunk/__init__.py`

For forward kernel details, read:

1. `flash_qla/ops/gated_delta_rule/chunk/hopper/kkt_solve.py`
2. `flash_qla/ops/gated_delta_rule/chunk/hopper/fused_fwd.py`

For backward behavior, read:

1. `flash_qla/ops/gated_delta_rule/chunk/hopper/prepare_h.py`
2. `flash_qla/ops/gated_delta_rule/chunk/hopper/fused_bwd.py`

For variable-length and context-parallel behavior, read:

1. `flash_qla/utils/index.py`
2. `flash_qla/ops/gated_delta_rule/chunk/cp_context.py`
3. `flash_qla/ops/gated_delta_rule/chunk/hopper/cp_fwd.py`
