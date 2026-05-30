# FlashQLA 源码结构

本文概述 FlashQLA 的主要源码布局和执行流程。

## 总览

FlashQLA 是一个围绕 TileLang kernel 构建的 Python package，用于 Gated
Delta Rule 的 chunked prefill。公开 Python API 保持较小，主要实现复杂度位于
`flash_qla/ops/gated_delta_rule/chunk/` 下的架构相关 TileLang kernel，以及
`flash_qla/ops/utils/` 下的共享 utility kernel。

总体结构：

- `flash_qla/__init__.py` 导出公开 API。
- `flash_qla/ops/gated_delta_rule/chunk/__init__.py` 串接 forward、backward、
  autograd、预处理和 kernel 调用。
- `flash_qla/ops/gated_delta_rule/chunk/backend.py` 根据 GPU compute capability
  选择 Hopper 或 Ampere 后端。
- `flash_qla/ops/gated_delta_rule/chunk/hopper/` 包含 SM90/Hopper TileLang kernel。
- `flash_qla/ops/gated_delta_rule/chunk/ampere/` 包含 Ampere 后端实现和待迁移 stub。
- `flash_qla/ops/utils/` 包含共享 TileLang utility kernel。
- `flash_qla/utils/` 包含 Python 侧 tensor、index、packing、profiling helper。
- `tests/` 包含 PyTorch reference 和 correctness test。
- `benchmark/` 包含与 FLA、FlashInfer 对比的 benchmark 脚本。

## 顶层布局

```text
FlashQLA/
├── flash_qla/
│   ├── __init__.py
│   ├── ops/
│   │   ├── gated_delta_rule/chunk/
│   │   │   ├── __init__.py
│   │   │   ├── backend.py
│   │   │   ├── cp_context.py
│   │   │   ├── hopper/
│   │   │   │   ├── __init__.py
│   │   │   │   ├── cp_fwd.py
│   │   │   │   ├── fused_bwd.py
│   │   │   │   ├── fused_fwd.py
│   │   │   │   ├── kkt_solve.py
│   │   │   │   └── prepare_h.py
│   │   │   └── ampere/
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

## 公开 API

package root 导出三个函数：

- `chunk_gated_delta_rule`
- `chunk_gated_delta_rule_fwd`
- `chunk_gated_delta_rule_bwd`

这些函数从 `flash_qla.ops.gated_delta_rule.chunk` 导入。

高层 `chunk_gated_delta_rule` 通过自定义 `torch.autograd.Function` 包装 fused
kernel。低层 forward 和 backward 函数可以被测试和 benchmark 脚本直接调用。

## 主执行流程

### Forward

```text
chunk_gated_delta_rule
  -> ChunkGatedDeltaRuleFunction.apply
    -> chunk_gated_delta_rule_fwd
      -> chunk_local_cumsum(g)
      -> kkt_solve(k, beta)
      -> intra_card_cp_preprocess(...)  # 可选 auto CP
      -> fused_gdr_fwd(...)
```

forward 预处理会计算 chunk-local cumulative gate，以及每个 chunk 的 `A` 矩阵。
如果启用 `auto_cp`，长序列的 single-batch 或 varlen 输入可能会先拆分成
intra-card context parallelism segment，再启动 fused forward kernel。

### Backward

```text
ChunkGatedDeltaRuleFunction.backward
  -> chunk_gated_delta_rule_bwd
    -> fused_gdr_h(...)
    -> fused_gdr_bwd(...)
    -> group_reduce_vector(...)      # 当 v heads 多于 q/k heads 时
    -> chunk_local_cumsum(dg, reverse=True)
```

backward 先重构 fused backward kernel 需要的 hidden states，然后计算梯度。如果
q/k heads 被更多 v heads 分组展开，`dq` 和 `dk` 会通过 `group_reduce_vector`
规约回 q/k head 数。

## 后端选择

`chunk/backend.py` 根据 `tilelang.contrib.nvcc.get_target_compute_version()` 选择
后端：

```text
sm90      -> hopper
sm80/sm86 -> ampere
其他架构   -> 显式报错
```

测试侧 `tests/op_accuracy/backend.py` 通过环境变量选择待测后端：

```bash
FLASH_QLA_OP_BACKEND=hopper pytest -q tests/op_accuracy
FLASH_QLA_OP_BACKEND=ampere pytest -q tests/op_accuracy
```

## 核心 Kernel 模块

### `chunk/hopper/kkt_solve.py`

从 `k` 和 `beta` 构建 chunk-local `A` 张量。wrapper 当前专门约束：

- key dimension `K == 128`
- `chunk_size == 64`

支持普通 batch layout 和通过 `cu_seqlens` 表示的 variable-length 输入。

### `chunk/ampere/kkt_solve.py`

Ampere 版本的 `kkt_solve` 初版实现。它保留 Hopper 数学流程，但移除 Hopper
producer/consumer schedule、named barrier 和 `T.set_max_nreg` 调度，使用更保守的
单阶段 `threads=128` kernel。

详细流程见：

- `docs/op-kernels/kkt-solve.md`

### `chunk/hopper/fused_fwd.py`

包含 fused forward TileLang kernel。它计算：

- output `o`
- 可选 per-chunk hidden states `h`
- 可选 final state

wrapper 会基于有效 grid size 和 GPU SM 数选择 `block_DV`，同时处理普通输入、
varlen 输入和 context-parallel metadata。

### `chunk/hopper/prepare_h.py`

计算或重构 hidden states。它用于两个场景：

- backward 预处理，因为 `fused_gdr_bwd` 需要 `h`
- context-parallel 预处理，因为需要中间 final states 来为拆分 sequence 构造
  corrected initial states

### `chunk/hopper/fused_bwd.py`

包含 fused backward TileLang kernel。它产生：

- `dq`
- `dk`
- `dv`
- `dg`
- `db`
- 可选 `dh0`

与 forward 路径一样，wrapper 假设 `K == V == 128` 且 `chunk_size == 64`。

### `chunk/hopper/cp_fwd.py`

提供 intra-card context parallelism helper kernel：

- `get_warmup_chunks` 根据 cumulative gate decay 判断 split state 可信前需要
  多少 warmup chunks。
- `correct_initial_states` 为拆分后的 CP segment 构造 corrected initial states。

## Context Parallel 预处理

`cp_context.py` 实现 auto-CP 的决策和预处理。

流程：

1. 构造或复用 `cu_seqlens`。
2. 根据 sequence length、v head 数和 GPU SM 数估算合适的 local chunk count。
3. 当有效 batch/head 并行度较低时，把长 sequence 拆成 CP segments。
4. 执行 warmup-state preparation。
5. 为每个 split segment 修正 initial state。
6. 把 CP metadata 传给 `fused_gdr_fwd`。

以下情况会绕过 CP path：

- 非 varlen 模式下 batch size 大于 1。
- heuristic 判断自然 occupancy 已经足够。
- `auto_cp=False`。

## Utility 模块

### `flash_qla/ops/utils/cumsum.py`

实现 `chunk_local_cumsum`。这是共享 TileLang kernel，用于对 gate tensor `g`
执行 forward 或 reverse 的 chunk-local cumulative sum。

### `flash_qla/ops/utils/group_reduce.py`

实现 `group_reduce_vector`。该共享 TileLang kernel 会把 expanded v-head 空间中的
梯度求和规约回 q/k head 空间。

### `flash_qla/utils/index.py`

提供：

- `tensor_cache`：一个小型 identity-based LRU cache。
- `prepare_lens`
- `prepare_chunk_indices`
- `prepare_chunk_offsets`

这些 helper 被 varlen 和 chunked kernel 大量使用。

### `flash_qla/utils/pack.py`

提供测试和 reference code 主要使用的工具：

- `pack`
- `unpack`
- `pad_and_reshape`
- `fill_last_chunk_of_g`

### `flash_qla/utils/math.py`

提供 `l2norm`。它通过 compiled helper 实现，供测试、benchmark 和可选的高层 API
normalization 路径使用。

### `flash_qla/utils/profiler.py`

封装 `torch.profiler` 和 `tilelang.profiler.do_bench`，用于收集单 kernel latency
和总 benchmark time。

## 测试

`tests/ref_gdr.py` 包含 pure PyTorch reference implementation，是 forward 和
backward Gated Delta Rule 操作的主要 correctness oracle。

`tests/op_accuracy/` 包含算子级 accuracy tests，用于逐个验证 utility、fused
kernel 和 CP helper。

`tests/test_gdr.py` 生成随机输入，把 QLA 与 PyTorch reference、FLA 对比，并可打印
速度对比。

`tests/test_function_signature.py` 静态解析 autograd class，确认 backward return
tuple 数量与 forward input list 数量一致，不包含 `ctx`。该测试可以不导入 CUDA
kernel 运行。

## Benchmark

`benchmark/bench_gated_delta_rule.py` 将 FlashQLA 与 FLA 以及可选的 FlashInfer
对比。它定义了代表性的 model/head 配置和 sequence-length 配置，用于 forward 和
backward timing。

benchmark 假设在 CUDA 上运行，并依赖 `README.md` 中列出的项目依赖。

## 重要约束

当前实现是专用实现，不是完全通用实现：

- Hopper 后端支持 SM90。
- Ampere 后端正在迁移，当前只具备部分算子实现。
- README 期望 CUDA 12.8 或更新版本。
- README 期望 PyTorch 2.8 或更新版本。
- `setup.py` 中 TileLang 固定为 `0.1.8`。
- 主要 fused kernel 假设 `K == V == 128`。
- chunk size 固定为 `64`。
- 高层 API 拒绝 `float32` 输入，期望 fp16 或 bf16。
- 不支持 `head_first=True`。
- varlen 模式期望 flattened input，batch size 为 `1`，并提供 `cu_seqlens`。

## 阅读顺序

理解 API 行为，先读：

1. `flash_qla/__init__.py`
2. `flash_qla/ops/gated_delta_rule/chunk/__init__.py`

理解 forward kernel，读：

1. `flash_qla/ops/gated_delta_rule/chunk/hopper/kkt_solve.py`
2. `flash_qla/ops/gated_delta_rule/chunk/hopper/fused_fwd.py`

理解 Ampere 迁移，读：

1. `flash_qla/ops/gated_delta_rule/chunk/backend.py`
2. `flash_qla/ops/gated_delta_rule/chunk/ampere/kkt_solve.py`
3. `docs/op-kernels/kkt-solve.md`

理解 backward 行为，读：

1. `flash_qla/ops/gated_delta_rule/chunk/hopper/prepare_h.py`
2. `flash_qla/ops/gated_delta_rule/chunk/hopper/fused_bwd.py`

理解 variable-length 和 context-parallel 行为，读：

1. `flash_qla/utils/index.py`
2. `flash_qla/ops/gated_delta_rule/chunk/cp_context.py`
3. `flash_qla/ops/gated_delta_rule/chunk/hopper/cp_fwd.py`
