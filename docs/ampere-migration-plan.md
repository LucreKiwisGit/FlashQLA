# FlashQLA Ampere 迁移计划

本文描述把当前 Hopper 优先的 FlashQLA 实现迁移到 Ampere 的分阶段计划。

核心原则：在某个 Ampere kernel 开始优化之前，必须先有算子级 accuracy test，并把
该 test 作为迁移正确性标准。

## 目标

1. 把当前端到端 Hopper 行为拆成算子级 accuracy checks。
2. 迁移 Ampere kernel 时，只以这些算子级 checks 作为正确性标准。
3. 保持高层 FlashQLA API 稳定，在算子层下面增加架构相关实现。

## 当前算子范围

当前公开接口：

- `chunk_gated_delta_rule_fwd`
- `chunk_gated_delta_rule_bwd`
- `chunk_gated_delta_rule`

当前 kernel 和 utility 算子列表：

- `chunk_local_cumsum`
- `kkt_solve`
- `fused_gdr_fwd`
- `fused_gdr_h`
- `fused_gdr_bwd`
- `group_reduce_vector`
- `get_warmup_chunks`
- `correct_initial_states`

`tests/ref_gdr.py` 中的 PyTorch reference 暴露了更细的算法分解：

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

迁移测试应该使用这套分解建立稳定的 correctness target，即使生产 kernel 仍然保持
fused 形态。

## 进度记录

最后更新：2026-05-30。

当前阶段：Stage 1 算子级 accuracy 标准已完成；backend skeleton 和 backend
dispatch 已就位；正在验证 shared utility 和 Ampere `kkt_solve` 初版实现。
Ampere `fused_gdr_fwd` 初版实现已落地，当前状态是等待 Ampere 机器上的
TileLang 编译和数值验证。

已完成：

- 生成初始 `tests/op_accuracy/` 测试套件，覆盖 shared cases、shared comparison
  helper、utility operators、fused forward-path kernels、fused backward-path
  kernels 和 CP helper kernels。
- 扩展 common strong case matrix，覆盖 single-token、exact chunk、tail chunk、
  multi-chunk、multi-batch initial state、grouped heads、random varlen packing、
  explicit varlen no-h0、explicit varlen tail、dense varlen boundaries 和
  varlen grouped tail。
- 用 Hopper 实现和 PyTorch reference 校准所有算子级测试：
  - `chunk_local_cumsum`
  - `group_reduce_vector`
  - `kkt_solve`
  - `fused_gdr_h`
  - `fused_gdr_fwd`
  - `fused_gdr_bwd`
  - `get_warmup_chunks`
  - `correct_initial_states`
- 验证 CP-enabled forward 行为和高层端到端公开 API 路径：
  - `fused_gdr_fwd` with CP behavior
  - `chunk_gated_delta_rule_fwd`
  - `chunk_gated_delta_rule_bwd`
  - `chunk_gated_delta_rule`
- 扩展 utility 和 CP helper 覆盖：
  - `test_group_reduce.py`: 8 cases
  - `test_cp_warmup.py`: 7 cases
  - `test_cp_correct_h0.py`: 8 cases
- 增加 backend dispatch 框架：
  - production `chunk` backend selector，支持 Hopper 和 Ampere。
  - `ampere` backend package skeleton，未迁移算子显式 stub。
  - `tests/op_accuracy/backend.py` 支持选择待测 backend。
- 复查 shared utility operator：
  - `chunk_local_cumsum` 保持在 `flash_qla.ops.utils`，作为 shared TileLang
    implementation；不需要单独 Ampere package 实现。
  - `group_reduce_vector` 保持在 `flash_qla.ops.utils`，作为 shared TileLang
    implementation；不需要单独 Ampere package 实现。
- 增加 `kkt_solve` 详细算子流程文档：
  - `docs/op-kernels/kkt-solve.md`
  - 覆盖抽象操作、tile 映射、shared-memory size、fragment buffer、执行阶段、
    Hopper/Ampere schedule 差异。
- 增加 `fused_gdr_fwd` Ampere 初版实现：
  - 使用 256 threads、单 shared-memory buffer、按 chunk 串行扫描。
  - 在 kernel 内组合 `A`、`g` mask 和 `beta`，匹配 Hopper forward 语义。
  - 使用元素级 `T.Parallel` load 避免 4D global slice 到 3D shared slice 的
    TileLang lowering 问题。
- 增加 `fused_gdr_fwd` 详细算子流程文档：
  - `docs/op-kernels/fused-gdr-fwd.md`
  - 覆盖抽象操作、tile 映射、shared-memory size、fragment buffer、执行阶段、
    Hopper/Ampere schedule 差异。

进行中：

- 在 Ampere 上验证 shared utility operators。
- 在 Ampere 上验证 `fused_gdr_fwd` 初版实现。

近期 git 上下文：

- `33a09e5 Add op accuracy tests`
- `6c53436 Fix explicit varlen op accuracy inputs`
- `2b19334 Strengthen op accuracy case coverage`
- `9966fa3 Align kkt solve test with raw solve semantics`
- `14d9e28 Expand strong op accuracy coverage`
- `d909bd5 Tighten fused op accuracy checks`
- `11a50da Focus fused h accuracy on hidden states`
- `624d6c0 Expand utility op accuracy cases`

## 算子迁移计划

每个算子都要跟踪 test generation、test calibration、Ampere implementation 和
dependent validation。不要把初始测试文件直接视为 correctness standard，必须先完成该
算子的校准。

| Order | Operator | Scope | 当前状态 | 下一步 |
| --- | --- | --- | --- | --- |
| 1 | `chunk_local_cumsum` | Shared utility | 已生成并校准测试；已复查 shared TileLang 实现 | 在 Ampere 上验证现有 shared 实现 |
| 2 | `group_reduce_vector` | Shared utility | 已生成并校准测试；已复查 shared TileLang 实现 | 在 Ampere 上验证现有 shared 实现 |
| 3 | `kkt_solve` | Forward dependency | Ampere 初版实现已在 sm86/3090 上验证通过 | 作为 `fused_gdr_h` 的 forward dependency 复用 |
| 4 | `fused_gdr_h` | Hidden-state preparation | base `h` 测试已生成并校准 | final-state/CP correction 覆盖保留在 CP-specific tests |
| 5 | `fused_gdr_fwd` without CP | Main forward fused kernel | Ampere 初版实现和算子流程文档已完成 | 用 `FLASH_QLA_OP_BACKEND=ampere` 在 Ampere 上验证 |
| 6 | `fused_gdr_bwd` | Backward fused kernel | 测试已生成并校准 | 在 `fused_gdr_h` 于 Ampere 稳定后迁移 |
| 7 | `get_warmup_chunks` | CP helper | 测试已生成并校准 | 作为 CP helper Ampere target |
| 8 | `correct_initial_states` | CP helper | 测试已生成并校准 | 作为 CP helper Ampere target |
| 9 | `fused_gdr_fwd` with CP | CP-enabled forward path | 已验证 | 在 CP helpers 和 non-CP forward 稳定后迁移 |
| 10 | `chunk_gated_delta_rule_fwd` | Public forward API | 端到端已验证 | Ampere backend selector 完成后重跑 |
| 11 | `chunk_gated_delta_rule_bwd` | Public backward API | 端到端已验证 | Ampere backend selector 完成后重跑 |
| 12 | `chunk_gated_delta_rule` | Public autograd API | 高层 autograd 已验证 | Ampere backend selector 完成后重跑 |

## Stage 1：建立算子级 Accuracy 标准

在写 Ampere kernel 之前，先建立算子级测试套件。

推荐文件布局：

```text
tests/op_accuracy/
├── conftest.py
├── cases.py
├── compare.py
├── backend.py
├── test_cumsum.py
├── test_kkt_solve.py
├── test_fused_gdr_fwd.py
├── test_fused_gdr_h.py
├── test_fused_gdr_bwd.py
├── test_group_reduce.py
├── test_cp_warmup.py
└── test_cp_correct_h0.py
```

### 共享测试工具

`tests/op_accuracy/cases.py` 集中生成 shape。它应覆盖与现有测试相同的场景族：

- 普通 batch 输入。
- 带 `cu_seqlens` 的 flattened varlen 输入。
- `initial_state=None`。
- 存在 `initial_state`。
- grouped head 场景，即 `num_v_heads > num_k_heads`。
- 短序列边界。
- 非 64 倍数的 tail chunk。
- 触发 auto CP 的长序列场景。

开发时使用较小默认矩阵，release validation 使用更大的 product matrix。

`tests/op_accuracy/compare.py` 集中做数值检查：

- absolute max error。
- 相对于 reference max absolute value 的 relative max error。
- 可选 mean absolute error。
- dtype-specific tolerance。
- deterministic seed handling。

端到端测试过去允许输出误差约为 reference max value 的 `2%`。算子级测试应尽可能使用
更严格阈值，并记录哪些算子需要更宽 tolerance。

### 各算子的 Accuracy 标准

#### `chunk_local_cumsum`

生产算子：

- `flash_qla.ops.utils.chunk_local_cumsum`

Reference：

- `tests.ref_gdr.torch_cumsum`

必测场景：

- forward cumsum
- reverse cumsum
- fixed batch
- varlen
- tail chunk

#### `kkt_solve`

生产算子：

- `flash_qla.ops.gated_delta_rule.chunk.hopper.kkt_solve`
- `flash_qla.ops.gated_delta_rule.chunk.ampere.kkt_solve`

Reference chain：

```text
torch_kkt_fwd
  -> torch_solve
```

必测内容：

- 比较最终 solved `A`。
- fixed batch 和 varlen。
- grouped q/k heads vs v heads。
- tail chunk。

这是第一个真正需要 Ampere package 实现的非平凡目标，因为它相对自包含，不依赖完整
forward state transition。

#### `fused_gdr_fwd`

生产算子：

- `flash_qla.ops.gated_delta_rule.chunk.hopper.fused_gdr_fwd`

Reference chain：

```text
torch_w_u_fwd
  -> torch_chunk_gdr_fwd
  -> torch_chunk_o_fwd
```

必测内容：

- output `o`
- 可选 hidden states `h`
- 可选 final state
- 有/无 initial state
- fixed batch 和 varlen
- CP metadata disabled

CP-specific check 初期单独保留。初版 Ampere forward kernel 应先通过 non-CP fixed
和 varlen correctness，再引入 CP。

#### `fused_gdr_h`

生产算子：

- `flash_qla.ops.gated_delta_rule.chunk.hopper.fused_gdr_h`

Reference chain：

```text
torch_w_u_fwd
  -> torch_chunk_gdr_fwd
```

必测内容：

- hidden states `h`
- final state
- final correction buffer 仅在测试 CP 行为时校验
- fixed batch 和 varlen
- 有/无 initial state

该算子是 backward 的依赖，因此必须先于 `fused_gdr_bwd` 验证。

#### `fused_gdr_bwd`

生产算子：

- `flash_qla.ops.gated_delta_rule.chunk.hopper.fused_gdr_bwd`

Reference chain：

```text
torch_chunk_dv_bwd
torch_chunk_gdr_bwd
torch_chunk_dqkwg_bwd
torch_chunk_wy_bwd
```

必测内容：

- `dq`
- `dk`
- `dv`
- `dg`
- `db`
- 可选 `dh0`
- 有/无 `dht`
- fixed batch 和 varlen

该算子应在 `fused_gdr_h` 之后迁移，因为 backward 消费 `h`。

#### `group_reduce_vector`

生产算子：

- `flash_qla.ops.utils.group_reduce_vector`

Reference：

- PyTorch reshape/sum over grouped heads

必测内容：

- `H == Hg`
- `H > Hg`
- 多种 group size
- tail token blocks

#### `get_warmup_chunks`

生产算子：

- `flash_qla.ops.gated_delta_rule.chunk.hopper.get_warmup_chunks`

Reference：

- 对 CP segments 和 heads 的 direct PyTorch loop

必测内容：

- 全部 `ht_mask=True`
- 全部 `ht_mask=False`
- mixed mask
- 没有 decay crossing threshold 的 heads
- 不同 chunk crossing threshold 的 heads

#### `correct_initial_states`

生产算子：

- `flash_qla.ops.gated_delta_rule.chunk.hopper.correct_initial_states`

Reference：

- 使用 `ht_buffer`、`mt_buffer`、`fallback_mask`、`seq_map_r2c` 的 direct
  PyTorch implementation

必测内容：

- `raw_h0=None`
- 存在 `raw_h0`
- 每个 raw sequence 一个 CP segment
- 每个 raw sequence 多个 CP segment
- fallback 和 non-fallback path

## Stage 1 退出标准

Stage 1 完成条件：

- 上述每个算子都有独立 accuracy test 文件。
- tests 不依赖 FLA 作为 reference。
- 每个算子在 shared compare helper 中有明确 tolerance。
- 现有端到端 tests 在 Hopper 上仍通过。
- 每个测试可以通过小型 dispatch layer 选择待测 backend。

backend dispatch layer 应能让同一个测试运行于：

- Hopper implementation
- Ampere implementation
- 可选 pure PyTorch reference，用于 debugging

## Stage 2：添加 Ampere Backend Skeleton

创建与 `hopper` 平行的架构相关模块布局：

```text
flash_qla/ops/gated_delta_rule/chunk/
├── hopper/
└── ampere/
    ├── __init__.py
    ├── cumsum.py              # 仅当 shared utility 不复用时需要
    ├── kkt_solve.py
    ├── fused_fwd.py
    ├── prepare_h.py
    ├── fused_bwd.py
    └── cp_fwd.py
```

把原来硬编码 SM90 的 import gate 改为 backend selector：

```text
sm90      -> hopper backend
sm80/sm86 -> ampere backend
else      -> explicit unsupported error
```

公开 API 保持不变。backend selection 发生在
`flash_qla.ops.gated_delta_rule.chunk` 下。

## Stage 3：逐个迁移算子

推荐顺序：

1. 在 Ampere 上验证 shared `chunk_local_cumsum`。
2. 在 Ampere 上验证 shared `group_reduce_vector`。
3. 实现并验证 Ampere `kkt_solve`。
4. 实现 Ampere `fused_gdr_h`。
5. 实现 Ampere `fused_gdr_fwd` without CP。
6. 实现 Ampere `fused_gdr_bwd`。
7. 实现 Ampere `get_warmup_chunks`。
8. 实现 Ampere `correct_initial_states`。
9. `fused_gdr_fwd` with CP。
10. 端到端 `chunk_gated_delta_rule_fwd`。
11. 端到端 `chunk_gated_delta_rule_bwd`。
12. 高层 autograd `chunk_gated_delta_rule`。

这个顺序从 isolated utilities 过渡到 stateful fused kernels，并把 CP 留到 base
forward/backward path 可靠之后。

每个算子迁移流程：

1. 添加或确认算子级 accuracy test。
2. 添加 Ampere implementation stub。
3. 实现最简单的正确 kernel。
4. 只运行该算子的 accuracy tests。
5. 运行依赖它的高层 tests。
6. 只有在 correctness 稳定后再优化或进入下一个算子。
7. 补充中文算子流程文档，重点记录抽象操作、tile size、shared memory size、
   fragment/register buffer 和 Hopper/Ampere 差异。

## Ampere 实现注意事项

Hopper kernel 使用了 SM90 相关假设和调度模式。迁移到 Ampere 时需要重新评估：

- warpgroup-specialized structure
- TMA-like data movement assumptions
- barrier usage 和 producer/consumer split
- register pressure 和 `set_max_nreg` 选择
- Tensor Core instruction selection
- shared memory layout 和 swizzling
- `block_DV` selection heuristics

不要机械保留 Hopper scheduling pattern。先保持 math 和 API behavior，再选择适合
Ampere 的 schedule。

### `chunk_size=16` 端到端验证状态

`chunk_size` 已经从 isolated op tests 推进到 decomposed public forward/backward API：

- `chunk_local_cumsum`、`kkt_solve`、`fused_gdr_fwd`、`fused_gdr_h`、
  `fused_gdr_bwd` 均已覆盖 `chunk_size in {64, 16}` 的 isolated op path。
- `chunk_gated_delta_rule_fwd` 新增 `chunk_size` 参数，并透传到 cumsum、
  `kkt_solve`、CP preprocess 和 `fused_gdr_fwd`。
- `chunk_gated_delta_rule_bwd` 新增 `chunk_size` 参数，并透传到 `fused_gdr_h`、
  `fused_gdr_bwd` 和 reverse `chunk_local_cumsum(dg)`。
- `tests/test_gdr.py` 新增 `--chunk-sizes`，默认 `64,16`。`chunk_size=64`
  保持 FLA/ref/QLA 对照；`chunk_size=16` 路径跳过 FLA，只比较 ref/QLA。
- 对大形状 `chunk_size=16`，torch reference 会因保存 `h_ref` 和 einsum 中间量占用
  过多显存。`tests/test_gdr.py` 默认在 `T > 8192` 时跳过 torch ref accuracy，
  但仍执行 QLA forward/backward smoke；可通过 `--max-ref-tokens-for-chunk16`
  调整阈值。

当前 Ampere `fused_gdr_bwd` 删除了 Hopper pipeline 遗留的 `dqkv_shared` staging。
shared-memory 估算为：

```text
chunk_size=64: 214,528 bytes = 209.5 KiB
chunk_size=16:  96,640 bytes = 94.375 KiB
```

`chunk_size=64` 仍不适合 sm86/3090 的 backward launch；`chunk_size=16` 已完成算子
功能验证。后续如果要继续压缩 shared memory，应优先分析 `tmp_shared_*`、`h_shared`
和 `tmp_shared_4_1` 的生命周期复用，或引入 value-dimension tiling。

截至当前进度，除 Ampere CP path enable 外，Ampere backend 的 shared utilities、
KKT、non-CP forward、hidden-state preparation、backward 和 decomposed public
forward/backward API 均已支持并完成验证。

#### `chunk_size=16` 适配过程

适配顺序按依赖链从小算子到 public API 推进，避免某个 kernel 单独切到 16 后与
上游生成的 `g/A/h` chunk 契约不一致。

1. 扩展 shared utility 和 reference：
   - `chunk_local_cumsum` 已有 `chunk_size` 参数，测试扩展到 `64/16`。
   - `tests/ref_gdr.py` 中所有依赖 chunk 切分的 helper 统一透传 `chunk_size`，
     包括 `torch_w_u_fwd` 的 `A = pad_and_reshape(..., chunk_size=chunk_size)`、
     backward reference 的 `torch_chunk_dv_bwd`、`torch_chunk_gdr_bwd`、
     `torch_chunk_dqkwg_bwd` 和 reverse `torch_cumsum(dg)`。
2. 扩展 `kkt_solve`：
   - wrapper 从 `chunk_size == 64` 放开到 `{64, 16}`。
   - `chunk_size=16` 使用 `32` threads / 1 warp，避免 TileLang 对 `16 x 16`
     solve tile lowering 时出现 `m_warp * n_warp != num_warps`。
   - 输出契约从 `[B, T, H, 64]` 扩展为 `[B, T, H, chunk_size]`。
3. 扩展 forward 依赖：
   - `fused_gdr_fwd` 和 `fused_gdr_h` wrapper 放开 `{64, 16}`，所有 `A` shape
     改为 `[B, T, H, chunk_size]`。
   - op accuracy tests 不再使用固定 64 的中间量，而是通过
     `fwd_intermediates(inputs, chunk_size)` 生成一致的 `g/a_ref/a_qla/w/u`。
   - `fused_gdr_h` 的 CP correction staging 在 `chunk_size=16` 时不能继续把
     `z_shared_*` 复用到 `a_shared`，因为 `z_fragment_*` 是 `16 x 64` 而
     `a_shared` 只有 `16 x 16`；因此为 16 路径单独保留 `z_shared`。
4. 扩展 backward kernel：
   - `fused_gdr_bwd` wrapper 放开 `{64, 16}`。
   - `chunk_size=16` 使用 `32` threads / 1 warp。原因是 backward 内存在小
     时间维 GEMM，TileLang lowering 会选择 `m_warp=1,n_warp=1`，如果仍使用
     `256` threads / 8 warps 会触发 `m_warp * n_warp must equal num_warps`。
   - 删除顺序化 Ampere path 中不再被读取的 `dqkv_shared`，从 shared memory 中
     省去 `block_S x 128` bf16 staging，使 16 路径降到约 `94.375 KiB`。
5. 接入 public decomposed API：
   - `chunk_gated_delta_rule_fwd` 新增 `chunk_size` 参数，并统一传给
     `chunk_local_cumsum`、`kkt_solve`、CP preprocess 和 `fused_gdr_fwd`。
   - `chunk_gated_delta_rule_bwd` 新增 `chunk_size` 参数，并统一传给
     `fused_gdr_h`、`fused_gdr_bwd` 和 reverse `chunk_local_cumsum(dg)`。
   - CP preprocess 根据 `A.shape[-1]` 推导 chunk size，并继续传给 warmup 和
     `fused_gdr_h`。
6. 调整端到端测试：
   - `tests/test_gdr.py` 新增 `--chunk-sizes`，默认跑 `64,16`。
   - FLA 对照只在 `chunk_size=64` 路径启用；`chunk_size=16` 使用 QLA/ref
     对照。
   - 大形状 `chunk_size=16` 默认跳过 PyTorch reference accuracy，避免
     `h_ref` 和 einsum 中间量造成 OOM，但仍执行 QLA forward/backward smoke。

## 验证命令

Stage 1 之后的预期命令：

```bash
python -m pytest tests/op_accuracy/test_cumsum.py
python -m pytest tests/op_accuracy/test_group_reduce.py
FLASH_QLA_OP_BACKEND=ampere python -m pytest tests/op_accuracy/test_kkt_solve.py
python -m pytest tests/op_accuracy/test_fused_gdr_h.py
python -m pytest tests/op_accuracy/test_fused_gdr_fwd.py
python -m pytest tests/op_accuracy/test_fused_gdr_bwd.py
python -m pytest tests/op_accuracy/test_cp_warmup.py
python -m pytest tests/op_accuracy/test_cp_correct_h0.py
```

预期端到端验证：

```bash
cd tests
FLASH_QLA_OP_BACKEND=ampere python test_gdr.py --set develop --chunk-sizes 64,16
FLASH_QLA_OP_BACKEND=ampere python test_gdr.py --set varlen --num-heads 32 --chunk-sizes 64,16
FLASH_QLA_OP_BACKEND=ampere python test_gdr.py --set product --ref-dtype float32 --num-heads 32 --chunk-sizes 64,16
FLASH_QLA_OP_BACKEND=ampere python test_gdr.py --set develop --chunk-sizes 16 --seqlen 4096
```

## 风险

- 现有 Hopper tests 偏端到端，不能隔离所有 kernel contract。
- CP 行为依赖 heuristic 和 state correction，因此移植前需要 dedicated tests。
- 当前实现假设 `K == V == 128`。Ampere migration tests 已覆盖
  `chunk_size in {64, 16}`，但 production 默认仍保持 64。
- performance optimization 应推迟到每个算子有稳定 accuracy coverage 之后。

## Milestone Checklist

- [x] 添加算子级 shared test case generator。
- [x] 添加 shared numerical comparison helper。
- [x] 添加 utility operators 初始 accuracy test 文件。
- [x] 添加 forward-path kernels 初始 accuracy test 文件。
- [x] 添加 backward-path kernels 初始 accuracy test 文件。
- [x] 添加 CP helper kernels 初始 accuracy test 文件。
- [x] 校准 `chunk_local_cumsum` 算子测试。
- [x] 校准 `group_reduce_vector` 算子测试。
- [x] 校准 `kkt_solve` 算子测试。
- [x] 校准 `fused_gdr_h` 算子测试。
- [x] 校准 `fused_gdr_fwd` without CP 算子测试。
- [x] 校准 `fused_gdr_bwd` 算子测试。
- [x] 校准 `get_warmup_chunks` 算子测试。
- [x] 校准 `correct_initial_states` 算子测试。
- [x] 校准 `fused_gdr_fwd` with CP behavior。
- [x] 验证 `chunk_gated_delta_rule_fwd` 端到端 forward API。
- [x] 验证 `chunk_gated_delta_rule_bwd` 端到端 backward API。
- [x] 验证 `chunk_gated_delta_rule` high-level autograd API。
- [x] 添加 op accuracy tests 的 backend dispatch。
- [x] 添加 Ampere backend package skeleton。
- [x] 添加 backend selector。
- [x] 将 `chunk_local_cumsum` 归类为 shared utility，不需要单独 Ampere 实现。
- [x] 将 `group_reduce_vector` 归类为 shared utility，不需要单独 Ampere 实现。
- [x] 在 Ampere 上验证 shared `chunk_local_cumsum`。
- [x] 在 Ampere 上验证 shared `group_reduce_vector`。
- [x] 实现并验证 Ampere `kkt_solve`。
- [x] 添加 `kkt_solve` 中文算子流程文档。
- [x] 实现 Ampere `fused_gdr_fwd` without CP。
- [x] 验证 Ampere `fused_gdr_fwd` without CP。
- [x] 实现并验证 Ampere `fused_gdr_h`。
- [x] 添加 `fused_gdr_h` 中文算子流程文档。
- [x] 实现并验证 Ampere `fused_gdr_bwd`。
- [x] 实现 Ampere CP helper kernels。
- [ ] 启用 Ampere CP path。
- [x] 通过端到端 forward tests。
- [x] 通过端到端 backward tests。
- [ ] 运行 benchmark 并开始 performance tuning。

codex:
  codex resume 019e771e-86c7-72a1-a100-edcf5314b6fd
