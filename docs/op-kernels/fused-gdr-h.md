# `fused_gdr_h` 算子迁移说明

## 抽象操作

`fused_gdr_h` 为 chunked gated delta rule 准备 per-chunk hidden state。它在每个
`(batch_or_segment, value_head)` program 内按 chunk 顺序扫描 sequence，并维护
recurrent state `S`。

对每个 chunk，算子执行以下逻辑：

1. 读取当前 chunk 的 `K/V/A/g/beta`。
2. 在处理当前 chunk 前，把当前 state `S` 写到 `h`，供 backward kernel 重建状态。
3. 计算：
   `X = -beta * (A^T @ K)`。
4. 计算：
   `Y = exp(g_last) * (K @ S) - exp(g_last - g) * V`。
5. 更新 state：
   `S = exp(g_last) * S + X^T @ Y`。
6. 按需写出 final state `ht`。
7. 在 CP warmup 路径中，额外构造 final correction matrix `mt`。

这里的输入 `A` 是 `kkt_solve` 输出的 solved KKT tile，不携带 gate mask；`g` 和
`beta` 在 `fused_gdr_h` 内组合进 `X/Y` 的计算。

## 张量契约

输入：

- `k`: `[B, T, Hg, 128]`
- `v`: `[B, T, H, 128]`
- `a`: `[B, T, H, chunk_size]`
- `g`: `[B, T, H]`，chunk-local cumulative gate
- `b`: `[B, T, H]`，beta
- `initial_state`: 可选 `[real_B, H, 128, 128]`
- `cu_seqlens`: 可选 flattened varlen 或 CP segment offsets
- `num_warmup_chunks`: 可选 `[real_B, H]`，存在时启用 CP warmup path

输出：

- `h`: `[B, num_chunks, H, 128, 128]`，每个 chunk 处理前的 state
- `final_state`: `[real_B, H, 128, 128]`
- `final_correction`: `[real_B, H, 128, 128]`，CP initial-state correction 使用

约束：

- `DK == DV == 128`
- Ampere backend 当前支持 `chunk_size in {64, 16}`。生产路径仍以 `64` 为默认；
  `16` 用于 backward 降 shared-memory 迁移中的 isolated `h/bwd` tests。
- grouped heads 通过 `bhg = bh // (H // Hg)` 将 value/state head 映射到 q/k head

## Grid 和 Tile 映射

Hopper 和当前 Ampere 初版都使用：

```text
grid = batch_size * H
```

program id 映射：

```text
bbh = program_id
bb = bbh // H
bh = bbh % H
bhg = bh // (H // Hg)
```

fixed batch：

```text
batch_idx = bb
seq_start_idx = 0
seq_end_idx = num_tokens
chunk_start_idx = 0
```

varlen：

```text
batch_idx = 0
seq_start_idx = cu_seqlens[bb]
seq_end_idx = cu_seqlens[bb + 1]
chunk_start_idx = chunk_offsets[bb]
```

CP warmup path：

```text
num_iters = num_warmup_chunks[bb, bh]
seq_start_idx = seq_end_idx - num_iters * chunk_size
calc_mt = num_iters >= ceildiv(seq_end_idx - original_seq_start_idx, chunk_size)
```

## 当前 Ampere 初版实现

当前 `flash_qla/ops/gated_delta_rule/chunk/ampere/prepare_h.py` 把 Hopper 的
warp-specialized pipeline 改成单 CTA 顺序 schedule：

- `threads = 256`
- 不使用 `T.alloc_barrier`
- 不使用 `T.set_max_nreg`
- 不使用 `num_stages` ping-pong shared buffer
- 一个 CTA 串行执行 load、store pre-chunk `h`、计算 `X`、计算 `Y`、更新 `S`、
  可选更新 CP correction

对应执行顺序为：

```text
for chunk:
  load K/V/A/g/beta
  h_shared = S
  store h_shared -> h
  X = A^T @ K
  X = -beta * X
  Y = exp(g_last) * (K @ h_shared) - exp(g_last - g) * V
  S = exp(g_last) * S + X^T @ Y
  if CP:
    M_R += X^T @ (K @ M_R)
    M_L += X^T @ (K @ M_L)
```

这个数学顺序与 Hopper base `h` path 对齐：`h` 写出的是当前 chunk 更新前的
state，`Y` 使用的也是更新前的 `S`。

## Shared Memory 估算

当前 Ampere 实现移除了 `num_stages=2`，并显式复用部分 shared memory。代码中保留
逻辑变量名以表达原始算子含义，但这些名字有一部分绑定到同一个物理 shared buffer：

```text
y_shared         = v_shared
g_rev_exp_shared = b_shared
m_shared_R       = h_shared[:, 0 : DK // 2]
m_shared_L       = h_shared[:, 0 : DK // 2]
z_shared_R/L     = a_shared when chunk_size >= 64, otherwise a dedicated
                   (chunk_size, DK // 2) buffer
```

生命周期假设：

- `v_shared` 在 `Y` 写入前已经完成作为原始 `V` 的使用，因此可复用为 `y_shared`。
- `b_shared` 在 `X = -beta * (A^T @ K)` 之后不再需要原始 beta，因此可复用为
  `g_rev_exp_shared`。
- `h_shared` 在 `K @ S` 之后不再需要完整 pre-chunk state，因此其左半部分可复用为
  CP `M` staging buffer。
- 当 `chunk_size >= DK // 2` 时，`a_shared` 在 `X = A^T @ K` 之后不再需要
  solved `A`，因此可复用为 CP `Z` staging buffer。
- 当 `chunk_size == 16` 时，`a_shared` 只有 `16 x 16`，无法容纳
  `z_fragment_*` 的 `16 x 64`，因此需要额外的 `z_shared`。

按 bf16 shared tile、fp32 gate buffer 估算，当前物理 shared allocations 为：

下表先按 `chunk_size == 64` 展开：

| Buffer | Shape | Dtype | Bytes | 用途 |
| --- | --- | --- | ---: | --- |
| `k_shared` | `64 x 128` | bf16 | 16,384 | 当前 chunk 的 K |
| `v_shared` / `y_shared` | `64 x 128` | bf16 | 16,384 | 先保存当前 chunk 的 `V`，随后复用为 `Y` staging |
| `a_shared` / `z_shared_*` | `64 x 64` | bf16 | 8,192 | 先保存 solved `A`，随后复用为 CP `K @ M_*` staging |
| `g_shared` | `64` | fp32 | 256 | cumulative gate |
| `b_shared` / `g_rev_exp_shared` | `64` | fp32 | 256 | 先保存 beta，随后复用为 `exp(g_last - g)` |
| `h_shared` / `m_shared_*` | `128 x 128` | bf16 | 32,768 | 先保存更新前 state，随后左半部分复用为 CP `M_*` staging |
| `x_shared` | `64 x 128` | bf16 | 16,384 | `X` staging |

总量：

```text
90,624 bytes = 88.5 KiB
```

如果 `chunk_size == 16`，同一 shared buffer 集合的估算为：

| Buffer | Shape | Dtype | Bytes |
| --- | --- | --- | ---: |
| `k_shared` | `16 x 128` | bf16 | 4,096 |
| `v_shared` / `y_shared` | `16 x 128` | bf16 | 4,096 |
| `a_shared` | `16 x 16` | bf16 | 512 |
| `z_shared_*` | `16 x 64` | bf16 | 2,048 |
| `g_shared` | `16` | fp32 | 64 |
| `b_shared` / `g_rev_exp_shared` | `16` | fp32 | 64 |
| `h_shared` / `m_shared_*` | `128 x 128` | bf16 | 32,768 |
| `x_shared` | `16 x 128` | bf16 | 4,096 |

总量：

```text
47,744 bytes = 46.625 KiB
```

这个 shared memory footprint 相比未复用版本明显下降，理论上更接近
Ampere/sm86 可接受范围。这里仍需以 3090 上的 TileLang/CUDA 编译和 launch 结果为准，
因为实际可用 dynamic shared memory 上限还受编译属性、driver 设置和 TileLang lowering
影响。

相比之下，Hopper 原实现使用双 buffer 后 shared memory 约为：

```text
197,888 bytes = 193.25 KiB
```

未做复用的 Ampere 初版 shared memory 约为：

```text
156,416 bytes = 152.75 KiB
```

当前复用后比未复用版本减少：

```text
65,792 bytes = 64.25 KiB
```

## Fragment / Register Buffer

当前 Ampere 初版把 Hopper 中三个 consumer warp-group 的 fragment 合并到同一 CTA
作用域：

| Fragment | Shape | Dtype | 逻辑字节数 | 用途 |
| --- | --- | --- | ---: | --- |
| `h_fragment` | `128 x 128` | fp32 | 65,536 | recurrent state `S` |
| `x_fragment` | `64 x 128` | fp32 | 32,768 | `X = -beta * A^T @ K` |
| `y_fragment` | `64 x 128` | fp32 | 32,768 | `Y` |
| `m_fragment_L` | `128 x 64` | fp32 | 32,768 | CP correction left half |
| `m_fragment_R` | `128 x 64` | fp32 | 32,768 | CP correction right half |
| `z_fragment_L` | `64 x 64` | fp32 | 16,384 | `K @ M_L` |
| `z_fragment_R` | `64 x 64` | fp32 | 16,384 | `K @ M_R` |

Hopper 通过 `tx < 128`、`tx < 256`、`tx < 384` 把 `S/X/Y` consumer 分到不同
warp-group，并用 `T.set_max_nreg` 控制每组寄存器预算。当前 Ampere 初版没有拆分
这些 fragment，也没有按 `block_DV` 切分 state，因此寄存器和 local memory 压力都
明显高于已有的 Ampere `fused_gdr_fwd` 实现。

## Hopper 和 Ampere 差异

Hopper 原实现：

- `threads = 512`
- 3 个 consumer groups：
  - `S` group 维护 `h_fragment` 并更新 state
  - `X` group 计算 `X = -beta * A^T @ K`
  - `Y` group 计算 `Y = exp(g_last) * K @ S - exp(g_last - g) * V`
- producer groups 分别加载 `K`、`V/A`、`g/beta`
- store group 写出 pre-chunk `h`
- 使用 `data_is_ready` / `data_is_free` 和 `bar_0..bar_3`
- 使用 `num_stages=2` ping-pong shared buffer
- 使用 `T.set_max_nreg` 给不同 warp-group 分配寄存器

当前 Ampere 初版：

- `threads = 256`
- 单 CTA 顺序执行全部阶段
- 使用 `T.sync_threads()` 做 CTA 内同步
- shared buffer 从双 buffer 降为单 buffer
- 保留完整 `DK x DV` state tile，没有按 value dimension 切分
- base `h` 数学顺序对齐 Hopper
- CP correction 数学顺序与 Hopper 等价，但尚未独立验证

## 静态审查结论

当前实现的 base `h` 语义看起来没有明显数学错位：

- `h` 写出发生在当前 chunk 更新 `S` 之前。
- `Y` 使用 `h_shared`，即更新前的 `S`。
- `S` 更新公式保持为 `exp(g_last) * S + X^T @ Y`。
- grouped head 映射、varlen offset 和 `initial_state` wrapper 行为保持与 Hopper 一致。

但当前实现存在两个迁移阻塞点：

1. shared memory 约 `152.75 KiB`，很可能超过 sm86/3090 单 CTA 上限。
2. 所有 large fragments 合并到同一 CTA scope，寄存器/local memory 压力很高，不能只靠
   `threads=256` 认定它适配 Ampere。

此外还继承了 Hopper 的 tail 行为：

- `K/V/A` 使用整块 `T.copy`。
- tail chunk 只对 `g/beta` 做显式越界处理。

这与 Hopper 原代码一致，但对 Ampere 迁移不是理想状态。已有 op accuracy cases 覆盖
tail 和 varlen tail，因此必须在 Ampere 上实际验证该路径。

## 建议迁移方向

建议不要把当前初版直接视为可用 Ampere kernel。更稳妥的下一步是先把 non-CP base
`h` path 拆成 Ampere 可承受的 tile：

1. 参考 Ampere `fused_gdr_fwd`，引入 `block_DV in {32, 64}`。
2. grid 从 `(batch_or_segment, H)` 扩展为 `(batch_or_segment, H, value_dim_tile)`。
3. `h_shared`、`y_shared`、`h_fragment` 按 `block_DV` 切分。
4. non-CP 路径不分配 `m/z` correction buffers。
5. 先只验证 `tests/op_accuracy/test_fused_gdr_h.py` 的 base `h` 输出。
6. base `h` 稳定后，再单独设计 CP correction kernel 或 CP-specific branch。

推荐验证命令：

```bash
cd /root/FlashQLA
FLASH_QLA_OP_BACKEND=ampere /root/miniconda3/bin/python -m pytest -q tests/op_accuracy/test_fused_gdr_h.py
```
