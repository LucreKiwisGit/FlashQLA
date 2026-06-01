# `fused_gdr_fwd` 算子说明

## 抽象操作

`fused_gdr_fwd` 是 chunked gated delta rule 的主 forward fused kernel。它以
`chunk_size` 为基本时间块，在每个 `(batch/segment, value_head, value_dim_tile)`
program 内串行扫描该 sequence 的所有 chunks，并维护一个 recurrent state `S`。

对每个 chunk，kernel 完成以下抽象操作：

1. 读取当前 chunk 的 `Q/K/V/A/g/beta`。
2. 使用当前 state `S` 计算 `U = K @ S`。
3. 计算 delta-rule value 残差：
   `W = V - exp(g) * U`。
4. 在 kernel 内根据 cumulative gate 构造 chunk-local decay matrix：
   `G[i, j] = exp(g_i - g_j)`，仅保留下三角。
5. 将不携带 gate mask 的 `A` 转成实际 forward 使用的：
   `Ag = G * A * beta_j`。
6. 计算 `Vd = Ag @ W`，以及 state update 使用的
   `Vn = exp(g_last - g) * Vd`。
7. 计算输出：
   `O = scale * exp(g) * (Q @ S) + scale * (G * (Q @ K^T)) @ Vd`。
8. 更新 state：
   `S = exp(g_last) * S + K^T @ Vn`。
9. 按需写出当前 chunk 处理前的 hidden state `h`，以及最后的 final state。

这里的输入 `a` 是 `kkt_solve` 的输出，即 `(I + S_kkt)^(-1)`，不携带 `g`
mask。`g` mask 和 `beta` 是在本 fused kernel 内通过 `Ag = G * A * beta_j`
组合进去的。

## 张量契约

输入：

- `q`: `[B, T, Hg, 128]`
- `k`: `[B, T, Hg, 128]`
- `v`: `[B, T, H, 128]`
- `a`: `[B, T, H, chunk_size]`
- `g`: `[B, T, H]`，chunk-local cumulative gate
- `b`: `[B, T, H]`，beta
- `initial_state`: 可选 `[real_B, H, 128, 128]`
- `cu_seqlens`: 可选 varlen 或 CP offsets
- `cp_seq_map`: 可选 CP segment 到 raw sequence 的映射
- `raw_cu_seqlens`: 可选 CP raw sequence offsets

输出：

- `o`: `[B, T, H, 128]`，可选
- `h`: `[B, num_chunks, H, 128, 128]`，可选
- `final_state`: `[real_B, H, 128, 128]` 或 CP raw batch shape，可选

约束：

- `DK == DV == 128`
- Ampere backend 当前支持 `chunk_size in {64, 16}`。生产路径仍以 `64` 为默认；
  `16` 用于 backward 降 shared-memory 迁移中的 isolated forward/h/bwd tests。
- `H` 可以大于 `Hg`，通过 `bhg = bh // (H // Hg)` 将 value/state head 映射到
  q/k head。

## Grid 和 Tile 映射

当前 Ampere 实现每个 program 负责一个 sequence segment、一个 value/state head、
一个 value-dimension tile：

```text
grid = ceil(DV / block_DV) * batch_size * H
threads = 256 if chunk_size == 64 else 32
```

program id 映射：

```text
bbhv = program_id
bbh = bbhv // ceil(DV / block_DV)
bv = bbhv % ceil(DV / block_DV)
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

tile 参数：

```text
block_S = chunk_size
DK = 128
block_DV in {32, 64, 128}
```

`block_DV` 由 wrapper 根据 `real_batch_size * H` 和 GPU SM 数选择，用于在并行度不足时拆分 value dimension。

## Shared Memory

当前 Ampere 实现使用单 buffer，不再保留 Hopper 的 ping-pong 双 buffer。以下按
`q/k/v/a/h/o` 为 bf16、`accum_dtype` 为 fp32 估算。

下表先按 `chunk_size == 64` 展开：

| Buffer | Shape | Dtype | block_DV=128 | block_DV=64 | block_DV=32 | 用途 |
| --- | --- | --- | ---: | ---: | ---: | --- |
| `q_shared` | `64 x 128` | bf16 | 16,384 | 16,384 | 16,384 | 当前 chunk 的 Q |
| `k_shared` | `64 x 128` | bf16 | 16,384 | 16,384 | 16,384 | 当前 chunk 的 K |
| `v_shared` | `64 x block_DV` | bf16 | 16,384 | 8,192 | 4,096 | 当前 chunk 的 V，随后复用为 `W` |
| `a_shared` | `64 x 64` | bf16 | 8,192 | 8,192 | 8,192 | 当前 chunk 的 `A`，随后复用为 `Ag` |
| `g_shared` | `64` | fp32 | 256 | 256 | 256 | cumulative gate |
| `b_shared` | `64` | fp32 | 256 | 256 | 256 | beta |
| `h_shared` | `128 x block_DV` | bf16 | 32,768 | 16,384 | 8,192 | 当前 state `S` 的 shared staging |
| `vd_shared` | `64 x block_DV` | bf16 | 16,384 | 8,192 | 4,096 | `Vd = Ag @ W` |
| `vn_shared` | `64 x block_DV` | bf16 | 16,384 | 8,192 | 4,096 | `Vn = exp(g_last - g) * Vd` |
| `p_shared` | `64 x 64` | bf16 | 8,192 | 8,192 | 8,192 | `scale * G * (Q @ K^T)` staging |
| `g_exp_shared` | `64` | fp32 | 256 | 256 | 256 | `exp(g)` |
| `g_rev_exp_shared` | `64` | fp32 | 256 | 256 | 256 | `exp(g_last - g)` |

shared memory 总量估算：

```text
固定部分:
q_shared + k_shared + a_shared + g_shared + b_shared
+ p_shared + g_exp_shared + g_rev_exp_shared
= 50,176 bytes

与 block_DV 相关部分:
v_shared + h_shared + vd_shared + vn_shared
= 640 * block_DV bytes

block_DV=128: 132,096 bytes，约 129.00 KiB
block_DV=64 :  91,136 bytes，约  89.00 KiB
block_DV=32 :  70,656 bytes，约  69.00 KiB
```

如果 `chunk_size == 16`，同一 shared buffer 集合的估算为：

```text
固定部分:
q_shared + k_shared + a_shared + g_shared + b_shared
+ p_shared + g_exp_shared + g_rev_exp_shared
= 9,408 bytes

与 block_DV 相关部分:
v_shared + h_shared + vd_shared + vn_shared
= 320 * block_DV bytes

block_DV=128: 50,368 bytes，约 49.19 KiB
block_DV=64 : 29,888 bytes，约 29.19 KiB
block_DV=32 : 19,648 bytes，约 19.19 KiB
```

相比 Hopper 双 buffer 版本，这个实现显著降低了 shared memory footprint。对
3090/sm86 更现实的配置通常是 `block_DV=32` 或 `64`。

## Fragment / Register Buffer

主要 fragment：

| Fragment | Shape | Dtype | 逻辑字节数 (`block_DV=128`) | 用途 |
| --- | --- | --- | ---: | --- |
| `h_fragment` | `128 x block_DV` | fp32 | 65,536 | program 私有 recurrent state |
| `o_fragment` | `block_S x block_DV` | fp32 | 32,768 | 当前 chunk 输出累加 |
| `v_fragment` | `block_S x block_DV` | fp32 | 32,768 | `Vd` / `Vn` 计算中间量 |
| `u_fragment` | `block_S x block_DV` | fp32 | 32,768 | `U = K @ S` 和 `W = V - exp(g) * U` |
| `p_fragment` | `block_S x block_S` | fp32 | 16,384 | `P = Q @ K^T` |
| `a_fragment` | `block_S x block_S` | fp32 | 16,384 | `Ag = G * A * beta` |
| `g_fragment` | `block_S x block_S` | fp32 | 16,384 | chunk 内 gate decay matrix |
| `g_last_local` | `1` | fp32 | 4 | 当前 chunk 的 `exp(g_last)` |

这些是 TileLang fragment/local buffer，主要映射到寄存器或 local storage。实际寄存器压力会随
`block_DV` 增大而显著上升。

## 执行流程

### 1. 初始化 recurrent state

如果 `initial_state` 存在：

```text
h_fragment = h0[bb, bh, :, bv * block_DV : (bv + 1) * block_DV]
```

否则清零 `h_fragment`。`h_fragment` 是当前 program 维护的 state `S`。

### 2. 串行扫描 chunks

kernel 使用：

```text
for i_s in T.serial(num_iters):
```

按 sequence 内 chunk 顺序处理。当前实现没有 Hopper 的 producer/consumer pipeline，
也没有双 buffer。

### 3. 读取当前 chunk

使用 `T.Parallel` 元素级协作读取：

- `q_shared[j_s, j_d]`
- `k_shared[j_s, j_d]`
- `v_shared[j_s, j_v]`
- `a_shared[j_s, j_t]`
- `g_shared[j_s]`
- `b_shared[j_s]`

tail chunk 处理：

- 超出 `seq_end_idx` 的 `Q/K/V/A` 置零。
- 超出 `seq_end_idx` 的 `beta` 置零。
- 超出 `seq_end_idx` 的 `g` 使用最后一个有效 token 的 `g`，保持 Hopper tail convention。

读取完成后使用 `T.sync_threads()` 保证 shared 数据可见。

### 4. 预计算 gate exponential

```text
g_exp[j] = exp(g[j])
g_rev_exp[j] = exp(g_last - g[j])
```

tail 位置的 `g_rev_exp` 置零。

### 5. 暂存并可选写出 pre-chunk state

当前 state `h_fragment` copy 到 `h_shared`。如果 `store_h=True`，则将 `h_shared`
写到输出 `h[batch, chunk, head, :, value_tile]`。

注意：这里写出的 `h` 是处理当前 chunk 前的 state，因此它是 backward 重建所需的
per-chunk hidden state。

### 6. 计算 value residual

```text
U = K @ S
W = V - exp(g) * U
```

`W` 写回复用 `v_shared`。

### 7. 计算 attention score 和 gated solve tile

先计算：

```text
P = Q @ K^T
```

再构造 chunk 内 gate decay：

```text
G[i, j] = exp(g[i] - g[j]) if i >= j else 0
```

然后组合：

```text
Ag[i, j] = A[i, j] * G[i, j] * beta[j]
```

`Ag` 写回复用 `a_shared`。

### 8. 计算 delta-rule value update

```text
Vd = Ag @ W
Vn = exp(g_last - g) * Vd
```

其中 `Vd` 写入 `vd_shared`，`Vn` 写入 `vn_shared`。

### 9. 计算输出

输出分两部分：

```text
O_state = scale * exp(g) * (Q @ S)
O_local = scale * (G * P) @ Vd
O = O_state + O_local
```

其中 `G * P` 会写入 `p_shared` 后参与 GEMM。若 `store_o=True`，只写回有效 token。

### 10. 更新 state

```text
S = exp(g_last) * S + K^T @ Vn
```

更新后的 state 留在 `h_fragment`，供下一个 chunk 使用。

### 11. 写 final state

所有 chunks 处理完成后，如果 `need_store_final_state=True`，写回：

```text
ht[raw_batch_idx, bh, :, value_tile] = h_fragment
```

CP 路径通过 `cp_seq_map` 和 `raw_cu_seqlens` 判断当前 segment 是否需要写最终 state。

## Hopper 和 Ampere 差异

Hopper 版本：

- 512 threads。
- 使用 producer/consumer 分工。
- 使用双 buffer `2 x block_S x ...`。
- 通过 `T.alloc_barrier` 组织 load、state update、value update、output、store 的流水。
- 使用 `T.set_max_nreg` 给不同 consumer/producer 线程组分配不同寄存器预算。

当前 Ampere 版本：

- 256 threads。
- `chunk_size == 16` 时使用 32 threads / 1 warp，避免小 `16 x 16` GEMM tile 在
  TileLang lowering 中被按 4 warps 分解。
- 单 buffer。
- 单 program 内按 chunk 串行执行完整 forward 流程。
- 使用 `T.sync_threads()` 做阶段同步。
- 保留 `T.use_swizzle(10)`。
- 使用元素级 `T.Parallel` load 避免 4D global slice 到 3D shared slice 的 lowering 问题。
- 不再有 Hopper 的 producer/consumer barrier pipeline。

这是一版 correctness-first 的 Ampere 实现。它牺牲 Hopper pipeline overlap，换取更低 shared
memory footprint 和更简单的 TVM lowering 形态。

## 验证

推荐先跑 non-CP op accuracy：

```bash
cd /root/FlashQLA
FLASH_QLA_OP_BACKEND=ampere /root/miniconda3/bin/python -m pytest -q tests/op_accuracy/test_fused_gdr_fwd.py
```

当前状态：

- 已完成当前 Ampere 实现文档同步。
- 本地静态 Python compile 已通过。
- `chunk_size == 64` CUDA 编译和数值验证等待在 Ampere 机器上执行。
- `chunk_size == 16` 已完成 isolated op accuracy 覆盖，等待 Ampere 机器验证。
