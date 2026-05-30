# `kkt_solve` 算子说明

## 抽象操作

`kkt_solve` 构造 chunk 内的已求解 KKT 张量 `A`，供 GDR 的 fused forward、
hidden-state 和 backward kernel 使用。

对每个逻辑 `(batch, chunk, value_head)` tile，kernel 执行以下操作：

1. 选择对应的 q/k head：`bhg = value_head // (H / Hg)`。
2. 读取一个 `64 x 128` 的 key tile，记为 `Kc`。
3. 构造局部 Gram 矩阵：`G = Kc @ Kc^T`。
4. 使用 beta 做行缩放：`G[i, j] = beta[i] * G[i, j]`。
5. 构造单位下三角矩阵：`L = I + tril(G, diagonal=-1)`。
6. 对固定 `64 x 64` tile 执行下三角求解/求逆式变换。
7. 写回 `A[batch, token, value_head, local_token]`。

生产 forward 路径传入的是原始 `beta`；gate decay 在后续 fused kernel 内处理。
因此该算子求解的是不携带 `g` mask 的 KKT 系统。

需要注意变量名语义：如果把 `torch_kkt_fwd(...)` 产生的 strict-lower KKT 矩阵记为
`S`，则 `kkt_solve` 输出的不是 `S` 本身，而是：

```text
A_out = (I + S)^(-1)
```

其中：

```text
S[i, j] = beta[i] * dot(k[i], k[j])   if i > j
S[i, j] = 0                           if i <= j
```

所以文档和代码中的输出 `A` 已经是 inverse 结果。不要把 `kkt_solve` 的输出再理解为
需要额外计算 `(I + A)^(-1)` 的原始 KKT 矩阵。

## 张量契约

输入：

- `k`: `[B, T, Hg, 128]`，通常为 `bfloat16`。
- `b`: `[B, T, H]`，通常为 `float32`。
- `chunk_size`: 固定为 `64`。
- `cu_seqlens`: 可选的 packed-varlen offset。

输出：

- `A`: `[B, T, H, 64]`，dtype 与 `k` 相同。

head 分组：

- `H` 是 value/state head 数。
- `Hg` 是 q/k head 数。
- 每个 value head 通过 `bhg = bh // (H // Hg)` 映射到一个 q/k head。

## Grid 和 Tile 映射

Ampere kernel 每个 program 负责一个 `(chunk, value_head)`：

```text
grid = num_chunks * H
threads = 128
```

固定 batch 路径：

```text
bc = program_id // H
bh = program_id % H
bb = bc % B
chunk_idx = bc // B
seq_start = 0
seq_end = T
```

varlen 路径：

```text
bc = program_id // H
bh = program_id % H
bb = 0
batch_idx = chunk_indices[bc, 0]
chunk_idx = chunk_indices[bc, 1]
seq_start = cu_seqlens[batch_idx]
seq_end = cu_seqlens[batch_idx + 1]
```

token tile 固定为：

```text
block_S = 64
DK = 128
```

因此主 key tile 是 `64 x 128`，求解后的 KKT tile 是 `64 x 64`。

## 内部 Tile 分解

下三角求解使用固定层级：

- 4 个对角 `16 x 16` block。
- 2 个一级 off-diagonal `16 x 16` 乘法。
- 1 个二级 `32 x 32` 乘法。
- 最后重组成完整 `64 x 64` 下三角 tile。

可以把 `64 x 64` 单位下三角矩阵抽象为：

```text
[ D0  0   0   0  ]
[ O1  D1  0   0  ]
[ O2  O3  D2  0  ]
[ O4  O5  O6  D3 ]
```

kernel 先对每个 `16 x 16` 对角 block 做求解，再组合 off-diagonal block
形成 `32 x 32`，最后形成 `64 x 64`。这样避免了通用动态 triangular solver，
并把实现固定到 `chunk_size == 64` 的专用 tile。

## Shared Memory

Ampere 实现保留 Hopper 数学路径中的 shared-memory tile 结构，但移除了 Hopper
的 producer/consumer staging。

常见配置为 `k.dtype == bfloat16`、`accum_dtype == float32`：

| Buffer | Shape | Dtype | Bytes | 用途 |
| --- | --- | --- | ---: | --- |
| `k_shared` | `64 x 128` | bf16 | 16,384 | `K @ K^T` 使用的 key tile |
| `b_shared` | `64` | fp32 | 256 | 当前 value head 的逐 token beta |
| `a16i_shared` | `4 x 17 x 16` | fp32 | 4,352 | 4 个带 padding 的对角 `16 x 16` block |
| `a16o_shared` | `2 x 17 x 16` | fp32 | 2,176 | 一级 off-diagonal `16 x 16` block |
| `a32i0_shared` | `32 x 32` | fp32 | 4,096 | 第一个 `32 x 32` 对角 block |
| `a32i1_shared` | `32 x 32` | fp32 | 4,096 | 第二个 `32 x 32` 对角 block |
| `a32o_shared` | `32 x 32` | fp32 | 4,096 | 二级 off-diagonal block |
| `a64_shared` | `64 x 64` | bf16 | 8,192 | store 前的最终求解 tile |

bf16 key 场景的 shared memory 总量：

```text
(64 * 128 + 64 * 64) * 2
+ (64 + 4 * 17 * 16 + 2 * 17 * 16 + 3 * 32 * 32) * 4
= 43,648 bytes
= 42.625 KiB
```

如果 `k.dtype == float32`，两个 qkva shared buffer 翻倍，总量变为
`68,224 bytes`，即 `66.625 KiB`。

`a16i_shared` 和 `a16o_shared` 中的 `17` 是 padding stride，用于降低
shared-memory bank conflict。

## Fragment / Register Buffer

逻辑 fragment buffer：

| Fragment | Shape | Dtype | 逻辑字节数 | 用途 |
| --- | --- | --- | ---: | --- |
| `a64_fragment` | `64 x 64` | fp32 | 16,384 | 累积 `K @ K^T` 并构造下三角输入 |
| `a16i_row` | `4 x 16` | fp32 | 256 | `16 x 16` 对角求解中的当前行 |
| `a16i_sum` | `4 x 16` | fp32 | 256 | 对角求解的行更新累加器 |
| `a16o_fragment` | `2 x 16 x 16` | fp32 | 2,048 | 一级 off-diagonal 乘法结果 |
| `a32i_fragment` | `2 x 32 x 32` | fp32 | 8,192 | 两个重构的 `32 x 32` 对角 block |
| `a32o_fragment` | `32 x 32` | fp32 | 4,096 | 二级 off-diagonal 乘法结果 |

这些是 TileLang fragment，编译器会把它们映射到 program 的寄存器和 local
storage，而不是 shared memory。

## 执行流程

1. 读取 `Kc`。
   program 把 `k[bb, left:right, bhg, :]` copy 到 `k_shared`。

2. 读取 `beta`。
   program 把 `b[bb, left:left+64, bh]` copy 到 `b_shared`。tail chunk 中
   超过 `seq_end` 的位置置零。

3. 构造局部 Gram 矩阵。
   `T.gemm_v1(k_shared, k_shared, transpose_B=True)` 在 `a64_fragment` 中生成
   一个 fp32 的 `64 x 64` tile。

4. 应用 beta 并构造单位下三角矩阵。
   行缩放使用 `b_shared[row]`；上三角清零；对角线覆盖为 1。
   此时逻辑上得到 `L = I + S`，其中 `S` 是 strict-lower KKT 矩阵。

5. 切分为 `16 x 16` 和 `32 x 32` 子块。
   对角 block 写入 `a16i_shared`，相邻下三角 block 写入 `a16o_shared`，
   左下 `32 x 32` block 写入 `a32o_shared`。

6. 求解 4 个对角 `16 x 16` block。
   对角循环通过 forward substitution 更新 strict-lower 元素。

7. 组合一级 off-diagonal block。
   两组 `16 x 16` 乘法构造每个 `32 x 32` group 内的左下 block。

8. 组合二级 `32 x 32` block。
   两个 `32 x 32` GEMM 把下半部分和上半部分组合起来。

9. 重构 `64 x 64` 求解 tile。
   对角和 off-diagonal 结果写入 `a64_shared`；右上区域置零。
   重构后的 tile 语义是 `L^(-1) = (I + S)^(-1)`。

10. 写回 `A`。
    完整 chunk 使用 bulk copy。tail chunk 只写 token index 位于 `seq_end`
    内的有效行。

## Hopper 和 Ampere 差异

Hopper 实现使用 producer/consumer schedule：

- 256 threads。
- `K` ready 和 `A` ready 使用 named barrier。
- 使用 `T.set_max_nreg` 给 producer 和 consumer 分配不同寄存器预算。
- load `K`、solve、store `A` 分成不同执行路径。

Ampere 实现保留相同数学 tile 分解，但使用更保守的单阶段 schedule：

- 128 threads。
- 不使用 `T.alloc_barrier`。
- 不使用 `T.set_max_nreg`。
- 单个 program 顺序完成 load `K`、求解 tile、store `A`。

这是 correctness-first 的移植版本。后续如果 profiling 显示单阶段 schedule
性能不足，再增加 Ampere-specific staging。

## 边界处理

固定 batch：

- `num_chunks = B * ceil(T / 64)`。
- tail chunk 中超过 `T` 的 beta 置零，只写有效行。

varlen：

- `prepare_chunk_indices(cu_seqlens, 64)` 把每个 flattened chunk 映射到
  `(raw_batch, local_chunk)`。
- `seq_start` 和 `seq_end` 保证 packed sequence 之间不会互相越界。
- 数据张量仍保持 `B == 1` 的 packed layout。

grouped heads：

- 输出对每个 value/state head `H` 都生成一份。
- key tile 通过 `bhg = bh // (H // Hg)` 从 `Hg` 中选择。
- 多个 value head 可以复用同一个 q/k head tile，但使用不同 beta 向量。

## 验证

op accuracy 测试会把 Ampere 实现与 PyTorch reference decomposition 对比：

```bash
cd /root/FlashQLA
FLASH_QLA_OP_BACKEND=ampere /root/miniconda3/bin/python -m pytest -q tests/op_accuracy/test_kkt_solve.py
```

当前状态：

- 本地静态 Python compile 已通过。
- sm86/3090 上的 CUDA 编译和数值验证已通过。
