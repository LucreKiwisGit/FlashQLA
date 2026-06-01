# `fused_gdr_bwd` 算子迁移说明

## 抽象操作

`fused_gdr_bwd` 是 chunked gated delta rule 的 fused backward kernel。它消费
forward 保存的 `Q/K/V/A/g/beta/h`、输出梯度 `do` 和可选 final-state 梯度 `dht`，
在每个 `(batch_or_segment, value_head)` program 内按 chunk 逆序扫描 sequence，
并生成：

- `dq`
- `dk`
- `dv`
- `dg`
- `db`
- 可选 `dh0`

当前实现返回的 raw `dq/dk` 位于 value/state head 空间 `[B, T, H, K]`。高层
backward wrapper 在 `H > Hg` 的 grouped-head 场景下再把它们 reduce 到 q/k head
空间 `[B, T, Hg, K]`。

## 张量契约

输入：

- `q`: `[B, T, Hg, 128]`
- `k`: `[B, T, Hg, 128]`
- `v`: `[B, T, H, 128]`
- `a`: `[B, T, H, chunk_size]`，`kkt_solve` 输出的 solved KKT tile
- `g`: `[B, T, H]`，chunk-local cumulative gate
- `b`: `[B, T, H]`，beta
- `do`: `[B, T, H, 128]`
- `dht`: 可选 `[real_B, H, 128, 128]`
- `h`: `[B, num_chunks, H, 128, 128]`，`fused_gdr_h` 或 forward path 保存的
  pre-chunk hidden states
- `cu_seqlens`: 可选 flattened varlen offsets

输出：

- `dq`: `[B, T, H, 128]`
- `dk`: `[B, T, H, 128]`
- `dv`: `[B, T, H, 128]`
- `dg`: `[B, T, H]`
- `db`: `[B, T, H]`
- `dh0`: 可选 `[real_B, H, 128, 128]`

约束：

- `DK == DV == 128`
- Ampere backend 当前支持 `chunk_size in {64, 16}`。生产路径仍以 `64` 为默认；
  `16` 用于降低 backward shared-memory footprint 的 isolated op tests。
- 当前算子级测试只覆盖 `H == Hg` 的 no-group cases；grouped-head reduce 由高层
  backward wrapper 负责。

## Grid 和 Tile 映射

当前 Ampere 初版和 Hopper 原实现一样，每个 program 负责一个 sequence segment 和
一个 value/state head：

```text
grid = batch_size * H
threads = 256 if chunk_size == 64 else 32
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

chunk 逆序扫描：

```text
num_iters = ceildiv(seq_end_idx - seq_start_idx, chunk_size)
for i_s in range(num_iters):
    chunk_idx = num_iters - i_s - 1
    left = seq_start_idx + chunk_idx * chunk_size
    right = left + chunk_size
```

## 当前 Ampere 初版实现

当前 `flash_qla/ops/gated_delta_rule/chunk/ampere/fused_bwd.py` 保留了 Hopper
backward 的主要数学分解和中间变量名，但移除了 Hopper-only 执行模型：

- `threads` 从 Hopper 的 `512` 改为 Ampere `256`；`chunk_size == 16` 时使用
  `32` threads / 1 warp，以匹配小时间块 GEMM 的 TileLang warp layout
- 移除 `T.alloc_barrier`
- 移除 `T.get_thread_binding()` 分支
- 移除 `T.set_max_nreg`
- 不再使用 producer/consumer warp groups
- 不再跨 group pipeline handoff；每个 chunk 在一个 CTA 内严格按顺序执行并立即写回

当前每个 chunk 的逻辑阶段如下。

### 1. 读取当前 chunk

读取或填零：

- `q_shared`
- `k_shared`
- `v_shared`
- `a_shared`
- `do_shared`
- `g_shared`
- `b_shared`
- 当前 chunk 的 pre-chunk state `h_shared`

tail chunk 中，超出 `seq_end_idx` 的 `Q/K/V/A/do/beta` 置零，`g` 使用最后一个有效
token 的 `g`，与 forward/Hopper tail convention 对齐。

### 2. 构造 gate 和 score 中间量

```text
g_exp[j]     = exp(g[j])
g_rev_exp[j] = exp(g_last - g[j])
P            = Q @ K^T
G[i, j]      = exp(g[i] - g[j]) if i >= j else 0
Pg           = scale * P * G
Ag           = G * A * beta_j
```

### 3. value/state 反传分支

从 incoming state gradient `dSt` 开始：

```text
dS0 = exp(g_last) * dSt
dV' = K @ dSt
dV' = exp(g_last - g) * dV'
dV' += Pg^T @ dO
dV = Ag^T @ dV'
dVg = -exp(g) * dV
```

并累积：

```text
dg += sum(dVg * U)
dS += K^T @ dVg
```

其中：

```text
U = K @ S0
W = V - exp(g) * U
V' = Ag @ W
```

### 4. score/query/key 反传分支

```text
dPg = dO @ V'^T
dP  = scale * G * dPg
dQ  = scale * exp(g) * (dO @ S0^T)
dQ += dP @ K
dK += dP^T @ Q
```

同时通过 `Q * dQ`、`P * dPg`、`dV'` 相关项累积 `dg`。

### 5. solved KKT / beta 分支

```text
dAg = dV' @ W^T
dAb = G * dAg
db  = sum((dAb * A)^T)
dAr = dAb * beta
dA  = -A^T @ dAr @ A^T
```

再使用 `K @ K^T` 把 `dA` 贡献回 `db` 和 `dk`：

```text
At  = K @ K^T
db += sum(dA * At)
dAs = beta_i * dA + (beta_i * dA)^T
dK += dAs @ K
```

### 6. 写回和跨 chunk state gradient

当前 Ampere 初版在每个 chunk 内完成后立即写回：

- `dq`
- `dk`
- `dv`
- `dg`
- `db`

然后把更新后的 `dh_fragment` 保存到 `tmp_shared_4_1`，供下一个更早 chunk 使用。

如果 `use_dht=True`，扫描结束后写出：

```text
dh0 = dh_fragment
```

如果没有传入 `dht`，wrapper 返回 `dh0=None`。

## Shared Memory 估算

当前 Ampere 初版保留 Hopper backward 的完整 shared-memory set，没有像
`fused_gdr_h` 那样做显式复用。按 `q/k/v/a/h/do` 为 bf16、gate 和 scalar shared 为
fp32 估算：

下表先按 `chunk_size == 64` 展开：

| Buffer | Shape | Dtype | Bytes | 用途 |
| --- | --- | --- | ---: | --- |
| `do_shared` | `64 x 128` | bf16 | 16,384 | 当前 chunk 的 `do` |
| `q_shared` | `64 x 128` | bf16 | 16,384 | 当前 chunk 的 Q |
| `k_shared` | `64 x 128` | bf16 | 16,384 | 当前 chunk 的 K |
| `v_shared` | `64 x 128` | bf16 | 16,384 | 当前 chunk 的 V |
| `a_shared` | `64 x 64` | bf16 | 8,192 | solved KKT tile |
| `h_shared` | `128 x 128` | bf16 | 32,768 | pre-chunk state `S0` |
| `g_shared` | `64` | fp32 | 256 | cumulative gate |
| `g_exp_shared` | `64` | fp32 | 256 | `exp(g)` |
| `g_rev_exp_shared` | `64` | fp32 | 256 | `exp(g_last - g)` |
| `b_shared` | `64` | fp32 | 256 | beta |
| `dg_shared` | `64` | fp32 | 256 | `dg` staging |
| `db_shared` | `64` | fp32 | 256 | `db` staging |
| `tmp_shared_1_1` | `64 x 64` | bf16 | 8,192 | `Pg` / `dP` / temporary matrix |
| `tmp_shared_1_2` | `64 x 64` | bf16 | 8,192 | `Ag` / `dAr` / `dAs` |
| `tmp_shared_1_3` | `64 x 64` | bf16 | 8,192 | `dAb * A` temporary |
| `tmp_shared_2_1` | `64 x 128` | bf16 | 16,384 | `dV'` / `V'` / `Q` staging |
| `tmp_shared_2_2` | `64 x 128` | bf16 | 16,384 | `W` / `K` staging |
| `tmp_shared_2_3` | `64 x 128` | bf16 | 16,384 | `U` / `dVg` / `dOg` staging |
| `tmp_shared_4_1` | `128 x 128` | bf16 | 32,768 | incoming state gradient staging |

总量：

```text
214,528 bytes = 209.5 KiB
```

如果 `chunk_size == 16`，同一 shared buffer 集合随 `block_S` 缩小后的估算为：

| Buffer | Shape | Dtype | Bytes |
| --- | --- | --- | ---: |
| `do_shared` | `16 x 128` | bf16 | 4,096 |
| `q_shared` | `16 x 128` | bf16 | 4,096 |
| `k_shared` | `16 x 128` | bf16 | 4,096 |
| `v_shared` | `16 x 128` | bf16 | 4,096 |
| `a_shared` | `16 x 16` | bf16 | 512 |
| `h_shared` | `128 x 128` | bf16 | 32,768 |
| `g_shared` | `16` | fp32 | 64 |
| `g_exp_shared` | `16` | fp32 | 64 |
| `g_rev_exp_shared` | `16` | fp32 | 64 |
| `b_shared` | `16` | fp32 | 64 |
| `dg_shared` | `16` | fp32 | 64 |
| `db_shared` | `16` | fp32 | 64 |
| `tmp_shared_1_1` | `16 x 16` | bf16 | 512 |
| `tmp_shared_1_2` | `16 x 16` | bf16 | 512 |
| `tmp_shared_1_3` | `16 x 16` | bf16 | 512 |
| `tmp_shared_2_1` | `16 x 128` | bf16 | 4,096 |
| `tmp_shared_2_2` | `16 x 128` | bf16 | 4,096 |
| `tmp_shared_2_3` | `16 x 128` | bf16 | 4,096 |
| `tmp_shared_4_1` | `128 x 128` | bf16 | 32,768 |

总量：

```text
96,640 bytes = 94.375 KiB
```

`chunk_size == 64` 仍明显超过常见 Ampere/sm86 单 CTA shared memory 上限；
`chunk_size == 16` 主要是为了把 footprint 降到 3090 可能可 launch 的区间。
实际能否编译和 launch 仍受 TileLang lowering、driver shared-memory 属性和寄存器/
local memory 压力影响。

## Fragment / Register Buffer

当前 Ampere 初版把 Hopper 的 `CONSUMER_K`、`CONSUMER_A`、`CONSUMER_S` 三类
fragment 合并到一个 CTA scope：

| Fragment | Shape | Dtype | 逻辑字节数 | 用途 |
| --- | --- | --- | ---: | --- |
| `dk_fragment` | `64 x 128` | fp32 | 32,768 | `dk` 累加 |
| `dv_fragment` | `64 x 128` | fp32 | 32,768 | `dv` / `dV'` |
| `odot_fragment_1` | `64 x 128` | fp32 | 32,768 | K/value 分支 dot temporary |
| `mask_fragment` | `64 x 64` | fp32 | 16,384 | gate decay mask `G` |
| `p_fragment` | `64 x 64` | fp32 | 16,384 | `P` / `Pg` temporary |
| `a_fragment` | `64 x 64` | fp32 | 16,384 | `A` / KKT temporary |
| `dp_fragment` | `64 x 64` | fp32 | 16,384 | `dP` / `dPg` |
| `da_fragment` | `64 x 64` | fp32 | 16,384 | `dA` / `dAg` |
| `u_fragment` | `64 x 128` | fp32 | 32,768 | `U` / `W` / `V'` |
| `dq_fragment` | `64 x 128` | fp32 | 32,768 | `dq` 累加 |
| `odot_fragment_2` | `64 x 128` | fp32 | 32,768 | Q branch dot temporary |
| `dh_fragment` | `128 x 128` | fp32 | 65,536 | state gradient |
| `reduce_fragment` | `128 x 2` | fp32 | 1,024 | `dg_last` reduction |

这些是逻辑大小，实际会映射到寄存器和 local memory。因为 Hopper 原实现用
`T.set_max_nreg` 给不同 warp-group 分配寄存器预算，当前单 CTA scope 合并后有明显
spill/编译风险。

## Hopper 和 Ampere 差异

Hopper 原实现：

- `threads = 512`
- 使用 `tx` 把 CTA 切成 producer、`CONSUMER_K`、`CONSUMER_A`、`CONSUMER_S`
  和 store groups
- 使用 `bar_00` 到 `bar_15` 编排 16 个 pipeline 阶段
- 使用 `T.set_max_nreg` 控制每个 group 的寄存器预算
- 先 prefetch 最后一个 chunk，再由 producer groups 提前加载前一个 chunk
- `dqkv_shared` 作为跨 group store handoff

当前 Ampere 初版：

- `threads = 256 if chunk_size == 64 else 32`
- 单 CTA 顺序执行完整 backward 逻辑
- 每个 chunk 内显式 load，然后依次完成原来 00-15 阶段的数学操作
- 不使用 named barrier，不使用 warp-group producer/consumer
- 每个 chunk 的 `dq/dk/dv/dg/db` 在 chunk 内完成后立即写回
- 保留 Hopper 的大多数 shared buffers 和 fragment 分解

## 静态审查结论

当前实现的数学阶段大体按 Hopper barrier 顺序串行化，主要语义路径可以对应回原实现：

- 逆序扫描 chunk。
- `h_shared` 是当前 chunk 的 pre-chunk state。
- `dh_fragment` 是跨 chunk 传播的 state gradient。
- `G`、`Pg`、`Ag`、`W`、`V'`、`dP`、`dA` 等中间量保留原 Hopper 命名和用途。
- tail chunk 对有效 token 做显式 store guard。

但有几个必须实测或继续收敛的风险：

1. `chunk_size == 64` shared memory 约 `209.5 KiB`，很可能无法在 sm86/3090 上
   launch；`chunk_size == 16` 降到约 `94.375 KiB`，但仍需实测确认。
2. large fragments 合并到一个 CTA scope，寄存器/local memory 压力很高。
3. 当前算子 accuracy test 只覆盖 `H == Hg`，grouped-head 端到端 reduce 路径还需要
   在 public backward API 层验证。
4. `dqkv_shared` 作为 Hopper pipeline handoff 的遗留 staging 已删除；后续还可以继续
   按生命周期复用其它 `tmp_shared_*` 来降低 shared memory。
5. wrapper docstring 仍写着 “Hopper fused backward kernel”，应在代码定稿时改成
   architecture-neutral 或 Ampere-compatible 描述。

## 建议迁移方向

建议下一步先解决 shared memory，再做性能优化：

1. 删除当前顺序化路径中不再需要的 `dqkv_shared` staging。
2. 按生命周期复用 `tmp_shared_*`，尤其是 `Pg/dP`、`Ag/dAr/dAs`、`U/W/V'`。
3. 参考 `fused_gdr_fwd` 引入 `block_DV in {32, 64}`，把 `h_shared`、
   `tmp_shared_4_1`、`dh_fragment` 等 `128 x 128` state 相关 buffer 切成
   `128 x block_DV`。
4. 先通过 no-group 算子级测试，再验证 high-level backward grouped-head reduce。

推荐单算子验证命令：

```bash
cd /root/FlashQLA
FLASH_QLA_OP_BACKEND=ampere /root/miniconda3/bin/python -m pytest -q tests/op_accuracy/test_fused_gdr_bwd.py
```
