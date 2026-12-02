# ADR 0010: STAMO 训练步的时间花在哪，以及怎么改的

Status: proposed
日期：2026-11-29
来源：按 [ADR 0009](0009-ai-optimization-methodology.md) 的六问协议，对 `statools.stamo`
在教程规模上做的一次分阶段 profile；原始笔记见 [`优化.md`](优化.md)。

## Context

端口已经能在教程规模上跑（P22 RNA 4,527 特征 + CUT&Tag 17,391 特征，9,370 spots，
73 步/epoch），但没人量过时间花在哪。先量，再改。

**端到端先分两段**（1 个 epoch，seed 666）：

| 量 | 值 |
| --- | --- |
| `stamo()` 全程（含三次 mclust EEE） | 341.3 s |
| 把聚类打桩后全程 | 51.3 s |
| 训练循环本身（73 步） | 30.6 s |

所以**短跑的墙钟由聚类尾巴主导**（约 290 s，与步数无关），训练循环只占 6%。这一点
决定了"优化哪一段"的答案：对 91 epoch 的运行，尾巴约占 17%；对 2 epoch 的冒烟跑，它
占 85%。下面只处理训练步，尾巴单列在候选里。

**分阶段**（73 步均值，`tools/profile_stamo_step.py`，改之前）：

| 段 | ms/步 | 说明 |
| --- | --- | --- |
| `Step.__init__` 合计 | 396 | 每步重建整个 step 对象 |
| — 其中 `dev.buf` | 193 | 287 次零初始化缓冲区 |
| — `dev.up` | 67 | 155 次上传 |
| — `_mk_modalities` | 184 | collate 后的 numpy、CSR、邻域边 |
| — `_mk_guidance` | 114 | 同一张图每步重算 |
| — `_mk_params` | 62 | 参数每步重抽初值并重传 |
| `Step.step`（设备） | 64 | 334 次 dispatch，27 ms 是提交侧 |
| `params()` + `optimizer_state()` | 44 | 每步读回 host，下一步再传上去 |
| collate | 37 | `k_hop_subgraph` + 邻接切片 |
| **合计** | **419** | |

分类（ADR 0009 第 2 节）：**Host 数据管线 + 数据搬运受限**，不是 kernel 效率问题。
设备步加 `dispatch` 合计不到 100 ms，其中还有一半是提交侧；先把 kernel 或并行度当
瓶颈会改错对象。

## Decision

一次改一个变量，每个都带门：

1. **`Device.buf` 不再走上传路径清零。** WebGPU 规定新缓冲区零初始化，
   `create_buffer_with_data(np.zeros(...))` 是在驱动之外又写了一趟零。改为
   `create_buffer`：`dev.buf` 193 → 5 ms/步，且不需要额外的 clear 通道
   （池化会对"局部写、整体读"的缓冲区改语义，所以没做池化）。
2. **参数与 RMSprop 二阶矩常驻显存。** `Trainer.train_step` 不再每步
   `params()` / `optimizer_state()` 读回、下一步再经 `init` / `opt_state` 传上去，而是把
   上一步的 buffer 交给下一步（`Step(resident=..., resident_shapes=...)`）。
   `trainer.params` / `trainer.optimizer` 成为按需从设备读的属性——`snapshot()`、
   `restore()` 与 `stamo()` 末尾那一步读回时各读一次。读回 44 → 0 ms/步。
3. **参数初始值惰性求值。** `_mk_params` 的默认值原本是"先抽再丢"——`W0` 单个模态就是
   `R*H` = 4.5M 次抽样。改为 `get(name, make)`，只有真正缺这个参数时才调用 `make()`；
   常驻时连形状也由 `resident_shapes` 给出，一次都不抽。62 → 2.4 ms/步。
4. **空间负采样向量化。** 节点对原本逐次 `randint` 拒绝采样；改为按块抽，
   `randint(0, m, (k, 2))` 与 k 次 `randint(0, m, 2)` 取的是同一个流的连续片段，接受的对在
   原候选流里仍是前缀，所以多块时要跨块带着没取完的 `queued` 尾巴，否则流的推进方式就变了。
   34 → 8.8 ms/步，抽出的边与逐次循环**逐位相同**（`tests/quick/test_stamo_host.py` 的
   oracle 覆盖六组图，含稠密与完全图）。上游那句 `known |= {(b, a) for b, a in known}` 是
   空操作，倒序对仍算合法负例——按原样保留，不当 bug 修。

结果：**419 → 206 ms/步**（2.0×），epoch 30.6 → 15.1 s，与上游 torch 包在同样数据上的
15 s/epoch 相当。

## Verification

- **训练门**：`check_stamo_loop`（上游自己的函数与类驱动，float64 参考）256 项、本树连跑
  两次都是 worst 0.07×（优化前的跑次记的是 0.11×）。
- **共享原语门**：`Device.buf` 是所有模块共用的，`python -m tests.check_all` 全量跑过。
- **复算**：`python tools/profile_stamo_step.py 1`（把聚类打桩，约 90 s 出表）。

**一个没对上的数**：同一 seed 下第 1 个 epoch 的 `vae_loss_first`，优化前的跑次读到
`2.565982905741267`，本树读到 `2.5868467235795127`（+0.8%），本树内多次复现逐位相同。
逐项回退实验都把它留在 2.5868，所以**不是这三处改动带来的**：

| 回退 | 结果 |
| --- | --- |
| 负采样恢复逐次循环 | 2.5868 |
| `Device.buf` 恢复 `create_buffer_with_data(np.zeros)` | 2.5868 |
| 参数/二阶矩不常驻（每步写回、下一步重传） | 2.5868 |
| `Device.forget` 变空操作 | 前 3 步 loss 逐位相同 |

惰性初值也不可能改数值：`_mk_params` 的 `RandomState` 是调用内的局部对象，用到的值来自
`init` 或常驻缓冲，省掉的只是被丢弃的抽样。剩下没排除的都在同一批未提交改动里——其中
`gath` 的行步长修正（`U(n, L)` → `U(n, L, g)`，一行一个工作组）会改变哪些行被写入，是最可能
的一项；无法再切细，因为这些改动都还没有提交，git 里没有中间状态可查。两种取值的训练门都在
0.11×–0.07× 之间过线，本节的时间结论与它无关；写进论文的数字用哪一次 `vae_loss_first` 都要
连同生成它的代码状态一起记。

## Remaining candidates（量过，没做，原因写在括号里）

| 段 | ms/步 | 为什么没做 |
| --- | --- | --- |
| `x` / `xT` / `rep` 上传 | 54 | `xT` 应在设备上转置、`rep` 应常驻后按行 gather；后者要 collate 暴露行号，改动更深 |
| `_mk_guidance` | 36 | 每步重建同一张图的 CSR 与上传；可跨步缓存（不改任何数值），是下一个该做的 |
| 334 次 dispatch | 27 | 启动/同步受限，只有融合或缓存 bind group 有效 |
| `_mk_loss_edges` | 9 | 每步的边集本来就变，属必要工作 |

**聚类尾巴（约 290 s，与步数无关）**：三次 mclust EEE（18,740×100 与 2×9,370×50）。
91 epoch 的运行里约占 17%，几百 epoch 时降到 1-2%；短跑要提速只能从它下手。它是 host
上的纯 Python 实现，按 ADR 0009 属"计算"类，与训练步无关，因此不在本次范围。
