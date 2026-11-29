# statools

把课题组 14 条空间组学算法做成一套能直接调用的 Python 包：numpy 主机侧 + WGSL 设备计算，
不需要 torch、CUDA runtime 或 nvcc。

**状态**：14 条算法各有一个公开入口，全部可调用，并且每条运行都写出 `uns['statools']['record']`
（`run.manifest.json` 的来源）。10 条复现了作者教程上的数字，3 条跑通但没有作者数值可对，
STAMO 只在一步与 host 环上与上游对拍、教程级 L2 尚未跑。每条线的证据、缺口和下一步在
[移植进度](https://github.com/LZJ-Developer/statools/blob/main/PORTING.md)；每个数的复算口径在 [验收记录](https://github.com/LZJ-Developer/statools/blob/main/docs/acceptance.md)。

## 安装

```bash
pip install .          # 基础依赖只有 numpy 和 wgpu
pip install '.[prep]'  # 需要 seurat_v3 的 HVG 时加 scanpy + scikit-misc
```

其余可选依赖按用途分组，见[依赖说明](https://github.com/LZJ-Developer/statools/blob/main/PORTING.md#依赖)。

## 怎么调用

```python
import statools

# 域划分
statools.stagate(adata)                                   # 域、嵌入、去噪矩阵
statools.stax(adata)                                      # 同一协议，换 DLPFC 切片
statools.stamarker(adata, n_domains=7, n_members=5)       # 域 + 每个域的 marker

# 跨切片 / 跨物种对应
statools.staligner({"a": a, "b": b})                      # 多切片联合嵌入
statools.stacame({"human": h, "mouse": m}, homolog_map=map)

# 参考映射
statools.stalocator(sc_adata, st_adata)                   # scRNA → 空间参考映射
statools.stamapper(adata, reference=scrna, batch_size=8192)  # 参考 → 切片迁移，上游 minibatch 协议

# 多模态与重建
statools.seareg(peaks_adata)                              # spot × peak 图；给 motifs 时导出 kout 与域对比
statools.stamo({"rna": rna, "atac": atac}, guidance=edges)
statools.stage(adata)                                     # 由坐标恢复表达
statools.stadiffuser(adata)                               # 扩散去噪 + 自编码器
statools.stascan(adata, image_dir)                        # H&E 切片分类

# 动力学与基因模块
statools.stavelo(adata)                                   # spliced/unspliced 速率
statools.stavag(adata, var_names=names)                   # DVG/TVG + 基因模块
```

除 `stamarker` 外都可以不传 `n_domains`：默认值是教程自己的那个数。论文之间比 ARI 时 k 和
对照都是固定的，改默认值会让两边的数不可比。要引擎替你读一个数就传 `None`。
参数与默认值以 `python -m statools schema <tool>` 为准；schema 由签名生成，不另存一份。

不知道用哪个入口时，按问题的词去找，而不是背工具名：

```python
statools.search("which domains does this section have")   # 排序后的候选，带类别与一句话用途
statools.list_tools(category="mapping")                    # 一类入口的全表
```

命令行等价：`python -m statools find "genes that mark the domains"`。

命令行入口：

```bash
python -m statools run stagate --in slice.npz --out runs/one \
    --params '{"n_epochs": 100}'
```

## 给 agent 的接口

方法本身不够：调用者可能是一个没读过本文档的 agent。它要选对入口、判对结果、事后能复算，
这三件事各有落点。

```bash
python -m statools find "which genes mark the domains"   # 按问题找入口，命中带 cost
python -m statools schema stamarker                      # 签名 + 卡片
```

- **卡片**：每个入口写明 `requires`（输入必须携带什么，以及哪个错误码会拒绝它）、
  `fails_as`（错数长什么样）与 `cost`（多贵）。"不能用来做什么"不在卡片里另写，
  直接读 docstring 的 `Not for` 一节，因此只有一份。
- **记录**：每次运行写 `uns['statools']['record']`——参数（包括"是你给的还是引擎选的"）、
  输入输出摘要、确定性类别，**不写判决**；`upstream_runs` 指回产出这份输入的那几次运行，
  所以一条链可以走到底。`python -m statools run` 把它落成 `run.manifest.json`，
  并且不覆盖已有运行的输出目录。
- **重跑**：本次不再产出的键会被删除，不留上一次的测量；同一对象上跑过多个工具，
  各自的记录在 `uns['statools']['runs']` 里，重跑同一工具时原位替换。
- **冷启动可量**：`export STATOOLS_EVENT_LOG=$PWD/session.jsonl` 后，每次
  `python -m statools` 都记一行；`python tools/ttfsc.py --log session.jsonl` 读出
  "到达第一次成功运行用了几轮"。它读包自己的日志，不依赖会话记录。

细节见 [接口契约](https://github.com/LZJ-Developer/statools/blob/main/docs/api.md)。

## 验证

```bash
python -m tests.quick           # 无设备、无额外依赖
./scripts/ci_local.sh           # lint + unit + 接口契约
./scripts/ci_local.sh --full    # 另跑全部 check_*.py
```

## 文档

| 文件 | 内容 |
| --- | --- |
| [PORTING.md](https://github.com/LZJ-Developer/statools/blob/main/PORTING.md) | 移植进度：每条线的状态、设计决定、依赖、验证、待办 |
| [docs/acceptance.md](https://github.com/LZJ-Developer/statools/blob/main/docs/acceptance.md) | 验收记录：每个数的来源、复算命令、对照口径 |
| [docs/api.md](https://github.com/LZJ-Developer/statools/blob/main/docs/api.md) | 入口与返回结构的契约 |
| [docs/examples.md](https://github.com/LZJ-Developer/statools/blob/main/docs/examples.md) | 端到端示例 |
| [docs/usage-errors.md](https://github.com/LZJ-Developer/statools/blob/main/docs/usage-errors.md) | "看起来对的错数"清单：症状、为什么看起来没问题、哪一步能抓住它 |
| [REVIEW_BRIEF.md](https://github.com/LZJ-Developer/statools/blob/main/REVIEW_BRIEF.md) | 评审单：范围、优先级、怎么跑、怎么报 |

## 打包与许可

```bash
uv build --no-sources       # 或 python -m build
```

许可见 [LICENSE](https://github.com/LZJ-Developer/statools/blob/main/LICENSE)。
