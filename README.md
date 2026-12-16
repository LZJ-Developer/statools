# statools

把课题组 14 条空间组学算法做成一套能直接调用的 Python 包。读者有两类：想在自己的切片上跑
这些方法的研究者，和替他们调方法的 agent。

计算是 numpy（主机）+ WGSL（WebGPU 的着色语言，设备）：前向、反向、优化器都写在 shader 里，
于是部署里没有 torch、不用装 CUDA runtime 或 nvcc，装 Python 包就是装完。

WGSL 在调用时编译成 **SPIR-V**，由 Vulkan 驱动在运行时编译执行：包本身不分发任何按显卡架构
预编译的二进制，同一份 shader 在 NVIDIA、AMD、Intel 的 Vulkan 驱动上都能跑。这一层由
`wgpu-py`（当前 0.33.0，PyPI 最新）→ wgpu-native → 驱动完成，不依赖 Vulkan SDK 或 nvcc。
性能口径说明：第三方基准普遍报告 Vulkan 后端在 NVIDIA 上达到 CUDA 的 ~85–100%，个别模型
反超；那是外部基准，不是本包测得的数字。本包只承诺**对拍**——同一输入分别喂给上游实现和这里，
比对前向、每个梯度与一次参数更新——以及 `docs/acceptance.md` 里逐工具的端到端 step 时间。代价是每个梯度都得
手动验证——没有 autograd 兜底，唯一的保证是「对拍」：同一份输入分别喂给上游实现和这里的实现，
比对一步的前向、每一个梯度与一次参数更新
（见[移植进度](https://github.com/LZJ-Developer/statools/blob/main/PORTING.md) §1）。
需要一张 wgpu 能用的 GPU（Linux 上就是可用的 Vulkan 驱动）；缺驱动时
`python -m statools doctor` 会指名失败项。Python ≥ 3.11。

**状态**：14 个入口都能调用，也可以从四个用户动词（`link` / `domain` / `align` / `dynamics`）
调用；每次调用都把输入摘要、参数规则与确定性类别写进 `uns['statools']['record']`。
`docs/acceptance.md` 为 14 条各记了一次教程级 L2 运行；其中
7 条有作者侧的数字可直接对照（教程或论文印出的数、教程提交的输出，或上游重跑）：
STAGATE、STAligner、STACAME、STAX、STAMarker、STASCAN、STAMapper。差值逐条写在该行，有高有低
（例如 STAGATE 0.5814 对 0.5147，STAX 0.5143 对教程 0.5763，STAligner 0.6080 对 0.6260，
STAMarker 0.5124 对 0.5282）。其余 7 条的教程本身不印数字：STALocator、STAVelo、STAVAG 只核对
结构与规模；STAGE 只印图（参照是上游重跑），STADiffuser、STAMO、SEAREG 的参照是上游重跑或记录值。STAMO 的端口
自己在 2026-11-30 跑过教程级（同一输入，早停 225/300、7 个域、跨模态 latent ARI
0.7057）；它与上游同输入运行（0.5029）不是 like-for-like——一次拟合 vs 预训练→FGW→微调、
log1p peak vs LSI、mclust EEE vs tied GMM、早停轮数不同，只作量级参考。逐条证据、缺口与下一步见
[移植进度](https://github.com/LZJ-Developer/statools/blob/main/PORTING.md)，每个数的复算口径见
[验收记录](https://github.com/LZJ-Developer/statools/blob/main/docs/acceptance.md)。

## 安装

从仓库 checkout 安装：

```bash
git clone git@github.com:LZJ-Developer/statools.git && cd statools
pip install .          # 基础依赖只有 numpy 和 wgpu
pip install anndata    # 需要读写 .h5ad 时；statools 运行时不依赖它
pip install '.[prep]'  # 需要 seurat_v3 的 HVG 时加 scanpy + scikit-misc
```

其余可选依赖按用途分组，见[依赖说明](https://github.com/LZJ-Developer/statools/blob/main/PORTING.md#依赖)。

## 怎么调用

入口收 AnnData 风格对象（按 `obs`/`obsm`/`layers`/`X` 鸭子类型，不 import anndata）：就地写回并
返回这个对象；传 dict of arrays 则返回该工具的 `Result`。完整合同见
[四个动词与 Link](docs/verbs.md)。

### 四个动词

研究者脚本和 notebook 推荐从四个动词进入：

```python
import statools as st

st.link(adata, radius=150)                  # 登记 spatial 描述符（默认不预存 CSR）
st.domain(adata, method="stagate")          # 写 obs['domain_stagate'] 等角色键
st.domain(adata, method="stax")             # 同一 Link 上的第二个方法，结果并列保留
adata.uns["statools"]["runs"]["stagate"]    # verb / resolution / output_keys

st.link(adata, radius=150, precompute=True) # 可选：保存 CSR 供多次调用复用（坐标变了报 stale_link）
```

- `st.link` 默认使用 `obsm["spatial"]`，按切片间距推导半径；也可传 `spatial_key=`、
  `key_added=`、`precompute=`。Link 存在 `uns["statools"]["links"]`，随 h5ad 保存和读取。
- 解析优先级固定：显式 `links=` > 默认键（`"spatial"`）> 唯一兼容 Link > 报错；没有隐藏的
  “当前 Link”状态。缺 Link 返回 `missing_link`，多个候选返回 `ambiguous_link`。
- 结果默认使用 `<role>_<method>`（如 `obs['domain_stagate']`、`obsm['embedding_stagate']`），
  与低层入口的原始键（`obs['domain']` 等）并存不覆盖；`key_added=` 只重命名主结果。
- 重跑同一 method 会清理本次不再产出的旧角色键；不同 method 的记录在
  `uns["statools"]["runs"]` 中各自保留。

需要多个对象的方法在 `st.align` 里接收 `对象名 -> AnnData-like` 的 mapping：

```python
for section in (human, mouse):
    st.link(section, radius=8)
st.align({"human": human, "mouse": mouse}, method="stacame",
         homolog_map=homolog)               # 键是物种名或模态名
st.link({"human": human, "mouse": mouse}, link_type="species",
        homolog_map={"human": genes, "mouse": genes})
st.align({"human": human, "mouse": mouse}, method="stacame")  # 从 species Link 取表

st.align({"ref": sc_adata, "section": st_adata}, method="stalocator")
st.link(adata, radius=150)
st.align(adata, method="stamapper", reference=scrna)
```

`staligner` 的 verb 接收单个 AnnData，用 `slice_key=` 指明切片列；`stamapper` 的 `reference`
是 method 参数而不是 mapping 成员。`st.link` 支持 `spatial`、`species`、`modality`、
`slice`、`reference`、`image`、`learned` 七种类型：`species` / `modality` 分别被
`stacame` / `stamo` 消费，后四种显式边 Link 已可登记、校验并随 h5ad 往返；每条方法的 Link
输入、命名规则、清理与错误码见 [docs/verbs.md](docs/verbs.md)。

### 直接调用方法

十四条方法入口保持不变，适合 dict of arrays 或需要原始键的脚本；与 verb 共用同一实现、内核
和记录：

```python
import statools

# 域划分
statools.stagate(adata)                                   # 域、嵌入、去噪矩阵
statools.stax(adata)                                      # 同一协议，换 DLPFC 切片
statools.stamarker(adata, n_domains=7, n_members=5)       # 域 + 每个域的 marker

# 跨切片 / 跨物种对应
statools.staligner(adata, slice_key="slice")              # 多切片联合嵌入
statools.stacame({"human": h, "mouse": m}, homolog_map=homolog)

# 参考映射
statools.stalocator(sc_adata, st_adata)                   # scRNA → 空间参考映射
statools.stamapper(adata, reference=scrna, batch_size=8192)  # 参考 → 切片迁移，上游 minibatch 协议

# 多模态与重建
statools.seareg(peaks_adata)                              # spot × peak 图；var_names 需为基因组区间
statools.stamo({"rna": rna, "atac": atac}, guidance=edges)
statools.stage(adata)                                     # 由坐标恢复表达
statools.stadiffuser(adata)                               # 扩散去噪 + 自编码器
statools.stascan(adata, image=he_image, prior_key="prior")  # H&E 切片分类

# 动力学与基因模块
statools.stavelo(adata)                                   # spliced/unspliced 速率
statools.stavag(adata)                                    # 空间可变基因（DVG/TVG）+ 基因模块
```

**SEAREG 单切片配置**　省略参数时沿用 statools 的 500 轮、半径倍数 3、
10 个分片和每 10 轮刷新负样本。要复用[上游 1.0.0 的新数据配置](https://github.com/xmyjy/SEAREG/blob/ebb3a689f601fb31987421994bea6de6c53358a3/seareg/defaults.py)，
可按下例显式传入。示例采用 ME13_joint_2187，过滤后有 2,187 个 spot 和
3,883,477 条二值正边。其他数据请替换为自己的过滤后统计量，已有运行可从
`peaks_adata.uns["seareg"]["positives"]` 读取正边数。

```python
n_spots, positive_edges = 2187, 3_883_477
pn_r = 10
small = n_spots <= 2500
shards = 10 * max(1, (positive_edges * pn_r + 69_999_999) // 70_000_000)
statools.seareg(
    peaks_adata, n_epochs=300 if small else 500,
    spatial_neighbors=4 if small else 3, spatial_weight=0.5,
    negative_refresh=5 if small else 10, pn_r=pn_r, shards=shards,
)
```

`negative_refresh=0` 仅在重新分片时换负样本。多切片省略该参数时每 5 轮刷新，
与每 50 轮更新的深度门控相互独立。实际间隔写入 `uns["seareg"]["training"]["batch"]`
和运行记录。示例只对齐训练日程与空间图设置，聚类仍使用 statools 的引擎。

内置 `mclust_eee` 统一使用 Python 实现 `mclust_py`（发行包 `pymclustR`）。
安装 `statools[cluster]` 即可，不需要 R 或 rpy2。STAX 的邻域投票也在 Python 中完成。

除 `stamarker` 外都可以不传 `n_domains`：默认值是教程自己的那个数，因为论文之间比 ARI 时
k 和对照都得固定，改默认值会让两边的数不可比。传 `None` 时由 mclust EEE 在 4..12 里按 BIC
选一个，并把整条 BIC 曲线和与次优的差写进记录——这是"看引擎怎么读"，不是"替你判断组织几层"
（在 DLPFC 151676 上三个准则都没落在注释的 7 上，见[移植进度](https://github.com/LZJ-Developer/statools/blob/main/PORTING.md) §2）。
参数与默认值以 `python -m statools schema <tool>`（方法是 `schema <verb>`）为准；schema 由
签名生成，不另存一份。

不知道用哪个入口时，按问题的词去找，而不是背工具名：

```python
statools.search("which domains does this section have")   # 排序后的候选，带类别与一句话用途
statools.list_tools(category="mapping")                    # 一类入口的全表
```

命令行等价：`python -m statools find "genes that mark the domains"`。

命令行入口（方法和四个动词都支持；动词收单个 AnnData 输入）：

```bash
python -m statools run stagate --in slice.npz --out runs/one \
    --params '{"n_epochs": 100}'
python -m statools run link --in slice.h5ad --out runs/linked \
    --params '{"radius": 150, "precompute": true}'
python -m statools run domain --in slice.h5ad --out runs/stagate \
    --method stagate --params '{"n_domains": 7}'
```

## 给 agent 的接口

方法本身不够：调用者可能是一个没读过本文档的 agent。它要选对入口、判对结果、事后能复算，
这三件事各有落点。

```bash
python -m statools find "which genes mark the domains"   # 按问题找入口，命中带 cost
python -m statools schema stamarker                      # 签名 + 卡片
python -m statools schema domain                         # 动词的方法、Link 类型与结果角色
python -m statools acceptance                            # 每个工具与上游的保真类别
```

- **卡片**：每个入口写明 `requires`（输入必须携带什么，以及哪个错误码会拒绝它）、
  `fails_as`（错数长什么样）与 `cost`（在同一张卡上与上游实测过时是墙钟，否则是它随规模增长的阶）。
  "不能用来做什么"不在卡片里另写，直接读 docstring 的 `Not for` 一节，因此只有一份。
- **记录**：每次运行写 `uns['statools']['record']`——参数（包括"是你给的还是引擎选的"）、
  输入输出摘要、确定性类别（`seed_sensitive`，或没有测量时的 `unmeasured`），**不写判决**；
  `upstream_runs` 列出产出这份输入的运行及其摘要，所以一条链可以走到底。
  `python -m statools run` 把记录落成 `run.manifest.json`，并且不覆盖已有运行的输出目录。
  包内随附 `py.typed` 标记；类型检查器可读取内联注解，CI 未以 mypy 为门禁。
- **重跑**：本次不再产出的键会被删除，不留上一次的测量；同一对象上跑过多个工具，
  各自的记录在 `uns['statools']['runs']` 里，重跑同一工具时原位替换。
- **冷启动可量**：`export STATOOLS_EVENT_LOG=$PWD/session.jsonl` 后，每次
  `python -m statools` 都记一行；`python tools/ttfsc.py --log session.jsonl` 读出
  "到达第一次成功运行用了几次调用"——探测与失败都算。它读包自己的日志，不依赖会话记录。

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
| [docs/verbs.md](https://github.com/LZJ-Developer/statools/blob/main/docs/verbs.md) | 四个用户动词、七种 Link、预计算 CSR、多对象输入、命令行、结果命名与错误 |
| [docs/acceptance.md](https://github.com/LZJ-Developer/statools/blob/main/docs/acceptance.md) | 验收记录：每个数的来源、复算命令、对照口径 |
| [docs/api.md](https://github.com/LZJ-Developer/statools/blob/main/docs/api.md) | 入口与返回结构的契约 |
| [docs/examples.md](https://github.com/LZJ-Developer/statools/blob/main/docs/examples.md) | 六个示例的预发布计划（含 `statools.datasets` 规划） |
| [docs/usage-errors.md](https://github.com/LZJ-Developer/statools/blob/main/docs/usage-errors.md) | "看起来对的错数"清单：症状、为什么看起来没问题、哪一步能抓住它 |
| [REVIEW_BRIEF.md](https://github.com/LZJ-Developer/statools/blob/main/REVIEW_BRIEF.md) | 评审单：范围、优先级、怎么跑、怎么报 |

## 打包与许可

```bash
uv build --no-sources       # 或 python -m build
```

许可见 [LICENSE](https://github.com/LZJ-Developer/statools/blob/main/LICENSE)。
