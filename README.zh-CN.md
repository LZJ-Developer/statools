# statools

组里的空间转录组模型，重写成**不需要 CUDA、也不需要 torch** 的 GPU kernel。
`pip install statools` 装六个发行包：本包、numpy、`wgpu`（约 12 MB 的 wheel，
经 Vulkan 访问显卡），以及 `wgpu` 自己需要的 `cffi`、`pycparser`、`rendercanvas`。
没有 torch，没有 CUDA 运行时，没有编译器。

[English](README.md)

每个模块都对一份**独立写的 float64 第二实现**对拍。21 项验收里，8 项把判据设在
"把同一份参考用 float32 再算一遍"量出的地板乘 32，另外 7 项用固定的 2e-4
（`check_stage` 的梯度块用 5e-3，理由写在文件里）。这证明的是**算术一致**——
这个移植在 float32 精度内算的是同一个函数；它还没有证明结果仍等于论文的结果，
那需要逐个工具复现教程，是下一道门槛，进度记在 `docs/acceptance.md`。

```bash
python -m tests.check_all          # every check, 900 s each, PASS/FAIL per line
python -m tests.check_epoch        # one check, verbose
```

在仓库根目录用装好本包的环境跑（`python -m tests.…` 才能同时找到
`statools.kernels` 与 `tests`）。`check_all` 把每一项放进子进程并设期限：grid stride
漏成 0 的 kernel 不会校验失败，它会停住队列，手跑时看起来只是慢。

## 安装

```bash
uv venv --python 3.11 && uv pip install -e .
# the evidence, as it was produced -- from this checkout:
pip install -e ".[check]"          # the 21 L0 checks: scikit-learn, pandas, scipy, networkx, anndata, h5py, lightgbm
pip install -e ".[lgbm]"           # STAVAG's boosted-tree statistic (LightGBM)
pip install -e ".[keras]"          # the real Keras VGG16 weights (check_stascan's last section)
pip install -e ".[prep]"           # scanpy's LOESS HVG path (hvg_flavor="seurat_v3")
pip install -e ".[knn]"            # STAligner's MNN search (scikit-learn's NearestNeighbors)
pip install "statools[check]"      # the same extras from a published wheel
```

Python 3.11 是下限，因为 `wgpu` 0.33 这样声明；numpy 会解析到你的解释器能用的
最新构建。

Vulkan 要的是驱动，不是工具链：NVIDIA 驱动装好后 `nvidia_icd.json` 已在
`/etc/vulkan/icd.d/`，`wgpu` 自己选到独立显卡。不需要 CUDA 运行时，不需要
nvcc，也不用折腾 `LD_LIBRARY_PATH`。

`python -m tests.quick` 不需要任何额外依赖：这正是第一道阶梯的意义。

## 版本策略

本包处于 0.x，这是一个工作面而不是稳定性承诺：minor 版本可以改名、删除或改变
公开函数的行为，不设弃用期，也不提供迁移路径；那次 minor 的变更记录是唯一需要
给出的通知。

这条规则在某个函数第一次被使用之后改变——被论文、被产品、或被下游流程使用。
从该函数被使用的那一版发布起，它下一次的删除或签名变更遵循 NEP 23：

- 在移除之前，跨两个 minor 版本发出 `DeprecationWarning`；
- `stacklevel` 指向调用方那一行，而不是本包内部；
- 两个版本的 release notes 都列出该弃用。

"被使用"由引用它的论文或 release notes 认定，而不是由它是否公开决定。

## 四道测试阶梯

每一道回答不同的问题。只有第一道不需要设备，这是架构性质而不是预算问题：一个在
主机构造 `Device` 的函数，在别处也无法测试。

| 层 | 内容 | 运行在 | 命令 | 现状 |
| --- | --- | --- | --- | --- |
| unit | 纯函数，无设备，秒级 | 任意机器，无需 Vulkan | `python -m tests.quick` | 59 项，2 s |
| L0 | 每个模块一份独立写的 float64 实现 | 设备 | `python -m tests.check_<tool>` / `python -m tests.check_all` | 21 项，全绿 |
| L0t | torch 自己的模型、相同权重、一步优化器 | 两个解释器，其中一个装 torch | `python tools/torch_diff_<tool>.py` | 13 |
| L2 | 工具自己的教程，同数据同种子 | 数据与上游环境 | 尚未接线 | 只有 STAGATE |

单元层覆盖的是真正纯的那部分：`kernels/mnn.py`（kNN、互为最近邻、批次对字典、
三元组索引数组）、STAMO 主机半边（`anneal_at`、`resolve_hyperparams`、
`normalize_edges`、`Guidance`、两个 dataset，以及由桩 trainer 驱动的 `fit`）、
`ToolError`、`_schema.describe`，还有 stagate 的半径推导与半径图。它的架构检查
在一个全新子进程里跑主机 import，只要 `wgpu` 进了 `sys.modules` 就失败，所以一个
开始需要显卡的主机函数会按名字弄坏这一层，而不是把它变成 GPU 测试。

## 公共面

两个消费者，一个库。

**agent** 读工具的卡片——`id`、每个参数及其默认值的依据、前置条件、输出名、
失败模式，以及带行号的教程配方。卡片住在 `spatia` 产品侧
（`config/tools/*.json`）；本仓库提供它们调用的引擎。

**人**调一个工具一个函数：

```python
import statools
ad = statools.stagate(adata, spatial_key="spatial", n_domains=7, n_epochs=1000, seed=42)
ad.obs["domain"], ad.obsm["STAGATE"]
```

在跑任何东西之前，agent 可以先问这台机器和这个版本能做什么——答案都是 JSON：

```bash
python -m statools doctor          # adapter, driver, optional engines; exit 1 with a fix if not
python -m statools schema          # every tool's parameters, emitted from the signatures
python -m statools schema stagate  # one tool
```

失败是 `statools.ToolError`，带稳定的码（卡片已经公布的 52 个 slug）、`fix`，以及
`retry_with`——按测到的值能改成的参数。traceback 永远不是工具结果。

目前只有引擎，在 `statools.kernels` 下；上面这十三个入口是下一层。它们按工具命名，
所以 `statools.stage`（人调的函数）和 `statools.kernels.stage`（它驱动的引擎）
不冲突。

## 目录


| 路径 | 作用 |
| --- | --- |
| `src/statools/stagate.py` | 参考实现：类型化签名、numpy 主机侧预处理、半径图（G + I）、设备上的 `Epoch`、mclust、provenance——另外十二个照它复制 |
| `src/statools/errors.py` | `ToolError(code, message, fix, retry_with)`，沿用卡片公布的 52 个失败码；未知码在构造时报错 |
| `src/statools/_schema.py` | `Annotated` 里的 `Param(...)` 与 `describe(fn)`——schema 由签名生成，不手写 |
| `src/statools/_registry.py` | `@tool` 装饰器；`python -m statools schema` 读它 |
| `src/statools/__main__.py` | `doctor`（适配器、驱动、可选引擎）与 `schema` |
| `src/statools/__init__.py` | 包根；十三个工具入口落在这里 |
| `src/statools/kernels/core.py` | 共用机制：带步长的矩阵乘（含一条按 vec4 载入的 NN 路径）、卷积（隐式 GEMM 分块）及其反向、逐边 pass、规约、Adam、SGD、绑定组缓存 |
| `src/statools/kernels/stagate_epoch.py` | 一个完整 epoch，4 次 submit，epoch 内不同步主机 |
| `src/statools/kernels/stax.py` | 双头 VAE，含批归一化 |
| `src/statools/kernels/stage.py` | STAGE 的产品路径一步：编码器、sliced Wasserstein 项、解码器、两个 Adam |
| `src/statools/kernels/stascan_net.py` | STASCAN 的 VGG16 分类器整条链 |
| `src/statools/kernels/stamarker.py` | 分类器与显著图 |
| `src/statools/kernels/staligner.py` | 跨切片三元组项（加在 embedding 处） |
| `src/statools/kernels/mnn.py` | STAligner 的 MNN 构建，宿主侧：kNN 搜索（sklearn 的 `NearestNeighbors`，即 `[knn]` extra，与上游同一个估计器）、互为最近邻、每个批次对的字典与三元组索引数组；无 WGSL |
| `src/statools/kernels/stavelo.py` | 速率头与两个 cosine 项 |
| `src/statools/kernels/stacame.py` | 多带宽 RBF 的 MMD 与多类判别器 |
| `src/statools/kernels/stacame_step.py` | STACAME 的联合回合：两个自编码器、三组三元组、四块 MMD、一次联合裁剪 |
| `src/statools/kernels/stamapper.py` | 12 头注意力分类器，标签平滑的加权交叉熵 |
| `src/statools/kernels/stalocator.py` | STALOCATOR 的判别器半边，两种 GAN 模式 |
| `src/statools/kernels/stadiffuser.py` | DDPM 反向链，17 入/1 出的去噪器；GAT 自编码器（`SpaAE` 前向、一步 `train_autoencoder`、`decode`、`get_recon`） |
| `src/statools/kernels/stamo.py` | STAMO 两半：`Step` 是设备上的一步训练（两个模态、判别器、两个优化器）；`Guidance`、`AnnDataset`、`GraphDataset`、`Trainer` 与 `fit` 是主机侧——引导图、minibatch 拼装，以及跨 minibatch 携带参数与两个 RMSprop 二阶矩的 trainer。`Step` 编码*整张*引导图而只对取到的边计分，与上游一致（`stamo.py:401`、`:405`） |
| `src/statools/kernels/gw.py` | 与 POT 同语义的半松弛 fused Gromov-Wasserstein 求解器，常驻设备 |
| `src/statools/kernels/stavag.py` | STAVAG 的 DVG/TVG：每个坐标轴一个提升树模型，取 LightGBM 的 gain 重要性，再做上游的 SPS / 分位数 / 经验零分布检验（无 WGSL：没有梯度；`lightgbm` 是可选的 `[lgbm]` extra） |
| `src/statools/_hcvvv.py` | mclust 的精确闭式 VVV 初始化，移植自产品侧；没有它，3611 个点的 embedding 聚类要几分钟而不是约一秒 |
| `tests/check_*.py` | 21 项验收：每个移植一项，卷积另加两项；`stacame` 两项（各类头、联合回合），`stamo` 三项（`check_gw` 它的 OT 求解器、`check_stamo` 模型单步、`check_stamo_loop` 引导图、minibatch 拼装与 epoch 循环）；`check_mnn` 用上游自己的 `create_dictionary_mnn` 对拍 MNN 构建并逐序比较字典（需要 scikit-learn，仅开发用）；`check_stavag` 用上游自己的 `DVG_detection` / `TVG_detection` / `gene_modules` 在固定种子下对拍移植（需要 `lightgbm` 与 STAVAG 源码）；`check_stagate_api` 查的是公开入口而不是算术；`check_hcvvv` 用 `mclust_py` 自己的 VVV linkage（它的两条路径都跑）对拍 `_hcvvv.py` 的快速初值，并测量输入含精确并列时两棵树从哪里分开 |
| `tests/quick/` | 无设备的单元层：纯主机函数（MNN、STAMO 的引导图/拼装/调度、`ToolError`、`describe`、stagate 的半径图），外加"主机模块不加载 `wgpu` 也能 import"的子进程检查；`python -m tests.quick` |
| `tools/` | 基准与探针（逐 kernel 计时、派发地板、金标形状）；`torch_diff_<tool>.py` 是各移植的 torch 侧对拍（STAVAG 不再需要：`lightgbm` 能装在本环境里，`check_stavag` 直接原地跑上游）。外加两个变异harness，故意打断代码以证明检查能变红：`mutate_stamo_loop.py`（STAMO 宿主侧五处）、`mutate_hcvvv.py`（`_hcvvv.py` 的判据四处——那里的失效模式是成比例的，看不出 1e-9 量级偏差的检查等于没测）。其中 `tools.run_stagate.graph` 被四个检查当成合成图的来源，所以这个目录是跑验收所需的 checkout 的一部分——但不是 wheel 的一部分 |

形状取自各工具金标 run 的形状，所以一个模块的代价就是论文那次跑这一步的代价，
不是玩具尺寸。

## 刻意**不**做依赖的东西

一条依赖的准入标准是"它是这个方法本身的一部分"，不是"这行数学我们懒得写"：

- **不引入 OT 求解器包。** `gw.py` 就是 POT 实现的那个半松弛 FGW 循环（同样的
  迭代、同样的停机准则）；`check_gw.py` 把 POT 自己的 float64 代码路径逐位转写，
  所以这句话是被核对的，不是被宣称的。为一个工具的一个函数引入 176 MB 加一个
  编译扩展，不值。
- **scanpy 与 scikit-learn 是可选引擎，不是依赖**（`[prep]`、`[knn]`），各自只
  有一个调用点，import 写在用到它的函数里。判据是这个方法 *是什么*：STAligner
  的对象是 MNN 配对，不是最近邻搜索，而上游调的就是 `NearestNeighbors`——这里也
  调。之前手写的那份搜索在 3 600 个 spot 时慢 28 倍，8 000 时慢 87 倍。HVG 同理
  （`hvg_flavor="seurat_v3"` 一处）。构图、模型与 OT 求解器是写出来的，因为重写
  *那些* 才是移植本身——而且每一项都有对原实现的检查。
- **不引入 matplotlib / seaborn。** 预处理整体仍然是调用方的事：这些模块吃数组，
  返回数组、标签或标量。画图也是调用方的事——一个自己会画图的模型没法被拼进
  别人的版式。
- **不引入 numba、Cython 或任何编译助手。** GPU 那侧是 WGSL，主机那侧是 numpy。
- **h5py 是可选依赖**（`pip install -e ".[keras]"`），只被 `check_stascan.py`
  最后一节用，加载真实的 Keras VGG16 权重。模块内部把这次 import 放在用到它的
  函数里，所以普通安装下其余部分照跑。
- **lightgbm 是可选依赖**（`pip install -e ".[lgbm]"`，安装后 9.3 MB，其中
  8.9 MB 是编译好的 `lib_lightgbm.so`），只被 `kernels/stavag.py` 用。与这里
  其他所有模型不同，它不重写：STAVAG 的统计量 *就是*一棵 LightGBM 提升树，
  自己写一套梯度提升树会回答另一个问题。模块内部惰性 import；缺它时工具抛
  `hvg_failed`，`fix` 就是这行安装命令。

Anndata（是文件格式，不是分析包）是薄前端调用这些 kernel 时的天然边界；它**不是
这里**的依赖，因为这个仓库里没有一个 kernel 读文件。

## 出处

从 `spatia` 仓库的 `algorithms/wgpu/` 抽出，那里的每个数都对过
`algorithms/packages/` 里对应的上游模型，那些副本来自组里的仓库
<https://github.com/zhanglabtools>（STAGATE、STALIGNER、STAMARKER、STAGE、
STASCAN、STALOCATOR、STAMAPPER、STAVELO、STACAME、STAMO、STAX、STAVAG、
STADIFFUSER）。`tests/` 里的 float64 参考写自那些源码（`STASCAN/model.py`、
`STACAME/…`、`STALOCATOR/…` 等），不写自移植代码：同一个错误抄进对拍的两侧是
能过的。

这份出处还没覆盖三件事，写在这里而不是等人去发现：

- 上游是**打过补丁的工作副本**；补丁本身和每份参考所读的提交都在 `spatia` 的
  `algorithms/MANIFEST.json`，不在本仓库；
- 有少数参考的初值取自移植自己的初始权重（`check_epoch.py`、`check_stacame_step.py`），
  所以初值错了它们看不出来——这是一条没被覆盖的轴，不是算术问题；
- 没有任何检查跑下游对照（聚类、ARI、标签一致性），所以目前只证明了数值一致。
  `docs/acceptance.md` 是逐个工具补这一层的阶梯。

设计取舍与每一步的实测代价记在那个仓库的 `docs/gpu-port-survey.md`。
