# statools

把课题组 14 条空间组学算法做成一套能直接调用的 Python 包：numpy 主机侧 + WGSL 设备计算，
不需要 torch、CUDA runtime 或 nvcc。

**结论**：14 条算法各有一个公开入口，全部可以从 `import statools` 调到；其中 9 条在作者自己的
教程数据和参数上复现了作者的数字（L2），3 条跑通但没有作者数值可对，2 条卡在
尚未移植的那一半流程上。每一次调用都写出输入摘要、参数规则和确定性类别，不写判决。

## 先看这张表

每条算法线要回答两个问题：

- **算法对不对**：同一份输入分别喂给上游实现和这里的实现，比对一步的前向、每一个梯度、
  以及一次参数更新（下称"对拍"）。
- **结果对不对**：在作者自己的教程数据和参数上跑一遍，看数字是不是作者那个数（下称 L2）。

两列都过，这条线才算可用。下表 L2 一栏除非注明，都是 ARI（聚类与作者标注的一致度，1 为完全
一致）；"已测·无对照"指教程本身不印数字，只能核对形状与规模。

| 算法 | 公开入口 | 对拍对象 | L2 参照 → 结果 | 状态 |
| --- | --- | --- | --- | --- |
| STAGATE | `stagate` | 设备端一个训练 epoch 与 numpy 参考逐张量比对（`check_epoch`） | 教程 0.60 → **0.6163**（151676） | 已复现 |
| STAX | `stax` | 一步前向 + 全部参数梯度（`check_stax`），跨步（`check_stax_steps`） | 12 切片均值，上游 `Model.fit` 0.5305 → **0.5143**（平滑后 0.5579 / 0.5407） | 已复现 |
| STAMarker | `stamarker` | 分类器一步 + 显著性（`check_stamarker`） | 教程五成员 0.5282 → 成员均值 **0.5124**、共识 **0.5229**；marker 半两档损失都测：上游 batch 损失下分类器塌缩（每成员把 63–88% 的 spot 判给同一个类），表 AUC 0.740；换类轴交叉熵 **0.909**，域不变（两档 ARI 1.0000） | 已复现 |
| STAligner | `staligner` | triplet 与整个 epoch（`check_staligner`）；MNN 对上游 `create_dictionary_mnn`（`check_mnn`） | 教程 0.6260 → **0.6080**；同一 latent 换 k-means 是 0.3241 | 已复现 |
| STACAME | `stacame` | MMD/判别器（`check_stacame`），联合步 vs float64（`check_stacame_step`） | 教程 0.644（mouse）/ 0.423（human）→ 三 seed：mouse **0.7335**、human **0.4766**（均值） | 已复现（差在 seed 波动内） |
| STAMapper | `stamapper` | 有监督模块一步（`check_stamapper`） | 教程 0.869 / 0.596；端口跑通同一迁移任务（上游代码同数据复现 0.86495）→ **0.4362 / 0.2883**（500 步） | 未完成：缺 minibatch 采样路径 |
| STALocator | `stalocator` | 对抗核心（`check_stalocator`）、localization 半（`check_stalocator_site`）、GW 对 POT（`check_gw`） | 教程不印数字：两半各 5,000 步跑通，输出是到最近 spot 的映射与距离表 | 已测·无对照 |
| STAMO | `stamo` | 一步 vs float64 第二实现（`check_stamo`），host 环（`check_stamo_loop`），guidance 图对上游 | 教程级运行要走 torch runner，本包只跑宿主侧与一步；指导图作为输入被摘要 | 未完成 |
| STAGE | `stage` | 一步的 latent、重建与三个损失（`check_stage`） | 同协议 200 epoch：上游 `decoder(coords)` 0.168 → 端口 **0.133**（教程训 10,000 epoch）；同权重同 latent 下两个解码器逐位一致，差在训练轨迹与 seed 波动 | 已复现 |
| STADiffuser | `stadiffuser` | 采样器与它调用的去噪器（`check_stadiffuser`） | 作者模型同矩阵 0.100 → **0.111**；PCA(32) 天花板 0.132 | 已复现 |
| STASCAN | `stascan` | logits、损失与全部梯度（`check_stascan`）；卷积核（`check_conv`、`check_conv_bwd`） | 教程 50/57（0.8772）→ **49/57（0.8596）** 验证集准确个数 | 已复现 |
| STAVelo | `stavelo` | 一步的全部参数梯度（`check_stavelo`） | 教程不印数字：结构 3,430 spot / 19,954 边 / 1,000 基因与教程一致；`filter_and_normalize` 按 scvelo 0.2.5 重做（1,000 基因取自 6,441 个过筛基因，拟合 cos(ds) **0.660** / cos(du) **0.942**） | 已测·无对照 |
| STAVAG | `stavag` | 与上游自己的 `DVG_detection`/`TVG_detection`/`gene_modules` 逐项（`check_stavag`） | 教程不印数字：Case I 跑通，78/67 个 DVG，并集 134 个基因切成模块 [5,11,17,23,32,46] | 已测·无对照 |
| SEAREG | `seareg` | LightGCN 步 vs float64 转写（`check_seareg`），adaptive depth gate（`check_seareg_gate*`） | T6 bpr 0.15345 → **0.15536**；T1 0.44455 → 0.46498（bpr 越低越好） | 已复现（motif 隐层未移植） |

**9 条已复现，3 条有测量但没有作者数值可对，2 条未完成。**
未完成的两条缺的是流程而不是数据：STAMapper 的 scRNA 参考在本机，缺消费它的迁移 pipeline；
STAMO 的教程级运行需要 torch 环境，本包覆盖的是宿主侧装配与一步计算。

运行命令、数据来源和每个数的复算口径在 [验收记录](docs/acceptance.md)。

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
statools.stamapper(adata)                                 # 图侧；迁移侧待移植

# 多模态与重建
statools.seareg(peaks_adata)                              # spot × peak 图
statools.stamo({"rna": rna, "atac": atac}, guidance=edges)
statools.stage(adata)                                     # 由坐标恢复表达
statools.stadiffuser(adata)                               # 扩散去噪 + 自编码器
statools.stascan(adata, image_dir)                        # H&E 切片分类

# 动力学与基因模块
statools.stavelo(adata)                                   # spliced/unspliced 速率
statools.stavag(adata, var_names=names)                   # DVG/TVG + 基因模块
```

除 `stamarker` 外都可以不传 `n_domains`：默认值是教程自己的那个数。论文之间比 ARI 时 k 和
对照都是固定的，改默认值会让两边的数不可比。要引擎替你读一个数就传 `None`（见下）。
`statools.stax` 的默认 7 是教程在十二条切片里八条上的数，151669-151672 用 5。
参数与默认值以 `python -m statools schema <tool>` 为准；schema 由签名生成，不另存一份。

## 三个设计决定

### 1. torch-free：省掉的是部署，不是精度

前向、反向、优化器都在 WGSL 里显式实现，没有 autograd 后备。代价是每个梯度都要单独验证
（这就是对拍那一列的由来），收益是把 torch/CUDA 整棵树从部署里拿掉：直接依赖只有 numpy 和 wgpu。
性能不是这条线的目标，每个任务的耗时见验收记录。

### 2. 参数不是魔法数

`n_domains` 的默认值是**教程自己的那个数**，并且记录把它写全：`rule: "the tutorial's
count (comparable to a published ARI)"`。把它标成"教程的数"而不是"工具默认"，读者才知道它是
沿用约定、不是从这个切片量出来的。调用方传别的值，记录就写 `rule: "caller"`。

`n_domains=None` 是显式的另一条路：让 mclust EEE 在预声明区间 4..12 上拟合、BIC 取最大，
整条曲线、与次优的差、后验模糊比例一起进记录，并标出这个选择算不算数。它是"看看引擎怎么读"，
不是"替你判断组织几层"——在 DLPFC 151676 上 BIC 选 11（注释是 7），轮廓系数选 4，
bootstrap 稳定性选 12，三个准则没有一个落在真值上。

`stamarker` 也沿用教程的数，但只能显式给定，不能传 `None`：它的成员与共识必须切在同一个
数上，逐成员扫会改变共分配率的分母。

`marker_loss` 记录的是损失的身份，不是"是否默认"。默认 `"batch"` 是作者自己的组合——沿 batch
轴的 softmax 再交给类轴交叉熵——它让分类器塌缩：每个成员把 63–88% 的 spot 判给同一个类，于是每个域
拿到同一份梯度，作者那张表每个域列的是同一批基因。`"class"` 把 logits 直接交给类轴交叉熵，
是偏离上游的那一档；域划分不变（两档之间 ARI 1.0000），marker 表才分得开域（AUC 0.740 →
0.909）。默认不动，所以不写这个参数的调用仍可与作者的表对照；summary 和记录都写明这一档，
并附分类器每个成员的 argmax 类计数作为塌缩检查。

聚类引擎是命名而非可调用对象：`cluster="mclust_eee"`，因为同一份嵌入在 k-means 下 ARI 0.3241、
在 mclust EEE 下 0.6080——引擎是结果的一部分，记录里必须带名字。

### 3. 记录里没有判决

`statools.run/1` 的清单只写证据：每个参数的值、规则、依据，输入（表达矩阵、坐标、以及
调用方给的指导图）的 sha256，环境，确定性类别，以及哪些字段是模型推断。它**没有**
`verdict` / `passed` / `audit` 字段——判决只能在调用方那边产生。两侧分开，才有"这个数出自
哪次运行"和"这次运行可不可信"分别可查。

## 共享输入与命令行

- **坐标可以是 2 列或 3 列。** `prep.spatial_coords` 原样保留宽度，半径图按所有列计算欧氏距离；
  `stagate`、`stamarker`、`seareg` 不再截到 `[:, :2]`，第三个坐标参与构图。
- **`statools.filter_genes(counts, genes=None, min_cells=0, min_counts=0)` 只过滤基因**，
  返回 `(counts, genes, kept_idx, report)`。行永远不变：输出第 i 行就是输入第 i 行。
- **命令行：**

```bash
python -m statools run stagate --in slice.npz --out runs/one \
    --params '{"n_epochs": 100}'
```

  `--in` 收 `.npz`（`x`、`coords`，可选 `genes`/`truth`；点号键嵌套成多模态，如 `rna.x`）
  或 `.h5ad`（需要 `[prep]`）；`--out` 写 `run.manifest.json`、`summary.json` 与 `arrays.npz`。

## 依赖

基础安装只有 `numpy` 和 `wgpu`。其余按用途懒加载，不装也能跑不相关的东西：

| 安装项 | 用途 |
| --- | --- |
| 基础 | `numpy`、`wgpu` |
| `[prep]` | scanpy、scikit-misc：`seurat_v3` 的 HVG |
| `[knn]` | scikit-learn：MNN 近邻、LSI 的归一化与随机 SVD |
| `[cluster]` | pymclustR：mclust 聚类（域划分的默认引擎） |
| `[lgbm]` | LightGBM：STAVAG 的提升树统计量 |
| `[keras]` | 只装 h5py，读 STASCAN 上游导出的 VGG16 权重；不装 Keras / TensorFlow |

判据是这条库承担的是不是真活：LightGBM 的统计量就是提升树本身，`seurat_v3` 就是 scanpy 的
LOESS，mclust 就是 mclust。一个公式拉进整棵树的情况不在此列，那些手写。

## 验证怎么跑

```bash
python -m tests.quick           # 无设备、无额外依赖
python -m tests.check_all       # 逐子进程，默认每项 900 s
./scripts/ci_local.sh           # lint + unit + 接口契约
./scripts/ci_local.sh --full    # 另跑全部 check_*.py
```

`upstream/` 存着对拍用的上游源码副本，`tests/check_upstream.py` 逐文件核对 hash。
L0t 的对拍在独立的 torch 环境里跑，不把 torch 加回运行依赖。
L2 驱动是 `tools/run_l2_<tool>.py`，数据路径由 `STATOOLS_DATA` 指向。

## 给 agent：skill 从注册表渲染

```bash
python -m statools skill --path     # wheel 里的 plugin 根目录
python -m statools skill --install  # 放进 ~/.claude/skills/statools
```

`SKILL.md` 把问题路由到入口，`references/<id>.md` 是每个工具的契约页。页面不是手写的：
工具多一个参数，下次渲染就多一行；工具被删，路由与参考页同时消失。唯一手写的是路由表
（`statools._skill.ROUTES`），因为"什么问题交给哪个入口"是判断，签名读不出来。

## 打包

同一份 wheel/sdist，pip 与 uv 通用：

```bash
uv build --no-sources       # 或 python -m build
```

## 来源与版本

代码从 `spatia/algorithms/wgpu/` 抽出，上游是 [zhanglabtools](https://github.com/zhanglabtools)
各算法仓库；打过补丁的源码副本与 `MANIFEST.json` 在 `upstream/`，L2 的数字按这个 pin 复算。
项目处于 0.x：未被使用的公开函数可以在 minor 版本调整；一旦被论文或下游使用，删除或签名变更
按 NEP 23 提前两个 minor 发 `DeprecationWarning`。

许可见 [LICENSE](LICENSE)。
