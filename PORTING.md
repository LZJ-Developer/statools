# statools 移植进度

> 本文件是移植进度的唯一记录：每条算法现在走到哪一步、它的数字出自哪次运行、还缺什么。
> 使用与安装见 [README](README.md)；每个数的复算命令与数据来源见 [验收记录](docs/acceptance.md)。
> 机器可读的契约（参数、错误码、schemas）以 `python -m statools schema <tool>` 为准。

## STADiffuser 三维查询更新（2026-12-16）

[实测、迁移与复算](docs/stadiffuser-metal.md) 记录 Metal 上的原始对照、修正版本与实验路径。
旧版查询按自身最小值重新编码，训练漏用了 z_division。新版本训练和查询共用训练原点与尺度。
历史三维结果请按旧 pin 复现，新分析需重跑训练与生成。半径图使用原始 XYZ 距离，孤点查询拒绝。
原默认保留 SpaAE、量化 U-Net 和 DDPM1000。可显式选择 sampler="ddim"、denoiser="mlp256"
和 conditioning="continuous"。三者均不改变直接使用 SpaAE latent 的约定。

M2 Max 上，T4 小区域同一 DDIM100 预算的公开入口中位耗时由 2.512 秒（U-Net）降至
0.536 秒（连续坐标 MLP）。三种子、十次采样的 S11 留片观察值空间相关为 −0.0017
（连续坐标 MLP）。现有证据仅支持实验性提速，不能据此声称能恢复未见平面的空间表达。
下表保留历史教程口径。

## 历史等价移植的两条判据

修复缺陷、引入近似和扩展交互能力的验收方案见 [ADR 0014](docs/adr/0014-algorithm-evolution.md)。下表描述已有移植基线。

每条算法线要回答两个问题，两个都过才算可用：

- **算法对不对（对拍）**：同一份输入分别喂给上游实现和这里的实现，比对一步的前向、每一个
  梯度、以及一次参数更新。
- **结果对不对（L2）**：在作者自己的教程数据和参数上跑一遍，看数字是不是作者那个数。

"作者那个数"指同一份教程数据与参数下的同一量级，不是逐位相等。每一行都写了差多少，"已复现"
是据此下的判断，不是套一个阈值：有的差落在 seed 区间内（STAGE 十 seed 跨 0.0415–0.1638，
端点就在作者一侧），有的差说明端口略逊（SEAREG 的 bpr、STASCAN 少对 1 个）。读那一行的数，
别只看状态标签。验收记录里另有一张阈值提议表，尚未逐条落成判据。

## 现状（2026-12-03）

每条算法各有一个公开入口，全部可以从 `import statools` 调到。L2 的对照逐条写在表里：
STAGATE、STAMarker、STAligner、STACAME、STAMapper、STASCAN、SEAREG 七行对的是作者给出的数
（教程、论文或随附的教程结果）；STAX、STAGE、STADiffuser 三行对的是同一协议下上游一侧的重跑
（STAX 的教程数只作参照，STAGE 与 STADiffuser 的教程不印数字）；STALocator、STAVelo、STAVAG
三行跑通，但教程只给形状与规模，没有可对的数；STAMO 的教程级运行 2026-11-30 由端口自己跑通，
但对手是上游 2026-11-29 的同输入运行、两边的口径有四处不同，只对形状与跨模态 ARI。每一次调用
都写出输入摘要、参数规则和确定性类别，不写判决。

下表 L2 一栏除非注明，都是 ARI（聚类与作者标注的一致度，1 为完全一致）；151673 / 151676 是
DLPFC 教程用的两个切片编号；"已测·无对照"指教程本身不印数字，只能核对形状与规模。

| 算法 | 公开入口 | 对拍对象 | L2 参照 → 结果 | 状态 |
| --- | --- | --- | --- | --- |
| STAGATE | `stagate` | 设备端一个训练 epoch 与 numpy 参考逐张量比对（`check_epoch`） | 教程 0.60 → **0.6163**（151676）；151673 上 **0.5814** vs 上游 0.5147 | 已复现 |
| STAX | `stax` | 一步前向 + 全部参数梯度（`check_stax`），跨步（`check_stax_steps`） | 教程 0.5763；12 切片均值，上游 `Model.fit` 0.5305 → **0.5143**（平滑后 0.5579 / 0.5407） | 已复现 |
| STAMarker | `stamarker` | 分类器一步 + 显著性（`check_stamarker`） | 教程五成员 0.5282 → 成员均值 **0.5124**、共识 **0.5229**；marker 表的两个损失档都测：上游 batch 损失下分类器塌缩（每成员把 63–88% 的 spot 判给同一个类），表 AUC 0.740；换类轴交叉熵 **0.909**，域不变（两档 ARI 1.0000） | 已复现 |
| STAligner | `staligner` | triplet 与整个 epoch（`check_staligner`）；MNN 对上游 `create_dictionary_mnn`（`check_mnn`） | 教程 0.6260 → **0.6080**；同一 latent 换 k-means 是 0.3241 | 已复现 |
| STACAME | `stacame` | MMD/判别器（`check_stacame`），联合步 vs float64（`check_stacame_step`） | 教程 0.644（mouse）/ 0.423（human）→ 三 seed 均值：mouse **0.7532**、human **0.5000**（2026-12-03 MNN fix 后；同驱动 `--mnn-pca 0` 的 raw-block 对照 0.6767 / 0.4507） | 已复现（差在 seed 波动内） |
| STAMapper | `stamapper` | 有监督模块一步，含 minibatch 掩码（`check_stamapper`） | 教程 0.869 / 0.596；上游同数据 0.86495 / 0.59467（500 epochs）→ 端口 seed 1234（准确率 / macro F1）：整图 500 步 **0.8642 / 0.6153**；minibatch 8192 500 步（125 epochs）0.8589 / 0.5374；2,000 minibatch 步 × h_dim 512（4 步/epoch，即 500 epochs）**0.8765 / 0.6096**，seed 1/2/3 为 0.8756/0.6518、0.8757/0.5757、0.8742/0.6034（以上 dropout=0；默认 dropout 复测 0.8676–0.8740 / 0.5899–0.6002，见下方缺口表） | 已复现：2,000 步四 seed 准确率均高于作者实测（默认 dropout 下同样成立）；macro F1 三高一低 |
| STALocator | `stalocator` | 对抗核心（`check_stalocator`）、localization 半（`check_stalocator_site`）、GW 对 POT（`check_gw`） | 教程不印数字：两半各 5,000 步跑通，输出是到最近 spot 的映射与距离表 | 已测·无对照 |
| STAMO | `stamo` | 一步 vs float64 第二实现（`check_stamo`），host 循环（`check_stamo_loop`），guidance 图对上游 | 教程不印数字。端口 2026-11-30 教程级实跑（同输入、300 epoch 上限）：**7 个域**、两模态 latent ARI **0.7057**、早停在 **225/300**（best 194）、训练 3,871.9 s。上游 2026-11-29 同输入跑的是**上游 torch 包**（`omics-stamo-1.0.0`）：7 个域、ARI 0.5029、91/300、1,371 s。两边口径四处不同（一次拟合 vs 预训练→FGW→微调、log1p peak vs LSI、mclust EEE vs tied GMM、225 vs 91 epoch），ARI 不作高下比较 | 已对拍·教程级已跑（口径不同） |
| STAGE | `stage` | 一步的 latent、重建与三个损失（`check_stage`） | 同协议 200 epoch，读数是逐基因 Pearson：上游 `decoder(coords)` 0.168 → 端口 **0.133**（教程训 10,000 epoch）；同权重同 latent 下两个解码器逐位一致，差在训练轨迹与 seed 波动 | 已复现（对上游同协议重跑；教程不印数字） |
| STADiffuser | `stadiffuser` | 采样器与它调用的去噪器（`check_stadiffuser`）；NeighborLoader 批次与 PyG 2.7.0 记录的批次逐项一致（`test_neighbor_batches_match_the_recorded_loader_batches`：种子、两跳节点顺序、遍历序边表） | 作者模型同矩阵，逐基因重建 Pearson 0.100 → **0.111**；PCA(32) 天花板 0.132 | 已复现（对上游重跑；教程不印数字） |
| STASCAN | `stascan` | logits、损失与全部梯度（`check_stascan`）；卷积核（`check_conv`、`check_conv_bwd`） | 教程 50/57（0.8772）→ **49/57（0.8596）** 验证集准确个数 | 已复现 |
| STAVelo | `stavelo` | 一步的全部参数梯度（`check_stavelo`） | 教程不印数字：结构 3,430 spot / 19,954 边 / 1,000 基因与教程一致；`filter_and_normalize` 按 scvelo 0.2.5 重做（1,000 基因取自 6,441 个过筛基因，拟合 cos(ds) **0.660** / cos(du) **0.942**） | 已测·无对照 |
| STAVAG | `stavag` | 与上游自己的 `DVG_detection`/`TVG_detection`/`gene_modules` 逐项（`check_stavag`） | 教程不印数字：Case I 跑通，两路各 78 / 67 个 DVG，去重后 134 个基因切成模块 [5,11,17,23,32,46] | 已测·无对照 |
| SEAREG | `seareg` | LightGCN 步 vs float64 转写（`check_seareg`，含 `kout`），adaptive depth gate（`check_seareg_gate*`），多切片公开路径 vs L2 驱动（`check_seareg_multislice`：2 epoch 的 bpr 序列 0.680126 / 0.555086，打印精度一致），peak–gene 表 vs 图脚本 JSON（`check_peak_gene_p22`：9,205 基因 / 39,898 对 / 13,147 对 BH<0.05 / 最佳 0.185 对空模型中位 0.015） | T6 bpr 0.15345 → **0.15536**；T1 0.44455 → 0.46474（bpr 是 Bayesian Personalized Ranking 损失，越低越好；T1–T6 是教程里的任务编号）；motif 传播与逐域对比已导出 | 已复现 |

**对的是作者给出的数的七行：STAGATE、STAMarker、STAligner、STACAME、STAMapper、STASCAN、
SEAREG。STAX、STAGE、STADiffuser 对的是上游重跑。STALocator、STAVelo、STAVAG 只有形状与
规模可对。STAMO 教程级已跑但口径与上游不同。**

STAMapper 的 scRNA 参考已在本机自己的环境里跑通，剩下的差异是模型结构与选轮判据，不是流程
（逐项见下表）。STAMO 的教程级运行 2026-11-30 由端口自己跑通；上游那一行是 2026-11-29 用
`omics-stamo-1.0.0` 跑的同输入结果。两边差在四处：一次拟合 vs 预训练→FGW→微调、peak 用
log1p 计数 vs 教程的 LSI、域用 mclust EEE vs tied GMM、早停落在 225 vs 91 epoch。所以可比的是
形状（9,370 spot、两模态各 4,527 / 17,391 列、7 个域）与跨模态 ARI 的量级，不是高下。

运行命令、数据来源和每个数的复算口径在 [验收记录](docs/acceptance.md)。

STAGATE 是第一个被产品调用的入口：`spatia` 的 stagate 卡在 `SPATIA_STAGATE_ENGINE=statools`
下调用 `statools.stagate`，同一输入（DLPFC 151673，1 000 epochs）与作者实现的划分
**ARI 0.9278**，端口 run record 随 `result.h5ad` 的 `uns['statools']` 落盘。这条接缝上查出
的硬约束（`requires-python>=3.11`、anndata 0.13→0.11 的写入方、按工具解释器）记在
`spatia/docs/decisions.md` 的 2026-12-12 条目。

## 速度（已测到哪一步）

主表回答"对不对"，这一节回答"贵不贵"。只有同卡、同数据的配对才写成对比；没有配对的只列端口
自己的墙钟，不拿它和论文里的数字比。本机 GPU 是 RTX 5090，上游一侧是**同一张卡上我们转写的
torch 实现**（`tools/run_torch_*.py`），不是作者机器上的原版——跨卡、跨机器的数字只作记录。

| 配对 | 端口 | 同卡上游 | 比 |
| --- | ---: | ---: | --- |
| SEAREG T1–T5，每优化步 | 1 | 3.9–4.1× | 端口快 3.9–4.1× |
| SEAREG T6，500 epochs | 2 046.0 s（5090，2026-11-29 复跑） | 2 659.8 s（RTX 3090） | 跨卡，不作结论 |
| STAMapper（18 586 × 30 370） | 2 000 minibatch 步（500 epochs）**140.6–142.6 s**；整图 500 步 **31.9 s**；minibatch 500 步（125 epochs）**33.3 s** | 未测 | — |
| STAMO 教程级（9 370 spots，4 527 RNA / 17 391 CUT&Tag，73 步/epoch） | 实跑 **3 871.9 s / 225 epoch ≈ 17.2 s/epoch**（2026-11-30，含约 290 s 的一次性聚类尾巴；单 epoch profile **15.1 s**，206 ms/步） | 1 371 s / 91 epoch ≈ 15.1 s/epoch（torch 环境跑的是上游代码） | 每 epoch 相当；端到端不可直接比——端口跑到 225 epoch 才早停 |

端口自己的墙钟（无配对，仅供估预算）：STAMarker 5 成员 × 400 epochs **95.5 s**；STASCAN
200 epochs **273 s**；STAVAG Case I **17.6 s**；STAVelo 1 000 epochs 的 epoch 循环 **9.4 s**；
STALocator 5 000 集成步 **44.5 s** + 5 000 定位步 **20.6 s**；STAGATE 151676 1 000 epochs
**16.9 s**；STAMapper 2 000 minibatch 步 **140.6–142.6 s**（h_dim 512），整图 500 步 31.9 s、
minibatch 500 步 33.3 s；STAligner 14 364 spots × 1 000 epochs **90.0 s**；STADiffuser
151676（30 AE epochs + 100 去噪步 + 采样）**218.7 s**（2026-12-03，常驻缓冲区；同日优化前
基线 737.9 s，机器带并发负载，倍数按受控 A/B 的 2.0× / 1.67× 引用）。

同形状、同卡的逐单元配对见 `tools/bench_tools.py`（2026-12-03，RTX 5090，共享卡）：

| 工具 | 单元 | 端口中位 | 同形状 torch | 比 |
| --- | --- | ---: | ---: | --- |
| STAGATE | epoch（3 639 × 3 000） | 4.70 ms | 3.60 ms | 端口慢 1.31× |
| STAX | epoch（3 639 × 5 000，全批） | 18.89 ms | 20.19 ms | 端口快 6% |
| STAGE | step（512 × 3 000） | 6.05 ms | 6.06 ms | 相当 |
| STAGE | step（455 行平均批） | 5.33 ms | 6.06 ms | 端口快 12% |
| STASCAN | step（32 × 224²） | 143.0 ms（p10 142.7，2026-12-07 复测） | 50.60 ms（FP32） | 端口慢 2.8×（已知卷积 kernel 受限） |
| STACAME | epoch（21 986 × 200/500） | 108.05 ms | 343.0 ms | 端口快 3.2× |

STASCAN 的 143.0 ms 是 2026-12-07 的空闲卡复测（`python -m tools.bench_tools stascan`）；
2026-12-03 卷积 8×8 改动前跨 158.9–249.5 ms（p10–中位），差值主要是共享卡负载，不是 host
问题（ADR 0009 已归到卷积 kernel 效率）。其余行 p10–p90 的扩散小于 5%。

**端到端墙钟（2026-12-07 复测；同数据、同轮数，但不是逐单元配对）**

作者一侧是 `runs/*/summary.json` 的 `wall_ms`（本卡 cuda:0 上跑作者实现的金色 run）；
端口一侧是 `/usr/bin/time` 量的驱动整进程（含导入、读盘与聚类）。两侧切片不同：
作者 run 用 151673（3,639 spots），驱动默认 151676（3,460 spots）。

| 工具 | 作者实现（金色 run） | 端口（驱动） | 比 | 复算 |
| --- | ---: | ---: | --- | --- |
| STAGATE | 10.8 s（`run-stagate-1793803867489`，1000 轮） | 14.5 s | 慢 1.3× | `python tools/run_l2_stagate.py 1000` |
| STAX | 10.1 s（`run-stax-1793773999230`，300 轮） | 19.2 s | 慢 1.9× | `python tools/run_l2_stax.py 151676 300` |
| STAGE | 242.6 s（`run-stage-1793775201915`，40,000 步） | 93.0 s（15,000 步） | 每步 6.1 → 5.7 ms | `python tools/run_l2_stage.py 5000 512` |
| STALocator | 62.7 s（`run-stalocator-1793783234390`） | 68.8 s | 慢 1.10× | `python tools/run_l2_stalocator.py` |
| STACAME | 762 s（`run-stacame-1792946848683`，T1，21,986 spots） | 69.8 s（T4，4,340 spots） | 数据不同，不给比值 | `python tools/run_l2_stacame.py` |
| SEAREG | 2,659.8 s（RTX 3090，`docs/acceptance.md`） | 1,958.5 s（RTX 5090） | 跨卡，不作结论 | — |

STACAME 的端口墙钟只对 T4（4,340 spots）；同数据的配对是 T4 教程计时 436 s（作者机器）
对端口 69.8 s。SEAREG 的同卡证据是同形状逐单元 3.9–4.1×（上表），不是这组跨卡墙钟。

资源（2026-12-03，同机实测）：设备空载显存 **wgpu 225 MiB / torch 584 MiB**（都是框架
与驱动上下文，不含数据）；安装体积 **statools venv 777 MB / torch 环境 8.5 GB**，且上游
每个工具通常还要自己的环境。STADiffuser 全流程稳定在 481 MiB；上游 STAMO 那次运行
上报的峰值是 0.395 GB（口径以那条 run 为准，未在本机复测）。

逐单元配对目前是 SEAREG T1–T5 一条（`run_torch_seareg.py` 记了逐步时间），加
`bench_tools.py` 里五个同形状 kernel 的对拍；其余工具的配对脚本（STAGE、STADiffuser、
STAVelo、STAX）只记了得分或没记时间。上游每个工具要独立环境（torch + DGL/pyG +
各自版本），补齐整条端到端速度表仍要给每个工具各做一次同卡跑。

STAGATE 的整跑墙钟此前口径没记全（151673 的"每 epoch 是上游 CPU 的几十倍"与 151676 的
1 000 epochs / 16.9 s 不可能同时成立）。2026-12-07 的端到端表重测后那条作废，上表的
STAGATE 行仍是同形状单 epoch 的 kernel 对拍，两处不互相引用。

### Python 聚类与 STASCAN 探针（2026-12-16）

`mclust_eee` 统一用 Python 模块 `mclust_py`（本机发行包 `pymclustR==0.2.1`）。
隐藏 PATH 后，`tests.check_hcvvv`、`tests.check_clustering_sweep` 和
`tests.check_stax_api` 全部通过。初始化时复用已合并簇的物理槽位，按逻辑编号处理
并列距离，float64 代价表从 (2n−1)² 缩到 n²，仍需二次空间。

- 与 `c874f6e` 对照，112 组小输入的合并树逐项相同。取 [P22](docs/adr/0010-stamo-step-cost.md)
  RNA 嵌入前 4,096 行，按 `tests.check_hcvvv._whiten` 处理后执行 `linkage_vvv`，
  合并树完全一致。独立进程峰值 RSS 786 → 403 MiB，单次耗时 9.38 → 7.60 s。
- P22 联合嵌入 18,740 × 50，七组。旧版两次 209.95、201.44 s，新版一次 161.65 s，
  峰值 RSS 3.55 GiB，56 次迭代收敛。新旧各组人数一致，未逐点核对全量新旧标签。
- STASCAN 用 `python -m tools.ablate_stascan --compare-rgb` 在共享 RTX 5090 上交替测量，
  合成输入 32 × 224 × 224 × 3，每组四步。跳过 RGB 输入梯度前后中位数为
  209.84、212.13 ms/步，仅 8/16 对更快。固定掩码下参数梯度逐项一致
  （`tests.check_stascan`）。保留省略无用计算的训练路径，暂不声称加速。

### STAGATE 与 STAX 的同切片复测（2026-12-16）

DLPFC 151676，3,460 spots × 33,538 genes，共享 RTX 5090。先用两个公开入口各跑
两次（20 轮，seed 42，3,000 HVG，半径 150，七组），第二次各阶段耗时如下。
训练含设备初始化与回读，STAX 另有平滑和写回。表内为改动前的单次定位值。

| 秒 | 预处理 | 构图 | 训练 | Python 聚类 | 总计（不含读盘） |
| --- | ---: | ---: | ---: | ---: | ---: |
| STAGATE | 1.039 | 0.071 | 0.365 | 3.274 | 5.675 |
| STAX | 5.826 | 0.073 | 1.011 | 2.104 | 10.052 |

以下按新旧交替顺序测量，预热一对后取各自中位数。对照为本轮修改前的
`prep.py`、`kernels/stax.py`、`stax/_train.py`（与 `c874f6e` 相同）。

- STAGATE 的 `prep.hvg_matrix(x, 3000, "seurat")` 四对 1.036 → 0.652 s，
  基因索引和模型矩阵逐元素相同。`seurat_v3` 的归一化顺序不变。
- STAX 用 5,000 HVG、seed 0。梯度平方和每步从 42 × 4,096 个工作组缩至
  9,179 个，保留求和次序，优化器从四次提交合为一次。两个模型各跑 300 轮，
  每 25 轮读取 mu、rec、stat，12 次逐元素一致。去掉首段后 11 对耗时
  0.812 → 0.779 s，只有 6 对更快且与执行顺序有关，暂不认定稳定提速。
- STAX 的 `_train` 在同一份特征和图上独立重建模型，20 轮八对 1.497 → 1.332 s，
  7 对更快。包含上述优化和首尾读出复用，潜变量、重建矩阵与四个损失值逐项相等。
  单轮首尾共用一份记录。`python -m tests.check_stax_steps` 另用 NaN 填充
  梯度归约缓冲区，检查未写入的尾部不会污染裁剪系数。

完整复算用 `PYTHONPATH=src:. python tools/run_l2_stagate.py 1000`，ARI 0.6163。
`PYTHONPATH=src:. python tools/run_l2_stax.py 151676 300 0` 得到原始 ARI 0.5624、
平滑后 0.5913。均为单切片结果，两个驱动的计时范围不同。

<a id="round-four"></a>

### 组内算法第四轮复测（2026-12-16）

对照采用本轮开始时的工作树，两边共享上一轮 Python 聚类与预处理改动。
GPU 使用共享 RTX 5090，单次对照仅用于排查瓶颈。复算在仓库根目录运行，
设 `PYTHONPATH=src:.`、`OPENBLAS_NUM_THREADS=1`、`OMP_NUM_THREADS=1`、
`PYTHONHASHSEED=0`。所有收益只适用于指定阶段。

**真实数据**

| 方法与复算命令 | 观察值 | 限制 |
| --- | --- | --- |
| STALocator · `python tools/run_l2_stalocator_tool.py 600 123` | MTG 10,000 细胞、DLPFC 151673 共 3,639 个 spot，整次方法调用 61.4 → 44.7 s。集成循环 7.29 → 3.31 s，定位循环 3.49 → 1.69 s。两次均映射 9,913 个细胞，全部预测坐标字节相同，末步损失记录相同 | 每阶段 300 步，单次。新版切片编码移到定位循环之前，整次调用包含该成本。映射比例不衡量位置准确性 |
| STAVelo · `python tools/run_l2_stavelo.py 1000 1000` | 3,430 spots、19,954 条非自环边、1,000 基因。训练计时 12.2 → 7.8 s，两次打印的四个损失值、拟合余弦 0.660 / 0.942、邻域平滑度 0.618 相同 | 单次，驱动在第 1、10、100、末轮读损失。公开入口只需首轮和末五轮，1,000 轮损失回读从 2,000 次减至 12 次 |
| SEAREG · ME13_joint_2187 单分片负采样 | 2,187 × 25,422，10 分片，第一个分片重复用户 3,893,350 次。排序查找 190.49 → 布尔索引 61.50 ms，4 对中位数，抽样逐项一致 | 额外选择 53.0 MiB 布尔表替代约 29.6 MiB 排序键。表大小上限 64 MiB，且每条正边最多摊 32 字节。超限回退 |

SEAREG 复算用 `tools.seareg_case.load("ME13_joint_2187")["x"]`，构造
`seareg._train._Sampler`，seed 1234、10 分片、pn_r 10，分别设置 `mask_limit=0`
及默认值。将 `_raws(0)[0][0]` 的每个元素重复 10 次，送入 `_negatives`，
两边重置相同的 `default_rng(i)`，i 从 0 到 4，跳过首对计时。

**放弃的改动**　`python tools/run_l2_seareg.py ME13_joint_2187 --epochs 6`
使用驱动已有的布尔表。去掉分片同步时第六轮 0.545 → 25.650 s，恢复后 0.555 s。
三次第六轮 BPR 均为 0.527010。保留逐分片同步，不据此推断完整 300 轮性能。
公开入口另用 `tests.check_seareg_api.fixture()` 的 120 × 300 矩阵跑 102 轮，
4 分片、32 维，跨过重分片边界。新旧嵌入相对 L2 差 5.77e−8，旧版自身重跑 5.47e−8。

**SEAREG 上游核查与刷新边界（2026-12-16）**

GitHub 主分支和 Spatia 本地参考目录均指向
[`ebb3a68`](https://github.com/xmyjy/SEAREG/commit/ebb3a689f601fb31987421994bea6de6c53358a3)，
Git 树均为 `9180d637cac96ac28118e1736a1dcd418ff3d829`。保留原有来源标识。
[上游单切片设置](https://github.com/xmyjy/SEAREG/blob/ebb3a689f601fb31987421994bea6de6c53358a3/seareg/defaults.py)
按 spot 数及过滤后的正边数推导。statools 保留固定默认值，
[README](README.md) 示范如何显式设置。运行记录保存实际刷新间隔。

[上游多切片采样](https://github.com/xmyjy/SEAREG/blob/ebb3a689f601fb31987421994bea6de6c53358a3/seareg/multislice/sampling.py)
在第 6 轮开始使用第二次抽样。修复前，公开入口的采样器每 5 轮重抽，
GPU 批次和正则项系数的键却每 10 轮才变化。双切片、四分片的重现用例中，
四个键都曾指向不同的负样本。修复后两个缓存以采样器的实际代次为准。
`python -m tests.check_seareg_api` 验证连续 11 轮内同一键的样本恒定，
默认、间隔 3 及间隔 0 的刷新轮次分别为 1/6/11、1/4/7/10、1。
0 表示只在重新分片时刷新。历史公开入口的轨迹可用 `c874f6e` 回放。
原 T6 驱动已采用 5 轮刷新，其历史 500 轮结果不受此问题影响。

真实 T6 四切片（7,118 个 spot、120,380 个峰、60 个分片）复测。
`python tools/run_l2_seareg.py Embryo_multislice --gpu 1 --epochs 6`
和 `python -m tests.check_seareg_multislice --epochs 6` 在两张 RTX 5090 上
前六轮 BPR 均为 0.680126、0.555086、0.415434、0.384485、0.382940、0.382217。
对照覆盖第一次负样本刷新，未覆盖 50 轮门控更新或完整 500 轮训练。

**算子与接口验证**

- STAligner、STACAME 共用的 `Triplets.grad`。用 `RandomState(21)` 顺序生成
  14,364 × 30 的标准正态 float32 嵌入和三个长度 200,000 的随机行索引。
  原实现分别按三种角色重算，现按锚点计算一次，按三个稳定排序的索引读梯度。
  同设备交替 12 对，每侧每组 6 次，另预热一对。含上传与损失回读的单次中位数
  3.766 → 1.258 ms，12 对均更快，loss、dz 逐项相等。`Triplets.b` 中缓冲区合计
  231,792,100 → 81,392,100 字节，未测全模型显存峰值。训练入口进一步复用 GPU
  上的嵌入。`tests.check_dispatch` 覆盖超过 65,535 个工作组的输入。
- 两种对齐方法仍使用原有近邻集合。`tests.check_staligner` 覆盖设备端梯度、
  别名释放和 float64 对照。`tests.check_stacame_step` 覆盖分类器、MMD 和联合梯度。
  STACAME 接口样例的 20 轮嵌入出现过两种摘要，旧版重跑也出现同样两种结果，
  最大绝对差 1.67e−6。该测试的聚类器固定返回零，不能用于判断对齐质量。
- STAGE 用 455 × 3,000 合成输入和固定投影，删去每步 40 次平方和调度以及
  46 个闲置的 4,096 元素缓冲区。12 对十步计时中位数 66.63 → 63.67 ms，
  仅 6 对更快，每组末步损失一致。暂不声称提速。
- STAMapper 的 `tests.check_stamapper_api.check_cluster_selection` 在 112 步、
  每轮一步时只评估第 100 至 112 轮，省去 99 次整图推理。接口样例预测数组一致。
  STADiffuser 的 `tests.check_stadiffuser_resident` 比较固定全图输入连续三步
  与逐步上传的损失及所有权重，逐项一致。30 轮加一次评估只上传一次固定输入，
  省去 30 次整矩阵上传。两项未测端到端加速。
- STAVAG 的一次置换 SPS，5,000 个含并列值的合成分数，12 对中位数
  11.131 → 0.477 ms，输出相同，消除 2,500 万元素比较矩阵。LightGBM 拟合未改。
  `STAVAG_SRC=$PWD/upstream/stavag/STAVAG python -m tests.check_stavag`
  通过 70 项上游检查。

## 已知缺口与下一步

| 项 | 现状 | 缺什么 | 谁在等 |
| --- | --- | --- | --- |
| STAMapper 训练协议（评审 issue #1 的 F1/F2） | 2026-11-29 已修：有参考时切片行不再进入 loss（去掉哨兵类，改为设备端行掩码，C = 参考类数）；minibatch 改为上游的 epoch 遍历——每个 epoch 对训练行做一次排列、按 `batch_size` 逐批消费、尾批较短（`DataLoader(shuffle=True, drop_last=False)`），不再每步独立抽样。2,000 步 × 8192 在 30,370 行上是 4 步/epoch，即 500 epochs；`patience=100` 与 epoch-500 下限在该预算内不触发（最优 epoch 162–364）。选最优 epoch：`cluster_key=` 给出切片自身聚类的 obs 列时按 AMI 选、从第 100 轮起算（`train_minibatch` 的规则，无 `train_acc>0.9` 那道门；AMI 由本包实现，含超几何零假设的期望，与 sklearn 逐例差 <1e-14），没有该列时退回切片准确率，两者都没有时取最后一步，`training.selector` 写明跑的是哪一条 | 剩余差异是结构性的、不是流程：h_dim 256 默认 vs 512（`hidden=512` 可配）；dropout 已按上游实现并默认开启——0.2 加在每层激活之后（embed 层同样，`CGGCNet` 把自己的 `dropout` 传进 `_build_embed_layer`），0.6 加在注意力系数上，每次前向按计数器哈希重新抽掩码；`dropout_hidden=0, dropout_attn=0` 回到 eval 路径，也是 `check_stamapper` 的 float64 参考所对的口径。上表数字是 dropout 关闭时测的；2026-12-09 默认 dropout（0.2/0.6）复测：2,000 步 h_dim 512 四 seed 0.8730/0.5976、0.8676/0.5899、0.8697/0.5944、0.8740/0.6002（均值 0.8711/0.5955，作者实测 0.86495/0.59467）；整图 500 步四 seed 0.838–0.848 / 0.519–0.556，低于关 dropout 时的 0.8642/0.6153；`num>1` 不算缺口——上游对多个成员没有聚合代码，各自落盘、返回最后一个，默认就是 1；特征归一化已是上游的 `normalize_total(target_sum=None)`（各 block 中位数后 log1p，再逐基因 z-score）；1e4 消融 2026-12-09 已在新协议下复测：**0.8264 / 0.5248** 对默认的 **0.8730 / 0.5976**（同 2,000 步、h_dim 512、seed 1234），即 1e4 损失 0.047 accuracy / 0.073 macro F1（`docs/acceptance.md`）。上游的邻居采样 fanout=50 大于本图平均度，整图传播与采样子图数值一致 | 论文里 STAMapper 那一栏 |
| STAMO 教程级 L2 | 2026-11-30 端口自己跑通（`tools/run_l2_stamo_port.py 300`）：7 个域、跨模态 ARI 0.7057、早停 225/300、3,871.9 s。上游对照是 2026-11-29 的 `omics-stamo-1.0.0` 同输入运行（7 个域、ARI 0.5029、91/300、1,371 s）。guidance 图本端口 21,918 节点 / 36,016 边，上游 21,918 / 57,018 | 同口径对照：一次拟合 vs 预训练→FGW→微调、log1p peak vs LSI、mclust EEE vs tied GMM 三处差异都还在，ARI 差值不能读成优劣。guidance 边数差两万已查明：**不是构图算法，是峰集**——上游先从 125,158 个峰里取 `n_peak=100,000` 个高变峰建图，再用 RNA HVG 可达性把峰筛到 17,391 个（可达即落在基因窗口内，约 17,550 对基因–峰），本端口直接取方差前 17,391 个峰，其中 6,928 个与基因窗口相交、构成 7,049 对（构图函数与默认参数相同；上游见 `service/tools/runners/stamo.py` 的 `propagate_highly_variable` + `subgraph`，端口见 `tools/run_l2_stamo_port.py` 的 `select_hvg`）。要让两次运行真正可比，须按可达性选峰后再跑一次 | 论文里 STAMO 那一栏（可写形状与量级，不写"优于"） |
| SEAREG 调控读数 | 2026-11-29 补齐：每次运行都导出传播后的 peak 表与逐域余弦对比（`peak_activity` / `uns['seareg_peaks']`），`uns['seareg_motif']` 仍是 motif 那一栏；`seareg_regulatory` 提供 distal 选择（`take_distal`，按对比取可用峰的前 10%，可用性来自注释文件）与区间门（`interval_support`，≥50 bp 且 ≥10% 长度）。DNA 图的 `rd` 按上游语义只缩放 peak 分支 | P2G → motif→TF → PWM → RNA 证据链没有移植：它吃外部的 TF 结合与 PWM 表，本包不带这些表，也不该假装有 | 论文里 SEAREG 调控那一栏（distal 部分已可做） |
| 轻量 CI 契约 | 2026-12-09 核对：`./scripts/ci_local.sh` 的默认层已按 glob 跑全部 14 个 `check_*_api.py`（缺文件即失败，不再静默跳过），`--full` 追加 `tests.check_all --strict` 的 L0 差分 | 本机没有 CI，这份脚本就是信号；skip 的契约只计数并明确写「不是发布通过」，不阻断 | 无阻塞 |
| 三物种 STACAME 入口 | 2026-12-07 端到端跑通（鼠 4,540 / 狨猴 28,566 / 猕猴 28,499 spots，同源 2,000 基因、MNN 5,298 对）：24:26 墙钟、`runtime_s` 1,459.6，其中 98% 是 CPU 时间，峰值内存 41.3 GB；三个物种 `n_domains_resolved` 都是 **false**。入口 2026-12-09 入库 `tools/run_l2_stacame_three.py`（此前只存在于 /tmp），三种物种与 `n_domains=None` 的 BIC 路径都冒烟跑通 | 三个物种的 BIC 最优 G 都落在范围上缘 12，按规则记为未分辨并沿用 —— 12 是范围上限、不是选出来的答案。2026-12-09 用保存的联合 latent 把网格扫到 4..24 验证：鼠 23（比 24 只高 55.3，且曲线一路上升，不算稳健内点）、狨猴 24、猕猴 24（仍在上缘，边际 6,147 / 2,642）；BIC 随 G 单调变好，扩大范围只是把截断点后移，所以「扩大 SWEEP」不构成域数的解。SWEEP 是 stagate/seareg/stamarker/stacame 共用的模块常量，改它等于改四处的记录规则，属可比性决定（未改）。host 两处热点已量化：`stacame.py` 的同源块每行重建 `set(genes)`（2026-12-09 提到循环外，profile 省 27.8 s，占该冒烟约 30%）；`_hcvvv.linkage_vvv` 的 (2n−1)² float64 合并代价表在 n=28,566 时 26.1 GB，是 41.3 GB 峰值的主因（写进模块 docstring；换写法会改所有工具的 mclust 初值，未动）。Fig 5 若沿用此结果必须写明「域数=12 为声明上限、BIC 未分辨」 | 论文 Fig 5 的三物种那一栏 |

| 数据对象：Scene / Frame / Table / Points / Affine | 2026-12-12 落地 S1–S4（`_scene.py` + `_xform.py` + `_capabilities.py`，只用 numpy 的 dataclass）。S1：`Scene.wrap` 把现有对象包成单表单帧，属性读转发给表，`prep._unpack` 认它、`_state.publish` 照旧写进表的 `uns`，14 条入口行为不变。S2：`Points`（实例集）+ `Table.region/instance`（按 id 绑定）+ `Scene.aggregate`（跨表按实例 id 联接）；划分是表上的可寻址类别（按实例 id 作用于其他表），不加第二份数据。S3：`Frame.xform`（`Affine` 3×3）沿父链合成，`Scene.points` 可查任意帧，`aggregate` 的坐标一律在 common 帧；成环、缺变换、无根在构造期拒绝。S4：`Card.capabilities`（独立字段，先声明 stagate 的 counts/coords 与 `min_instances=100`）+ `scene_capabilities`（按内容判）+ `answerable` 三态（ok / missing / too_small，按表判）。**14 个工具全部声明**；派生已覆盖 counts / coords / velocity_layers / paired_modalities，labels / peaks / image / homologs / same_frame 无派生，对应行标 `unverifiable`；地址由 schema 透出、不进 `Result`，`Scene.wrap` 必须显式给表名。`tests.quick` 全绿（479 项） | `shared_vars` 等词汇表缺口见 `_capabilities.GAPS`；卡片 `requires` 有约 18 处与代码不符（调查结论，未改），见 `spatia/docs/decisions.md` 同日条目；`answerable` 暂不进渲染页面；S3 的工具侧接线要等第一个真正产出帧变换的工具（十四件工具都不估计变换）。决策与理由在 `spatia/docs/adr/0006-spatialdata-model-and-agent-interface.md`；本仓库只实现判据，不依赖 `spatialdata`、不做 `from_sdata` | 论文 Fig 3（Agentic ready）那一栏 |
| 用户层四动词与 Spatial Link | 2026-12-15 落地 `st.link` / `st.domain` / `st.align` / `st.dynamics`（ADR 0013）：14/14 方法声明 `MethodSpec` 并接入 spatial Link，结果按 `<role>_<method>` 写回、按角色清理，记录含 `resolution` / `output_keys`；`stacame` / `stamo` / `stalocator` 支持多对象 mapping 与逐对象暂存提交；半径图构造委托共享 `_links.spatial_graph`。2026-12-15 补齐剩余项：七种 Link 类型（`spatial` / `slice` / `species` / `modality` / `reference` / `image` / `learned`）均可登记、校验并随 h5ad 往返；`species` / `modality` Link 分别作为 `stacame` 的 `homolog_map` / `stamo` 的 `guidance` 可选输入（显式参数优先），STAMO 的 guidance 同时接受列字典；`st.link(..., precompute=True)` 可选保存 CSR + 坐标摘要，verb 通过上下文内钩子让 `spatial_graph` 直接消费，`tests.check_verbs` 用禁用 `radius_edges` 验证不重建；`python -m statools run` 支持四个动词（`--method` / `--links` / `--key-added` / `--params`）；包内加入 `py.typed` 标记；`tests.quick` 582 项、`check_verbs` / `check_verbs_methods` / `check_verbs_multi` / `check_publish` / 全部 `check_*_api` 通过 | `slice` / `reference` / `image` / `learned` 已有登记/校验/`edges_for` 读取，尚无内建方法直接消费；几何 Link 默认仍只存描述符，预计算 CSR 为显式 opt-in；verb 的 CLI 只支持单对象 AnnData，多对象 mapping 留在 Python API；`py.typed` 尚无 mypy/类型检查 CI 门禁 | spatia 用户层与论文系统抽象那一栏 |

14 条入口现在都构造 `uns['statools']['record']`（`seareg` / `stacame` / `stalocator`
于 2026-11-29 补齐），就地跑与 CLI 都能写出 `run.manifest.json`。

## 四个设计决定

### 1. torch-free：省掉的是部署，不是精度

前向、反向、优化器都在 WGSL 里显式实现，没有 autograd 后备。代价是每个梯度都要单独验证
（这就是对拍那一列的由来），收益是把 torch/CUDA 整棵树从部署里拿掉：直接依赖只有 numpy 和 wgpu。

便携性来自编译链：WGSL 在调用时编成 **SPIR-V**，由 Vulkan 驱动在运行时编译，包不分发任何按
显卡架构预编译的二进制——同一份 shader 在 NVIDIA、AMD、Intel 的 Vulkan 驱动上都能跑
（本机验证环境：wgpu-py 0.33.0，NVIDIA 驱动 580.65.06）。**AMD/Intel 只是编译链层面的推断**：
本机只有 NVIDIA 卡，没有第二家厂商的实测，论文里按这个分寸写。横向性能参考：第三方基准普遍报告
Vulkan 后端在 NVIDIA 上达到 CUDA 的 ~85–100%，个别模型反超（Khronos 的 ML 部署调研与公开
benchmark）；这是外部数字，不是本包测得的。本包自己的性能口径只有 `docs/acceptance.md` 里
逐工具的端到端 step 时间；优化以不改变对拍结果为前提。

### 2. 参数不是魔法数

`n_domains` 的默认值是**教程自己的那个数**，并且记录把它写全：`rule: "the tutorial's
count (comparable to a published ARI)"`。把它标成"教程的数"而不是"工具默认"，读者才知道它是
沿用约定、不是从这个切片量出来的。调用方传别的值，记录就写 `rule: "caller"`。

`n_domains=None` 是显式的另一条路：让 mclust 的 EEE 协方差模型（所有簇共用同一个椭球）在预声明区间 4..12 上拟合、按 BIC 取最大，
整条曲线、与次优的差、后验模糊比例一起进记录，并标出这个选择算不算数。它是"看看引擎怎么读"，
不是"替你判断组织几层"——在 DLPFC 151676 上 BIC 选 11（注释是 7），轮廓系数选 4，
bootstrap 稳定性选 12，三个准则没有一个落在真值上。

`stamarker` 也沿用教程的数，但只能显式给定，不能传 `None`：它的成员与共识必须切在同一个
数上，逐成员扫会改变共分配率的分母。

**STAMarker（2026-12-16）** 默认使用 `marker_loss="class"`，对 logits 直接计算类别交叉熵。
复现旧版请指定 `marker_loss="batch"`。两者均记录实际损失及各成员的预测类别计数。
用 `PYTHONPATH=src .venv/bin/python tools/run_l2_stamarker_markers.py --section 151673`
复算，另一切片传 151507。固定 5 成员、400 + 300 轮、seed 42，比较同方法两种训练目标。

| DLPFC | 平均 marker AUC | 前 20 基因召回 | 最大类别占比（成员均值） | 第六层 AUC |
| --- | ---: | ---: | ---: | ---: |
| 151507 | 0.740 → 0.909 | 0.40 → 0.74 | 0.763 → 0.278 | 0.970 → 0.617 |
| 151673 | 0.544 → 0.926 | 0.21 → 0.74 | 0.997 → 0.183 | 0.640 → 0.968 |

箭头从 batch 指向 class。每张切片两次域划分间 ARI 都是 1。选择 class 的依据是
分类塌缩减轻且平均排序改善。标记集来自同切片人工分层与表达矩阵，缺少独立生物学验证。
151507 第六层召回从 0.75 降至 0.30，151673 第五层 AUC 从 0.952 降至 0.931。

**STAMO（2026-12-16）** 对称内积解码的负例已排除相邻边的两个方向。
旧实验按 `c874f6e` 回放。表中的 225 轮结果属于历史版本，新版只复测了 P22 首轮。
冲突统计与计时见 [ADR 0010](docs/adr/0010-stamo-step-cost.md)。

聚类引擎是命名而非可调用对象：`cluster="mclust_eee"`，因为同一份嵌入在 k-means 下 ARI 0.3241、
在 mclust EEE 下 0.6080——引擎是结果的一部分，记录里必须带名字。

### 3. 记录里没有判决

`statools.run/1` 的清单只写证据：每个参数的值、规则、依据，输入（表达矩阵、坐标、以及
调用方给的指导图）的 sha256，环境，确定性类别，以及哪些字段是模型推断。它**没有**
`verdict` / `passed` / `audit` 字段——判决只能在调用方那边产生。两侧分开，才有"这个数出自
哪次运行"和"这次运行可不可信"分别可查。

### 4. 接口的读者是 agent，不只是人

Scanpy / Squidpy 那一代工具包按"人读教程、看图判断、凭记忆复现"设计，抽象是对的，隐含假设
不再是。这个包保留它们的抽象（一个共享对象、一组入口、docstring 就是文档），把三件人本来
负责的事交给接口自己：

- **选入口**：`find` 按问题词排序，命中带 `cost`；`schema <tool>` 的卡片写明
  `fails_as`（错数长什么样）与 `cost`；"不能用来做什么"直接读 docstring 的 `Not for`，
  不存第二份。
- **判结果**：记录只写证据（决策 3）；`docs/usage-errors.md` 把"看起来对的错数"列成清单，
  每条给出能抓住它的检查。
- **重跑**：就地写回走 `_state.publish`——本次不再产出的键删掉，同一对象上多个工具各留一份
  记录在 `uns['statools']['runs']`。agent 会重试，重试不能留下上一次的测量。
- **量一次冷启动**：`STATOOLS_EVENT_LOG` 记录每次命令行调用，`tools/ttfsc.py` 读出"到达
  第一次成功运行用了几轮"，读的是包自己的日志而不是会话记录。

判据只有一条：**文档说了但机器读不到的东西，不算接口。**

## 可测性与单一事实源：架构怎么保证

**可测性不是测试阶段补出来的，是入口的形状给的。** 每个公开入口吃普通数据
（AnnData-like 对象或 `{'x', 'coords', 'genes'}` 字典），把结果写回同一个对象；于是测试
直接构造状态、调用一次、断言对象上的键与数值——不需要浏览器、截图、DISPLAY 或人工看图。
`tests/check_*_api.py` 就是按这个形状写的：14 个入口各一份，2026-12-09 复跑 14/14 通过，
最长 20 s。数值正确性同样与画面无关：每个 kernel 对齐 numpy float64 参考
（`check_conv`、`check_conv_bwd`、`check_stax_steps`、`check_stadiffuser`…），失败给出
相对误差与它自己的 bar。

**单一事实源靠结构，不靠纪律。** 同一事实只在一处写，其余从它派生，或用双向比对把两者
钉死：

| 事实 | 唯一定义处 | 派生 / 校验 |
| --- | --- | --- |
| 参数类型、范围、默认值 | 函数签名 + `Param` | `describe()` 与 skill 页面从签名渲染 |
| 一次调用写哪些 slot | 模块的 `WRITES` 表 | `describe()` 与 `_state.publish` 消费同一张表；声明了却没写、或写了没声明，发布即失败 |
| 失败码 | `errors.RAISED` | `ToolError` 拒绝未声明的码；`tests/check_codes.py` 与源码双向比对 |
| 工具卡（问题 / 错答长什么样 / 成本 / 保真） | `_cards.py` | 渲染进 skill；没卡的入口 import 即失败 |
| `Not for` | 模块 docstring | `not_for_of` 直接读 docstring，不另存一份 |
| 优化器更新规则 | `kernels/stadiffuser/_opt.py` | 去噪器与自编码器两半共用 |
| conv kernel 正文 | `_conv2d_block` / `_dx_block` / `_dw_block` 生成器 | 8×8、8×4、64 宽三种 tile 只是参数；`(4,4)` 与旧手写文本次位相同 |
| 性能数字 | `PORTING.md`（台账）与 `docs/acceptance.md`（验收叙事） | 报告、图、CHANGELOG 只引用，不新抄数 |

允许存在的“两处”只有一类：`docs/acceptance.md` 记录每条 L2 的口径与证据，`PORTING.md`
给汇总结论；两者来自同一批 run，改一处必须同时改另一处。若再发现第三处手抄，先合并来源，
再谈要不要加检查。

怎么验：

```bash
python -m statools skill --check      # skill 页面与注册表一致
python -m tests.check_codes           # 声明与源码双向
./scripts/ci_local.sh                 # lint + 单元 + skill + 14 个契约
```

`scripts/ci_local.sh` 现在把这三件事都放进默认层：skill 页面过期、契约声明漂移、缺一个
`check_*_api.py`，都会让脚本失败而不是静默通过。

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
L0t（同权重下与作者 torch 模型的对拍）在独立环境里跑，不把 torch 加回运行依赖。
L2 驱动是 `tools/run_l2_<tool>.py`，数据路径由 `STATOOLS_DATA` 指向。

## 给 agent：skill 从注册表渲染

```bash
python -m statools skill --path     # wheel 里的 plugin 根目录
python -m statools skill --install  # 放进 ~/.claude/skills/statools
```

`SKILL.md` 把问题路由到入口，`references/<id>.md` 是每个工具的契约页。页面不是手写的：
工具多一个参数，下次渲染就多一行；工具被删，路由与参考页同时消失。路由表不是单独的表：
它由每个工具的卡片（`statools._cards`）渲染而来，因为"什么问题交给哪个入口"是判断，
签名读不出来。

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
