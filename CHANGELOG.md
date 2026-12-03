# Changelog

所有值得注意的变化都记在这里。格式参照 [Keep a Changelog](https://keepachangelog.com/zh-CN/1.1.0/)，
版本号遵循 [语义化版本](https://semver.org/lang/zh-CN/)。

## [Unreleased]

### Added

- 输出契约现在**机器可读**：`describe()` 从结果 dataclass 发射 `result`（字段名与
  类型），并从 docstring 的 `Writes` 段发射 `writes`（`obs`/`obsm`/`layers`/`uns`
  的键与目标对象）。skill 的每个工具页新增 `## What you get`，agent 不必解析散文
  才知道一次调用会留下什么。
- 每张卡片新增 `fidelity`：与上游的保真类别（`exact` / `close` / `within_spread` /
  `structural` / `partial`）、一句结论和 `docs/acceptance.md` 的证据指针；
  `python -m statools acceptance [--json]` 打印整张表。
- run record 的 `environment` 补上 `wgpu` 版本，以及本次实际导入的可选引擎版本
  （scanpy / scikit-misc / pymclustR / scikit-learn / lightgbm / h5py / anndata /
  pandas / scipy）。同一输入换环境后摘要变了，记录能指出是哪一个。
- `tests/check_chains.py`：两条可执行的组合链（跨物种对齐 → 标记基因；域 →
  标记基因），并断言第二条记录通过输入摘要指向前一条的 `upstream_runs`。

- `stadiffuser` 的**小批量路径**（上游的 `NeighborLoader`）成为公开参数：
  `batch_size` 给整数即按作者 `cli.py` 的批次训练——每个 epoch 把全部 spot 走一遍，
  每个种子 spot 再抽至多 5 个、它们的邻居各再抽至多 3 个入邻居（`num_neighbors
  = [5, 3]`），每个采样出的子图一次优化步，学习率按 epoch 余弦退火；缺省 `None`
  仍是 L2 驱动与 0.111 那一行的整图协议。采样器与 torch_geometric 2.7.0 的
  `NeighborLoader` **逐批对拍**（`test_neighbor_batches_match_the_recorded_loader_
  batches`：种子、两跳节点顺序、遍历序边表一致；度不足以截断的图上无随机性，
  所以可以逐项比）。接这个路径时量出两件事：每个批次模型必须显式 `release()`，
  否则 wgpu-native 会经管线的 bind-group 缓存留住缓冲区（600 节点模型 122 MiB/个，
  200 次构建-丢弃后 24 GB；加 `release()` 后稳定在 481 MiB）；整批 spot 在半径图
  里都孤立时没有入边可做注意力，该批跳过（这些 spot 已计入 `graph['isolated_spots']`）。

- `seareg` 的**多切片路径**（上游 T6 的 adaptive depth gate）成为公开参数，不再只是
  L2 驱动：给 `slice_key`（obs 列，2 个以上水平）即按上游 `multislice/balanced.py`
  训练——每个切片一个 sampler、每 epoch `updates_per_epoch` 次均衡更新（旋转顺序、
  每个切片的 BPR 乘 1/切片数）、四次共享 Adam 步，gate 在首个 epoch 与之后每 50
  个 epoch 从第一层消息刷新。空间图按切片分别建（半径 = `spatial_neighbors` ×
  该切片最小 NN，切片之间不连边），`slice_shards` 给每切片的分片数（T6 为
  [10, 10, 20, 20]）。gate 用 `kernels/seareg_gate.py` 的 numpy 转写，CSR 用包内的
  小适配器，不引入 scipy。motif 项与多切片不混用（上游 T6 没有 motif 表）。
  `tests/check_seareg_multislice.py` 与 L2 驱动
  （`tools/run_l2_seareg.py Embryo_multislice --epochs 2`）**对拍**：同一份四切片
  胎儿计数、同一 seed 与调度，两个实现的 bpr 序列在打印精度上一致
  （0.680126 / 0.555086），耗时也相当（30.5 s 对 36.4 s；GPU 与 gate 内核相同，
  循环各自实现）。

- `seareg_regulatory` 补上 Fig. 6 用到的**实测计数读数**，案例分析因此不再依赖
  主机脚本：
  - `peak_contrast`：区域 A 减区域 B 的逐 peak 差异（每 spot 以自身全轴总量做
    CPM、再 log1p，零值留在均值里），返回 `delta` 与按差值排序的 `table`；
  - `interval_map` / `domain_profiles` / `shaped_profiles` / `profile_correlation` /
    `match_domains`：两切片共享区间的域谱匹配与置换零（`centered`/`ranked`/`mean`）；
  - `rank_agreement`：与配准无关的 Spearman 一致性；
  - `umeyama` / `initial_fit` / `icp` / `coherence` / `register_sections`：相似变换
    配准，残差按固定切片的实测 spot pitch 报告，迁移标签做邻域一致性与置换零。
  这些是纯 numpy（kNN 优先用已可选的 scipy KD-tree，没有则分块暴力扫描），
  不进设备、不依赖 torch。
- `tests/check_seareg_readouts.py` 用 P22 的已发布数字做**对拍**：peak 排名与
  差值、配准的 scale/残差/一致性、`centered` 域谱相关，17 行全部与记录一致
  （`--perms 200` 另对拍置换零）。它暴露并固化了一处口径：图的 profile 匹配
  记录用的是**CPM 均值**（脚本 docstring 写的是 CPM-log，代码没有取对数），
  因此 `domain_profiles` 默认 `log_cpm=False`，与图上数字同口径。
- `seareg_regulatory.peak_gene_association`：Fig. 6c 的 peak–gene 表收进包——窗口内
  邻近（按 TSS 距离取每基因最近的若干峰）+ 跨 spot 的 Spearman 共变（CPM-log），
  全部配对做 BH，并按基因给一个**异染色体峰的空模型**（同基因对别处峰的 rho 中位数）。
  `genes_from_gtf` 读 GTF 的 gene 行（protein_coding / lncRNA，重名取最长跨度）。
  P22 上与图脚本原有的表逐项一致：9,205 个基因、39,898 对、13,147 对 BH<0.05、
  最佳 |rho| 0.185（Plp1）对空模型中位 0.015。
  `tests/check_peak_gene_p22.py` 用 `paper/figure/data/p22_peak_gene.json` 对拍；
  该图脚本已改为调用这个入口，两边不再各写一份。

### Changed

- 参数命名统一（0.x 阶段，不保留别名）：`stascan.batch` → `batch_size`、
  `stamo.data_batch_size` → `batch_size`、`seareg.dim` → `latent_dim`、
  `stalocator.n_latent` → `latent_dim`；每个参数的说明保留上游叫法，供对拍时对照。
- `stamarker` 的 `truth_key` 按列的原值记录摘要，不再先转成字符串：否则上游工具
  写出的标签与下游读到的标签摘要对不上，`uns['statools']['runs'][tool]
  ['upstream_runs']` 的内容链不会形成。

- `stacame` 的跨物种配对改在 **homolog 的 PCA(50)** 上做，对齐上游
  `if_pca_before_mnn=True` 的路径（两个教程都开着）；`mnn_pca_dim=0` 保留旧的
  原始 block 行为，供对拍。三物种 pilot 上原始 block 把 61,605 个 spot 配成
  8 对互近邻，是这次改动的起因。T4 双物种 MERFISH 的受控 A/B（同一驱动、
  1500 epoch、种子 666/0/1）：mouse **0.6575–0.6942（均值 0.6767）→
  0.6973–0.8098（0.7532）**，human **0.3911–0.5126（0.4507）→
  0.4459–0.5456（0.5000）**，互近邻对数 58 → 60；教程参考为 mouse 0.644 /
  human 0.423。改后六个运行全部高于参考。

- 14 个工具的卡片补上**实测成本**：`cost` 给出形状与单步/整跑数字（RTX 5090，
  2026-12-03），不再是“wall-clock not measured”，agent 可以在规划阶段比较预算。
- `tests/quick/test_ai_ready.py` 把两条 agent 契约变成检查：每次拒绝都带非空 `fix`；
  每个 `retry_with` 键都必须是 schema 声明的参数（支持循环表与 helper 调用两种写法）。
  `stamapper` 的两处循环拒绝改为显式字面量，检查因此能直接读值。

- `stadiffuser` 的小批量路径不再**每批重建**设备状态：权重、两个 Adam 矩和转置副本
  由下一个批次模型接管（`shared=`），只有批次相关的图/布局缓冲区随本批模型
  `release()` 销毁。优化器跨批的语义没有变——原来重建时也是把 `optimizer_state()`
  交给下一批，现在省掉的是每批的 H2D/D2H 与图缓冲区重复注册。等价性由
  `tests/check_stadiffuser_resident.py` 对拍（重建 vs 常驻，loss 与参数逐位相同）；
  受控 A/B 在教程宽度上 AE **105.4 → 53.2 ms/batch（2.0×）**、去噪器
  **613 → 367 ms/step（1.67×）**。151676 的 30 AE epoch / 100 步去噪全流程从
  **737.9 s 降到 218.7 s**（同日基线；当时卡上有并发负载，倍数以受控 A/B 为准），
  两次的 `pearson 0.06219821474214371` 与 `ae loss 0.754583 -> 0.644021` 逐位一致。

### Removed

- `errors.RESERVED` 的 22 个不可达错误码。14 个工具都已暴露，没有任何入口能抛出
  它们；写在契约里只会让 agent 为不会发生的失败做规划。`CODES` 现在等于
  `RAISED`，`tests/check_codes.py` 的双向检查不变：抛了没声明、声明了没抛，
  都失败。

## [0.3.0] - 2026-12-02

### Added

- `stadiffuser` 的 3-D 条件与指定坐标采样，接的是上游 `sinusoidal3d` 与
  `simulate(spatial_coord=...)` 这两条路径：
  - 三列坐标用 `modules.SpatialEncoding3D(concat=False)` 的 10/10/12 分块（新 shader
    `sd_spat3`），`z_division` 单独给第三轴定除数（`cli.py --new-spatial-z-division`）；
  - `sample_coords` 用训练好的权重在新坐标、加密网格或斜切面采样：按查询点重建
    位置码与半径图、复用同一份 AE/denoiser 权重，结果进
    `Result.query` 与 `uns['STADIFFUSER_query']`（坐标、latent、解码表达、图统计）；
  - 查询坐标按上游口径用**自身**每轴最小值平移（`quantize_coordination`），所以查询
    集合必须与训练集同框；
  - `check_stadiffuser` 增加 3-D 编码对照行：port 2.96e-08，floor 3.0e-08，bar 2.0e-06，
    163 行全部通过。
  仍是稠密 n×n 注意力，mini-batch 路径未移植；查询采样只是多一张图与一张位置表，
  不是上游 `NeighborLoader` 的分批。

### Changed

- SEAREG 的上游 pin 从已删除的私有镜像 `zhanglabtools/SEAREG@1da4419` 改为
  **`xmyjy/SEAREG@ebb3a68`（1.0.0，2026-10-29 首发）**。`seareg.py` 的常量与
  1.0.0 的 `config.py`/`defaults.py` 逐项核对（64-d、lr 1e-3、decay 1e-3、
  dna_decay 1e-5、alpha 0.5、clip 0.5、motif cap 2、dna_weight 0.1、pn_r 10、
  spatial_weight 0.5、peak 频率门 `0.01`/`0.005` 按 2,500 spot 切换、每 100 epoch
  reshard）；六个教程输入按 1.0.0 的 `data/manifest.json` 复核，11 个文件全部一致。
  单切片算法路径无需改动；多切片 adaptive depth gate 仍只有 L2 驱动，没有公开入口。

## [0.2.1] - 2026-12-02

### Fixed

- STAMapper 的评分 logits 改在 eval 模式读取，与上游 `infer_for_nodes` 的
  `model.train(False)` 一致。此前跨平台驱动读的是训练前向（dropout 开）的 logits，
  tutorial 数据上只有 **0.4798 / 0.1638**；0.2 的 hidden dropout 单独把分数降到 0.8554。
- STAMapper head 的 attention dropout 反向：梯度先乘 mask 是对的，但 softmax 的
  Jacobian 之前拿了 dropout **之后**的系数。dropout 在 softmax 之后，Jacobian 必须用
  原概率；用 mask 后的 `ATm` 会让 attn_drop=0.6 的训练退化（0.6 → 0.5183、0.3 → 0.7621、
  0 → 0.8554）。改用 `AT` 后默认配置回到 **0.8379 / 0.5560**（dropout=0 为
  0.8642 / 0.6153，上游 0.86495 / 0.59467）。
- `tools/run_l2_stadiffuser.py` 子采样后按子采样自身的最近邻间距重算半径。此前沿用
  教程的 150，500 spots 时 median degree 1，图构建报 `empty_graph`；改后半径 276、
  median degree 2，冒烟跑通。

### Added

- `seareg` extra：`louvain>=0.8.2` + `setuptools<81`。前者供
  `tools/seareg_domains.py` 的固定聚类器读数；后者因为 louvain 0.8.2 仍 import
  `pkg_resources`，而 setuptools 81 起不再提供它。

### Changed

- `stamarker` 的坐标说明改为 `(n, 2)` 或 `(n, 3)`；`prep.spatial_coords` 本来就不降维，
  3D 邻接可用（合成 3D 冒烟 ARI 0.53）。

## [0.2.0] - 2026-12-02

### Added

- `seareg_regulatory`：上游下游调控读数的 host 部分——`region_contrast`（逐域余弦对比）、
  `take_distal`（按对比取可用峰的前 10%，`ceil`）、`interval_support`（≥50 bp 且 ≥候选
  长度 10% 的区间门）。P2G → motif→TF → PWM 证据链仍不移植：它吃外部证据表。
- `seareg` 每次运行都导出传播后的 peak 表与逐域对比：`Result.peak_activity` /
  `uns['seareg_peaks']`（`embedding` / `domain` / `mean_in` / `mean_out` / `delta`）。
  motif 那一栏（`motif_activity` / `uns['seareg_motif']`）不变；两者的对比算术同一份代码。
- `stamapper(..., cluster_key=...)`：给出切片自身聚类的 obs 列（字典形式为 `clusters` 键）时，
  最优 epoch 按 AMI 选，从第 100 轮起算——`train_minibatch` 的规则，没有 `train_acc>0.9`
  那道门。AMI 由本包实现（超几何零假设 + 算术归一化），与 sklearn 1.9.1 逐例差 <1e-14；
  `training.selector` 与记录的 `cluster_key` 参数写明跑的是哪一条选择规则。
- `tools/ablate_stamapper_norm.py`：复算旧哨兵协议下被取代的 1e4 归一化配置（见下条）。
- `docs/provenance.md`：上游来源、commit、patch 与许可。
- `_cards.py`：每个入口一张卡，回答签名回答不了的三件事——输入要什么（`requires`）、
  算错会长什么样（`fails_as`）、这一次要花多少（`cost`）。卡片进入 `schema <tool>` 的 `card` 字段与
  渲染出的 `references/<tool>.md`，"不能用来做什么"直接读 docstring 里已有的
  `Not for` 一节，不再抄第二份；注册一个没有卡的入口会在 import 时报错。
- 卡片增加 `requires`：输入必须携带什么（counts / coords / 层 / 先验 / 同源基因），
  每行挂着拒绝它的错误码；没有码可挂的写 `None`，明说无人强制。`test_cards.py` 逐个比对
  `errors.CODES`，所以它不是愿望清单。
- 记录增加 `upstream_runs`：`{工具: 那次记录 JSON 的 sha256}`，指向产出这份输入的运行；
  只存指针，链可以往回走而体积不随历史增长。
- `uns['statools']['runs']`：按工具存运行记录。三个工具都写 `obs['domain']`，此前第二个
  工具会连第一个的 provenance 一起覆盖。
- `STATOOLS_EVENT_LOG` 与 `tools/ttfsc.py`：包自己的调用日志，以及"到达第一次成功运行
  用了几轮"（TTFSC）的读数；`--write-task` 生成一次冷启动测量的工作目录。
- `src/statools/recipes/` 补齐到 14 条：每条入口自带它的教程调用序列，渲染进 skill 的
  "The tutorial's path"，并把与教程不一致的地方写在末尾（stamo 的教程级运行跑的是上游包、
  stadiffuser 在 denoiser 之后停等）。
- `seareg` / `stacame` / `stalocator` 补 `_record.build`：14 个入口全部写出
  `run.manifest.json`，就地运行与 CLI 一致。

### Changed

- 依赖方向收成单向（ADR 0011）：`stamo` 不再从 `stamarker` 取 `_ari`（该函数在 `stax` 与
  `stamarker` 各有一份逐字相同的副本），改由 `_clustering.ari` 一处提供；`stacame` /
  `stalocator` 不再经 `stagate` 转发共享函数，改直接取 `_clustering` / `_graph` / `prep`；
  `stagate` 删除 `_cluster`、`_nn_spacing`、`_radius_edges`、`_mclust_labels`、`_scanpy_hvg`
  五个转发别名；`stagate` 内名为 `_graph` 的函数改名为 `_radius_graph`（它遮蔽了同名模块）。
  `_graph` 新增 `require_radius`：规则与「退化间距即报错」的策略各在一处，`stagate` /
  `stacame` / `stamarker` 与 `stamo` 的推导分支都用它。新增
  `tests/quick/test_layering.py`：AST 断言工具不互相 import、共享模块不指向工具、kernels
  只指向 `kernels.*` 与 `errors`、`errors` 为叶子；往三处各放一条违规边都能让它变红。
- STAMO 的教程级 L2 改由端口自己跑通（`tools/run_l2_stamo_port.py 300`，2026-11-30）：同输入
  9,370 spot、4,527 RNA / 17,391 CUT&Tag 列，早停 **225/300**（best 194，16,425 步），
  3,871.9 s（含约 290 s 聚类尾巴），**7 个域**、两模态 latent ARI **0.7057**。上游
  `omics-stamo-1.0.0` 同输入是 7 个域、0.5029、91/300、1,371 s。三处口径不同（一次拟合 vs
  预训练→FGW→微调、log1p peak vs LSI、mclust EEE vs tied GMM）且早停轮数不同，ARI 只作量级，
  不作优劣。guidance 图 21,918 节点 / 36,016 边，上游是 21,918 / 57,018——少两万条边的
  原因未查。
- STAMO 的训练步按分阶段 profile 改了三处（2026-11-29，教程宽度 4,527 RNA + 17,391
  CUT&Tag / 9,370 spots，73 步/epoch）：**419 → 206 ms/步**（2.0×），epoch 由 30.6 s
  降到 15.1 s，与上游 torch 包的 15 s/epoch 相当。`check_stamo_loop` 仍是 256 项、worst
  0.07×（优化前记 0.11×）。同一 seed 下第 1 个 epoch 的 `vae_loss_first` 由 2.5659 变成
  2.5868：逐项回退这三处改动都不改这个数，来源在 ADR 0010 里写明为未定因。
  1. `Device.buf` 改用 `create_buffer`（WebGPU 要求新缓冲零初始化），不再
     `create_buffer_with_data(np.zeros(...))` 走上传路径做第二次清零：每步 287 个缓冲区
     从 193 ms 降到 5 ms。
  2. 参数与 RMSprop 二阶矩常驻显存：`Trainer` 不再每步 `params()` /
     `optimizer_state()` 读回 host 再上传，而是把上一步的 buffer 交给下一步
     （`Step(resident=..., resident_shapes=...)`）；`trainer.params` / `trainer.optimizer`
     改为按需从设备读（`snapshot()`、读回那一步），每步省 43 ms 读回。
  3. `Step._mk_params` 的初始值改为惰性：参数由 `init` 给出或已常驻时不抽随机数
     （`W0` 单个模态就是 `R*H` = 4.5M 次抽样），48 → 2.4 ms。
  未改、已量出大小并留作候选（换实现会改随机流或数据流，需单独验收）：`_spatial_edges`
  的拒绝采样 34 ms/步、guidance 图每步重建 36 ms/步、`x`/`xT`/`rep` 的上传 54 ms/步。
  短跑的墙钟另由聚类尾巴主导：三次 mclust EEE 约 290 s，与步数无关。
- STAMapper 训练协议按评审（GitHub issue #1）F1/F2 修正：有参考时切片行由设备端行掩码排除（去掉哨兵类，
  C = 参考类数）；minibatch 改为上游的 epoch 遍历（每个 epoch 一次训练行排列、
  `drop_last=False`、尾批较短），2,000 步 × 8192 在 30,370 行上是 4 步/epoch = 500 epochs。
  2026-11-29 重测（seed 1234）：整图 500 步 **0.8642 / 0.6153**；minibatch 500 步
  （125 epochs）0.8589 / 0.5374；2,000 步 × h_dim 512 **0.8765 / 0.6096**，seed 1/2/3 为
  0.8756/0.6518、0.8757/0.5757、0.8742/0.6034；上游实测 0.86495 / 0.59467。transductive
  驱动的 0.7277 / 0.6056 没有重测。
- STAMapper 默认开启上游的训练期 dropout：`dropout_hidden=0.2` 加在每层
  `apply_out` 的最后一步（LayerNorm → bias → activation 之后，embed 层同样——`CGGCNet`
  把自己的 `dropout` 传进 `_build_embed_layer`），`dropout_attn=0.6` 加在 head 的
  softmax 系数上；掩码按（seed, forward 计数, 层, 节点类型）的计数器哈希现抽，
  backward 复用同一张。`0` 是 eval 路径，也是 `check_stamapper` 的 float64 参考口径。
  本节 STAMapper 的数字都是 dropout 关闭时测的，默认配置下尚未复测。
- STAMapper 特征归一化保持上游 `normalize_default(target_sum=None)`（各 block 中位数后
  log1p，再逐基因 z-score）。1e4 的消融（整图 0.4362、2,000 步 0.8316）是在旧哨兵协议下
  测的，未在新协议下重测，不再当作当前差距。
- 文档按评审（GitHub issue #1）F4 更正（`docs/acceptance.md`、`PORTING.md`）：STAMO 的教程级运行执行的是
  上游 torch 包，是上游基线，不是端口在教程规模上的证据；端口教程级 L2 列为未跑。
- README 对外链接改为绝对 URL；包元数据指向本仓库的 Homepage/Source/Issues/Documentation/Changelog。
- `statools run --out` 不再静默覆盖已有运行：目录里已有 `run.manifest.json`、`results.h5ad`
  或 `arrays.npz` 时写进 `<out>/<UTC 时间戳>/` 并在 stderr 说明；都不存在的目录照常复用。
- 就地写回改走 `_state.publish`：本次不再产出的工具名键（SEAREG 的 `seareg_motif`、
  STAVAG 的 `STAVAG_modules`）会被删除，不再留着上一次运行的测量；共享键
  （`obs['domain']`）只覆盖、不删除。`uns['statools']` 顶层仍是最新一次运行的
  provenance，`run.manifest.json` 只写它的 `record`，历史不进 manifest。

### Fixed

- `Device.forget()`：`_bind` 的槽池会强引用每个 bind group 所绑的 buffer（有意为之，见那里的地址复用说明），
  而 STAMO 的 trainer 每一步都重建一个 `Step`（含两模态稠密 `(M, F)` 表示）。教程宽度下几步就耗尽显存
  （实测在 4,527 RNA + 17,391 CUT&Tag 上第三次分配即 `Not enough memory left`）。`Trainer.train_step`
  在读完这一步的参数与优化器状态后调用它；`check_stamo_loop` 增加 `portstep.pool_bounded`。

- 评审代码修复（GitHub issue #1 的 F1–F8；F4 是上条的文档更正）：F1 哨兵类、F2 minibatch 逐 epoch 遍历、
  F3 `check_stamapper` 对 NaN 静默通过（非有限即失败，新增 `test_check_stamapper_nan`）、
  F5 `statools run` 对 AnnData 结果不写盘（写 `results.h5ad` / `run.manifest.json` /
  `summary.json`；缺 `record` 的工具在 stderr 与输出 JSON 的 `missing` 中点名，退出码仍为 0）、
  F6 `digest()` 对 object/str 数组按指针哈希（改为按元素内容编码，此前写入的字符串数组
  摘要会变、数值摘要不变）、F7 `upstream/` 三份 stadiffuser 脚本被 `.gitignore` 挡住
  （`check_upstream` 增加 `git ls-files` 跟踪检查）、F8 STAX 平滑测试断言未定义的平票顺序
  （改为严格多数/不同距离，新增 2-2 平票用例）。
- SEAREG：`r_dna` 只缩放每次 `D` 应用的 peak 半，motif 半与 motif 表梯度不再被缩放；
  导出 `kout = k1 + k2` 与逐域 motif 对比。
- STAMO 的 `gath` 内核改为按行跨步（`p.a` 总行数、`p.c` 行步长 = 工作组数，不是
  `grid()` 的元素步长）：教程规模的 2 × 边数行数（冒烟运行时 111,648）超过 WebGPU
  单次 dispatch 的 65,535 个工作组上限，此前在第一个 epoch 就报错退出。行步长若误用元素
  步长，第一行以后的行全部不写、仍是 0——`check_dispatch` 现在在 1.7 倍上限的行数上
  比对 `O == S[IDX]`，`gath` 也登记进 `STRIDE_AT`，零步长会被拒绝而不是挂住队列。
- 受跟踪文件里不再出现本机绝对路径（`docs/acceptance.md`、`docs/datasets/manifest.json`、
  `tests/check_lsi.py`）。

## [0.1.0] - 2026-11-29

首个公开版本。14 条空间组学算法的公开入口，计算在 WGSL 里实现，依赖只有 numpy 与 wgpu。

### Added

- 入口：`stagate`、`stax`、`stamarker`、`staligner`、`stacame`、`stamapper`、`stalocator`、
  `stamo`、`stage`、`stadiffuser`、`stascan`、`stavelo`、`stavag`、`seareg`。
- 每次调用返回摘要与 `statools.run/1` 运行记录：输入/输出摘要、参数（值 + 规则 + 证据）、
  确定性分类、`not_claimed`；记录里没有判决。
- 从注册表渲染的 agent skill 页面（`python -m statools skill`），与函数签名同源。
- 验收记录 `docs/acceptance.md`、移植进度 `PORTING.md`、上游来源 `docs/provenance.md`。

### Known gaps

- SEAREG 的 motif 对比之外（distal 选择、network gate）未移植。
- STAMarker 的上游仓库当前没有 LICENSE 文件；组内按开源发布，待上游补齐。
- 轻量 CI（`scripts/ci_local.sh`）只覆盖 3 个 API 契约；完整契约在 `python -m tests.check_all`。
- 验收记录里 STAGATE 的两处计时口径不一致，尚未重新测量（见 `PORTING.md` 速度一节）。
