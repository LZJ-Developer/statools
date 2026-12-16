# Changelog

所有值得注意的变化都记在这里。格式参照 [Keep a Changelog](https://keepachangelog.com/zh-CN/1.1.0/)，
版本号遵循 [语义化版本](https://semver.org/lang/zh-CN/)。

## [Unreleased]

### Changed

- 对拍默认读取仓库内上游源码。P22 论文对照移至下游，通用读数的独立测试保留在 `tests/quick/test_seareg_regulatory.py`。
- STAMO 上游基线由独立驱动直接训练，要求基因组注释，按历史对照默认使用 tied GMM。移植版仍使用原聚类设置。

### Added

- SEAREG 公开 `negative_refresh`。单切片默认 10，多切片默认 5，可设为 0 仅在
  重新分片时刷新。运行记录保存实际间隔。README 提供上游单切片参数示例。

- **用户层四动词与 Spatial Link**（`verbs.py`、`_links.py`、`_methods.py`、`_resolve.py`、
  `_staging.py`，ADR 0013）：`statools.link` / `domain` / `align` / `dynamics` 接收
  AnnData-like 对象，在 `uns['statools']['links']` 登记并解析 spatial Link，经只读暂存代理
  运行原有 14 个方法实现，按 `<role>_<method>` 提交角色结果并清理旧键；运行记录新增
  `verb` / `method` / `resolution` / `output_keys`。14/14 方法完成 `MethodSpec` 注册；
  `stacame` / `stamo` / `stalocator` 在 verb 中接受 `对象名 -> AnnData-like` mapping 并逐对象
  写回；`stacame` / `stamo` 可分别在不同 Link 半径上运行。公开说明见 `docs/guide/verbs.md`，
  schema 由 `python -m statools schema` 的 `verbs` 段给出。
- **其余 Link 类型、预计算 CSR 消费与动词 CLI**：`st.link` 现在支持 `species`（`homolog_map`）
  与 `modality`（`guidance`）特征关系——可登记到单个对象或一次原子写入多对象 mapping——
  以及 `slice` / `reference` / `image` / `learned` 显式边关系（同对象 CSR/pairs 或带
  `target_ids` + `target_object` 的跨对象 pairs）。`stacame` / `stamo` 声明
  `MethodSpec.optional_links`：对应特征 Link 可自动提供 `homolog_map` / `guidance`，显式参数
  优先；STAMO 的 guidance 同时接受 `source`/`target`/`weights`/`signs` 列字典。
  `st.link(..., precompute=True)` 显式保存 CSR 与坐标内容摘要，verb 在方法调用期间通过
  上下文把预计算边交给共享 `spatial_graph` 直接还原图，不改方法签名；坐标改变时返回
  `stale_link`，默认几何 Link 仍不存边。`python -m statools run` 扩展支持四个动词
  （`--method` / `--links` / `--key-added` / `--params`，`link` 用 `--link-type`）并输出
  JSON 错误；包内加入 `py.typed` 标记。新增 `_link_store` / `_link_validate` /
  `_link_feature` / `_link_explicit` / `_cli` 拆分模块并更新 `docs/guide/verbs.md`。
- **STADiffuser** 新增连续 XY/XYZ 条件、MLP256 和 DDIM 采样。
  E0 支持整片图解码，E5 支持独立逐点解码。可在自己的基因面板上训练、
  保存并重复查询。用法和验证范围见[方法说明](docs/stadiffuser/e5.md)。

- **三物种 STACAME 的运行入口入库**（`tools/run_l2_stacame_three.py`）：鼠 T315 / 狨猴 T447 /
  猕猴 T36 与同源表，参数与 2026-12-07 的归档运行逐项一致（`n_domains=None`、2,000 个联合
  epoch、300 个预训练 epoch、种子 666）。此前该运行只有一份放在 `/tmp` 的临时脚本。冒烟
  两种路径都跑通；`n_domains=None` 时的域数仍按 `SWEEP` 上缘记录为未分辨。

### Changed

- SEAREG 多切片的 GPU 负样本与正则项权重缓存现在跟随采样器同时刷新。
  旧实现每 5 轮重采样，缓存键每 10 轮才变化，可能从第 6 轮起复用旧负样本。
  依赖旧轨迹的分析应使用旧提交回放。独立 T6 驱动已有正确的刷新周期。

- STAligner 和 STACAME 共享单次三元组求导。STALocator 复用冻结切片编码。
  STAVelo 按报告需要回读损失，STAMapper 跳过不参与 AMI 选择的推理。
- STAGE 删除未使用的梯度归约，STADiffuser 全图训练复用输入及掩码。
  SEAREG 限制采样缓存生命周期并按大小选择索引，STAVAG 用二分查找计算单次置换 SPS。

- STAGATE 等使用 `seurat` 的入口复用全矩阵归一化结果。STAX 合并梯度裁剪与
  Adam 提交，复用首尾轮读出，修复单轮训练记录缺失末轮损失的问题。

- 聚类记录标明 Python 实现 `mclust_py`，层次初始化复用空闲槽位以降低内存占用。
- STAMO 最终编码仅计算均值。STASCAN 训练省略 RGB 输入梯度，显式反向调用仍默认计算。

- STAMO 的空间负采样排除反向邻边，完全图仅计算正项。相同种子的训练轨迹会改变。
  旧结果用 `c874f6e` 回放。复用引导图，省去冗余噪声、计数矩阵上传和邻居计数切片。
- STAMarker 默认使用 `marker_loss="class"`。旧实验可显式指定 `"batch"`。
  两张 DLPFC 切片的平均 marker 排序改善，部分层下降，分层数据见 PORTING.md。

- **STAGATE、STAX、STAMarker、STAligner、STAVELO、STADiffuser 的半径图统一委托
  `_links.spatial_graph`**：直接入口与 verb 用同一构造器生成同一条 `G + I` 边关系，保留各自
  的拒绝措辞与半径类型；SEAREG 的对称归一化图不同，保持自有构图但消费 Link 的 radius。
  agent skill 页面新增四个动词的路由说明并重新渲染（`python -m statools skill --check`）。
- STADiffuser 的训练和查询共用坐标原点与尺度，修复单片查询丢失 Z 位置的问题。
  旧版默认 U-Net 与 DDPM 保留。半径支持小数，旧版曾截断为整数。
  重新生成时，坐标平移、裁剪或小数半径可能改变结果。

- **STACAME 的同源块不再逐行重建基因集合**（`stacame.py::_blocks`）：每个同源行 × 每个
  物种都重做一次 `set(genes)`，冒烟 4,000 spot 上是 12,595 次、27.8 s；提到循环外后冒烟
  89.9 s → 61.2 s，latent 与 labels 逐位一致。

- **STADiffuser 的优化器与梯度范数按 8 个张量一批**（`sd_adamw8` / `sd_sq18`，
  `kernels/stadiffuser/_shaders_c.py` + `_opt.py`）。去噪器与自编码器两半共用
  `_opt` 的同一张表、同一个更新规则与同一组 betas；naga 不支持
  `STORAGE_BUFFER_BINDING_ARRAY`（报 "Capability ... is not supported"），跨 buffer
  的融合只能用多绑定。去噪器一侧（316 个张量 → 40 批）一步的 dispatch
  1,648 → 1,096，`tools/bench_denominators.py stadiffuser` 的形状（243 spots ×
  32 latent，2026-12-07 复测）71.3 ms/步；`check_stadiffuser` 163 行最差 0.38x，
  `torch_diff_stadiffuser` 93 行最差 0.389x。补齐用的槽绑到两个只写/只读的填充
  buffer（同一 dispatch 里一个 buffer 不能既 read_only 又 read_write）。

- **卷积的寄存器块从 4×4 放大到 8×8，k 方向一次搬两块**（`_conv2d_block` /
  `_conv2d_dx_block` / `_conv2d_dw_block` 生成源，`Device.conv`/`conv_bwd` 按通道数选
  8×8 / 8×4 / 64 宽三种）。STASCAN：前向卷积 41.0 → 34.8 ms（12.0 → 14.1 TMAC/s），
  整步 159.1 → 141.0 ms；`check_stascan`、`check_conv`、`check_conv_bwd` 仍过。
  实测并否掉的两条路：只放大寄存器块 +5%，双缓冲无增益——瓶颈是同一套分块下 2048³ 的
  纯 GEMM 也只有 12.8 TMAC/s（本卡 FP32 峰值的 25%），不是卷积的写法。
  `cooperative-matrix`（张量核心）适配器通告但 wgpu-native 未开实验特性，请求即报
  `experimental features are not enabled`。三份额外的 64 宽手写 kernel 文本
  （`CONV2D`/`CONV2D_DX`/`CONV2D_DW`）已删除：回退路径改用同一个生成器的
  `(4, 4)` 版本，与旧文本在 6 个前向形状、3 个 dX/dW 形状上逐位相同。

- **每条契约事实只有一个来源。** 输出的 `result` 与 `writes` 不再从 docstring 解析：
  每个工具在模块里声明 `RESULT = <结果类>` 与 `WRITES = {槽: {键: 一句话}}`，
  `describe()` 与 `_state.publish` 消费同一张表。声明了却没写出来的键会让发布失败，
  带工具名前缀却没声明的键会被清理——契约与写入不可能各自演化。上一版从散文解析，
  把 stavelo 说明里的"上游的 `layers['velocity']`"当成了它自己的输出，agent 页面因此
  多了三条不存在的写入。
- 运行记录的 `params` 是唯一一份（值 + 规则）；`provenance["params"]` 由 `_record.flat`
  从它投影，不再是同一函数里手写的第二份裸值表。`_record.build` 拒绝裸值。
- 版本只有一个来源（`statools._version`：安装元数据，回退到 `pyproject.toml`）；
  十四个模块内的 `_package_version` 副本删除，未安装 checkout 上记录不再写 `0+unknown`。
- 清理覆盖 `obsm`/`obs`/`uns`/`layers`/`obsp` 五个槽，不再漏掉 layer 输出；空标签
  集合统一为 `_prep.BLANK_LABELS`（`none`/`N/A` 也算缺失）；`_as_labels`、HVG+归一化
  顺序、半径图的拒绝与重试各收成一份实现。
- `python -m statools acceptance` 的文本输出补上证据指针；删掉永远不可能命中的类别检查
  （`Fidelity` 在 import 时已拒绝非法类别）。

- 按编码规范迭代的第一轮（《CLAUDE.md》「编码规范」）：
  - `stamapper` 从 1,810 行的单文件拆成包：`__init__`（入口，368 行）、`_input`、
    `_features`、`_train`、`_pipeline`（summary / provenance）、`_record_params`、
    `_write`、`_contract`（Result 与 WRITES）、`_notes`（常量与实测说明）。
    入口体从 430 行降到约 250 行，summary 与记录各自成函数。行为不变：
    `check_stamapper` 0.08x 条差、`check_stamapper_api` 126/126、单元 451 条全过。
  - `stascan` 从 1,253 行的单文件拆成包：`__init__`（入口，381 行）、`_input`（图像与
    先验契约）、`_frame`（裁剪与最近邻重采样）、`_split`（按类划分）、`_weights`、
    `_train`、`_readout`、`_record_params`、`_write`、`_contract`、`_notes`。
    行为不变：`check_stascan` 0.37x 条差、`check_stascan_api` 113/113、宿主测试全过。
  - 另外五个入口同样拆包，旧的单文件删除：`stavelo`（1,142 → 入口 387）、
    `stamarker`（1,015 → 472）、`staligner`（1,003 → 386）、`stage`（976 → 417）、
    `stax`（918 → 434）。每个包沿用同一组职责：`_notes`（长说明 + 常量）、`_contract`
    （Result 与 WRITES）、`_record_params`（延迟导入入口的规则表）、`_input`/`_features`
    （输入、预处理与图）、`_train`、`_readout`、`_write`。包内最大文件 472 行。
    纯搬运：stamarker 与 stage 的 `.pyc` 比对显示除 `_params_record` 的延迟入口查询外，
    代码对象逐字节一致。差分检查 `check_stavelo` 5.29e-07、`check_stamarker` 1.71e-06、
    `check_staligner` 1.13e-07、`check_stage` 3.59e-03、`check_stax` 8.47e-07
    （还有 `check_stax_steps` 0.00e+00）；API 检查 90/90、108/108、113/113、90/90、
    99/99；宿主测试 21/21、28/28、23/23、18/18、30/30。`staligner` 的 API 检查断言
    包 `__doc__` 含实测数字，`__init__` 因此把 `_notes` 的那份说明接到自己的短说明前，
    不复制第二份。
  - 内核层十个模块同样拆包（`kernels/core.py` 仍是文档化例外）：`stamo`（2,925 →
    最大 457）、`stadiffuser`（2,732 → 437）、`stamapper`（2,261 → 457）、`seareg`
    （1,639 → 367）、`stalocator`（1,433 → 316）、`gw`（667 → 311）、`stavag`
    （658 → 138）、`seareg_gate`（584 → 178）、`stacame`（552 → 276）、
    `stascan_net`（542 → 411）。WGSL 字符串按段集中到 `_shaders_a/_b/...`，`SHADERS`
    与 `attach` 只定义一次；超大的 `Step`、`LightGCN`、`Autoencoder` 按方法组拆成
    build/forward/backward mixin，主类保留 `__init__` 与编排方法——`set(dir(cls))`
    与全部签名和拆分前一致。行为验收：`check_stamo` 0.31x、`check_stadiffuser`
    0.38x、`check_stamapper` 0.08x、`check_seareg` 1e-07 级、`check_stalocator`
    0.13x、`check_gw`、`check_seareg_gate`、`check_stacame` 0.50x、`check_stascan`
    0.37x 条差全过；API 检查 129/129、126/126、96/96、80/80、118/118、72/72、
    113/113；`check_stavag` 因缺 `STAVAG_SRC` 跳过，未伪造通过。`stamo` 的
    `_spatial_edges` 改为经 `_graph_host` 模块属性调用，`tools/profile_stamo_step.py`
    的计时补丁仍能命中。
  - `_device_name` 在九个工具里逐字复制，合并为 `statools._device.device_name`；
    seareg 原来的 `except Exception: return "wgpu"` 一并去掉——名称查询不该吞错。
  - 分层检查与 agent 契约扫描改为把「工具包」当作工具模块（`stamapper/__init__.py`），
    不再只认 `*.py`。
  - ruff 固定为 0.17.6（`pyproject.toml` 的 dev 组与 `scripts/ci_local.sh` 同一版本），
    全仓 `ruff check src tests tools` 清到 0 告警：未用解包、`dict()`、多余 noqa、
    隐式字符串拼接、裸 `except`、`open()` 无上下文等逐条修掉。此前告警随 ruff 版本漂移，
    「干净」没有确定含义。

### Added

- 输出契约**机器可读**：`describe()` 发射 `result`（字段名与类型）与 `writes`
  （槽与键）。skill 的每个工具页新增 `## What you get`，agent 不必解析散文
  才知道一次调用会留下什么。
- 每张卡片新增 `fidelity`：与上游的保真类别（`exact` / `close` / `within_spread` /
  `structural` / `partial`）、一句结论和 `docs/acceptance.md` 的证据指针；
  `python -m statools acceptance [--json]` 打印整张表。
- run record 的 `environment` 补上 `wgpu` 版本，以及本次实际导入的可选引擎版本
  （scanpy / scikit-misc / pymclustR / scikit-learn / lightgbm / h5py / anndata /
  pandas / scipy）。同一输入换环境后摘要变了，记录能指出是哪一个。
- 运行记录的血缘现在是函数而不是参考对象的状态：多段工具共用的 provenance 不再把
  上一段的 `upstream_runs` 带进下一段；上游工具重跑后，指向被替换记录的指针会被删除
  而不是留下一个查不到的哈希。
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

### Fixed

- `stacame` 的物种特异块现在按物种各占一段列：上游是
  `specific_start_col = n_homo_genes + sp_idx * max_specific_genes`，块宽是
  `n_homo + max_spec * n_species`。移植版此前丢掉 `sp_idx`，所有物种的特异基因写进
  同一段列、后半恒为零，再交给 `scale`/PCA；两物种时总宽度碰巧相等，所以从不报错。
  三物种时还会少一整个物种的宽度。**该修复改变 STACAME 的所有 ARI**，L2 数字在重测后
  更新；受影响的旧数字保留在 `docs/acceptance.md` 的历史说明里。
- `stacame` 的联合步在 `resample_mmd=True`（工具自己的路径）下，MMD 的梯度被散射到
  **第一次抽样**的行上：损失值按本轮抽到的行算，`srow` 读的 `i1_k`/`i2_k` 索引缓冲却
  只在构造时上传过一次，此后每轮都是首轮的索引。训练照样收敛，损失看不出异常，只有
  索引缓冲能暴露它。现在每轮重抽样后把索引写回（`JointStep._set_rows`），
  `tests/check_stacame_step.py` 的 `check_resample` 逐步比对缓冲与本轮 `mmd_pairs`，
  并断言抽样在轮次之间确实变了。L2 驱动不重抽样，0.111 那一批数字不受影响。
- `stavelo` 的两处邻域平均不再展开 `n x n`：观测矩（`_moments`）和
  `_fit_summary` 的邻域均值都改为沿边表逐基因累加（`_edge_sum`，内部 float64）。
  稠密版在 3,430 spot 时是 47 MB float32 加一份 n² 的 float64 `bincount`，在
  61,605 spot 时要 45 GB（n² 的 float64 索引数组加 float32 矩阵），实测直接跑不动；边表版同规模（1,000 基因、37 万条边）
  6.1 s、峰值 RSS 1.27 GB。数值随之与驱动的 sparse float64 对到 float32 舍入
  （教程切片上最大 |差| 1.1e-5，量级到 1.2e2），STAVelo 的拟合从
  0.649/0.932/0.606 变为 0.655/0.943/0.612（驱动 0.660/0.942/0.618），
  `docs/acceptance.md` 的 STAVelo 一行已按复测结果更新。
- `stamarker` 的单成员路径不再为 `n_members=1` 先建 `n x n` 的共联矩阵：结果只用到
  成员自己的划分，矩阵随即被丢弃（61,605 spot 时是 30 GB float64）。多成员路径仍需
  这个矩阵交给 sklearn 的 average linkage，规模上限不变。
- `stacame` 的 run record 现在记下解析后的 MMD 块大小（`mmd_batch`）：它是最小切片的
  spot 数（教程的调用方式，T4 是 986），不是上游默认的 2,048；这个值决定了
  `(own, rest)` Gram 的宽度，此前没有出现在记录里。

### Fixed

- 两份消融脚本此前静默失败，现在都能跑通并已记录结果：`tools/ablate_stamapper_norm.py`
  从包里 import 了函数而不是模块，patch `_features._normalise` 直接 `AttributeError`；
  `tools/ablate_stascan_bwd.py` 给 `maxpool_bwd` 的缓冲区名写成 `feature`，规范名是
  `dfeat`。STAMapper 1e4 消融在新协议下复测为 0.8264 / 0.5248（默认 0.8730 / 0.5976），
  STASCAN 反向拆分为 dX 49.5 ms / dW 53.7 ms（13 层合计）。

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
  0 → 0.8554）。改用 `AT` 后这次对照里默认配置测得 **0.8379 / 0.5560**（dropout=0 为
  0.8642 / 0.6153，上游 0.86495 / 0.59467）。这组默认配置的数没有写进
  `docs/acceptance.md`；验收记录里的当前口径仍是 dropout=0 的数，默认配置没有进入该记录
  （2026-12-03 核对）。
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
  "The tutorial's path"，并把与教程不一致的地方写在末尾（stamo 的教程级基线跑的是上游包、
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
  不作优劣。guidance 图 21,918 节点 / 36,016 边，上游是 21,918 / 57,018；2026-12-09 查明
  差别来自峰集而非构图：上游先取 100,000 个高变峰建图、按 RNA HVG 可达性筛到 17,391
  （构造上近基因，17,550 对基因–峰），端口取方差前 17,391 个峰（6,928 个与基因窗口相交，
  7,049 对）。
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
- 文档按评审（GitHub issue #1）F4 更正（`docs/acceptance.md`、`PORTING.md`）：截至 2026-11-29 的教程级
  运行执行的是上游 torch 包，是上游基线，不是端口在教程规模上的证据，端口教程级 L2 当时列为未跑。
  这一状态已被 2026-11-30 端口自己的教程级运行取代（见上方「STAMO 的教程级 L2 改由端口自己跑通」，
  2026-12-03 核对）。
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
