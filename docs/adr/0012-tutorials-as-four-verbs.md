# ADR 0012: 教程以四个动词为主线，用真实数据讲完整工作流

Status: proposed
日期：2026-12-15
上游：
[ADR 0001](0001-human-and-agent-friendly-api.md)（面向研究者与 AI 的算法 API）、
[ADR 0008](0008-platforms-and-doctor.md)（平台与 doctor 判定）、
spatia 仓库 ADR 0013（statools 的用户层四动词与 Links，本机路径
`spatia/docs/adr/0013-statools-spatial-verbs-and-links.md`；跨仓库不放进仓库内相对链接）。

## Context

### 1. 工具层已经有了，用户层还没有入口

`statools` 现在有 14 个可调用入口、四个生物学动词
（`st.link` / `st.domain` / `st.align` / `st.dynamics`）、七种 Link 类型、
统一的 AnnData-like 写回、schema、卡片、错误契约与运行记录。算法侧和 agent 侧的
接口已经成型，但面向生物学家的入口还是空的：

- 没有 `docs/tutorials/`，没有可下载的 notebook，也没有安装页；
- `src/statools/recipes/<tool>.md` 是上游教程的调用序列，供 skill 渲染，不是教程；
- `docs/acceptance.md` 和 `tools/run_l2_*.py` 是数值证据，不是入门材料；
- `docs/examples.md` 仍是预发布规划，里面的 `statools.datasets` 尚未实现；
- 上游算法教程的离线镜像已经在本机 `method-tutorials`，但它们是“一个工具一篇”
  的论文教程，不能直接重跑，也不应成为 statools 的教程模板。

### 2. 定位：读者先看到生物学问题，不是工程实现

statools 的定位不是“又一个空间分析工具箱”，而是：

> 把课题组十四种空间转录组方法，统一成四个动词；让生物学专家和 agent 在同一份
> AnnData 上建立关系、找空间域、对齐样本、看清动力学与重建，并且装得轻、跑得广。

对外叙事以生物学问题为主：

> **从一张切片，读懂一个组织。**
>
> 四个问题，一套空间组学模型。

四个动词对应四幕故事：

| 动词 | 读者的问题 | 工程事实放在哪里 |
| --- | --- | --- |
| `st.link` | 这块组织和谁相邻，哪些基因同源，两种模态怎样互相引导？ | Link 存入 `uns`，可预计算 CSR、可随 h5ad 往返 |
| `st.domain` | 它分成哪些空间区域，每个区域由哪些基因标记？ | 同一 Link 上通过 `method=` 换模型，结果按方法并存 |
| `st.align` | 其他切片、物种、模态或单细胞参考怎样和它对上？ | 多对象 mapping、参考映射、图像分类走同一动词 |
| `st.dynamics` | 细胞往哪里走，缺失表达怎样补全，哪些基因沿空间轴变化？ | 速率、重建、生成、空间基因共用同一写回与记录 |

“无 torch/CUDA、WGSL + wgpu、跨平台 GPU、浏览器延展、schema、错误码”
是让这套东西**装得上、跑得广、被 agent 用得稳**的支撑事实，放在安装页、
Architecture 页和“给 agent 的接口”页，不放进首页主标题。浏览器是 WGSL/WebGPU
架构带来的方向，不是本 ADR 交付的运行时能力。

### 3. 对标 scanpy / Squidpy 的教程逻辑

看过 scanpy 与 Squidpy 的当前教程后，确认它们的有效逻辑不是“每个函数一篇”：

- **教程 = 一份真实数据上的完整流程。**
  scanpy 的《Preprocessing and clustering》从 QC、标准化、HVG、PCA、邻域图、
  UMAP、聚类走到注释；Squidpy 的《Analyze Visium H&E data》在同一张 Visium
  数据上依次做图像特征、邻域富集、共现、配体–受体、空间可变基因。
- **每一步是“为什么 → 一行 API → 图/表 → 怎么读 → 何时换方法”。**
  读者学到的是判断，不是函数签名。
- **三层文档分工。**
  Tutorials 放少量完整工作流；Examples / How-to 放短小功能片段；
  Reference 放 API、schema 与错误。
- **命名空间是心智模型。**
  scanpy 是 `pp` / `tl` / `pl`，Squidpy 是 `gr` / `im` / `tl` / `pl`；
  statools 要让读者先记住 `link` / `domain` / `align` / `dynamics`。

上游教程镜像共 82 篇（76 个 notebook、1 个脚本、5 个网页），来自各组自己的仓库；
它们的结构是“工具 → 数据 → 复现论文”，与 statools 的“问题 → 数据 → 四个动词”
不同。本 ADR 不复制、不运行这些 notebook；方法与上游的数值关系留在
`docs/acceptance.md`。

### 4. 已确认的交付约束

- 首版不发布 PyPI；从 GitHub 安装，支持一键安装脚本。
- 用户不关心工程细节，先看**怎么一键装、有哪些应用场景**。
- 教程必须使用真实数据；本机已有真实数据，先用本机数据开发，确定后上传
  Google Drive；不依赖本机绝对路径。
- 不使用 DLPFC 数据。
- 每篇教程实测控制在 1 小时内。
- 大文件允许生成固定真实子集并记录抽样规则（见 Decision）。
- 教程不能只是把上游教程复制一遍；方法通过 `method=` 在动词页内切换，
  方法变体放 Examples/Reference。
- 文档风格参考 GAUGE：Sphinx + Furo + MyST-NB、真实数据教程、独立数据发布、
  SHA-256 校验、notebook 可下载。

## Decision

### 1. 文档信息架构

采用 Sphinx + Furo + MyST-NB，导航固定为：

```text
Getting started
  Installation          一键安装、GPU/Vulkan 前提、doctor
  Quickstart            一份真实数据上四个动词跑通
  Concepts              AnnData-like、Link、结果键、运行记录

Tutorials               四篇动词教程 + 一篇串联教程
  st.link               先建立关系
  st.domain             同一 Link 上划分空间域
  st.align              对齐、映射与参考迁移
  st.dynamics           动力学、重建与空间基因
  four-verbs-workflow   一份数据走完四个动词

Examples / How-to       短片段：换 method、换 Link 类型、dict-of-arrays 入口
Reference               API、schema、错误码、数据策略、验收记录
```

- **Tutorials 只保留上述五篇。** 不按 14 个方法各写一篇。
- **Examples / How-to 是短片段，不是教程。** 一个方法或一种 Link 类型一个片段；
  方法级输入契约、参数和完整示例由现有签名、卡片、`schema` 与
  `recipes/<tool>.md` 提供。
- **Reference 由契约生成。** schema、工具卡片、错误码、acceptance 继续从注册表
  和现有文档派生，不手写第二份事实。
- `docs/examples.md` 的预发布计划在落地时标记为历史计划或改指向本 ADR，
  不再作为用户教程入口。

### 2. 五篇教程的内容与数据

全部使用本机已有的真实数据，不含 DLPFC。数据键名在实现时写入 manifest；
表中 shape 为本机现行版本，发布前以固定真实子集为准。

| 教程 | 主问题 | 真实数据（本机已有，非 DLPFC） | 展示内容与动词 |
| --- | --- | --- | --- |
| `st.link` | 先把关系定义一次，后面方法共用 | 小鼠胚胎 E9.5 Stereo-seq（6,063 spots，52 MB，spatial）；人/鼠 MERFISH（23 MB，species）；小鼠脑 P22 RNA+H3K27ac（85 MB，modality） | `st.link` 登记 spatial / species / modality；查看 `uns["statools"]["links"]`；`precompute=True` 的 CSR 与坐标摘要；h5ad 往返；`stale_link`/`ambiguous_link` 的触发条件 |
| `st.domain` | 同一张切片，域模型怎么选 | 小鼠胚胎 E9.5 Stereo-seq（表达，6,063 × 23,881）；人扁桃体 ATAC（2,488 spots，43 MB + motifs 7.8 MB） | `st.link` → `st.domain` 依次跑 STAGATE、STAX、STAMARKER；另一切片跑 SEAREG；结果按方法并存、比较、读 marker / peak / motif 与 `uns["statools"]["runs"]` |
| `st.align` | 按输入类型选对齐或映射方式 | E7–9h 小鼠胚胎 Stereo-seq（20 切片，25,921 spots，固定真实子集，STALIGNER）；人/鼠 MERFISH（STACAME）；小鼠下丘脑 MERFISH（18,586 spots × 161） + scRNA（30,370 cells，固定真实子集，STAMAPPER / STALOCATOR）；P22 RNA+H3K27ac（STAMO，固定真实子集，见 §4 运行时门槛）；肠道 H&E（346 spots，30 MB，STASCAN） | 按“多切片 / 跨物种 / 多模态 / 参考→空间 / 图像→注释”分节；每节给可运行结果、输出键与解释；参考映射页对比标签迁移与位置映射两种输出 |
| `st.dynamics` | 方向、重建、空间基因 | 小鼠胚胎 E9.5 Stereo-seq（spliced/unspliced，STAVELO）；cSCC Case I（666 spots × 17,138，15 MB，STAVAG）；果蝇 S11 胚胎 3D（25,208 spots × 1,000，5.1 MB，固定真实子集，STADIFFUSER）；小鼠胚胎 E9.5 的 2D 固定子集（STAGE，实施前验证坐标单位） | 同一对象上读 RNA 速率、由坐标重建表达、生成 3D 虚拟切片、找空间轴基因和模块；展示不同输出分别回答什么问题 |
| `four-verbs-workflow` | 四个动词怎么一起用 | 小鼠胚胎 E7–9h Stereo-seq 固定真实子集（20 切片、2D/3D 坐标、annotation、spliced/unspliced） | `link` → `domain` → `align` → `dynamics` 串联；一份数据、一个 Link、一条记录链；最后从 `runs` 还原每步参数、Link 解析和结果键 |

每篇必须实测后写清楚：

- 数据集来源、许可、固定子集规则、shape、下载大小；
- 运行时间（复现环境写进页面，不在 notebook 中写本机路径）；
- 输出写入哪个 `obs` / `obsm` / `layers` / `uns` 键；
- “什么时候换 `method=` / 换 Link”的简短判断；
- 输入换成自己的数据时需要的字段，以及失败时的错误码与修复。

每篇页面结构固定为：

1. 一句生物学问题；
2. 数据与输入检查；
3. 为什么做这一步；
4. 一行 statools 调用；
5. 图/表结果与解读；
6. 换方法的提示与边界；
7. 延伸阅读（Reference / acceptance / 其他动词）。

### 3. 一键安装

首版从 GitHub 安装，不上 PyPI：

```bash
git clone https://github.com/LZJ-Developer/statools.git && cd statools && bash scripts/install_tutorial.sh
```

新增内容与约束：

1. `pyproject.toml` 增加 `[tutorial]` optional extra：包含教程 notebook 需要的
   `anndata`、`matplotlib`、Jupyter / notebook 执行依赖，以及教程所涉方法的可选引擎。
   核心运行时依赖仍只有 `numpy` 和 `wgpu`；核心包不 import `[tutorial]` 中的库。
2. 文档构建依赖（Sphinx、Furo、MyST-NB 等）放入 `[docs]` extra 或 dependency
   group，不进入运行时与教程安装路径。
3. `scripts/install_tutorial.sh`：
   - 检查 Python ≥ 3.11；
   - 没有 `.venv` 时创建并激活等价环境；
   - 安装 `.[tutorial]`；
   - 运行 `python -m statools doctor`，报告 adapter / 后端 / 可选教程依赖；
   - 打印下一步（激活环境、启动 Jupyter、查看数据目录）；
   - **不下载数据**。
4. 手动等价路径写进 `docs/installation.md`（Linux/macOS 命令，Windows 可用
   `python -m venv` 与 `pip` 直接安装）。平台声明遵守 ADR 0008：只写实际验证过的
   组合，不声称“全平台兼容”。
5. `doctor` 仍是第一印象检查：GPU / Vulkan 驱动缺失时在安装阶段给出修复项；
   安装脚本不自动安装驱动。

### 4. 真实数据发布与读取

包内新增最小数据入口，教程只写数据集键，不写本机路径：

```python
import anndata as ad
import statools as st

path = st.datasets.fetch("mouse_embryo_e95")
adata = ad.read_h5ad(path)
```

（实际键名以 manifest 为准；本 ADR 的教程清单不使用 DLPFC 数据。）

1. **版本化清单** `tutorial-data-v1`，放在包内（例如
   `src/statools/datasets_manifest.json`），由 `src/statools/datasets.py` 读取。
   每项记录：数据集键、文件名、下载 URL、SHA-256、字节数、shape、来源、引用、
   许可、固定子集规则。清单不写本机路径。
2. **解析顺序**：
   - 调用者显式 `data_dir=`；
   - 环境变量 `STATOOLS_TUTORIAL_DATA`（共享目录 / 离线）；
   - 环境变量 `STATOOLS_CACHE_DIR` 指定或默认的本地缓存目录；
   - 按清单 URL 下载到缓存，写入临时文件，校验 SHA-256 后原子落盘。
3. `fetch` 返回可交给 `anndata.read_h5ad` 的路径；`statools` 核心仍不 import
   `anndata`。`download=False` 时只查本地，缺失时报错并给出下载命令/配置方法。
4. 哈希不匹配、文件缺失、URL 不可达必须给出明确错误与修复建议，不返回半下载文件。
   新增错误码遵守 `errors.CODES` 与 `tests/check_codes.py` 的既有契约。
5. **数据不进 Git，也不进 wheel/sdist**。notebook 不嵌入 h5ad，不写大输出。
6. **开发期准备**：`scripts/prepare_tutorial_data.py` 读取本机数据源，
   按固定规则生成 `artifacts/tutorial-data-v1/`（gitignored）和 manifest 条目；
   数据源通过开发侧配置解析，不进入教程代码。准备完成后上传到 Google Drive；
   manifest 再填入公开 URL，并用空缓存从零验证一次下载。
7. **固定真实子集**：大文件（E7–9h 20 切片、下丘脑 30k 单细胞参考、P22 CUT&Tag、
   S11 3D 等）允许做固定真实子集到能以 1 小时完成且可发布的大小。子集规则必须：
   - 由固定 seed / 固定空间或标签分层规则确定，不按模型结果挑选；
   - 保留原始标签与主要组织覆盖，记录原数据键、行数/特征数变化；
   - 在教程和 manifest 中明确“这是固定真实子集，不是论文数字复现”；
   - 核对源数据许可后再上传；不能再分发的数据只支持 `data_dir` 指向用户自备文件。
8. **运行时门槛**：每篇教程必须在参考 GPU 上实测 `<= 3600 s`。
   - 已测/已知：STAGATE 151676 类型配置约 17 s、STAligner 四切片约 90 s、
     STACAME T4 约 60 s/seed、STASCAN demo1 约 273 s、STAVAG Case I 约 17.6 s；
     新组合（SEAREG、STAVELO、STAGE、STADIFFUSER、多方法串联等）在写页面前实测。
   - STAMO 当前教程级完整运行约 3,871.9 s（> 1 h），**首批只放 Examples /
     Reference 的方法卡片；用固定真实子集压到 1 h 内并实测后，再决定是否进
     `st.align` 教程**；不允许通过悄悄减少 epoch 冒充完整教程。
   - 超过 1 h 的教程缩小真实子集或推迟，不扩大门槛。

### 5. 教程不使用上游 notebook

- Tutorials 中不 import 上游 torch/scanpy 算法包，不执行 `method-tutorials`
  中的 notebook，不复制其输出。
- 数据来源可以引用上游公开数据；每篇写清来源、引用与许可。
- 与上游的数值对照继续由 `tools/run_l2_*.py` 和 `docs/acceptance.md` 持有；
  教程页面只链接这些记录，不把论文数字当成教程断言。
- `src/statools/recipes/<tool>.md` 保留为上游调用序列的参考，渲染进 skill；
  不升级为人类教程。

### 6. 教程验证与文档构建

1. `scripts/check_notebook.py` 在干净 kernel 中执行全部 tutorial notebook：
   - 使用清单数据或 `STATOOLS_TUTORIAL_DATA`；
   - 捕获异常、超时（单篇上限 3600 s）与断言失败；
   - 把执行副本和日志写入被忽略的 `artifacts/`，不污染 notebook 源文件；
   - 检查 notebook 源码不含本机绝对路径、用户名或开发侧 `.data_root` 路径；
   - 检查不 import 上游算法包；
   - 记录每篇实际运行时间与源文件哈希。
2. 教程代码块内部带轻量断言（输出键、形状、记录存在、Link 可解析），
   不靠人眼看图判断“跑通”。
3. 文档构建用 `sphinx-build -W` 验证链接、MyST-NB 页面和 notebook 下载；
   生成文档不要求真实数据时，教程页面可展示执行副本，但源码始终是唯一来源。
4. 数据清单的 SHA-256、解析顺序、离线行为与错误路径由无设备单元测试覆盖；
   真实 notebook 执行属于设备侧检查，不加入 `tests.quick`。
5. 不把数据或执行产物提交进 Git；发布产物检查确认 wheel/sdist 只带 manifest，
   不带 h5ad/图像大文件。
6. 现有 `python -m tests.quick`、`tests/check_codes.py`、`python -m statools
   skill --check` 继续作为基线门禁。

## Verification

以下验证在实现本 ADR 时逐项执行；当前只写规则，尚未实现。

```bash
# 安装与自检（干净容器或新机器）
git clone https://github.com/LZJ-Developer/statools.git && cd statools
bash scripts/install_tutorial.sh
python -m statools doctor

# 数据解析与哈希
python - <<'PY'
import statools as st
print(st.datasets.fetch("mouse_embryo_e95"))
PY

# notebook 执行、路径检查、运行时记录
python scripts/check_notebook.py

# 文档构建与现有门禁
sphinx-build -W docs docs/_build
python -m tests.quick
python -m tests.check_codes
python -m statools skill --check
```

验收标准：

- 四篇动词教程 + 一篇串联教程全部在新鲜环境、干净 kernel 中执行通过，
  每篇实测不超过 3600 s；
- 教程源码与文档中不存在本机绝对路径、用户名或凭据；
- 清单中所有文件 SHA-256 校验通过；空缓存可完成一次下载并离线重跑；
- 教程不使用 DLPFC，不运行上游 notebook，不把上游论文数字写成教程结果；
- 安装脚本不下载数据，核心运行时仍只依赖 numpy + wgpu；
- 文档导航、API 生成入口、错误码和 skill 检查保持一致。

## Consequences

- **教程的单元变了**：从“一个方法一篇”变成“四个动词 + 一条串联工作流”。
  14 个方法仍然完整可用，但不再各自拥有一篇与上游同构的教程；方法级内容由
  Examples、卡片、schema、`recipes` 和 skill 承担。
- **新增文档与安装面**：`scripts/install_tutorial.sh`、`scripts/check_notebook.py`、
  `scripts/prepare_tutorial_data.py`、`src/statools/datasets.py`、
  `docs/tutorials/`、`notebooks/`、Sphinx 配置与 `[tutorial]` / `[docs]` 依赖。
  这些都是教程/文档侧资产，不改变核心运行时依赖和模型实现。
- **数据发布成为一项独立工作**：manifest、SHA-256、Google Drive 链接、
  子集生成脚本需要维护；Drive 链接失效或限流要有镜像/重新上传流程。
  固定真实子集的结果可能不与 L2/论文数字逐位可比，页面必须写明这一点。
- **STAMO、STAGE、STADiffuser、STASCAN 等方法的教程位置延后或由场景决定**：
  不为覆盖 14 个方法而复制上游教程；STAMO 尤其受 1 小时预算约束，
  必须先完成固定真实子集实测。
- **定位得以表达**：对外先讲“从一张切片，读懂一个组织”与四个动词；
  工程优势（无 torch/CUDA、WGSL/wgpu、跨平台、schema、记录）作为支撑事实
  放在安装页、架构页和 agent 页，而不是压在主标题里。
- **回滚简单**：本 ADR 未实现前不改运行时代码；实现后如教程体系回退，
  删除教程/文档/数据脚本与 extras 即可，不影响四个动词和 14 个方法入口。

## Out of scope

- 发布到 PyPI；本 ADR 只做 GitHub 安装与发布脚本。
- 浏览器/WebGPU 运行时；WGSL 架构保留延展性，但不在本 ADR 交付。
- 修改模型算法、内核、L2/验收数值或 `tools/run_l2_*.py` 的判据。
- 为 `slice` / `reference` / `image` / `learned` 四种显式 Link 接入新的内建消费者。
- 多对象 CLI、`mypy`/类型检查门禁、CI 平台矩阵等既有缺口。
- 在教程中复现上游论文图或重新运行 `method-tutorials` 的 notebook。
