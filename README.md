# statools

**将课题组空间组学算法沉淀为一套可验证的 torch-free 移植方法：共享 WGSL 执行层、统一数据契约、四级验证体系，以及可供研究者和 Agent 调用的接口。**

项目预计覆盖 14 个算法，SEAREG 纳入其中；每个算法都是这套方法的实例。项目的长期资产，是新算法也能沿用的计算、封装与验证流程。
基础运行依赖为 NumPy 与 wgpu，GPU 路径无需 PyTorch、CUDA runtime 或 nvcc。
当前版本为 `0.1.0`（Alpha）；14 条算法线已有不同范围的引擎实现，其中 3 个已有公开入口；SEAREG 当前覆盖部分计算路径。

```text
可验证的 torch-free 移植方法
├── 约束：NumPy 主机侧 + WGSL GPU 计算，wgpu 访问设备
├── 复用：core 共享执行机制，prep 逐步统一预处理
├── 证据：unit → L0 → L0t → L2，分别回答不同问题
└── 契约：类型化签名、自动 schema、可修复错误、两种输入形式
```

## 为什么做

课题组的空间组学算法来自彼此独立的上游仓库，模型环境、预处理和调用方式各不相同。
部署需要处理 torch/CUDA 依赖；重复编写的预处理容易产生不同的数据语义；训练能运行，
也不足以证明公式和科学结论正确。

本项目要回答：**如何摆脱 torch/CUDA 运行依赖，同时保留算法语义，并让调用方能够判断结果是否可信？**
答案包含四个部分：显式重写计算、复用共同机制、分级验证、约束输入输出与失败行为。

## 快速开始

需要 Python ≥ 3.11。模型计算需要可用的 GPU 后端与驱动；本项目主要验证 Vulkan 路径。
纯主机函数和 unit 测试无需设备。安装 Python 包不会替你安装系统显卡驱动；
本包可安装也不代表所有操作系统和显卡组合均已验证。

以下从本仓库安装，不以 PyPI 上已存在同名发行版为前提。

### 使用 pip

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[prep,cluster]'
python -m statools doctor
python -m statools schema
```

### 使用 uv

只需要安装到虚拟环境时：

```bash
uv venv --python 3.11
uv pip install -e '.[prep,cluster]'
.venv/bin/python -m statools doctor
.venv/bin/python -m statools schema
```

在自己的 uv 项目中使用本地库：

```bash
uv add '/absolute/path/to/statools[prep,cluster]'
uv run python -m statools doctor
```

上述两条路径安装的是同一个标准 Python 包。发布后可分别使用
`python -m pip install 'statools[prep,cluster]'` 或 `uv add 'statools[prep,cluster]'`。

### 调用公开工具

```python
import statools

# adata 由调用方加载，包含表达矩阵及 obsm['spatial'] 坐标。
ad = statools.stagate(
    adata, spatial_key="spatial", n_domains=7, n_epochs=1000, seed=42,
)
embedding = ad.obsm["STAGATE"]
domains = ad.obs["domain"]
```

当前公开函数：`statools.stagate`、`statools.stalocator`、`statools.stacame`。
参数与默认值以 `python -m statools schema <tool>` 为准。

## 算法能力版图

下表按主要用途归类，部分算法跨多个任务。引擎覆盖不等于端到端工具已交付。

| 能力方向 | 算法 | 实现范围或主要用途 |
| --- | --- | --- |
| 空间表征与区域识别 | STAGATE、STAX、STAMarker | 图自编码、双头 VAE、分类与显著图 |
| 数据整合与映射 | STAligner、STACAME、STAMapper、STALocator、STAMO | 跨切片、跨物种、参考映射及多模态整合 |
| 生成与表达重建 | STAGE、STADiffuser | 编解码、Wasserstein 项、扩散采样与自编码器 |
| 图像辅助分析 | STASCAN | VGG16 分类链及其训练计算 |
| 动态与变异基因 | STAVelo、STAVAG | 速率与 cosine 项；空间变异基因和基因模块 |
| spot–peak 图表征 | SEAREG | 两层 LightGCN、分组采样 BPR、反向传播、加权 ego L2、空间项与多切片 adaptive depth gate；公开入口 `statools.seareg` 已接（单切片：域与嵌入），尚缺 motif 隐层 |

`kernels/` 中的实现范围因算法而异：有完整训练回合，也有模型步骤或采样链。
教程驱动位于 `tools/run_l2_<tool>.py`，算法与验收细节见 [验收记录](docs/acceptance.md)。

## 约束：torch-free 如何落地

- 主机侧使用 NumPy；模型 GPU 计算以 WGSL 编写，通过 wgpu 调度，主要经 Vulkan 访问 GPU。
- 前向、反向和优化器更新显式实现，没有 autograd 后备，因此必须逐项验证梯度与参数更新。
- 基础直接依赖只有 `numpy` 与 `wgpu`；包括传递依赖的安装体积随版本、平台而变。
- buffer 常驻设备、bind group 缓存和分块矩阵乘法用于降低调度与计算成本。
  **部署简化与算术一致是目标，性能需要逐任务测量。**

### 依赖边界

| 安装项 | 用途 |
| --- | --- |
| 基础安装 | `numpy`、`wgpu` |
| `[prep]` | scanpy、scikit-misc；例如 `seurat_v3` HVG |
| `[knn]` | scikit-learn；MNN 的近邻搜索，以及 LSI 的 L1 归一化与随机 SVD |
| `[cluster]` | pymclustR；mclust 聚类 |
| `[lgbm]` | LightGBM；STAVAG 的提升树统计量 |
| `[keras]` | 只装 `h5py`；读 STASCAN 上游 Keras VGG16 权重（HDF5）。**不安装 Keras / TensorFlow** |
| `[check]` | 复现检查使用的外部参考依赖，部分检查还需上游源码或数据 |

可选依赖在使用点惰性导入。STAVAG 保留 LightGBM，因为其统计量本身由提升树定义。

**依赖只做一次优化，那一次已经做完。** 收益来自把 torch/CUDA 换成 numpy + wgpu——一个数量级；
除此之外不再为了"少一个依赖"去手写成熟实现，按 Amdahl，投入不在瓶颈上就没有回报。留下一条库的
判据是它承担的是真活，而不是"一个公式拉进整棵树"：

- **留下**：LightGBM（统计量就是提升树）、scanpy + scikit-misc（`seurat_v3` 的 LOESS）、
  scikit-learn（MNN 的近邻、LSI 的归一化与 SVD）、mclust_py（EEE）、h5py（Keras 权重文件）。
- **写出来**：只有在库的传递依赖远大于那一个公式时才值得。
- **手写的部分不是为省依赖**：OT 方案与各损失的前向/反向手写，是因为没有 autograd、计算要
  随图落在 WGSL 上——换成 Python 库也就跑不上设备。
- **Keras 不是依赖**：它只是上游 STASCAN 训练那个 VGG16 时用的框架。本包用 `h5py` 读它导出的
  权重文件（HDF5 里的一组 numpy 数组），把卷积层按 WGSL 跑；没有任何 `keras` / `tensorflow` 导入。

两条与依赖数量无关、必须守住的约束：模块层只 import `numpy`（导入代价与崩溃面），可选库一律
在使用点惰性导入（不装也能跑）。
OT 求解器及模型损失由项目实现；绘图交给调用方，不引入 matplotlib/seaborn、
numba、Cython 或自定义编译扩展。AnnData-like 通过鸭子类型接入，库不直接导入 anndata。

## 复用：执行机制与数据契约

| 层 | 位置 | 职责 |
| --- | --- | --- |
| 入口层 | `src/statools/<tool>.py` | 参数、数据检查、预处理、构图、训练编排、结果写回与溯源 |
| 引擎层 | `src/statools/kernels/<tool>.py` | WGSL shader 与 Python 驱动类；实现算法特有计算 |
| 共享层 | `src/statools/kernels/core.py` | Device、Graph、GEMM、卷积、规约、优化器与绑定缓存 |
| 数据契约 | `src/statools/prep.py` | 归一化、HVG、PCA、LSI，以及 `Prep` 数据和状态 |

`prep` 固定三条不变式：spot 行序保持输入顺序；选中基因的列序保持输入基因顺序；
HVG 方法改变选中集合，不能隐式改变输出排列。

STACAME T4 的排查说明，归一化顺序、物种输入块与矩阵行序都可能让正确内核得到错误结果。
共享实现减少同类错误的重复入口；其自身仍需测试。当前 `stagate`、`stacame` 已使用共享
预处理，`stalocator` 仍保留方法特有的预处理实现，迁移时必须保留上游语义。

抽取纪律是：**第二个工具出现相同需求时再提取公共部件。**
统一契约不要求所有算法采用相同的预处理参数与顺序。

## 证据：分级验证，逐项声明完成度

| 阶梯 | 回答的问题 | 参照物 | 当前证据 |
| --- | --- | --- | --- |
| unit | 纯主机逻辑是否正确，导入是否不建设备？ | 手写断言、隔离进程检查 | 本次核验 69/69 通过，约 1.9 s |
| L0 | 是否计算同一个函数？ | 独立编写的 float64 实现 | 历史 README 记录 26 项全绿；新增检查后应重新统计 |
| L0t | 是否与作者模型同权重、同输入单步一致？ | 上游 torch 前向、反向及参数更新 | 有逐算法脚本；判定及例外见验收记录 |
| L2 | 是否复现真实教程的分析效果？ | 同数据、参数与种子的教程/上游结果 | STAGATE 有结果记录；其他工具有驱动，须逐项核实验收 |

L0/L0t 的部分判据取自 float32 噪声底的 32 倍，另有检查采用明确声明的固定阈值。
STASCAN 的 maxpool/ReLU 存在不连续点，需结合风险条目计数解释梯度差异。

L0t 曾发现 L0 参考与移植共同误读的五类缺陷：STAX 的 KL 梯度、STAVelo 的两层传播行为、
triplet anchor 梯度、STACAME 判别器梯度贡献，以及 STAMO 的损失权重与梯度路由。
这说明独立参考和作者实现对拍互相补充，不能省略其中一层。

已知边界包括：部分参考沿用移植初值；相同公式误读可能出现在对拍两侧；
下游任务指标尚未系统比较；随机数流也不保证与 torch 逐位一致。

### 已记录的教程结果

| STAGATE 数据 | 本实现 ARI | 对照 | 范围 |
| --- | ---: | --- | --- |
| DLPFC 151673 | 0.5814 | 上游 torch pyG：0.5147 | 同一切片及指定设置 |
| DLPFC 151676 | 0.6163 | Tutorial 1 公布值：约 0.60 | 3,431 个有标签 spot、1,000 epochs |

这些是既有记录，本次文档整理未重跑。两个切片的标注与参数不同，不能平均，
也不能据此认定其他算法通过 L2。**三个公开入口不等于三个已完成的 L2 验收。**

### 运行检查

在仓库根目录、安装本包的环境中执行：

```bash
python -m tests.quick                 # 无设备、无额外检查依赖
python -m tests.check_epoch           # 一个 GPU 数值检查
python -m tests.check_all             # 逐子进程运行，默认每项 900 s
./scripts/ci_local.sh                 # lint + unit + 三个接口契约
./scripts/ci_local.sh --full          # 另跑全部 check_*.py
```

`ci_local.sh` 的 GPU 检查需要相应 extras、上游参考与驱动环境。
L0t 使用独立的 torch 参考环境，不能把 torch 加回库的运行依赖。
L2 使用机器本地配置的数据路径；`tools/` 不进入 wheel，但部分 checkout 检查依赖它。

## 契约：让调用和失败都可解释

- `@tool` 注册类型化函数，`describe()` 从签名及 `Annotated[..., Param(...)]` 生成 schema。
- `ToolError(code, message, fix, retry_with)` 使用 55 个已定义失败码；未知码在构造时拒绝。
- AnnData-like 输入就地写回并返回对象；数组字典输入返回工具自己的 `Result`。
  两种输入共享结果语义，各工具的输出字段以 schema 与 docstring 为准。
- `doctor` 返回设备及可选能力信息，`schema` 返回当前版本支持的工具与参数。
- provenance 用于记录参数、输入形状和版本等运行信息。

公开工具需同时具备：类型化签名、注册、结构化失败、包含使用边界与输出的 docstring，
以及 API 契约检查。详细设计见 [API 文档](docs/api.md)。
后续 API 设计与实现里程碑见 [ADR-0001](docs/adr/0001-human-and-agent-friendly-api.md)（拟采纳，尚未全部实现）。

## 现状与下一步

| 维度 | 已有 | 待补齐 |
| --- | --- | --- |
| 算法 | 14 条算法线的引擎，含 SEAREG 部分路径 | 按教程核实每条线的端到端覆盖范围；补齐 SEAREG 其余路径 |
| 公开面 | stagate、stalocator、stacame | 其余 11 个公开工具及接口契约 |
| 预处理 | `prep` 与两个入口的委托 | 其余入口、教程驱动逐项迁移；保留方法差异 |
| 验证 | unit、数值对拍、上游对拍和部分教程证据 | 每工具版本化的 L2 结果与下游指标 |
| 打包 | src 布局、Hatchling、extras、dev 组、本地 CI 脚本 | 干净环境产物验收、CHANGELOG、锁文件与发布记录 |

SEAREG 已纳入 14 个算法的项目范围。实现分两处：`kernels/seareg.py` 承担传播、采样
BPR、反向、加权 ego L2、空间项与 DNA/motif 块；`kernels/seareg_gate.py` 是 T6 的
adaptive depth gate 几何与系数。三个检查分工：`tests/check_seareg.py` 对单切片目标与
一步 Adam，`tests/check_seareg_gate.py` 对 gate 几何，`tests/check_seareg_gate_kernel.py`
对带 gate 的前向与伴随式（链式法则对中心差分 2.61e-09，设备侧 ≤1.6e-07）。
公开入口 `statools.seareg` 已接（单切片路径：域与嵌入）；motif 隐层（motif 活性）
与 streamed/checkpointed loss 后端未做。

L2 已有实测，数字与口径见 [验收记录](docs/acceptance.md) 的 SEAREG 一节：T6 多切片
500 轮 bpr 0.15536（作者记录 0.15345），T1 300 轮 0.46498（记录 0.44455，差异来自
初值 RNG，同初值对拍 5.1e-04）。驱动为 `tools/seareg_graphs.py`（建图）、
`tools/run_l2_seareg.py`（内核）、`tools/run_torch_seareg.py`（torch 基线）与
`tools/seareg_domains.py`（作者自己的域读出）。
文档中的旧计数和状态需按实际运行持续更新；脚本存在只表明有验证入口。

下一步优先迁移预处理与封装，每完成一个工具就运行对应 L2，再固化输入数据摘要、
上游版本、参数、指标与设备环境。GPU 性能另行测量，不替代正确性验收。

## 单独使用（不装 spatia）

statools 是一个自包含的 Python 包：装好之后，Claude Code 只靠它就完成一次空间分析，
不需要本仓库的任何前端或服务。

```bash
pip install statools                 # numpy + wgpu，约 47 MB
python -m statools doctor            # 有 Vulkan 设备才退出 0
python -m statools skill --install   # 把 skill 放进 ~/.claude/skills/statools
```

如果宿主按 plugin 装载（Claude Code 的 `--plugin-dir`、Agent SDK 的 `plugins` 选项），
`python -m statools skill --path` 打印 wheel 里那个 plugin 根目录，直接指给它。
实测：同一个目录，`--plugin-dir` 认，SDK 的 `plugins` 不认——后者要求
`.claude-plugin/plugin.json` 加 `skills/<name>/SKILL.md` 的标准布局，所以随包发的是这个布局，
`--install` 写的是同一批文件去掉那层 `skills/statools/`。

之后在 Claude Code 里直接提问（域的划分、跨切片/跨物种对应、参考映射），它会读 skill，
用 `python -m statools schema <id>` 取参数，调用入口，并按 `summary` / `provenance`
把结果分成 measured / model-inferred / absent。

```python
import statools
res = statools.stagate({"x": counts, "coords": coords}, n_domains=7)
```

## 给 agent：skill 从注册表渲染

agent 要用上这些方法，缺的不是参数表——`schema` 已经能生成——而是「什么情况下该想到它、
什么时候它不对、结果里哪些数是算出来的、一个默认值凭什么改」。这部分知识写成 skill，
随包发布在 `src/statools/plugin/`（标准 plugin 布局）：`skills/statools/SKILL.md` 把问题
路由到入口，`skills/statools/references/<id>.md` 是每个工具自己的契约页（含教程调用序列，
就地内联，因为两种安装布局把这些页放在不同的深度）。

```bash
python -m statools skill                      # 由注册表与 docstring 渲染（写进包内）
python -m statools skill --check              # 包内副本过期时退出 1
python -m statools skill --path               # 打印 plugin 根目录
python -m statools skill --install [--to DIR] # 渲染成 ~/.claude/skills/statools
```

页面不是手写的：工具多一个参数，参考页下一次渲染就多一行；工具被删掉，路由表与参考页
同时消失。唯一手写的是路由表本身（`statools._skill.ROUTES`：哪个问题交给哪个入口），
因为那是判断而不是签名能读出来的东西。

用 `docs/skill-evals.md` 里的三个问题检验它是否真的把 agent 引到了正确的入口。

## 打包与分发

**pip 和 uv 使用同一份 wheel/sdist，不需要制作两种包。**
本项目保留现有 Hatchling + `pyproject.toml`；开发环境可由 uv 管理。
推荐流程是构建标准产物，再在仓库外验证安装与导入，最后发布。
官方依据与适合本项目的完整操作见 [pip / uv 打包最佳实践](docs/packaging-best-practices.md)。

```bash
# 在有构建依赖可用的环境中运行；仅生成本地产物
uv build --no-sources
# 不使用 uv 的等价构建流程：python -m build
```

库的依赖范围用于下游兼容；`uv.lock` 用于维护者开发与复现实验。
目前仓库尚未提供锁文件，相关建议与发布命令均见打包文档。

## 版本与来源

项目处于 0.x：尚未被使用的公开函数可以在 minor 版本调整，需记录变更。
某个函数一旦被论文、产品或下游流程使用，其后删除或签名变更遵循项目采用的
NEP 23 策略：跨两个 minor 版本发出指向调用方的 `DeprecationWarning`，并记录 release notes。
包版本从安装元数据读取；未经安装的 checkout 返回 `0+unknown`。

代码从 `spatia/algorithms/wgpu/` 抽出，上游来源为
[zhanglabtools](https://github.com/zhanglabtools) 的对应算法仓库。
上游参考是打过补丁的工作副本，提交和补丁清单位于另一仓库的
`algorithms/MANIFEST.json`；发布前应将可追溯摘要随版本归档。
算法取舍与历史性能测量在 `spatia/docs/gpu-port-survey.md`，更完整的教程状态在
`spatia/docs/l2-tutorials.md`。这些外部记录不能视为本仓库自带的验证产物。

许可见 [LICENSE](LICENSE)。
