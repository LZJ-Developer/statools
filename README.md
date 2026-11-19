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
| spot–peak 图表征 | SEAREG | 两层 LightGCN、分组采样 BPR、反向传播、加权 ego L2、空间项与多切片 adaptive depth gate；单切片与 T6 多切片训练链已跑通，尚缺 motif 隐层与公开入口 |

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
| `[knn]` | scikit-learn；MNN 的近邻搜索 |
| `[cluster]` | pymclustR；mclust 聚类 |
| `[lgbm]` | LightGBM；STAVAG 的提升树统计量 |
| `[keras]` | h5py；读取 Keras VGG16 权重 |
| `[check]` | 复现检查使用的外部参考依赖，部分检查还需上游源码或数据 |

可选依赖在使用点惰性导入。STAVAG 保留 LightGBM，因为其统计量本身由提升树定义。
OT 求解器及模型损失由项目实现；绘图交给调用方，不引入 matplotlib/seaborn、
numba、Cython 或自定义编译扩展。AnnData-like 通过鸭子类型接入，库不直接导入 anndata。

## 复用：执行机制与数据契约

| 层 | 位置 | 职责 |
| --- | --- | --- |
| 入口层 | `src/statools/<tool>.py` | 参数、数据检查、预处理、构图、训练编排、结果写回与溯源 |
| 引擎层 | `src/statools/kernels/<tool>.py` | WGSL shader 与 Python 驱动类；实现算法特有计算 |
| 共享层 | `src/statools/kernels/core.py` | Device、Graph、GEMM、卷积、规约、优化器与绑定缓存 |
| 数据契约 | `src/statools/prep.py` | 归一化、HVG、PCA，以及 `Prep` 数据和状态 |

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
python tools/data_check.py            # 本地数据集齐不齐（0 / 77 / 1 / 2）
./scripts/ci_local.sh                 # lint + unit + 三个接口契约
./scripts/ci_local.sh --full          # 另跑全部 check_*.py
```

`tools/data_check.py` 按 `docs/datasets/manifest.json` 核对本机数据集：缺文件或形状未验证
退出 77（不算通过），大小或形状不符退出 1。换机器后先跑它，比逐个驱动试快。

`check_all` 只看退出码，四种状态分开计数：PASS、SKIP、FAIL、TIMEOUT。SKIP 表示
缺参考实现或 fixture，那一部分没有被验证，**不算通过**，也不计入通过数；退出码 77。
加 `--strict` 让 SKIP 判失败，发布验收用这个参数。

`ci_local.sh` 的 GPU 检查需要相应 extras、上游参考与驱动环境。
L0t 使用独立的 torch 参考环境，不能把 torch 加回库的运行依赖。
L2 使用机器本地配置的数据路径；`tools/` 不进入 wheel，但部分 checkout 检查依赖它。

## 契约：让调用和失败都可解释

- `@tool` 注册类型化函数，`describe()` 从签名及 `Annotated[..., Param(...)]` 生成 schema。
- `ToolError(code, message, fix, retry_with)` 使用 52 个已定义失败码；未知码在构造时拒绝。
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
尚未接公开入口，streamed/checkpointed loss 后端未做。

L2 已有实测，数字与口径见 [验收记录](docs/acceptance.md) 的 SEAREG 一节：T6 多切片
500 轮 bpr 0.15536（作者记录 0.15345），T1 300 轮 0.46498（记录 0.44455，差异来自
初值 RNG，同初值对拍 5.1e-04）。驱动为 `tools/seareg_graphs.py`（建图）、
`tools/run_l2_seareg.py`（内核）、`tools/run_torch_seareg.py`（torch 基线）与
`tools/seareg_domains.py`（作者自己的域读出）。
文档中的旧计数和状态需按实际运行持续更新；脚本存在只表明有验证入口。

下一步优先迁移预处理与封装，每完成一个工具就运行对应 L2，再固化输入数据摘要、
上游版本、参数、指标与设备环境。GPU 性能见下一节的实测，它不替代正确性验收。

## 性能：与上游教程的实测差距

这一节只回答"换算到 GPU 之后慢了多少"，不含任何正确性结论。读法：每行是同一张卡上的
实测，移植侧按那次 golden 运行的形状与批量构造输入，9 批取中位；golden 侧一律取那次
运行**自己的训练计时器**（`summary.timings.train_s`、进度条、或 `runtime.csv`），
不用 wall clock 除以单位数——后者只是每单位时间的上界，会把移植侧的比例算得好看
（stagate 的 10.8 s wall 对 3.6 s 训练就是这种偏差）。

| 工具 | 单位 | 移植侧中位 | p10–p90 | golden | 对 golden |
| --- | --- | ---: | ---: | ---: | ---: |
| stascan | step | 158.63 ms | 158.10–159.11 | 50.60 ms | 3.13x |
| stax | epoch | 56.47 ms | 56.37–56.54 | 20.19 ms | 2.80x |
| stadiffuser | step | 78.87 ms | 78.81–78.95 | 39.30 ms | 2.01x |
| stavelo | epoch | 4.97 ms | 4.96–4.99 | 3.66 ms | 1.36x |
| staligner | epoch | 10.88 ms | 10.88–10.90 | 8.00 ms | 1.36x |
| stagate | epoch | 4.72 ms | 4.72–4.73 | 3.60 ms | 1.31x |
| stage | step | 5.89 ms | 5.88–5.89 | 6.06 ms | 0.97x |
| stage（455 行均批） | step | 5.34 ms | 5.33–5.34 | 6.06 ms | 0.88x |
| stamapper | step | 32.02 ms | 31.98–32.10 | 92.80 ms | 0.35x |
| stacame | epoch | 72.63 ms | 72.57–72.70 | 343.00 ms | 0.21x |
| stamarker | epoch | 5.36 ms | 5.35–5.37 | 31.00 ms | 0.17x |
| stamo | step | 11.77 ms | 11.76–11.81 | 132.60 ms | 0.09x |

没有一行超过一个数量级；最慢是 stascan 3.13x。比上游快的几行，原因是分母里含上游
每步的 Python 与数据侧开销，而移植侧把这一步真正需要的计算压成了一次提交——这不表示
移植侧算了更多东西，也不表示上游的实现有问题。

stamapper 的分母取上游训练器自己每轮打印的 `Time:`（0.0928 s，只含 batch 循环；
`batch_size=None`，所以一轮就是一个整图 step）。它的运行记录里 `n_pass=20` 是
**checkpoint 参数**（"epochs to skip before backing up"），不是每轮跑几遍；
按 `train_s/120 = 144.9 ms` 算也一样（那一版还含每轮 eval，移植侧没有）。两个
基准都在同一款卡上实测。

stalocator 的分母是它自己运行的 `train_s`，seareg 由 `run_l2_seareg.py` /
`run_torch_seareg.py` 报 ms/step，两者不在本表内。

测量条件：NVIDIA GeForce RTX 5090（设备、驱动与 extras 以 `python -m statools doctor`
为准）。**两行不能放进同一个进程**——同一进程里第二个引擎会稳定慢约 20 倍，所以两个
脚本都按行分叉或按行单独调用。卡上同时有他人作业时数字偏高，上表是那一次的原值。

内核侧决定这些数字的是三件事，前两件逐位不变（`tests/check_all` 31 项全过，各检查
的误差项与改动前逐项相同）：

- **共享内存四元组打包**：`As[k][m/4]` 的一个 16 字节字正好是某线程寄存器块的四个 m，
  内层循环每 16 次 FMA 从 8 条 32 位共享内存读降到 2 条 128 位读。原先卡在这里的
  是共享内存，不是 FP32 流水线。
- **按实测定的天花板**：本机纯寄存器 FFMA 实测 84.5 TFLOP/s（标称 104 不可达），
  而 64x64 tile 的 GEMM 在干净的 4096^3 上也只到 28 TFLOP/s。stascan 的 conv
  现在约 25 TFLOP/s，已贴着这个 tile 的上限；再上一个台阶要换 tile 形状与双缓冲
  暂存，而不是改公式。
- **长归约按轴拆分、宽行改四元组**（stamapper）：头部反向的三个归约原来一个线程
  走完 12,440～32,340 项，dA 只有 0.8 GFLOP/s；逐边求和又在只有 152 个目的节点
  的关系上退化成一个线程扫完整条边表。按收缩轴切块交给 `SUMSTACK`、宽行按 vec4
  累加后，一步 62.8 → 32.0 ms，现在 72% 的时间在 14+14+14 个 GEMM 上，即下一刀
  只能落在 tile 上。

复现：

```bash
python -m tools.bench_tools            # 五个工具，分母在卡上
python -m tools.bench_denominators     # 六个工具，分母取自各自运行的训练计时器
python -m tools.ablate_stascan         # stascan 一步的四个阶段与逐层 conv 前向
python -m tools.ablate_stascan_bwd     # 同一层的 dX/dW 与非 conv 通道
python -m tools.ablate_stamapper       # stamapper 一步的五个阶段与两个核族
python -m tools.dw_gemm                # dW 形状的 GEMM：split-k 与逐位一致性
```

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
