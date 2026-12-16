# statools 开发导航

目标是在普通工作站和笔记本上降低空间组学分析的安装成本、计算成本和交互延迟，同时保持生物学结论可靠。先按任务定位，只读相关文件。

## 从任务找到代码

路径相对 [src/statools](src/statools)。`<tool>` 用注册名，如 `stagate`。有代码索引时可先查调用图定位入口。

| 任务 | 从这里开始 | 检查 |
| --- | --- | --- |
| 运行一个方法 | `python -m statools schema <tool>`，再看 `recipes/<tool>.md` | [输入、返回与错误](docs/guide/api.md) |
| 改公开接口 | `<tool>.py` 或同名包 → `_registry.py`、`_schema.py`、`_cards.py`、`errors.py` | `python -m tests.check_<tool>_api` |
| 改空间关系或写回 | [四个动词](docs/guide/verbs.md) → `verbs.py`、`_links.py`、`_state.py`、`_runrecord.py` | `python -m tests.quick` |
| 调整算法 | `prep.py`、`kernels/<tool>`，共享设备层在 `kernels/core.py` | [决策索引](docs/adr/README.md) → 对应的 `tests/check_*.py` |
| 查实验或提速 | [移植进度](PORTING.md) → [复测命令](docs/benchmarks.md) | [数据准备](docs/datasets/README.md) → `tools/run_l2_<tool>.py` |
| 修改发布物 | `pyproject.toml`、`scripts/ci_local.sh` | [发布检查](docs/release.md) |

独立算子和调度实验在 `tools/microbench/`，从仓库根目录按模块运行，如 `python -m tools.microbench.dw_gemm`。整步分析使用 `tools/profile_kernels.py`。

## 修改边界

- 下游可以提出需求。接口用通用输入、操作和结果描述，安装、运行、验收及实验驱动不读取下游仓库。集成适配、界面与论文图稿核验归调用方。独立测试使用可构造的输入、固定上游源码或显式配置的数据根。

- 工具层负责校验、构图、预处理和写回，内核负责计算。工具之间通过共享模块复用逻辑。保持模块职责单一，接近 500 行时检查拆分边界，独立算子放在所属模块。
- 基础依赖为 NumPy 和 wgpu。设备和 extras 延迟加载，宿主导入无需 GPU。运行时不依赖 Torch、CUDA、R 或 `upstream/`。保留上游固定版本及许可。
- 保持观测行顺序与基因列顺序。公开入口需兼顾 AnnData 风格对象和数组字典。修改写回时检查重复调用、过期结果清理和记录隔离。错误使用已登记的 `ToolError`，避免记录敏感数据与本机路径。
- 内核检查形状、步幅和归约顺序。缓冲区常驻并按模块传 scope，复用绑定组，逐元素调度用 `dev.grid(n)`。工具私有 shader 在本模块注册。
- 区分等价加速、缺陷修复与近似，按 [ADR 0014](docs/adr/0014-algorithm-evolution.md) 选择对照。公开契约变更需评估兼容性，已使用的公开函数按两次小版本弃用期处理。

## 验证与收尾

在仓库根目录使用 Python 3.11+。无设备可跑 `python -m tests.quick`。接口修改后运行相应 API 检查。注册表、卡片、配方或模板变动时执行 `python -m statools skill`，再执行 `python -m statools skill --check`，生成页随源文件提交。

数值改动先做小规模独立参考检查，必要时用 `tools/torch_diff_*.py` 做上游单步对照，再跑真实数据。退出码 77 表示未完整验证。说明实际测试范围和未验证项。

优先更新已有文件。方法进度归 [PORTING](PORTING.md)，科学结果与复算条件归[验收记录](docs/acceptance.md)，跨方法耗时与瓶颈只更新[性能对照表](docs/report-2026-12-03.md#五移植前后性能对照)。临时计划、截图和日志留在仓库外。历史快照用 Git 找回。移动文件后同步修正链接和生成页。
