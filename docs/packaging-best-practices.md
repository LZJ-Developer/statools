# statools 的 pip / uv 打包与发布实践

调研日期：2026-11-16。依据为 PyPA、uv 官方文档；下文区分仓库已有配置、建议流程与本次实际验证。

## 结论：一个发行包，两种使用工作流

pip、uv 都能安装标准 Python wheel；uv 还负责项目依赖、环境、锁文件、构建与上传。
无需单独维护“pip 包”和“uv 包”，也无需为了使用 uv 更换现有 Hatchling 后端。
标准元数据放在 `pyproject.toml`，构建产物为 wheel 与 sdist。
参见 [PyPA 打包教程](https://packaging.python.org/en/latest/tutorials/packaging-projects/) 和
[uv 构建发布指南](https://docs.astral.sh/uv/guides/package/)。

对本项目的建议：**继续一个 statools 包，以 extras 按能力安装；用 uv 管理维护者环境；以安装后的产物作为发布验收对象。**
暂不按 14 个算法拆包：共享执行机制与数据契约紧密，拆分会增加版本兼容和重复发布成本。
只有某个算法有独立重依赖、维护周期与使用群体时，再评估拆包。

## 1. 元数据与目录：保留现有方案，补齐发布信息

现有配置已经具备 Hatchling、`src/statools` 布局、PEP 621 元数据、Python ≥ 3.11、
MIT SPDX 标识及 license 文件。`__version__` 从安装元数据读取，避免双份版本号。
这些符合标准工具链的使用方式。见 [pyproject 编写指南](https://packaging.python.org/en/latest/guides/writing-pyproject-toml/)。

`src` 布局隔离可导入源码与仓库脚本，有助于发现“只在仓库里能 import”的问题。
因此验收时还应切换到仓库外目录，禁止靠工作目录补齐漏包。
见 [PyPA 的 src 布局说明](https://packaging.python.org/en/latest/discussions/src-layout-vs-flat-layout/)。

发布前建议补齐：真实项目级 Source / Issues / Documentation URL、CHANGELOG、支持平台说明、
算法来源与许可核对记录。当前 URL 仅指向组织首页，不能替代项目源码地址。
不要把仓库 Alpha 状态写成稳定性或广泛硬件兼容承诺。

## 2. 依赖：运行能力与维护工具分开

| 声明位置 | 当前内容 | 建议 |
| --- | --- | --- |
| `[project.dependencies]` | NumPy、wgpu | 保持最小；按实际兼容验证设版本范围 |
| `[project.optional-dependencies]` | prep / knn / cluster / lgbm / keras / check | 随发行元数据公开，调用缺失能力时给安装修复提示 |
| `[dependency-groups]` | dev：ruff | 维护用途；以后可按需补 build / docs 组 |
| 系统环境 | GPU 驱动、后端 | 文档声明 + doctor 探测，不交给 pip 安装 |
| 外部验证材料 | 上游 torch 环境、数据、补丁 | 单独归档，不能塞进基础依赖 |

extras 是用户可选择的发行能力；开发 dependency groups 不进入发行元数据。
见 [Dependency Groups 规范](https://packaging.python.org/en/latest/specifications/dependency-groups/)。

基础依赖与可选依赖都需要定期检查最低可用版本和新版本兼容性。避免把开发机器的
`pip freeze` 直接复制成库的运行依赖，也不应在缺少不兼容证据时随意添加上限。
这是针对本项目可组合性与复现需求的工程建议。

## 3. uv：库的依赖范围与实验锁定各司其职

维护者可使用下面的流程；目前尚无 `uv.lock`，第一次执行会解析并创建它：

```bash
uv lock
uv sync --locked --extra prep --extra cluster
uv run --locked --extra prep --extra cluster python -m tests.quick
```

后续应将审核后的 `uv.lock` 纳入版本管理；CI 用 `--locked` 检测元数据与锁文件是否一致。
uv 的锁文件记录具体解析版本，`pyproject.toml` 保留库对外的依赖范围。
见 [uv 项目结构与锁文件](https://docs.astral.sh/uv/concepts/projects/layout/)。

不要在 uv 管理的项目环境里长期混用手工安装与自动同步；项目依赖用 `uv add` 管理，
同步和运行时显式传入所需 extras。上游 torch 对拍继续使用单独环境。
见 [uv 项目工作流](https://docs.astral.sh/uv/guides/projects/)。

锁定 Python 依赖不足以锁定实验：还应记录 Python、GPU、驱动、wgpu、数据摘要、上游提交、
补丁、参数和种子。对于 RNG 或 GPU 浮点差异，按预设指标验收，不能承诺逐位复现。

## 4. 构建：wheel 和 sdist 都要验证

建议在干净的发布工作区构建，输出到该版本专属目录，避免上传混入旧版本：

```bash
uv build --no-sources --out-dir /tmp/statools-release-0.1.0
uvx twine check /tmp/statools-release-0.1.0/*
```

`--no-sources` 检查构建不依赖 uv 的本地 source 覆盖。Hatchling 仍是实际构建后端。
这些命令见 [uv 发布指南](https://docs.astral.sh/uv/guides/package/)。

不使用 uv 时，可以在独立构建环境安装 `build`、`twine`，执行：

```bash
python -m build --outdir /tmp/statools-release-0.1.0
python -m twine check /tmp/statools-release-0.1.0/*
```

这是 [PyPA 标准打包流程](https://packaging.python.org/en/latest/tutorials/packaging-projects/) 的等价路径。
上述目录须为本次发布专用；已有产物时应先检查，或换一个新目录。

本项目 shader 嵌在 Python 源码中，目前没有单独 WGSL 资源遗漏问题。
若以后拆成 `.wgsl` 文件，必须显式纳入包并通过 `importlib.resources` 读取。
检查 wheel 的模块、METADATA、许可证与 shader 资源，也要从 sdist 再构建 wheel。
不要打包数据集、权重、机器路径、缓存和环境；sdist 可保留必要源码、测试与工具，
其清单要单独审查，不能从 wheel 的 include/exclude 推断。

中文 README 可以作为包描述。使用基础 Markdown 和文本图，让不支持 Mermaid 的页面也可读；
发布前检查渲染。见 [PyPI README 指南](https://packaging.python.org/en/latest/guides/making-a-pypi-friendly-readme/)。

## 5. 验收：安装产物，而非仅验证 editable checkout

建议建立三类独立环境：

| 环境 | 安装内容 | 验收 |
| --- | --- | --- |
| 基础安装 | wheel 与基础依赖 | 仓库外 import、版本、schema；不意外导入 torch、wgpu 或可选包 |
| 可选能力 | wheel + 对应 extras | 各能力正常调用；缺依赖时错误可修复 |
| 科学复现 | 已安装 wheel + checkout 测试/驱动 + 参考环境 | unit、接口、L0、L0t、L2 各自报告 |

下面是本地 wheel 的 uv 安装示例，路径中的版本应替换成实际产物：

```bash
uv venv /tmp/statools-wheel-smoke
uv pip install --python /tmp/statools-wheel-smoke/bin/python \
  /tmp/statools-release-0.1.0/statools-0.1.0-py3-none-any.whl
cd /tmp
/tmp/statools-wheel-smoke/bin/python -m statools schema
/tmp/statools-wheel-smoke/bin/python -c \
  'import statools, sys; print(statools.__version__); assert "torch" not in sys.modules; assert "wgpu" not in sys.modules'
```

pip 应在另一个干净环境安装同一 wheel，并执行相同 smoke check；这证明两个安装器消费
同一产物。基础环境的依赖解析和已锁环境的测试都需要：前者检查声明是否完整，后者保证可复查。

`doctor` 还应在目标设备上执行。无设备环境只能确认结构化诊断，不能把发现无 GPU 的
非零退出码当成包安装失败。`py3-none-any` 仅描述本包没有平台相关 Python 扩展，
不会保证 wgpu、其传递依赖或驱动在所有平台可用。

当前部分测试从 `tools.run_stagate` 取合成图，工具目录又不进入 wheel。因此：
测试代码从 checkout 执行可以保留，但必须确认被测 `statools` 来自已安装 wheel，
且发布包运行时没有反向依赖 `tools/`。以后可把测试夹具迁入 tests，避免扩大运行时包。

## 6. 发布：测试索引演练，再上传已验收产物

先在 TestPyPI 演练包名、元数据与安装。TestPyPI 的依赖不一定齐全，
可以先从正式索引安装审查过的依赖，再从测试索引 `--no-deps` 安装目标版本。
正式发布前需核实包名所有权、凭据、版本与许可来源；本次未进行上传。

下面是维护者手工发布命令示例，**不要在普通验证过程中自动执行**：

```bash
# TestPyPI
uv publish --publish-url https://test.pypi.org/legacy/ \
  /tmp/statools-release-0.1.0/*

# 正式 PyPI：仅上传已经验收的同一批产物
uv publish /tmp/statools-release-0.1.0/*
```

上传接口由 [uv 发布指南](https://docs.astral.sh/uv/guides/package/) 说明。
凭据应由安全的凭据机制提供，不写入仓库或命令示例。
具备可运行的 CI 后，优先采用 PyPI Trusted Publishing，减少长期令牌维护；
这是 [PyPA 工具建议](https://packaging.python.org/en/latest/guides/tool-recommendations/) 的推荐方式。
当前本地 CI 脚本可作为验证入口，GitHub Actions 的可用性应届时重新核实。

## 7. 对 statools 的落地优先级

1. **先完成产物验收**：wheel/sdist 清单、sdist 重建、仓库外安装、schema 与惰性导入检查。
2. **再固定维护环境**：提交审核后的锁文件，明确基础、extras、GPU 与上游对拍环境。
3. **补发布材料**：CHANGELOG、项目级 URL、上游提交与补丁摘要、版本对应的测试报告。
4. **扩展兼容范围**：无 GPU 的 Python 版本检查与真实设备检查分开；仅声明已验证的平台。
5. **工具逐个交付**：封装入口、迁移共享预处理、补契约检查、运行对应 L2，再记录验收结论。

本次工作整理 README 与调研，不代表上述所有建议均已实现，也不改变现有依赖和发布配置。

## 本次实际验证

- `python -m tests.quick`：69/69 通过，约 1.9 s。
- Markdown 相对链接、代码围栏配对与 `git diff --check`：通过。
- `uv build --no-sources`：未完成。当前环境没有 Hatchling，离线缓存也没有；
  联网获取 `https://pypi.org/simple/hatchling/` 被网络限制阻断。
- 因此本次未验证 wheel/sdist 内容、安装 smoke check、Twine 渲染或实际上传；
  前述构建与发布命令是待在具备依赖和网络的环境执行的流程。
