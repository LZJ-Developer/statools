# statools ADR

本目录记录架构与发布决策。每条 ADR 只回答一个决策问题：Context 保留证据，
Decision 写规则，Verification 写可执行的验收方式。

状态约定：

- **proposed**：审计提出，尚未批准；不得当作已生效的约束。
- **accepted**：已采纳；在 Status 行补批准日期。
- **superseded**：由新 ADR 取代，保留原文并注明替代者。
- **拟采纳**：ADR 0001 原有状态，表示设计方向已定但尚待实现验证。

## 审计基线（2026-11-16）

依据 [`docs/packaging-best-practices.md`](../packaging-best-practices.md)，本次审计覆盖三条线：
构建产物、安装运行时、发布文档。内核算术正确性不在本次范围；发布面有三类问题：

| 优先级 | 含义 | 主要发现 |
| --- | --- | --- |
| P0 | 发布阻断 | `dist/` 旧产物；新产物混入未提交文件；CI 不验收安装产物 |
| P1 | 发布前必修 | `knn_unavailable` 缺失；stacame 隐式依赖 scanpy；项目 URL；CHANGELOG/results/provenance；`uv.lock`；TestPyPI 演练；L2 证据路径 |
| P2 | 契约与诊断 | stalocator 指向错误 extra；doctor 把 OpenGL 回退报成 ok；h5py 裸 ImportError；`schema --json` 文档与实现不符；文档计数漂移；`packaging.md` 过期 |
| P3 | 低风险 | 平台矩阵缺失；`ci_local.sh` 在 sdist 中丢失执行位；`kernels` 是命名空间包 |

## ADR 索引

| ADR | 主题 | 覆盖发现 | 状态 |
| --- | --- | --- | --- |
| [0001](0001-human-and-agent-friendly-api.md) | 面向研究者与 AI 的算法 API | 非本次审计；API、数据契约、schema 与失败设计 | 拟采纳，待实现验证 |
| [0002](0002-release-artifact-acceptance.md) | 发布以安装产物为验收对象 | P0-1、P0-3 | proposed |
| [0003](0003-artifact-contents.md) | 产物内容与可复现性 | P0-2、P3-2、P3-3 | proposed |
| [0004](0004-structured-failures.md) | 可选依赖失败一律结构化 | P1-1、P1-2、P2-1、P2-3 | proposed |
| [0005](0005-release-materials.md) | 发布材料、溯源与演练 | P1-3、P1-4、P1-5、P1-7、P1-8 | proposed |
| [0006](0006-locked-environment.md) | 维护环境用锁文件 | P1-6 | proposed |
| [0007](0007-documentation-counts.md) | 文档计数只有一个来源 | P2-4、P2-5、P2-6、P3-4 | proposed |
| [0008](0008-platforms-and-doctor.md) | 平台矩阵与 doctor 后端判定 | P2-2、P3-1 | proposed |
| [0009](0009-ai-optimization-methodology.md) | AI 优化方法论：先定位瓶颈，再改数据流 | 非本次打包审计；整理自 [`优化.md`](优化.md) | proposed |
| [0010](0010-stamo-step-cost.md) | STAMO 训练步的时间预算与三条改动 | 按 0009 的流程对教程规模做的一次 profile；419 → 206 ms/步 | proposed |
| [0011](0011-layer-direction.md) | 依赖只有一个方向：工具不 import 工具 | 2026-11-30 的 import 图审计；`tests/quick/test_layering.py` 断言方向 | proposed |
| [0012](0012-tutorials-as-four-verbs.md) | 教程以四个动词为主线，用真实数据讲完整工作流 | 非打包审计；安装、真实数据发布、教程结构、对外定位与验证 | proposed |
| [0014](0014-algorithm-evolution.md) | 用最小实验决定算法如何演进 | 等价提速、缺陷修正、近似与交互能力分开验收 | proposed |

0013 对应 Spatia 仓库的 `docs/adr/0013-statools-spatial-verbs-and-links.md`，沿用两仓库现有引用。

ADR 0001 是本次审计前已有的 API 设计记录，编号保留；打包与发布审计从 0002 开始。
ADR 0009 把 `优化.md` 的原始笔记抽象成可执行的优化流程，不改变 0002–0008 的发布优先级。

## 建议执行顺序

1. 0002 + 0003：先让发布产物可信，再决定产物里有什么。
2. 0004：修失败契约；这是一行到十行的改动，收益最大。
3. 0006 + 0005：固定维护环境，补齐发布材料与演练。
4. 0007 + 0008：最后统一文档口径、平台声明与 doctor 判定。

## 范围外

- L0/L0t/L2 的科学正确性未在本次审计中重跑；ADR 0005 只处理“验收记录放在哪里”，不判定结果。
- 实际 PyPI/TestPyPI 上传未执行；ADR 0005 只规定演练与发布前置条件。
- 性能测量不属于发布阻断项；不以“更快”替代“同函数”。
