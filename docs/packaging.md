# 封装：照着成熟库的做法改 statools

> 预发布计划文档，中文。对外发布时按 CI 规则补英文权威版。

## 为什么现在做这件事

13 个内核里只有 `stagate` 和 `stalocator` 有公开入口，其余 11 个仍以 kernel 形态存在，
产品侧 runner 还在 import 上游 torch 源码。同时，stacame 的 T4 复现连续三轮
（0.013 → 0.596 mclust ARI）的**全部**根因都不在内核里，而在"每个驱动/每个工具自己
写一遍预处理"这件事上：归一化与选基因的先后顺序、补零的输入块、三份矩阵拼了两种行顺序。

所以封装要解决的不是"把函数挂到包顶层"，而是**让同一类错误没有第二次发生的入口**。

## 调研到的三条做法

| 做法 | 出处 | 对 statools 的含义 |
| --- | --- | --- |
| **数据契约单独一层**：模型不碰原始对象，只声明要哪些字段；字段注册与状态由一个 manager 持有，同一个 AnnData 上多个模型互不覆盖 | scvi-tools 的 `AnnDataManager` + 每模型 `setup_anndata`（v0.15.0 重构的三条目标：数据处 理可读、加字段模块化、同会话多模型不互相覆盖） | 建 `statools.prep`：正常化、选基因、降维只有一份实现；工具拿 `Prep`（已处理矩阵 + 行序 + 状态），不自己算 |
| **可复用的训练基础设施**，模型只提供部件 | scvi-tools：`BaseModelClass` + `UnsupervisedTrainingMixin.train` + `DataSplitter`/`TrainingPlan`/`TrainRunner` 全模型共用；构造参数用 `init_params_ = self._get_init_params(locals())` 固定 | statools 的等价物已经有一半：`kernels/` 是共享引擎；缺的是 `_pretrain`/训练循环/图构造这些**每工具抄一遍**的部件 |
| **API 面向对象而不是面向数据格式**：AnnData-first，函数签名与生态里已有的名字对齐，返回写回传入对象 | rapids-singlecell 自述 "AnnData-first API, largely compatible with Scanpy"；`docs/api.md` 的"就地写回 / 否则返回 `Result`"同一条规则 | statools 已是这个形状，保持不变；新工具必须同时支持两种输入形态（现契约第 1 条） |

另有一条来自本仓库自身、比上面三条更硬的证据：**接口测试不替代对拍**。stacame 的三轮
根因里，没有一条能被"schema 与签名一致"的契约检查抓到；它们分别由对拍（证明算术无罪）、
消融（证明损失项无罪）和一次针对问题本身的对拍（同输入、同种子、两种指标口径）抓到。
所以封装层只提高"不再写第二遍"，**不提高**"写对了"。

## 现状与缺口

| 部件 | 现状 | 缺口 |
| --- | --- | --- |
| 数据契约 | `statools.prep`：`normalise` / `select_hvg` / `reduce_pca` / `prepare`，返回 `Prep(x, counts, genes, coords, pca, state)`；`stagate` 的三个私有助手改为委托它（`check_stagate_api` 54/54 仍过）；`stacame` 是第一个整条走它的工具 | 其余工具与 15 个 L2 驱动仍各有一份预处理；迁移要一个一个来，每迁一个跑一次它的 L2 |
| 注册表 | `_registry.tool` + `describe()` 由签名生成 | 10/13 未注册（`stagate`、`stalocator`、`stacame` 在册） |
| 失败面 | 52 个 slug，带 `fix` / `retry_with` | 新工具的失败路径要按 `docs/api.md` 补齐 |
| 共享训练部件 | `kernels/` 引擎；驱动里各写一份 `_pretrain`、图构造、MNN 配对 | 抽出 `statools.train`（预训练循环、联合回合的调度）与 `statools.graph`（半径图、kNN 图），但**只在第二个工具有同样需求时才抽**——一次是巧合，两次才是接口 |
| 打包元数据 | `pyproject.toml`：hatchling、src 布局、按用途分组的 extras（cluster/prep/knn/lgbm/check）、PEP 735 dev 组、版本从安装元数据读 | 缺 `CHANGELOG`/版本策略；缺一个本地 CI 等价脚本（本机 GitHub Actions 起不来，见本机环境记录） |
| 验证 | `tests/quick`（69 个单测，不建设备，含 6 条 `test_prep`）、`tests/check_*`（对拍，需要设备）、`tests/check_*_api`（契约：54 / 79 / 64 项） | 契约检查覆盖 3 个工具 |

## 顺序

先做证据最强的那个：**stacame**。它是刚被逐条定位过的工具，预处理里的每个坑都点过名，
把它接到 `prep` 上并把 `@tool` 入口补齐，等于给"数据契约 + 入口"这条链做了一次有对照的验收。

1. `statools.prep` —— 已落，含行序/列序/状态三条不变式与 6 个单测；
2. 把 `stagate` 的私有助手改为委托 —— 已落，行为不变（`seurat` 路径逐位相同）；
3. `statools.stacame` 公开入口 —— **已落**：两种输入形态、`@tool` 注册、三条失败码、`tests/check_stacame_api` 64 项、`tools/run_l2_stacame.py --api` 走它复跑 T4；
4. 迁移其余工具时，**只有第二个重复品出现才抽共享部件**；
5. 打包补齐：`CHANGELOG.md`、`scripts/ci_local.sh`（依次跑 quick → ruff → 契约 → 对拍），
   以及 `docs/api.md` 的现状列同步。
