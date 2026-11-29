# Changelog

所有值得注意的变化都记在这里。格式参照 [Keep a Changelog](https://keepachangelog.com/zh-CN/1.1.0/)，
版本号遵循 [语义化版本](https://semver.org/lang/zh-CN/)。

## [Unreleased]

### Added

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

- STAMapper 训练协议按评审（GitHub issue #1）F1/F2 修正：有参考时切片行由设备端行掩码排除（去掉哨兵类，
  C = 参考类数）；minibatch 改为上游的 epoch 遍历（每个 epoch 一次训练行排列、
  `drop_last=False`、尾批较短），2,000 步 × 8192 在 30,370 行上是 4 步/epoch = 500 epochs。
  2026-11-29 重测（seed 1234）：整图 500 步 **0.8642 / 0.6153**；minibatch 500 步
  （125 epochs）0.8589 / 0.5374；2,000 步 × h_dim 512 **0.8765 / 0.6096**，seed 1/2/3 为
  0.8756/0.6518、0.8757/0.5757、0.8742/0.6034；上游实测 0.86495 / 0.59467。transductive
  驱动的 0.7277 / 0.6056 没有重测。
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
