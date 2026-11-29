# Changelog

所有值得注意的变化都记在这里。格式参照 [Keep a Changelog](https://keepachangelog.com/zh-CN/1.1.0/)，
版本号遵循 [语义化版本](https://semver.org/lang/zh-CN/)。

## [Unreleased]

### Added

- `tools/ablate_stamapper_norm.py`：复算被取代的 1e4 归一化配置（见下条）。
- `docs/provenance.md`：上游来源、commit、patch 与许可。

### Changed

- STAMapper 的特征归一化改为上游 `normalize_default(target_sum=None)`（各 block 中位数后
  log1p，再逐基因 z-score）。原先缩放 1e4：整图 500 步从 0.4362 到 0.7740，500 epochs 从
  0.8316 到 0.8746（accuracy，seed 1234；`tools/ablate_stamapper_norm.py` 可复算前者）。
- STAMapper 训练走 `train_minibatch` 的协议：每步抽 `batch_size` 个参考细胞，loss 的两个
  归一化取批内值（设备端行掩码），返回最优 epoch 的 logits；`patience` 按 epoch 计，且
  不早于 epoch 500 才允许停。
- README 对外链接改为绝对 URL；包元数据指向本仓库的 Homepage/Source/Issues/Documentation/Changelog。

### Fixed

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
