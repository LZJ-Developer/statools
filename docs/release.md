# 发布检查

构建配置与可选依赖见 [pyproject.toml](../pyproject.toml)，实际检查顺序见 [ci_local.sh](../scripts/ci_local.sh)。

## 本地验证

在 Python 3.11+ 的开发环境中使用 uv，按任务安装可选依赖。完整验收还需要 GPU、[数据](datasets/README.md)和部分上游参考文件。

```bash
env_dir=$(mktemp -d)
uv venv --python 3.11 "$env_dir/venv"
source "$env_dir/venv/bin/activate"
export PYTHON="$VIRTUAL_ENV/bin/python"
uv pip install -e '.[check,cluster,prep,knn,seareg]'
./scripts/ci_local.sh
./scripts/ci_local.sh --full
```

STASCAN 的端到端测试另需 Keras VGG16 无分类头权重。在仓库根目录的 `.statools/cache/` 放置 `vgg16_weights_tf_dim_ordering_tf_kernels_notop.h5`，安装 wheel 后可在虚拟环境根目录使用相同的缓存布局。直接调用支持 `weights=文件路径`。其他方法的独立对拍默认读取 `upstream/`，复现实验需要的数据见[验收记录](acceptance.md)。

默认检查清单、lint、宿主测试、生成页、公开入口和安装产物。脚本在临时目录构建 wheel 与 sdist，分别在仓库外安装并检查导入、schema、skill 和 doctor 输出。doctor 能返回结构化诊断，只说明诊断链路可用。确认设备支持还需核对所选后端并实际运行方法。

`--full` 追加严格数值检查。核对日志中的跳过项，缺失的参考或数据需单独说明。平台记录应包含设备、系统、Python、后端、提交号和实际运行范围。

## 准备候选版本

1. 核对 [更新记录](../CHANGELOG.md)、[许可与来源](provenance.md)、[验收记录](acceptance.md)和当前提交。记录依赖版本，检查工作区是否混入本地路径或实验产物。
2. 本地检查临时文件会被清理。需要保留候选时，在干净 checkout 先用 `candidate=$(mktemp -d)` 创建空目录，再用 `uv build --no-sources --out-dir "$candidate"` 构建候选。检查归档清单和元数据，对该批文件重新做安装验证。
3. 发布前区分 TestPyPI 演练与正式上传。仅上传已验证的同一批文件，保留版本、提交和校验和。

2026-11-16 的发布审计提案 0002–0008 可用 `git show 66045cb:docs/adr/README.md` 查阅索引。提案里的锁文件、平台覆盖与上传计划均需以当前仓库和实际记录核实。
