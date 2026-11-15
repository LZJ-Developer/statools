# ADR 0008: 平台矩阵与 doctor 后端判定

Status: proposed
日期：2026-11-16
审计依据：`docs/packaging-best-practices.md` §1、§5

## Context

`doctor` 的 `ok` 目前只表示“拿到了一个 adapter”，不表示“走的是已验证的后端”。
在审计机上强制 `VK_ICD_FILENAMES=/nonexistent`，`doctor` 仍返回：

```json
{ "ok": true, "adapter": { "backend": "OpenGL", "vendor": "", "type": "Unknown" } }
```

也就是说，Vulkan ICD 缺失时 wgpu 回退到 OpenGL，`doctor` 会把回退路径报成成功。
这不满足“第一印象检查”的目的：调用方会以为 GPU 路径已经验证。

平台声明也只有免责声明：README 说主要经 Vulkan 访问 GPU，Python >=3.11，且不保证所有
OS/GPU 组合；classifier 只列 3.11/3.12，没有 `Operating System ::`。`py3-none-any`
正确地表示“没有平台相关 Python 扩展”，但它不保证 wgpu、传递依赖或驱动可用。

## Decision

1. **`doctor` 增加“已验证”字段**，不改变 `ok` 的既有语义（有 adapter 即可创建设备）：
   - `validated: true` 仅当 `backend` 是 `Vulkan`、`vendor` 非空、adapter 类型可识别；
   - 否则 `validated: false`，并给出 `degraded: true` 与 `fix`，说明 OpenGL 回退不是
     本项目验证过的路径；
   - 无 adapter 仍保持 `ok: false`、`validated: false`，退出码 1，并带驱动修复提示。
2. **发布门禁增加断言**：在有 GPU 的验收机上，`doctor` 必须 `validated: true`；
   只有 `ok: true` 不算通过。ADR 0002 的 smoke 阶段引用本字段。
3. **README 增加“已验证平台”表**，至少列：OS、Python、后端、adapter/driver、wgpu 版本、
   状态。当前可写的是审计机：Linux 5.14、Python 3.12、Vulkan、RTX 5090、
   驱动 580.65.06、wgpu 0.33.0。未实际安装验证的 Python/OS 标为 `not verified`。
4. **classifier 只声明已验证组合**：保留 3.11/3.12 的 Python classifier（若 3.11 尚未装过，
   在发布前补一次 smoke）；只在真实验证后添加 `Operating System ::`。不写“全平台兼容”。
5. `py3-none-any` 保持不变，并在 README 解释它的含义：无编译扩展，不等于驱动可用。
6. 把平台信息写入 `results/<version>/environment.json`，与 ADR 0005 的验收记录一致。
7. 增加一个设备无关的回归测试（stub wgpu 或调用 `doctor` 的纯函数分支），覆盖
   `validated=false` 的回退路径；真实无 Vulkan 环境的 smoke 单独记录，不放进 `tests.quick`
   的设备约束里。

## Consequences

- `doctor` 的 JSON 多出 `validated`/`degraded`；现有消费者按 `ok` 读取不会中断，但发布门禁
  必须改用 `validated`。
- 平台表会暴露“只在少数组合上验证过”的事实；这是准确的，不应当用 classifier 掩盖。
- OpenGL 回退仍可用于临时运行，但不被当作发布验收通过。
- 3.11/3.13 的支持声明需要实际安装 smoke；在补完前标为未验证。

## Verification

```bash
# 已验证路径
python -m statools doctor
# 期望：ok true, validated true, backend Vulkan, vendor 非空

# 回退路径
VK_ICD_FILENAMES=/nonexistent python -m statools doctor
# 期望：validated false, degraded true, fix 指向 Vulkan 驱动
```

再在 README 的“已验证平台”表中逐行核对：每一行都有对应的 `results/<version>` 记录或
一次可复现的 smoke。

## Out of scope

- 安装或修复 GPU 驱动：`doctor` 只报告与给出 fix。
- 性能基准：平台表只记录可运行性，不承诺速度。
- Python 3.11/3.13 的兼容性结论：补 smoke 后再写。
