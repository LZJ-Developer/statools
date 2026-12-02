# 来源与许可

每条算法的上游代码、固定 commit、patch 与许可证。`upstream/` 里的副本只服务于一件事：
论文与验收记录里的数字，按这个 pin 可以复算。产品代码不 import 它。

机器可读的版本在 `upstream/MANIFEST.json`（`statools.upstream/1`）：每个工具的上游地址、
`base_commit`、`head_commit`、patch 路径、逐文件 sha256，以及 vendoring 时排除掉了什么
（教程、notebook、checkpoint、图片、数据文件——它们是材料，不是源码）。

| 算法 | 上游 | commit | patch | 上游许可 |
| --- | --- | --- | --- | --- |
| SEAREG | https://github.com/xmyjy/SEAREG | `ebb3a689f6` | —（无 vendoring；kernel 逐行对照） | MIT |
| STACAME | https://github.com/zhanglabtools/STACAME | `6801b6f097` | `stacame.patch` | MIT |
| STADiffuser | https://github.com/messcode/STADiffuser | `eb591e8c4a` | `stadiffuser.patch` | MIT |
| STAGATE | https://github.com/QIFEIDKN/STAGATE_pyG | `ae1158ca8c` | `stagate.patch` | MIT |
| STAGE | https://github.com/zhanglabtools/STAGE | `73954b44e9` | `stage.patch` | MIT |
| STAligner | https://github.com/zhanglabtools/STAligner | `7ccad57918` | `staligner.patch` | MIT |
| STALocator | https://github.com/zhanglabtools/STALocator | `cf437b1673` | `stalocator.patch` | MIT |
| STAMapper | https://github.com/zhanglabtools/STAMapper | `28e06050e1` | `stamapper.patch` | MIT |
| STAMarker | https://github.com/zhanglabtools/STAMarker | `0ef279ac90` | `stamarker.patch` | **无** |
| STAMO | https://github.com/zhanglabtools/STAMO | `bcaf45ba2a` | `stamo.patch` | MIT |
| STASCAN | https://github.com/zhanglabtools/STASCAN | `c74f6997d3` | `stascan.patch` | MIT |
| STAVAG | https://github.com/zhanglabtools/STAVAG | `60dec86028` | — | MIT |
| STAVelo | https://github.com/zhanglabtools/STAVelo | `26af281f07` | `stavelo.patch` | MIT |
| STAX | https://github.com/zhanglabtools/STAX | `a5af4dac59` | `stax.patch` | MIT |

`upstream/patches/*.patch` 是我们自己的改动，随本仓库的 MIT 许可发布；它们作用于上表的
commit，patch 内容就是与上游的差异，没有别的手工修改。

## 与 MIT 的兼容结论

- **MIT 的 12 个**：保留原版权声明（各副本目录内的 `LICENSE` 文件原样保留），在本仓库内
  以子目录形式分发，与本项目的 MIT 许可兼容。它们仍是各自作者的代码，不是本项目的代码。
- **STAMarker**：上游仓库（`messcode/STAMarker` 与实验室 fork）目前都**没有 LICENSE
  文件**。组内确认这批算法按开源发布，本仓库因此随附同一副本；补齐许可证文件的工作在上游
  仓库进行，补齐后以那份文件为准。在这一步完成前，读者引用 STAMarker 时请同时指向上游
  仓库（上表 commit）而不是本仓库。

## 产品代码的边界

`src/statools/` 全部为本项目重写，不复制上游实现：kernel 的数学逐行对照上游并写成
float64 参考实现（`tests/check_*`），差异以数值报告。`upstream/` 只在验收脚本里被读取，
用来给参考实现提供真实数据路径，产品运行时不需要它，也不 import 它。
