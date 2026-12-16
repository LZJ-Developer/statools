# 设计决策

先按问题定位。各文档的状态以正文为准，提案仅供评估。当前行为见[接口契约](../guide/api.md)和测试。

| 问题 | 关联决策 |
| --- | --- |
| 怎样组织公开接口和空间分析流程？ | [0001 API](0001-human-and-agent-friendly-api.md) · [0012 教程设计](0012-tutorials-as-four-verbs.md) · [0013 Spatia 空间关系](https://github.com/LZJ-Developer/spatia/blob/main/docs/adr/0013-statools-spatial-verbs-and-links.md) |
| 工具与共享内核如何分层？ | [0011 依赖方向](0011-layer-direction.md) |
| 如何定位慢点，何时允许改变方法？ | [0014 算法演进](0014-algorithm-evolution.md) · [0009 优化方法](0009-ai-optimization-methodology.md) · [0010 STAMO 实例](0010-stamo-step-cost.md) |
| 如何验证安装和发布？ | [发布检查与历史审计 0002–0008](../release.md) |

新决策沿用已有编号，新增时从 0015 起。决策记录保留问题、取舍和验证方式，实测数值维护在[验收记录](../acceptance.md)或[性能对照表](../report-2026-12-03.md#五移植前后性能对照)。
