# 需求与验收追溯

依据：已提交作业二 §1–10 与 SRS v2 §4、§6。当前实现和旧测试不是新的验收证据；表内任务完成并提供实测记录后再更新状态。
治理配置本身不表示产品需求完成。GPU、性能、用户研究分别保留独立证据。

[#56 安装与 CPU 演示](../delivery-preparation.md) 汇总当前制品、演示和验收证据。

## AC 验收

| AC | 判据摘要 | 实现与验证任务 | 状态 |
| --- | --- | --- | --- |
| AC01（Must） | 非法字段拒绝并指出原因 | [#15](https://github.com/Palind-Rome/nano-verl/issues/15)、[#20](https://github.com/Palind-Rome/nano-verl/issues/20)、[#22](https://github.com/Palind-Rome/nano-verl/issues/22) | 已通过配置入口复验。 [#20](https://github.com/Palind-Rome/nano-verl/pull/48) |
| AC02（Must） | 全量JSONL非法行/空Prompt校验 | [#15](https://github.com/Palind-Rome/nano-verl/issues/15)、[#20](https://github.com/Palind-Rome/nano-verl/issues/20)、[#22](https://github.com/Palind-Rome/nano-verl/issues/22) | 已通过全量 JSONL 和错误行定位复验。 [#20](https://github.com/Palind-Rome/nano-verl/pull/48) |
| AC03（Must） | 真实双GPU至少10步与DDP事件 | [#15](https://github.com/Palind-Rome/nano-verl/issues/15)、[#16](https://github.com/Palind-Rome/nano-verl/issues/16) | [双 GPU/NCCL 10 步已通过](../evidence/dual-gpu/README.md)。 [#16](https://github.com/Palind-Rome/nano-verl/issues/16) |
| AC04（Must） | 固定批次loss/梯度/参数逐元素容差 | [#11](https://github.com/Palind-Rome/nano-verl/issues/11)、[#16](https://github.com/Palind-Rome/nano-verl/issues/16) | [CPU 和真实 GPU 四组逐元素对照均通过](../evidence/dual-gpu/README.md)。 [测试说明](../testing.md#作业二验收) · [#16](https://github.com/Palind-Rome/nano-verl/issues/16) |
| AC05（Must） | Worker退出与清理时限 | [#10](https://github.com/Palind-Rome/nano-verl/issues/10)、[#23](https://github.com/Palind-Rome/nano-verl/issues/23) | 已完成 [#23 CPU 复验](../testing.md#运行时故障与停止验收) |
| AC06（Must） | 完整组与样本解释 | [#18](https://github.com/Palind-Rome/nano-verl/issues/18)、[#19](https://github.com/Palind-Rome/nano-verl/issues/19)、[#25](https://github.com/Palind-Rome/nano-verl/issues/25) | 技术字段已验证；真人解释任务本轮暂缓、未实测 |
| AC07（Must） | Stop 2秒确认、安全保存清理 | [#15](https://github.com/Palind-Rome/nano-verl/issues/15)、[#20](https://github.com/Palind-Rome/nano-verl/issues/20)、[#23](https://github.com/Palind-Rome/nano-verl/issues/23) | 已完成 [#23 CPU 复验](../testing.md#运行时故障与停止验收) |
| AC08（Must） | 缺优化器/损坏文件拒绝 | [#14](https://github.com/Palind-Rome/nano-verl/issues/14)、[#24](https://github.com/Palind-Rome/nano-verl/issues/24) | 已通过真实文件缺失和篡改复验。 [F05](../evidence/storage-faults/f05-preflight.json) |
| AC09（Must） | 新Attempt从k+1续训10步、历史保留 | [#9](https://github.com/Palind-Rome/nano-verl/issues/9)、[#15](https://github.com/Palind-Rome/nano-verl/issues/15) | 已通过双 CPU Rank 续训十步复验。 [F08](../evidence/storage-faults/f08-recovery-export-cpu.json) |
| AC10（Must） | 零方差优势为零 | [#11](https://github.com/Palind-Rome/nano-verl/issues/11) | 已通过确定性 CPU 算法测试。 [算法测试](../../tests/test_algorithms.py) |
| AC11（Must） | 固定截点离线导出，无权重凭据 | [#21](https://github.com/Palind-Rome/nano-verl/issues/21) | 已通过固定快照导出及离线复验。 [#21](https://github.com/Palind-Rome/nano-verl/pull/43) · [F08](../evidence/storage-faults/f08-recovery-export-cpu.json) |
| AC12（Must） | 改奖励派生新Run，保留基线 | [#13](https://github.com/Palind-Rome/nano-verl/issues/13)、[#21](https://github.com/Palind-Rome/nano-verl/issues/21) | 已通过独立 CPU Run 派生复验。 [#21](https://github.com/Palind-Rome/nano-verl/pull/43) · [安装与演示](../delivery-preparation.md) |
| AC13（Must） | 第二Actor失败仍清理首个 | [#10](https://github.com/Palind-Rome/nano-verl/issues/10)、[#23](https://github.com/Palind-Rome/nano-verl/issues/23) | 已完成 [#23 CPU 复验](../testing.md#运行时故障与停止验收) |
| AC14（Must） | 磁盘/权限失败不发布半成品 | [#14](https://github.com/Palind-Rome/nano-verl/issues/14)、[#24](https://github.com/Palind-Rome/nano-verl/issues/24) | 已通过受控存储故障复验。 [F04](../evidence/storage-faults/f04-publication.json) · [真实 CPU 部分保存](../evidence/storage-faults/f04-partial-save-cpu.json) |
| AC15（Must） | 主控退出独立监督接管 | [#10](https://github.com/Palind-Rome/nano-verl/issues/10)、[#23](https://github.com/Palind-Rome/nano-verl/issues/23) | 已完成 [#23 CPU 复验](../testing.md#运行时故障与停止验收) |
| AC16（Must） | 页面断连训练继续，重连真实状态 | [#19](https://github.com/Palind-Rome/nano-verl/issues/19)、[#25](https://github.com/Palind-Rome/nano-verl/issues/25) | [本机真实 CPU/Chromium 已通过](../evidence/interface-acceptance/reconnect.json) |
| AC17（Must） | C5恢复重做6，新旧历史同时保留 | [#9](https://github.com/Palind-Rome/nano-verl/issues/9)、[#18](https://github.com/Palind-Rome/nano-verl/issues/18)、[#21](https://github.com/Palind-Rome/nano-verl/issues/21)、[#24](https://github.com/Palind-Rome/nano-verl/issues/24) | 已通过双 CPU Rank 的 C5 恢复和历史保留复验。 [F08](../evidence/storage-faults/f08-recovery-export-cpu.json) |
| AC18（Must） | world_size/数据/代码/目标步不兼容拒绝 | [#14](https://github.com/Palind-Rome/nano-verl/issues/14)、[#13](https://github.com/Palind-Rome/nano-verl/issues/13)、[#20](https://github.com/Palind-Rome/nano-verl/issues/20) | 已通过多个兼容性字段的复验。 [F05](../evidence/storage-faults/f05-preflight.json) |
| AC19（Must） | 无法清理30秒明确失败并阻止启动 | [#10](https://github.com/Palind-Rome/nano-verl/issues/10)、[#23](https://github.com/Palind-Rome/nano-verl/issues/23) | 已完成 [#23 CPU 复验](../testing.md#运行时故障与停止验收) |
| AC20（Must） | P2G3W2通过、P3G3W2拒绝 | [#11](https://github.com/Palind-Rome/nano-verl/issues/11)、[#15](https://github.com/Palind-Rome/nano-verl/issues/15)、[#20](https://github.com/Palind-Rome/nano-verl/issues/20) | 已通过实际 Web 配置与 CPU 启动复验。 [#20](https://github.com/Palind-Rome/nano-verl/pull/48) |
| AC21（Should） | 实际组统计/Token计数/公式展开 | [#11](https://github.com/Palind-Rome/nano-verl/issues/11)、[#12](https://github.com/Palind-Rome/nano-verl/issues/12)、[#19](https://github.com/Palind-Rome/nano-verl/issues/19) | 部分验证，实际组统计及 Token 字段已检查，公式展开完整交付复验待补。 [#19 实测](../evidence/trace-live-2026-12-06.json) · [CPU 演示](../delivery-preparation.md#tiny-cpu-演示) |
| AC22（Should） | 多因素配置差异提示 | [#13](https://github.com/Palind-Rome/nano-verl/issues/13)、[#21](https://github.com/Palind-Rome/nano-verl/issues/21) | 部分验证，CLI 已识别多因素差异，浏览器提示交付复验待补。 [CPU 演示](../delivery-preparation.md#tiny-cpu-演示) |

## 功能要求

| FR | 对应任务 |
| --- | --- |
| FR01（Must） | [#15](https://github.com/Palind-Rome/nano-verl/issues/15)、[#20](https://github.com/Palind-Rome/nano-verl/issues/20) |
| FR02（Must） | [#11](https://github.com/Palind-Rome/nano-verl/issues/11)、[#15](https://github.com/Palind-Rome/nano-verl/issues/15)、[#20](https://github.com/Palind-Rome/nano-verl/issues/20) |
| FR03（Must） | [#10](https://github.com/Palind-Rome/nano-verl/issues/10)、[#15](https://github.com/Palind-Rome/nano-verl/issues/15) |
| FR04（Must） | [#15](https://github.com/Palind-Rome/nano-verl/issues/15)、[#16](https://github.com/Palind-Rome/nano-verl/issues/16) |
| FR05（Must） | [#15](https://github.com/Palind-Rome/nano-verl/issues/15)、[#19](https://github.com/Palind-Rome/nano-verl/issues/19) |
| FR06（Must） | [#12](https://github.com/Palind-Rome/nano-verl/issues/12)、[#18](https://github.com/Palind-Rome/nano-verl/issues/18)、[#19](https://github.com/Palind-Rome/nano-verl/issues/19) |
| FR07（Must） | [#10](https://github.com/Palind-Rome/nano-verl/issues/10)、[#15](https://github.com/Palind-Rome/nano-verl/issues/15)、[#20](https://github.com/Palind-Rome/nano-verl/issues/20) |
| FR08（Must） | [#15](https://github.com/Palind-Rome/nano-verl/issues/15)、[#20](https://github.com/Palind-Rome/nano-verl/issues/20) |
| FR09（Must） | [#14](https://github.com/Palind-Rome/nano-verl/issues/14)、[#15](https://github.com/Palind-Rome/nano-verl/issues/15) |
| FR10（Must） | [#14](https://github.com/Palind-Rome/nano-verl/issues/14)、[#20](https://github.com/Palind-Rome/nano-verl/issues/20) |
| FR11（Must） | [#21](https://github.com/Palind-Rome/nano-verl/issues/21) |
| FR12（Must） | [#18](https://github.com/Palind-Rome/nano-verl/issues/18)、[#20](https://github.com/Palind-Rome/nano-verl/issues/20)、[#21](https://github.com/Palind-Rome/nano-verl/issues/21) |
| FR13（Must） | [#13](https://github.com/Palind-Rome/nano-verl/issues/13) |
| FR14（Must） | [#13](https://github.com/Palind-Rome/nano-verl/issues/13)、[#21](https://github.com/Palind-Rome/nano-verl/issues/21) |
| FR15（Must） | [#10](https://github.com/Palind-Rome/nano-verl/issues/10)、[#23](https://github.com/Palind-Rome/nano-verl/issues/23) |
| FR16（Must） | [#10](https://github.com/Palind-Rome/nano-verl/issues/10)、[#23](https://github.com/Palind-Rome/nano-verl/issues/23) |
| FR17（Must） | [#9](https://github.com/Palind-Rome/nano-verl/issues/9)、[#18](https://github.com/Palind-Rome/nano-verl/issues/18)、[#21](https://github.com/Palind-Rome/nano-verl/issues/21) |
| FR18（Should） | [#12](https://github.com/Palind-Rome/nano-verl/issues/12)、[#19](https://github.com/Palind-Rome/nano-verl/issues/19) |
| FR19（Should） | [#13](https://github.com/Palind-Rome/nano-verl/issues/13)、[#21](https://github.com/Palind-Rome/nano-verl/issues/21) |
| FR20（Must） | [#19](https://github.com/Palind-Rome/nano-verl/issues/19)、[#25](https://github.com/Palind-Rome/nano-verl/issues/25) |

## 业务规则、修订与故障

| 依据 | 对应任务 |
| --- | --- |
| BR01 完整组 | [#11](https://github.com/Palind-Rome/nano-verl/issues/11) |
| BR02 概率/掩码 | [#8](https://github.com/Palind-Rome/nano-verl/issues/8)、[#11](https://github.com/Palind-Rome/nano-verl/issues/11)、[#12](https://github.com/Palind-Rome/nano-verl/issues/12) |
| BR03 全局归一化 | [#11](https://github.com/Palind-Rome/nano-verl/issues/11)、[#16](https://github.com/Palind-Rome/nano-verl/issues/16) |
| BR04 完成/保存进度 | [#8](https://github.com/Palind-Rome/nano-verl/issues/8)、[#15](https://github.com/Palind-Rome/nano-verl/issues/15)、[#14](https://github.com/Palind-Rome/nano-verl/issues/14) |
| BR05 恢复兼容 | [#14](https://github.com/Palind-Rome/nano-verl/issues/14)、[#13](https://github.com/Palind-Rome/nano-verl/issues/13) |
| BR06 禁止部分提交 | [#8](https://github.com/Palind-Rome/nano-verl/issues/8)、[#15](https://github.com/Palind-Rome/nano-verl/issues/15)、[#24](https://github.com/Palind-Rome/nano-verl/issues/24) |
| BR07 独立派生 | [#13](https://github.com/Palind-Rome/nano-verl/issues/13)、[#21](https://github.com/Palind-Rome/nano-verl/issues/21) |
| BR08 数量约束 | [#11](https://github.com/Palind-Rome/nano-verl/issues/11)、[#15](https://github.com/Palind-Rome/nano-verl/issues/15) |
| BR09 历史隔离 | [#9](https://github.com/Palind-Rome/nano-verl/issues/9)、[#24](https://github.com/Palind-Rome/nano-verl/issues/24) |
| BR10 资源归属 | [#10](https://github.com/Palind-Rome/nano-verl/issues/10)、[#23](https://github.com/Palind-Rome/nano-verl/issues/23) |
| D-01 跨入口样本一致 | [#12](https://github.com/Palind-Rome/nano-verl/issues/12)、[#18](https://github.com/Palind-Rome/nano-verl/issues/18)、[#19](https://github.com/Palind-Rome/nano-verl/issues/19) |
| D-02 详细阶段回放（Should） | [#19](https://github.com/Palind-Rome/nano-verl/issues/19) |
| D-03 策略版本 | [#8](https://github.com/Palind-Rome/nano-verl/issues/8)、[#15](https://github.com/Palind-Rome/nano-verl/issues/15) |
| D-04 确认恢复 | [#14](https://github.com/Palind-Rome/nano-verl/issues/14)、[#10](https://github.com/Palind-Rome/nano-verl/issues/10)、[#15](https://github.com/Palind-Rome/nano-verl/issues/15)、[#20](https://github.com/Palind-Rome/nano-verl/issues/20) |
| D-05 故障来源与证据 | [#22](https://github.com/Palind-Rome/nano-verl/issues/22)、[#23](https://github.com/Palind-Rome/nano-verl/issues/23)、[#24](https://github.com/Palind-Rome/nano-verl/issues/24) |
| F01/F02/F06 进程与监督 | [#10](https://github.com/Palind-Rome/nano-verl/issues/10)、[#23](https://github.com/Palind-Rome/nano-verl/issues/23) |
| F03 回执/部分更新 | [#8](https://github.com/Palind-Rome/nano-verl/issues/8)、[#24](https://github.com/Palind-Rome/nano-verl/issues/24) |
| F04/F05 保存/完整性 | [#14](https://github.com/Palind-Rome/nano-verl/issues/14)、[#24](https://github.com/Palind-Rome/nano-verl/issues/24) |
| F07 断连 | [#19](https://github.com/Palind-Rome/nano-verl/issues/19)、[#25](https://github.com/Palind-Rome/nano-verl/issues/25) |
| F08 历史重做 | [#9](https://github.com/Palind-Rome/nano-verl/issues/9)、[#24](https://github.com/Palind-Rome/nano-verl/issues/24) |
| NFR-U01/U02/U04 首次启动/解释/可读性 | [#17](https://github.com/Palind-Rome/nano-verl/issues/17)、[#25](https://github.com/Palind-Rome/nano-verl/issues/25) |
| NFR-U03 输入错误 | [#15](https://github.com/Palind-Rome/nano-verl/issues/15)、[#20](https://github.com/Palind-Rome/nano-verl/issues/20) |
| NFR-C01/C02 数值 | [#11](https://github.com/Palind-Rome/nano-verl/issues/11)、[#16](https://github.com/Palind-Rome/nano-verl/issues/16) |
| NFR-R01/R03/R04 检测/停止/清理 | [#10](https://github.com/Palind-Rome/nano-verl/issues/10)、[#15](https://github.com/Palind-Rome/nano-verl/issues/15)、[#23](https://github.com/Palind-Rome/nano-verl/issues/23) |
| NFR-R02/R05 完整性/历史 | [#9](https://github.com/Palind-Rome/nano-verl/issues/9)、[#14](https://github.com/Palind-Rome/nano-verl/issues/14)、[#24](https://github.com/Palind-Rome/nano-verl/issues/24) |
| NFR-P01 查询P95 | [#18](https://github.com/Palind-Rome/nano-verl/issues/18)、[#25](https://github.com/Palind-Rome/nano-verl/issues/25) |
| NFR-P02 预算 | [#15](https://github.com/Palind-Rome/nano-verl/issues/15) |
| NFR-S01 本地服务边界 | [#20](https://github.com/Palind-Rome/nano-verl/issues/20)、[#25](https://github.com/Palind-Rome/nano-verl/issues/25) |
| NFR-S02 导出范围 | [#21](https://github.com/Palind-Rome/nano-verl/issues/21) |

## 交互复验入口

[#20 启停与恢复复验](../console.md#启停与恢复复验)覆盖 AC01/02/07/08/18/20 的界面及共享服务路径。

[#23 运行时故障与停止验收](../testing.md#运行时故障与停止验收)复验 F01/F02/F06 与 AC05/07/13/15/19。

## 证据更新规则

[F01–F08 用例目录](../evidence/fault-cases.json)将作业二 §7 的注入与 SRS 来源、控制组和预期断言关联。§8 的 36 条回执序列、6 个文件边界及 Token 缩放对照可按[仓库复现命令](../../README.md#复现作业二的协议演算cpu)运行。逐项验收时，用[执行记录格式](../testing.md#证据格式)登记实际覆盖的层级及限制。

[#24 的存储与恢复矩阵](../testing.md#部分提交存储与恢复故障矩阵)覆盖 F03/F04/F05/F08。AC08/14/18 的受控文件测试逐项检查拒绝原因；AC09/17 的双 Rank CPU 测试验证 C5 恢复后续训 10 步，AC11 的离线对照验证当前和历史样本以及故障事件。

每项记录提交SHA、命令、环境、实际结果、失败/跳过原因及制品链接。不能用任务关闭数量代替验收。
数值容差、故障时限、性能规模和目标用户样本数见 [测试说明](../testing.md)。
协议演算、真实CPU、GPU、性能和用户测试分开；Should延期不豁免关联Must。
新Part III公布后增设差异Issue，更新矩阵并保留变更理由。

## 2026-12-07 本轮验收范围调整

负责人明确要求因暂时无法招募，先跳过至少 10 位真实用户研究。NFR-U01/U02 的真人效果本轮标为暂缓、未实测，不计为通过，也不再阻塞本轮 #25 关闭和交付准备。自动化性能、真实浏览器断连/历史及必要技术验收继续由 #54 实施；双 GPU AC03/04 仍待 #16 资源。#26 的安装、演示和矩阵准备可通过 #56 立即开展，最终交付保留 GPU 与实际技术结果要求。此调整不是对教师原要求已变更的声明。

## #54 自动化验收实测

[结果与原始观察](../evidence/interface-acceptance/README.md)对应源码 b802957：100×1000 合成记录的真实 HTTP/Chromium 各类查询 P95 均低于 2 秒；真实浏览器离线后 Step 严格增加，重连后当前/历史样本与 CLI 一致；3 种子的详细追踪开关保持样本和模型/优化器/RNG 精确一致。追踪增加的小模型 CPU 成本如实记录，不外推为 GPU 性能。真人研究证据保持 pending（本轮暂缓），不计为用户实测通过。

### 答辩修订 #62
AC06/09/17：结果与恢复 → 定位故障 → 查看样本。tests/test_record_store.py 核对快照与尝试边界。对含 cpu-baseline 和 gsm42 的课程回放运行 node scripts/check_fault_view.cjs URL 输出目录（需 Playwright 及 CHROMIUM_PATH），验证历史第七步与正常实验隔离。
存储性能：python -m scripts.acceptance.storage_io 新文件.json。在目标磁盘创建临时数据，记录各 3 轮、300 步的写入、索引读取与本机 HTTP 查询。合成负载不含模型计算、事件追加和检查点。
