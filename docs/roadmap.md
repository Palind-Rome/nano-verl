# 四人实施计划

GitHub [项目总表](https://github.com/Palind-Rome/nano-verl/issues/5) 与各 Issue 的当前状态是执行依据。以下为 2026-11-23 首次规划；依赖解除与进度以 GitHub 为准。
Part III 尚未发布，四个里程碑不设虚构的课程截止日期。

## 第一批开工

| 账号 | 当前起点 | 工作边界 |
| --- | --- | --- |
| @Palind-Rome | #8 → #9 → #10，随后 #14 → #15 | 按用户要求优先承担可立即修复的核心差异；前三项无代码前置，可顺序推进 |
| @Aphrody-Dy | #11；之后 #12、#13 | 数学/完整组验证、Token 记录、奖励与分配；#12 等 #8 合并，避免同时修改 workers.py |
| @wendaining | #17；之后 #18 → #19/#20/#21 | 先明确视图与字段，用显式设计 fixture 开发；生产页面只使用真实记录 |
| @onnisama | #22；并负责 #6 的非作者审查 | 故障来源、验收证据与真实测试，依赖满足后 #23–#26 |

治理已合入 dev/main；2026-12-06 起不再等待非作者批准，从最新 dev 开工。main 上的事件自动化须经 #7 启用；本地 brief 不依赖这一步。
不要同时修改 trainer.py：#8 提供协议、#11 提供组校验，#15 统一接入。
存储先分模块：#9 建立 RecordStore/Attempt/索引，#14 建立 CheckpointStore；#18 消费查询契约，#15 最后统一切换旧 RunStore 路径。
#10 先建立独立监督与接口，#15 负责生命周期接入，#23 实际注入故障。

## 里程碑

- M0：协作、作业二基线、接口、任务与默认分支启用。
- M1：可独立验证的协议、记录、数学、监督、检查点与交互契约。
- M2：真实训练/停止/恢复、Web/CLI、故障、经授权的 GPU 数值验收。
- M3：性能与学习者验收、演示、安装制品与交付。

## 任务清单

| 任务 | 负责人 | 非作者审查者 | 前置 Issue | 初始状态 |
| --- | --- | --- | --- | --- |
| [#5](https://github.com/Palind-Rome/nano-verl/issues/5) [项目总表] 按作业二完成 nano-verl 期末项目 | @Palind-Rome | @onnisama | 无代码前置 | 进行中 |
| [#6](https://github.com/Palind-Rome/nano-verl/issues/6) ci: 建立作业二基线的 Agent 与四人协作流程 | @Palind-Rome | @onnisama | 无代码前置 | 进行中 |
| [#7](https://github.com/Palind-Rome/nano-verl/issues/7) chore: 审查并启用默认分支协作工作流 | @onnisama | @wendaining | [#6](https://github.com/Palind-Rome/nano-verl/issues/6) | 依赖阻塞 |
| [#8](https://github.com/Palind-Rome/nano-verl/issues/8) fix(core): 引入 Run/Attempt/Step 令牌及全组版本确认 | @Palind-Rome | @Aphrody-Dy | 无代码前置 | 可开工 |
| [#9](https://github.com/Palind-Rome/nano-verl/issues/9) fix(storage): 保留 Attempt 历史并重建当前有效轨迹 | @Palind-Rome | @onnisama | 无代码前置 | 可开工 |
| [#10](https://github.com/Palind-Rome/nano-verl/issues/10) feat(core): 建立独立 Supervisor 与资源清理确认 | @Palind-Rome | @onnisama | 无代码前置 | 可开工 |
| [#11](https://github.com/Palind-Rome/nano-verl/issues/11) fix(algorithm): 校验完整逻辑组与全局 Token 归一化 | @Aphrody-Dy | @Palind-Rome | 无代码前置 | 可开工 |
| [#12](https://github.com/Palind-Rome/nano-verl/issues/12) feat(algorithm): 持久化 Token 级采样与更新追踪数据 | @Aphrody-Dy | @wendaining | [#8](https://github.com/Palind-Rome/nano-verl/issues/8) | 依赖阻塞 |
| [#13](https://github.com/Palind-Rome/nano-verl/issues/13) feat(algorithm): 提供奖励与分配接口及派生配置规则 | @Aphrody-Dy | @Palind-Rome | [#11](https://github.com/Palind-Rome/nano-verl/issues/11) | 依赖阻塞 |
| [#14](https://github.com/Palind-Rome/nano-verl/issues/14) fix(storage): 实现清单发布、完整性扫描与恢复预检 | @Palind-Rome | @onnisama | [#9](https://github.com/Palind-Rome/nano-verl/issues/9) | 依赖阻塞 |
| [#15](https://github.com/Palind-Rome/nano-verl/issues/15) fix(core): 接入同步提交、停止确认与用户确认恢复流程 | @Palind-Rome | @Aphrody-Dy | [#8](https://github.com/Palind-Rome/nano-verl/issues/8)、[#9](https://github.com/Palind-Rome/nano-verl/issues/9)、[#10](https://github.com/Palind-Rome/nano-verl/issues/10)、[#11](https://github.com/Palind-Rome/nano-verl/issues/11)、[#12](https://github.com/Palind-Rome/nano-verl/issues/12)、[#14](https://github.com/Palind-Rome/nano-verl/issues/14) | 依赖阻塞 |
| [#16](https://github.com/Palind-Rome/nano-verl/issues/16) test(algorithm): 完成单双 Rank 数值验收与双卡证据 | @Aphrody-Dy | @onnisama | [#15](https://github.com/Palind-Rome/nano-verl/issues/15) | 依赖阻塞 |
| [#17](https://github.com/Palind-Rome/nano-verl/issues/17) feat(interface): 按作业二建立样本与恢复视图契约 | @wendaining | @Aphrody-Dy | 无代码前置 | 可开工 |
| [#18](https://github.com/Palind-Rome/nano-verl/issues/18) feat(interface): 实现 Web 与 CLI 共用的只读 trace 查询 | @wendaining | @onnisama | [#9](https://github.com/Palind-Rome/nano-verl/issues/9) | 依赖阻塞 |
| [#19](https://github.com/Palind-Rome/nano-verl/issues/19) feat(interface): 接入真实样本追踪与阶段事件回放 | @wendaining | @Aphrody-Dy | [#17](https://github.com/Palind-Rome/nano-verl/issues/17)、[#18](https://github.com/Palind-Rome/nano-verl/issues/18)、[#12](https://github.com/Palind-Rome/nano-verl/issues/12)、[#15](https://github.com/Palind-Rome/nano-verl/issues/15) | 依赖阻塞 |
| [#20](https://github.com/Palind-Rome/nano-verl/issues/20) feat(interface): 完成启动停止与恢复确认交互 | @wendaining | @onnisama | [#17](https://github.com/Palind-Rome/nano-verl/issues/17)、[#15](https://github.com/Palind-Rome/nano-verl/issues/15) | 依赖阻塞 |
| [#21](https://github.com/Palind-Rome/nano-verl/issues/21) feat(interface): 实现固定截点导出与对照实验派生 | @wendaining | @Aphrody-Dy | [#9](https://github.com/Palind-Rome/nano-verl/issues/9)、[#18](https://github.com/Palind-Rome/nano-verl/issues/18)、[#13](https://github.com/Palind-Rome/nano-verl/issues/13) | 依赖阻塞 |
| [#22](https://github.com/Palind-Rome/nano-verl/issues/22) test: 建立 AC 与 F01–F08 的证据和故障用例基线 | @onnisama | @Palind-Rome | 无代码前置 | 可开工 |
| [#23](https://github.com/Palind-Rome/nano-verl/issues/23) test(core): 验证真实进程与 Ray 故障清理 | @onnisama | @Palind-Rome | [#15](https://github.com/Palind-Rome/nano-verl/issues/15)、[#22](https://github.com/Palind-Rome/nano-verl/issues/22) | 依赖阻塞 |
| [#24](https://github.com/Palind-Rome/nano-verl/issues/24) test(storage): 验证部分提交、损坏与回滚历史 | @onnisama | @Aphrody-Dy | [#14](https://github.com/Palind-Rome/nano-verl/issues/14)、[#15](https://github.com/Palind-Rome/nano-verl/issues/15)、[#22](https://github.com/Palind-Rome/nano-verl/issues/22) | 依赖阻塞 |
| [#25](https://github.com/Palind-Rome/nano-verl/issues/25) test(interface): 验收查询性能、断连和学习者任务 | @onnisama | @wendaining | [#19](https://github.com/Palind-Rome/nano-verl/issues/19)、[#20](https://github.com/Palind-Rome/nano-verl/issues/20)、[#21](https://github.com/Palind-Rome/nano-verl/issues/21)、[#22](https://github.com/Palind-Rome/nano-verl/issues/22) | 依赖阻塞 |
| [#26](https://github.com/Palind-Rome/nano-verl/issues/26) build: 汇总验收证据并制作期末演示与交付版本 | @onnisama | @Palind-Rome | [#16](https://github.com/Palind-Rome/nano-verl/issues/16)、[#23](https://github.com/Palind-Rome/nano-verl/issues/23)、[#24](https://github.com/Palind-Rome/nano-verl/issues/24)、[#25](https://github.com/Palind-Rome/nano-verl/issues/25) | 依赖阻塞 |

## 依赖图

```mermaid
flowchart TD
  tokens["#8 引入 Run/Attempt/Step 令牌及全组版本确认"]
  history["#9 保留 Attempt 历史并重建当前有效轨迹"]
  supervisor["#10 建立独立 Supervisor 与资源清理确认"]
  groups["#11 校验完整逻辑组与全局 Token 归一化"]
  tracing["#12 持久化 Token 级采样与更新追踪数据"]
  plugins["#13 提供奖励与分配接口及派生配置规则"]
  checkpoints["#14 实现清单发布、完整性扫描与恢复预检"]
  controller["#15 接入同步提交、停止确认与用户确认恢复流程"]
  numerics["#16 完成单双 Rank 数值验收与双卡证据"]
  ui_contract["#17 按作业二建立样本与恢复视图契约"]
  query["#18 实现 Web 与 CLI 共用的只读 trace 查询"]
  trace_ui["#19 接入真实样本追踪与阶段事件回放"]
  recovery_ui["#20 完成启动停止与恢复确认交互"]
  export["#21 实现固定截点导出与对照实验派生"]
  evidence["#22 建立 AC 与 F01–F08 的证据和故障用例基线"]
  fault_runtime["#23 验证真实进程与 Ray 故障清理"]
  fault_storage["#24 验证部分提交、损坏与回滚历史"]
  user_accept["#25 验收查询性能、断连和学习者任务"]
  release["#26 汇总验收证据并制作期末演示与交付版本"]
  tokens --> tracing
  groups --> plugins
  history --> checkpoints
  tokens --> controller
  history --> controller
  supervisor --> controller
  groups --> controller
  tracing --> controller
  checkpoints --> controller
  controller --> numerics
  history --> query
  ui_contract --> trace_ui
  query --> trace_ui
  tracing --> trace_ui
  controller --> trace_ui
  ui_contract --> recovery_ui
  controller --> recovery_ui
  history --> export
  query --> export
  plugins --> export
  controller --> fault_runtime
  evidence --> fault_runtime
  checkpoints --> fault_storage
  controller --> fault_storage
  evidence --> fault_storage
  trace_ui --> user_accept
  recovery_ui --> user_accept
  export --> user_accept
  evidence --> user_accept
  numerics --> release
  fault_runtime --> release
  fault_storage --> release
  user_accept --> release
```

## 每个任务的完成定义

2026-12-06：用户授权 Codex 推进整个项目；表中的审查者为可选协作者，不再构成强制批准门槛。实际实现者与验证结果在 Issue 中记录，不虚构成员贡献。

实际实现与验收条件匹配，相关测试和文档更新，PR 关联一个 Issue，记录实际命令/结果/限制；自查、必需 CI 通过后合入 dev。
依赖任务结束后先检查接口和集成状态，再执行 `make task-ready ISSUE=编号`。
需要 GPU、目标用户或外部环境的任务即使代码完成，也要等真实证据，不能提前关闭为 completed。

任务拆分初稿和编号映射保存在 planning/；它们不是自动同步的状态数据库。
