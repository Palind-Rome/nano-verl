# 四人实施计划

当前范围与状态以 GitHub [项目总表 #5](https://github.com/Palind-Rome/nano-verl/issues/5) 和各 Issue 为准。2026-12-06 用户要求收尾当前两个任务后停止代理实施，剩余任务按工作量均衡交回四人。详细已有基础、实测与限制见[交接说明](handoff-2026-12-06.md)。

## 2026-12-07 最新后续安排

- @Palind-Rome：#16 的 GPU 资源/双卡验收、#25 本轮自动化验收收尾，以及新转交的 #26 最终整合与交付。
- @onnisama：#56 安装复验、演示脚本、矩阵和资料准备，可以立即开工，无须等待 GPU。
- 其他功能、界面和故障任务已合并；#26 仍等待 #16、#25 本轮范围及 #56。真人研究按负责人要求本轮暂缓，披露为未实测。

以下为此前分配记录，#26 的当前归属以上述最新安排和 GitHub Issue 为准。

## 此前分配（2026-12-06）

| 负责人 | 后续任务 | 可选审查者 |
| --- | --- | --- |
| @Palind-Rome | [#16 GPU 数值与双卡](https://github.com/Palind-Rome/nano-verl/issues/16)、[#25 性能与用户验收](https://github.com/Palind-Rome/nano-verl/issues/25) | @onnisama / @wendaining |
| @Aphrody-Dy | [#22 证据规范](https://github.com/Palind-Rome/nano-verl/issues/22)、[#24 存储与恢复故障](https://github.com/Palind-Rome/nano-verl/issues/24) | @Palind-Rome / @onnisama |
| @wendaining | [#19 真实追踪与重连](https://github.com/Palind-Rome/nano-verl/issues/19)、[#21 导出与派生](https://github.com/Palind-Rome/nano-verl/issues/21) | @Aphrody-Dy |
| @onnisama | [#20 启停恢复交互验收](https://github.com/Palind-Rome/nano-verl/issues/20)、[#23 运行时故障](https://github.com/Palind-Rome/nano-verl/issues/23)、[#26 交付](https://github.com/Palind-Rome/nano-verl/issues/26) | @wendaining / @Palind-Rome |

#20 和 #26 已有较多服务、页面与构建基础，主要补齐验收和收尾；分工按剩余工作量估计。用户研究由 #25 负责人统筹，四人共同招募和执行。

## 已完成基础

#8–#15 的协议、记录、监督、数学、追踪、奖励、检查点和主控已由实际 PR 集成到 dev。#18 查询与 #17 界面为本次收尾事项，状态以线上 Issue/PR 为准。此前题目中的账号是任务归属；代理实际完成的实现、命令与测试已经在 PR 记录，不作为成员虚构贡献。

强制审批数为 0，保留自查和 CI。当前功能集成在 dev，main 保留上次发布；最终交付由 #26 的 dev→main PR 完成。

## 依赖与开工顺序

```mermaid
flowchart LR
  I17["#17 界面契约收尾"] --> I19["#19 真实追踪与重连"]
  I17 --> I20["#20 恢复交互验收"]
  I18["#18 统一查询"] --> I19
  I18 --> I21["#21 导出与派生"]
  I22["#22 证据规范"] --> I23["#23 运行时故障"]
  I22 --> I24["#24 存储与恢复故障"]
  I19 --> I25["#25 性能与用户验收"]
  I20 --> I25
  I21 --> I25
  I22 --> I25
  I16["#16 双卡与数值，等待资源"] --> I26["#26 最终交付"]
  I23 --> I26
  I24 --> I26
  I25 --> I26
```

#22 可立即推进；#19/#20 在 #17 完成后、#21 在 #18 完成后领取。代码依赖关闭后先复核接口，再执行 `make task-ready ISSUE=编号` 和 `make agent-brief ISSUE=编号`。资源或用户参与仍不足的验收保持未完成，不因代码提交而关闭。

## 完成定义

任务的实现和验收条件匹配，测试/文档更新，PR 指向 dev 并关联任务，记录实际命令、结果和限制。GPU、目标用户与性能各保留独立证据；不能用 CPU 算术或设计截图替代。若 Part III 发布，另建差异任务核对；当前不虚构课程截止日期。

编号映射与任务范围保存在 planning/；其中负责人已同步此次分工，但文件不自动回写线上状态。
