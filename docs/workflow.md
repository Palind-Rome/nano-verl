# 小组协作流程

默认分支 main 保存审查后的交付版本，dev 用于集成，任务分支从最新 dev 开出。所有 PR 使用 merge commit。

## Issue 状态

| 元数据 | 规则 |
| --- | --- |
| type:feature / bug / task / docs | 恰好一个 |
| area:core / algorithm / storage / interface / verification / automation / delivery | 至少一个 |
| priority:p0 / p1 / p2 | 恰好一个，分别表示基线阻塞、本轮必需、后续增强 |
| status:triage / ready / in-progress / blocked | 恰好一个；关闭状态表示完成或取消 |
| agent:ready | 范围获确认，依赖完成，可交给 Agent |
| agent:assisted | PR 包含 Agent 参与的更改 |

一位成员负责实现，正文另列一位非作者审查者。称呼只使用 GitHub 账号。
添加新的 type、priority、status 标签时，Issue coordination 移除同类旧标签；关闭后移除 status 与 agent:ready。
blocked/triage 不保留 agent:ready。准备任务时检查开放状态、成员、表单章节、可验收复选框与依赖。
依赖在正文单独记录 `<!-- depends-on: #7, #8 -->`；无依赖使用 `none`。编号指向 Issue，不能依赖自身或 PR。
前置任务取消/重复关闭不算完成；只有 state_reason=completed 才满足依赖。
解除阻塞由成员执行 `make task-ready ISSUE=编号`，检查后再赋予 ready/agent:ready。

## PR 与评审

正文使用单独一行 `Closes #编号`。一个 PR 对应一个任务，负责人/type/area 与 Issue 一致。
PR policy 与必需的 Branch policy 都检查实时元数据；修正 Issue 后重跑失败工作流。
依赖更新也需工程 Issue 和负责人，机器人分支按既有 dependabot/ 命名接受审查。
训练、恢复、存储的语义变化须附对应真实集成证据；Agent 生成的说明不能代替证据。
用户于 2026-12-06 取消必须等待非作者批准的门槛。自查、处理实际反馈、必需检查通过后，用 GitHub merge commit 合并。

合入 dev 时 GitHub 原生 Closes 不关闭 Issue。dev 的 push CI 成功后，受限的 Issue coordination 从默认分支运行，读取关联的已合并 PR，按 requiredApprovals 配置检查当前策略，再关闭该任务；目前为 0。
该操作仅修改 Issue 元数据，不读取 PR 构建制品、不运行 PR 代码、不自动合并。
第一次启用或补偿失败时执行 `make task-finish PR=编号`；缺少合并或成功 CI 证据会拒绝。

## Workflow 分工

| Workflow | 职责与权限 |
| --- | --- |
| CI | 只读；分支/任务元数据、两版 Python 的静态与 CPU 检查、打包、汇总 |
| PR policy | 只读；标题、Issue、负责人、标签、依赖、Agent 标记 |
| Issue coordination | Issue 写权限；互斥标签、完成衔接；只执行默认分支代码 |
| Agent handoff | 手动，只读；生成真实任务资料，保留 7 天 |
| Manual CPU integration | 手动或 Release 调用；真实 Ray/Gloo、微型模型，无下载 |
| Release package | 手动 main；版本校验、完整 CI、CPU 集成后调用 Delivery |
| Delivery | contents 写权限；校验制品并创建草稿 Release，无服务器部署 |

Actions 固定完整 commit，依赖锁定，作业有超时，权限显式最小化。没有 pull_request_target。
纯 Markdown PR 可跳过 CPU 行为测试，但仍运行治理检查和打包；其他未知路径默认执行完整 CPU 检查。

## 远端保护

2026-12-06 按用户要求将 dev/main 强制审批数改为 0；仍禁止强推、删除，管理员同样受约束，讨论须解决。
必需检查是 Branch policy、Quality (Python 3.11)、Quality (Python 3.12)、Build package。dev 要求最新基线，main 不要求把发布 merge commit 反合入 dev。
本次保留这些设置。hooks 可以绕过，不能代替服务端保护。`make repo-sync` 只同步标签与 merge-only 设置，不修改保护规则、不启用自动删除 dev。
后续若更改 required checks，先让新检查成功出现，再修改远端，避免挂起所有 PR。

GitHub 行为依据：[关闭关键词](https://docs.github.com/en/issues/tracking-your-work-with-issues/using-issues/linking-a-pull-request-to-an-issue)、[默认分支事件](https://docs.github.com/en/actions/reference/workflows-and-actions/events-that-trigger-workflows)。
