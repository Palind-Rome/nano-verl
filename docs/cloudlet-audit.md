# cloudlet 协作流程调研与适配

> 本页保留初始调研。用户于 2026-12-06 取消强制非作者审批；当前策略以 CONTRIBUTING.md 和 requiredApprovals=0 为准，CI 和任务追溯仍保留。

调研日期：2026-11-23。源仓库 [wendaining/cloudlet](https://github.com/wendaining/cloudlet)，固定提交 `e7f903191681ab14c72e7529be07697e05b2d7ba`。
已读取 AGENTS.md、CONTRIBUTING.md、全部 .githooks/.github 内容，以及它们调用的脚本和 docs/agents.md、workflow.md、releases.md、Makefile。
这里只参考协作方法，未移植 Go 服务或其 Docker/运行时产品代码。

## 文件与行为

| 来源文件 | 实际行为 | nano-verl 对应 |
| --- | --- | --- |
| AGENTS.md | Issue范围、fail fast、真实测试、小步提交、他人审查 | 根 AGENTS，补上作业二约束和GPU授权边界 |
| CONTRIBUTING.md / docs/workflow.md | ready任务、账号负责人、Conventional Commits、merge-only | CONTRIBUTING、docs/workflow，保留dev→main |
| docs/agents.md | agent:ready后生成brief，本地会话执行，不放模型密钥 | docs/agents、make agent-brief、Agent handoff |
| .githooks/commit-msg / commitlint.config.js | 本地提交信息格式与100字符标题检查 | Python标准库等价检查；保留现有分支/推送/Ruff hooks |
| .github/labels.json / maintainers.json | 标签配置、分诊、同步merge-only设置 | 同样配置文件，四账号与本项目领域 |
| scripts/github.mjs | sync、互斥标签协调、ready校验、生成brief | scripts/collaboration.py，额外检查单一负责人、任务依赖和验收章节 |
| ISSUE_TEMPLATE/* / pull_request_template.md | 工程/功能/缺陷表单与执行记录 | 同类表单，增加AC依据、依赖、评审和证据 |
| pr-policy.yml / check-pull-request.mjs | 标题、closing Issue、标签和负责人一致，Agent标记 | PR policy；同时嵌入原必需Branch policy |
| ci.yml / ci-paths.yml | 按改动范围选择真实检查，固定CI汇总，未知路径受约束 | 仅纯文档允许跳过CPU行为测试；未知路径执行完整CPU检查，保留四个必需检查名 |
| scripts/check-repository.mjs | JSON/YAML唯一键、标签/表单、超时、权限、固定Action | check_repository.py；另核对文档链接 |
| collaboration.yml | Issue事件协调，默认分支代码，issues写权限 | 同样约束；增加dev合并后CI成功的任务关闭衔接 |
| agent-handoff.yml | workflow_dispatch读取实际Issue，artifact7天 | 同名流程，Python/gh，无Node/模型密钥 |
| delivery.yml / release.yml | 版本验证→完整CI→镜像和二进制交付 | 版本验证→完整CI+CPU集成→wheel/sdist草稿Release |
| dependabot.yml | 每周固定依赖更新、仍需审查 | 每周Actions更新到dev，关联工程任务后评审 |

## 保留与必要适配

- 保留 Issue 驱动、Agent handoff、人类非作者审批、merge commit、互斥标签、固定Action、最小权限、真实依赖证据。
- cloudlet 单 master；nano-verl 已有 dev/main 且远端保护实际启用，因此保留现有路径，不强行改默认分支或历史。
- cloudlet 用 closingIssuesReferences 获取默认分支关联。nano-verl PR先到dev，GitHub会忽略默认分支以外的关闭关键词，所以解析严格的本仓库独立 Closes 行并检查真实Issue；合并后再核对CI/审批完成任务。
- cloudlet 有Go/Node/Docker部署，本项目使用Python/uv和本地模型。普通CI使用CPU；模型训练和GPU不挂到提交hook。
- cloudlet公开发布容器，本项目既有政策是手动草稿Release；保留这一交付边界，不新增服务器SSH部署。
- 源脚本对负责人主要做相等比较；本项目还要求一个明确的小组负责人，避免双方均为空时误过。
- 源流程的标签检查不执行Agent模型。本项目同样不把“Agent Workflow”写成自动调用模型或自动合并。
- 现有测试含替身，明确其证据边界并安排真实流程测试；不批量删除已有测试来追求形式一致。

源文档提到默认 CODEOWNERS，但该固定提交的文件树中未包含 CODEOWNERS；本项目实际提交四账号的审查路由，且保留至少一名非作者审批。

## 可运行验收

本地 make check；真实Issue的 make agent-brief；PR路由/标签/负责人错误反例；GitHub四项必需检查；另一成员审批；默认分支启用后Issue状态及handoff实测。
最终交付时分别说明文件已提交、PR已通过检查、工作流是否已在默认分支启用，不混淆三个状态。

参考：[cloudlet协作说明](https://github.com/wendaining/cloudlet/blob/e7f903191681ab14c72e7529be07697e05b2d7ba/CONTRIBUTING.md)、[Agent流程](https://github.com/wendaining/cloudlet/blob/e7f903191681ab14c72e7529be07697e05b2d7ba/docs/agents.md)、[所有工作流](https://github.com/wendaining/cloudlet/tree/e7f903191681ab14c72e7529be07697e05b2d7ba/.github/workflows)。
