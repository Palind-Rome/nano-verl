# 交付与发布

## 日常 CI

保留远端已经要求的 Branch policy、Quality (Python 3.11)、Quality (Python 3.12)、Build package 四个检查名。
Branch policy 包含原分支路径/历史检查和新增实时 Issue/PR 元数据检查。独立 PR policy 提供同样的元数据反馈。
质量作业运行静态/治理检查；纯 Markdown PR 可跳过 CPU 行为测试，其余路径默认执行。打包始终执行；CI 汇总检查所有必需作业实际成功。
普通 CI 不启动训练、不下载模型、不使用 GPU。真实 CPU 集成通过手动工作流执行；影响训练和恢复的 PR 必须附同一 head 的运行证据。

## 首次启用

治理 PR 在自查和 CI 通过后合入 dev，再通过独立的 dev → main PR 将工作流放入默认分支。
Issues/workflow_run/手动入口仅在默认分支具备 YAML 后生效；启用前用本地 make agent-brief、make task-ready、make task-finish 执行相同逻辑。
这是治理配置的启用，不表示产品达到期末验收。
Agent 不直接推送受保护分支，不绕过 CI；用户已将强制批准数设置为 0。

## 产品版本

1. 完成 [验收矩阵](requirements/traceability.md) 中 Must 证据。后续 Part III 发布后核对差异。
2. 建工程 Issue，任务分支更新 pyproject.toml、uv.lock、安装/演示说明和证据索引，PR 合入 dev。
3. 建发布 Issue；从同仓库 dev 向 main 创建 PR，使用相同任务元数据规则，自查与 CI 通过后 merge commit。
4. 维护者在 main 手动运行 Release package，输入与项目版本一致的新标签，例如 v0.1.0。
5. 流程验证 main、标签未存在、版本匹配；对该提交执行完整普通 CI 和真实 CPU 集成。
6. Delivery 下载同次运行的制品，校验 SHA256SUMS，创建绑定该提交的草稿 GitHub Release。
7. 维护者检查制品、验收证据和安装结果后决定是否正式发布。流程不推 PyPI、不连接服务器。

不复用标签，不覆盖已有发布。每个制品含 build-manifest.json 的 source_commit，wheel 包含 CLI 和 Web 静态资源。
发布失败保留日志，修复后重新评审；不以跳过检查来生成版本。

## 本地打包

```sh
make build
cd dist
sha256sum --check SHA256SUMS
```

构建目录若含其他版本会明确报错，先确认旧制品用途后另行归档。发布工作流使用全新 checkout。
使用[安装与 CPU 演示](delivery-preparation.md) 分别从 wheel 和 sdist 建立新环境，验证 CLI、静态资源及真实 Tiny CPU 工作流。

## 权限与状态

CI 只读，Issue coordination 仅写 Issue 元数据，Delivery 才有 contents 写权限。
不需要模型服务密钥或 SSH 密钥。所有外部 Actions 固定完整 commit，由 Dependabot 每周提更新并走同样审查。
远端保护实际状态及手动确认方法见 [协作流程](workflow.md)。未实际合并的 PR 不描述为已经生效；当前不要求真人审批。
