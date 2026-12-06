# 参与贡献

以 [作业二基线](docs/requirements/assignment2-baseline.md) 为目标，先修复旧实现与提交设计的差异。
所有开发工作通过 Issue 说明范围、依赖、负责人、评审人和验收条件。

## 准备环境

Linux（Windows 使用 WSL2）、Python 3.11/3.12、uv 0.12.5、Git、Make；GitHub 操作需要已登录的 gh。

```sh
git clone git@github.com:Palind-Rome/nano-verl.git
cd nano-verl
make setup
make check
```

`make setup` 安装 CPU 开发依赖并启用本地 hooks，不下载模型或启动训练。
`make check` 是普通开发检查，不包含真实 Ray 训练集成或 GPU 实验。
环境和首次启用步骤见 [开发说明](docs/development.md)。

## 领取任务

从 [任务总表](docs/roadmap.md) 选择分配给自己的 Issue。
任务需要一个 type、至少一个 area、一个 priority、一个 status 和一位负责人。
`status:ready` 才可实施；`status:blocked` 的依赖和解除条件必须明确。
Agent 任务需要 `agent:ready`，执行 `make agent-brief ISSUE=编号` 获取经过检查的真实任务资料。
开工时改为 `status:in-progress`。不要把未满足依赖的任务标成 ready。

## 分支与提交

保留既有路径：任务分支 → dev → main。每个分支只处理一个 Issue。

```sh
python3 scripts/branch.py start feat/编号-简述
# 开发，然后运行对应检查
make check
git add <明确选择的文件>
git commit -m "feat(storage): preserve attempt history"
git push -u origin feat/编号-简述
gh pr create --base dev --head feat/编号-简述 --body-file /tmp/pr-body.md
```

也可用 `fix/`、`test/`、`docs/`、`chore/`、`ci/`、`refactor/`、`build/`、`perf/`。
从最新 dev 开分支，更新分支用 `git rebase origin/dev`；只对自己的分支使用 `--force-with-lease`。
不直接提交或推送长期分支，不合并其他任务分支。合并 PR 使用 merge commit。
提交与 PR 标题遵守 Conventional Commits，标题最多 100 字符，不使用 skip-ci。

## 验证与 PR

遵循 [测试说明](docs/testing.md)。涉及 Ray/模型/训练控制的更改还需同一提交的 CPU 集成证据；GPU 验收另行授权。
复制 [PR 模板](.github/pull_request_template.md)，填写实际命令、结果、风险、未验证事项。
正文单独一行 `Closes #编号`；PR 与 Issue 负责人、type、area 一致。
Agent 辅助的 PR 添加 `agent:assisted` 并填写 Agent 记录，关联 Issue 必须有 `agent:ready`。
PR 必须通过分支/元数据、两个 Python 版本的质量检查和打包检查。按用户 2026-12-06 指令，不再要求其他成员批准后才能合并；审查保留为可选反馈。
依赖更新也需要关联工程任务；不要关闭检查来迁就机器人 PR。

## 合并与完成

负责人或代理自查、验证通过后合入 dev。GitHub 原生关闭关键词只作用于默认分支 main；本项目在 dev 合并后的 CI 成功后检查合并与 CI 证据并关闭任务。
首次启用前或自动化失败时，由成员执行 `make task-finish PR=编号`，它会核对实际合并与成功的 CI。
前置任务关闭后，负责人检查集成状态，再执行 `make task-ready ISSUE=编号`。
发布通过独立的 `dev → main` PR。发布和首次启用见 [交付说明](docs/releasing.md)。

## 进一步阅读

- [协作状态和自动化](docs/workflow.md)
- [Agent 任务和人工审查](docs/agents.md)
- [四人分工与依赖](docs/roadmap.md)
- [cloudlet 调研及适配](docs/cloudlet-audit.md)
