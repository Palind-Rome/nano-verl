# 开发环境与开工

## 第一次

```sh
git clone git@github.com:Palind-Rome/nano-verl.git
cd nano-verl
make setup
make check
gh auth status
```

需要 Linux、Python 3.11/3.12、uv 0.12.5、Git、Make。普通开发不需要 GPU、模型权重或服务器账号。
`make setup` 按 `uv.lock` 安装 CPU extra 和开发组，设置仓库局部 `core.hooksPath=.githooks`。
第一次安装需要下载依赖；首次 make check 还会下载并校验 actionlint 1.7.12（也可设置 ACTIONLINT_BIN 使用已安装版本）。网络失败应报告原始错误，不删除锁文件换版本。

## 每次开工

查看 [任务总表](roadmap.md)，以 GitHub Issue 当前状态为准。
先生成 brief，再从 dev 开分支；上一个任务分支不复用。

```sh
make agent-brief ISSUE=7
python3 scripts/branch.py start feat/7-task
```

helper 检查干净工作区，fetch 并快进 dev；本地 dev 分叉时拒绝覆盖。
`--offline` 只使用已有 origin/dev，提交 PR 前仍须核对远端。
用 `git config --get core.hooksPath` 核实 hooks 已启用；clone 不会自动安装 hooks。

## 并行工作

每人维护自己的 checkout；多个 Agent 会话使用独立任务目录并遵循工具对 worktree 的要求。
模块由任务中的负责人修改；接口消费者按 [契约](requirements/contracts.md) 编写，不复制未合并分支的代码。
改变契约时同步 Issue 和文档，让受影响成员参与审查。

## 首次启用

治理 PR 按当前策略在自查和 CI 通过后合入 dev，随后按 [启用任务](roadmap.md) 提交 `dev → main` 治理发布 PR。
Issues 事件、workflow_run 和手动工作流入口需要 YAML 已存在于默认分支 main。文件在任务分支上不等于已经启用。
首次治理 Issue 在自动化启用前不会自动关闭；合并后执行 `make task-finish PR=实际编号`。
标签可用 `make repo-sync` 重放。原有四项必需检查名称保留，Branch policy 内增加元数据验证。
