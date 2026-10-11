# 协作规范

本项目遵守 **从 dev 开发、先合入 dev、再由 dev 发布到 main** 的流程。
`main` 保存发布版本，`dev` 保存集成版本；仓库最初的空提交和两个长期分支建立完成后，不直接在这两个分支提交代码。

## 1. 分支规则

| 操作 | 规则 |
| --- | --- |
| 新建功能、修复、文档、维护分支 | 必须从最新 `dev` 开始 |
| 功能分支提交 PR | 目标只能是 `dev` |
| 发布提交 PR | 同仓库 `dev → main` |
| 更新落后的功能分支 | `rebase origin/dev`，不把 `dev` 或其他分支 merge 进功能分支 |
| 功能分支直接合入 `main` | 禁止 |
| 直接提交/推送 `main`、`dev`，删除或强推它们 | 禁止 |

日常分支使用 `feat/`、`fix/`、`docs/`、`test/`、`refactor/`、`perf/`、`chore/`、`build/`、`ci/` 前缀，例如 `feat/worker-group`。Dependabot 使用 `dependabot/` 前缀，并以 `dev` 为基线和目标。

```bash
# 一次性准备：独立 uv 环境，CPU 依赖；不修改其他人的环境。
uv sync --locked --extra cpu --group dev
sh scripts/install_hooks.sh

# 工具会检查干净工作区、fetch dev、快进本地 dev，并从 dev 创建分支。
python3 scripts/branch.py start feat/worker-group

# 完成修改后检查；提交前 hooks 还会检查分支和 Ruff。
uv run --no-sync ruff check .
uv run --no-sync ruff format --check .
git add <明确选择的文件>
git commit -m "feat: add ordered worker dispatch"
git push -u origin feat/worker-group
gh pr create --base dev --head feat/worker-group
```

没有网络时可显式使用 `start ... --offline`，它只读取缓存的 `origin/dev`；提交 PR 前仍须更新基线。工具会拒绝覆盖领先或分叉的本地 `dev`，请先检查原因，不要通过 reset 丢弃他人工作。

如果 `dev` 在另一个 worktree 中使用，先在该 worktree 更新 `dev`，再执行 `git worktree add -b feat/name <新目录> dev`；明确传入 `dev`，不要从当前功能分支创建子分支。多个 agent 使用独立工作分支和 worktree，约定文件归属，避免互相覆盖。

PR 合并前若 `dev` 已更新：

```bash
git fetch origin
git rebase origin/dev
# 只更新自己的功能分支；不强推 main/dev。
git push --force-with-lease
```

使用 GitHub 的 **Create a merge commit** 合并 PR，保留分支历史；特别是 `dev → main` 不使用 squash/rebase merge。发布后 `dev` 继续前进，不反向把 `main` 合入 `dev`。关闭的功能分支不复用，下一个任务重新从 `dev` 创建。

## 2. 哪些规则由哪里执行

| 层级 | 能检查的内容 | 边界 |
| --- | --- | --- |
| `scripts/branch.py` | 从当前 `dev` tip 创建分支，记录本地起点 | 手动 Git 命令可以绕过；本地 Git config 可修改 |
| commit/merge/push hooks | 阻止直接提交/推送长期分支；检查本地合并源；提交前 lint/format | hooks 不随 clone 自动启用，且可被跳过；fast-forward merge 不触发 pre-merge-commit |
| PR 的 Branch policy 检查 | `topic → dev → main` 路径、同仓库、功能分支包含 PR 当前 dev 基线、发布延续已发布 dev 历史 | Git 不记录历史上的“从哪个分支执行创建命令”；共享同一 commit 的分支无法区分来源 |
| GitHub branch protection/ruleset | 阻止绕过 PR、要求审查和检查、禁止强推/删除 | 必须在远端配置；私有仓库是否可用取决于账户套餐 |

**检查通过不证明分支最初一定从 dev 创建。** 协作规范要求使用 helper，评审检查来源；服务器上的保护才负责禁止直接更新。不要把仓库里有 YAML 文件描述为“已经开启保护”。

`pre-push` 默认拒绝任何以 `main`/`dev` 为目标的本地推送，包括本地合并后的推送；正常路径是推送功能分支后合并 GitHub PR。维护人员若进行已授权的初始导入或灾难恢复，应记录过程与 SHA，并仅对必要命令显式禁用 hooks；这不是日常提交方式。脚本没有可在普通命令中静默启用的全局绕过开关。

管理员应为 `main` 和 `dev` 配置：

1. Require a pull request before merging；团队成员到齐后要求至少一名非作者审批，过期审批失效。
2. Require status checks：`Branch policy`、`Quality (Python 3.11)`、`Quality (Python 3.12)`、`Build package`。`dev` 开启合并前更新基线；`main` 不开启 GitHub 的 strict up-to-date，因为发布 merge commit 只在 main 上，不能因此要求反向 main → dev。发布历史连续性由 Branch policy 检查。
3. 禁止 force push、deletion，并让规则适用于管理员；保留 merge commits，不强制 linear history。
4. 工作流、hooks、分支检查器改动需重点审查。PR 工作流来自可修改的仓库内容；仅靠同一 PR 的可修改脚本不能抵抗恶意更改。可用时以组织 ruleset 指定受保护的 required workflow，并为治理文件配置有权限的 CODEOWNER。
5. 仓库默认分支推荐 `main`。创建功能 PR 时显式填写 `--base dev`；不要接受网页默认目标。

GitHub Free 的私有仓库可能无法启用所需分支保护；届时必须将其说明为套餐限制，通过权限和人工评审遵守流程，不声称拥有服务端强制保证。依据：[GitHub protected branches](https://docs.github.com/en/repositories/configuring-branches-and-merges-in-your-repository/managing-protected-branches/about-protected-branches)、[Git hooks](https://git-scm.com/docs/githooks)。

## 3. 提交、设计与代码评审

- 提交采用 `type: 明确结果`，如 `fix: preserve sample order after collection`；每次变更可独立解释和回退。
- 需求关联 issue；重要决策记录动机、约束、备选方案、取舍和验证方式，避免只列出使用的技术。
- 新增公共配置、接口、状态转换或检查点格式时，同步相关文档和必要测试。
- 评审关注数据顺序、mask、参数版本、梯度归约、停止/恢复、失败传播；不能以“运行未报错”代替正确性证据。
- PR 描述写清实际运行的检查，不把预期效果或示意数据描述为实测结果。
- 不提交模型权重、训练数据、检查点、运行产物、访问令牌或个人服务器配置；给出配置/数据的小型示例即可。

## 4. CI、验证与发布

普通 PR、`main`/`dev` push 自动执行：分支规则、Ruff、分支/配置/HTTP 单元测试、wheel/sdist 打包。默认 CI 不运行训练、不访问 GPU，也不下载预训练模型。

`Manual CPU integration` 是独立的手动工作流，执行标记为 `integration` 的集成测试，在 GitHub 托管 CPU runner 上运行。开发者在适当环境中也可显式执行 `uv run --no-sync pytest -m integration -v`。不要把这个命令放进每次提交的 hook。

发布详见 [docs/releasing.md](docs/releasing.md)。CD 将 `main` 打包为 GitHub 的 draft release，发布由维护者手动触发和确认；不自动向 PyPI 上传，不向服务器部署训练作业。

## 5. Agentic Development

可以让 agent 分解任务、提出方案、实现代码、补充测试和辅助 review。人类成员负责选择设计、检查实现、批准合并，并记录关键决策依据。把 agent 的工作分成能评审的 PR，不把未经检查的整块生成结果直接合入长期分支。

当前用户明确要求不在 `NJU-A100` 上开展实验；不要 SSH 连接该机器，不要启动训练或下载模型来替用户验证。后续实验以用户新的明确指令为准。环境管理使用项目自己的 uv 环境，不修改其他人的 Conda 环境。
