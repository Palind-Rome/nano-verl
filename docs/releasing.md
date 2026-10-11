# 发布与工作流

## 持续集成

`.github/workflows/ci.yml` 在 PR 和 `main`/`dev` push 时运行，默认权限为 `contents: read`。各任务有超时限制，相同 PR 的旧 CI 会被新提交取消。

| Job | 内容 |
| --- | --- |
| Branch policy | PR 仅允许 `topic → dev`、同仓库 `dev → main`，并检查基线继承 |
| Quality (Python 3.11 / 3.12) | 按锁文件安装 CPU 依赖，Ruff lint/format，Git 规则、配置和 Web API 的非训练测试 |
| Build package | 构建 wheel/sdist，保存 GitHub artifact 14 天 |

CI 中启用 Hugging Face/Transformers 离线模式，并隐藏 CUDA 设备；它不运行训练或访问私有计算服务器。缓存仅用于依赖，不缓存凭证与训练产物。

`.github/workflows/integration.yml` 仅支持手动 `workflow_dispatch`，在 GitHub 托管 CPU runner 执行 integration 测试。它不会由代码推送或 PR 自动启动。

Actions 使用明确版本或完整 commit SHA，由 Dependabot 按月提出指向 `dev` 的更新 PR。保留最小权限，不使用 `pull_request_target` 执行 PR 提供的代码。

## 从 dev 发布

1. 从 dev 创建维护分支，更新 `pyproject.toml` 版本与相关发布说明，PR 合入 dev。
2. 创建 `dev → main` PR，检查 CI 与变更内容，使用 **merge commit** 合并；不得让功能分支直接进入 main。
3. 在 Actions → **Release package** 中选择 `main`，手动填写与项目版本完全一致的 tag（例如 `v0.1.0`）。工作流不接受从功能分支发布，也不复用已有 tag。
4. 构建任务重新检查静态规则、非训练测试并打包。仅之后的发布任务获得 `contents: write` 权限，它下载构建产物，创建指向本次 main commit 的 tag 和 **draft GitHub release**。
5. 维护者在 Releases 页面核对版本、SHA、变更说明与附件，然后发布 draft。需要发布到 PyPI 时另行设计 trusted publishing；当前工作流没有 PyPI 凭证或上传步骤。

用 CLI 触发示例（须已合并到 main）：

```bash
gh workflow run release.yml --ref main -f tag=v0.1.0
```

CD 的交付物是可安装的 Python wheel/sdist，不自动连接服务器或启动训练。团队以后如果需要部署常驻控制台，应另写包含目标环境、鉴权、回退和审批方式的设计决策。

## 故障与修复

- CI 失败：在从 dev 新建的修复分支处理，按正常 PR 流程集成。不要直接向 main 修补。
- 草稿附件或说明不正确：先保留问题证据，再删除错误草稿；已创建 tag 不覆盖或重用，修复后使用下一个版本。
- 已发布版本存在缺陷：提交修复，经 dev → main 发布补丁版本；旧版本保留可追溯历史。应用可临时安装之前的已知版本，训练检查点是否兼容由检查点格式与文档决定。
- Action 的 `Branch policy` 是 PR 检查，不是 push 防火墙。必须按 [协作规范](../contribution.md) 启用远端分支保护，确认私有仓库套餐支持；普通 CI 在 push 后失败不能撤销已经发生的推送。

参考：[uv in GitHub Actions](https://docs.astral.sh/uv/guides/integration/github/)、[GITHUB_TOKEN 最小权限](https://docs.github.com/en/actions/tutorials/authenticate-with-github_token)、[GitHub 分支保护](https://docs.github.com/en/repositories/configuring-branches-and-merges-in-your-repository/managing-protected-branches/about-protected-branches)。
