# nano-verl

面向学习者的单机同步分布式 GRPO 项目，使用 Ray 管理计算进程、PyTorch DDP 同步梯度。
当前仓库包含作业二之前的实现；小组正按已提交的作业二及老师反馈完成设计对齐。

## 开始工作

1. 阅读 [作业二基线](docs/requirements/assignment2-baseline.md) 和 [接口契约](docs/requirements/contracts.md)。
2. 从 [任务总表](docs/roadmap.md) 领取分配给自己的 ready Issue。
3. 阅读 [CONTRIBUTING.md](CONTRIBUTING.md)；使用 Agent 时同时阅读 [AGENTS.md](AGENTS.md)。

```sh
make setup
make check
make agent-brief ISSUE=任务编号
python3 scripts/branch.py start feat/任务编号-简述
```

环境为 Linux、Python 3.11/3.12、uv 0.12.5。普通检查使用锁定的 CPU 依赖，不下载模型、不访问服务器。
任务分支从 dev 开始，只合入 dev；发布为 dev → main。自查和必需 CI 通过后可合并；按用户要求不再强制等待他人批准。

## 当前基础与待实现目标

| 领域 | 已有基础 | 作业二对齐目标 |
| --- | --- | --- |
| 计算 | Tiny GRU、本地 HF 模型、GRPO、Ray/DDP | 完整组边界、身份令牌、全组持久提交与实测数值证据 |
| 记录 | JSONL 指标/样本/事件 | Attempt 历史保留、当前谱系索引、Token 级解释、共用 trace |
| 恢复 | Rank 状态与 SHA256 清单 | 唯一检查点、目录同步、扫描发现、UC10与确认恢复 |
| 生命周期 | 基本停止和异常处理 | 独立 Supervisor、归属清理与超时、清理失败禁止重启 |
| 交互 | 本地 CLI 与四视图 Web | 真实样本追踪、历史/缺口/断连、恢复预检、derive |
| 交付 | 包构建与部分测试 | 分层 CI、故障/性能/学习者验收、完整证据和演示 |

当前测试通过只说明其覆盖的已有行为，不能替代 [作业二验收矩阵](docs/requirements/traceability.md)。

## 本地检查与查看

```sh
make check
uv run --no-sync nano-verl --help
uv run --no-sync nano-verl serve --root runs --port 8765
```

Web 默认监听 127.0.0.1，生产页面只读取真实记录，不注入演示曲线。
真实 Ray CPU 集成需显式 `make integration`；GPU 验收和服务器使用另行获得用户授权。
模型从固定本地目录加载，默认禁止网络下载与远程自定义代码。

## 开发资料

- [四人分工、可立即开始任务与依赖](docs/roadmap.md)
- [环境与首次启用](docs/development.md)
- [协作状态和自动化](docs/workflow.md)
- [Agent 工作流程](docs/agents.md)
- [测试层级与证据要求](docs/testing.md)
- [交付与发布](docs/releasing.md)
- [cloudlet 调研与适配依据](docs/cloudlet-audit.md)
- [旧控制台使用说明](docs/console.md)（其中未升级的行为以任务计划为准）

## 参考与许可

设计参考 [verl](https://github.com/verl-project/verl)、[HybridFlow](https://verl.readthedocs.io/en/latest/hybrid_flow.html) 和 [GRPO / DeepSeekMath](https://arxiv.org/html/2402.03300)。
代码保留 MIT 许可。模型、数据和依赖遵循各自许可；不将已有算法与框架思想作为原创成果。
