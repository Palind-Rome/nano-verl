# nano-verl

面向学习者的单机同步分布式 GRPO 项目，使用 Ray 管理计算进程、PyTorch DDP 同步梯度。
已接入作业二的身份令牌、完整组计算、追加式 Attempt 历史、独立监督和确认恢复；界面与最终验收继续按老师反馈推进。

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

## 当前实现与验收边界

- 完整组计算、Token/mask/old_logprob 记录、全 Rank ACK 和持久 Step 提交。
- 独立 Controller/Supervisor/RayHost，归属校验、阶段超时和确认清理。
- 全 Rank 模型/优化器/RNG 检查点，预检后显式确认恢复，新 Attempt 保留旧历史。
- Web/CLI 共用应用服务；按身份查询记录、固定快照导出和派生配置草稿。

真实 CPU 测试覆盖训练、停止、故障清理、历史重做与数值重放。完整样本交互、故障证据、查询性能、真实双 GPU/NCCL 与学习者验收继续分别记录；CPU 测试不替代这些验收。参见 [追溯矩阵](docs/requirements/traceability.md)。

## 本地检查与查看

```sh
make check
uv run --no-sync nano-verl --help
uv run --no-sync nano-verl serve --root runs --port 8765
```

Web 默认监听 127.0.0.1，生产页面只读取真实记录，不注入演示曲线。
真实 Ray CPU 集成需显式 `make integration`；GPU 验收和服务器使用另行获得用户授权。
模型从固定本地目录加载，默认禁止网络下载与远程自定义代码。

### 复现作业二的协议演算（CPU）

在 Linux / WSL2 执行 `make setup` 后运行以下命令。三组固定输入分别检查 A1 从 v5 收到 36 种回执顺序、C6 的 6 个发布或损坏边界，以及两个 Rank 各有 2 和 6 个有效 Token 时的归一化。

```sh
uv run --no-sync pytest -q \
  tests/test_protocol.py::test_assignment_two_36_receipt_orders \
  tests/test_checkpoint_store.py::test_assignment_two_checkpoint_boundaries \
  tests/test_assignment2_protocol.py::test_assignment_two_token_normalization
uv run --no-sync pytest -q tests/test_validate_cli.py tests/test_fault_catalog.py tests/test_evidence.py
```

预期仅在本步两个 Rank 均成功且记录落盘后提交 v6。按边界顺序，从磁盘重新发现的步号为 `[5, 5, 5, 5, 6, 5]`。Token 全局均值与 W/M 缩放结果均为 2.5，直接平均两个局部均值得到 2.0。CLI 测试另覆盖有效输入和 JSONL 后段非法行的拒绝路径。

[F01–F08 用例目录](docs/evidence/fault-cases.json)给出注入位置、对照和预期结果。计时和结果按[证据格式](docs/testing.md#证据格式)记录。用下列命令校验上述 43 项的[协议实测记录](docs/evidence/assignment2-protocol.json)。

```sh
uv run --no-sync python -m nano_verl.evidence docs/evidence/assignment2-protocol.json
```

## 导出与派生

导出绑定一个固定记录截点，包含 Attempt 历史、失败诊断、样本、指标、事件、检查点清单和来源信息。归档不包含权重、凭据或本地绝对路径。

```sh
nano-verl export --run-dir runs/example --destination /tmp/example.zip
nano-verl trace --archive /tmp/example.zip --kind samples --attempt A0 --step 6 --json
nano-verl trace --archive /tmp/example.zip --kind checkpoints --json
nano-verl derive --run-dir runs/example --changes '{"reward_rule": "exact_match"}' --description "比较奖励规则" --destination /tmp/variant.json
nano-verl train --config /tmp/variant.json --output runs
```

`derive` 只生成新配置草稿并记录基线 Run、字段差异和说明，原 Run 保持不变。奖励、算法或模型变化通过新配置启动独立 Run，恢复入口拒绝这类变化。

## 开发资料

- [四人分工、可立即开始任务与依赖](docs/roadmap.md)
- [环境与首次启用](docs/development.md)
- [协作状态和自动化](docs/workflow.md)
- [Agent 工作流程](docs/agents.md)
- [测试层级与证据要求](docs/testing.md)
- [交付与发布](docs/releasing.md)
- [cloudlet 调研与适配依据](docs/cloudlet-audit.md)
- [运行、查询与确认恢复命令](docs/controller.md)
- [控制台说明](docs/console.md)（详细样本交互仍在对齐中）

## 参考与许可

设计参考 [verl](https://github.com/verl-project/verl)、[HybridFlow](https://verl.readthedocs.io/en/latest/hybrid_flow.html) 和 [GRPO / DeepSeekMath](https://arxiv.org/html/2402.03300)。
代码保留 MIT 许可。模型、数据和依赖遵循各自许可；不将已有算法与框架思想作为原创成果。

## 界面验收工具

[HTTP/浏览器性能与断连检查](docs/interface-acceptance.md)提供可重复本机命令；[目标用户测试规程](docs/usability-study.md)提供匿名记录与判定工具。自动化验收和真实用户结果分别记录，不以自动化通过代替至少 10 位用户的实测。

负责人已要求本轮暂缓真人用户测试，记录为未实测；当前继续推进自动化验收，双 GPU 验收仍等待资源。
