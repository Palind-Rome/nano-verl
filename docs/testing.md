# 验证与证据

## 立即可用的命令

| 命令 | 实际覆盖 | 不代表 |
| --- | --- | --- |
| make lint | Ruff 代码与格式 | 运行正确 |
| make governance | JSON/YAML、固定 Actions、文档链接、分支/协作策略测试 | 远端保护已启用 |
| make workflows | 固定版本 actionlint 的工作流语法与表达式 | 实际 GitHub 运行成功 |
| make test | 非 integration 测试，加现有算法/数据纯 CPU 用例 | 真实 Ray 生命周期或 GPU 一致性 |
| make build | wheel/sdist、静态资源、提交标识与 SHA256SUMS | 端到端训练成功 |
| make check | 上述五项 | 全部作业二要求完成 |
| make integration | 显式运行 integration 且非 gpu 的真实 CPU 集成 | NCCL、GPU 容差、用户学习效果 |

默认 HF_HUB_OFFLINE/TRANSFORMERS_OFFLINE，CUDA_VISIBLE_DEVICES 为空。数值测试只有固定张量计算，不下载模型。
tests/test_algorithms.py 和 test_data.py 旧有 integration 标记较宽，因此 make test 显式执行它们；没有把真实模型与 Ray 训练放进提交 hook。
`tests/test_web.py` 使用真实 HTTP 和记录文件；标记 integration 的用例还启动真实训练，验证停止、预检、确认与重新连接。`tests/test_lifecycle.py` 验证新 Attempt 恢复谱系及独立清理；`tests/test_distributed.py` 验证固定非零优势批次的更新和真实状态重放。旧删除历史测试已被保留旧 Attempt 的断言替换。
`tests/test_storage.py` 验证固定快照导出与旧数据只读归档。

## PR 选择检查

治理/文档执行 make check。改动 workers、models、trainer、存储恢复或进程控制时，还需同一 head SHA 的 make integration 或手动 Actions 链接。
阶段性纯模块任务可先提供纯逻辑/真实文件证据，说明未接入部分；集成验收由依赖任务负责，不提前宣布完成。
所有 GPU 操作需要单独授权。CPU Gloo 结果不能写成双 GPU NCCL 结果。

## 作业二验收

详细任务及 [追溯矩阵](requirements/traceability.md) 是依据。必须保留：

- AC03：真实双卡至少 10 步，记录 DDP 和版本推进。
- AC04：同初始权重/优化器、固定已生成批次、FP32、关闭 dropout，逐元素比较 loss、梯度、参数，绝对误差不超过 `1e-5 + 1e-4 * abs(reference)`。
- F01–F08：注入来源、种子、阶段、运行身份、预期及实测；区分进程退出、心跳正常但阶段超时、保存中断。
- 进程故障 10 秒内检测、再 2 秒内发终止，先等 5 秒，30 秒内确认退出或明确清理失败；初始化/阶段/保存默认 120/300/120 秒。
- Stop 2 秒内确认 Stopping；清理未确认不得启动或恢复。恢复重做第 6 步时仍保留 A0/6。
- 100 Run × 1000 Step 的分页查询 P95 ≤ 2 秒。记录测量机器、请求数、预热与计时范围。
- 至少 10 位非开发目标用户，至少 90% 在环境就绪后 10 分钟进入首个 Step；样本解释任务 15 分钟内完成。实测需另行组织，不编造受试者结果。

## 证据格式

每份证据记录提交 SHA、uv.lock 摘要、Python/依赖、硬件、模型/数据本地摘要、种子、完整命令、退出码、开始/结束时间、Run/Attempt、AC/F 编号、实际结果与限制。
JUnit 放 `.local/test-results/`，大型日志和权重不进 Git；PR 提供可访问的制品链接与摘要。[执行记录 schema](../src/nano_verl/evidence/evidence.schema.json) 与 [F01–F08 用例目录](evidence/fault-cases.json)分别描述实际观察和试验设计。旧版探索性证据保留原格式。
合成协议、微型 CPU、真实 GPU、查询性能、用户研究分别标记 evidence_kind，不能互相替代。
没有执行的条目保留 pending/blocked；不得将跳过测试计为通过。

每个 JSON 文件记录一种 `evidence_kind`，取值为 `protocol`、`cpu-integration`、`gpu`、`performance` 或 `usability`。同一个 AC 可以关联多份记录。协议演算使用受控消息、文件及张量；真实进程清理、断电后的文件持久性和双卡数值各需独立实测。

下面在仓库根目录验证一份待执行的双卡验收计划。删去 `result` 再执行同一命令，应得到字段错误与非零退出码。

```sh
mkdir -p .local
echo '{"schema_version":1,"evidence_kind":"gpu","status":"pending","criteria":["AC03"],"result":"待取得双卡资源并运行 10 步"}' > .local/pending.json
uv run --no-sync python -m nano_verl.evidence .local/pending.json
```

已运行的用例填写 `execution` 和实际结果。故障时间使用同一观察进程的 `monotonic_ns`，依次记录注入、检出、请求终止、确认清理或报告清理失败。没有观察到的边界填 null 并注明原因，不能用其他进程的时钟补齐或把耗时记为零。保留命令失败的原始退出码；校验命令的成功只说明记录格式有效。
