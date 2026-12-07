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

## 部分提交、存储与恢复故障矩阵

在已执行 `make setup` 的 Linux 仓库根目录运行：

```sh
mkdir -p .local/test-results
PYTHONHASHSEED=42 uv run --no-sync pytest -q tests/test_fault_update.py tests/test_fault_storage.py \
  --junitxml=.local/test-results/fault-storage.xml
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 CUDA_VISIBLE_DEVICES='' RAY_USAGE_STATS_ENABLED=0 \
  RAY_ENABLE_UV_RUN_RUNTIME_ENV=0 OMP_NUM_THREADS=1 uv run --no-sync pytest -q \
  tests/test_lifecycle.py::test_real_training_rolls_back_to_c5_without_deleting_a0_step6 \
  tests/test_lifecycle.py::test_partial_save_preserves_c5_while_control_publishes_c6 \
  --junitxml=.local/test-results/fault-recovery.xml
```

| 用例 | 故障和对照 | 核查结果 |
| --- | --- | --- |
| F03 | 两个本地 CPU SGD 更新，对照两份有效 ACK；故障组在 Rank 1 更新之后抛错，再送入迟到和重复 ACK | 重新打开日志，对照只提交一次第 6 步；故障组保留失败诊断且只提交到第 5 步 |
| F04 | 完整 C6 对照；写完 Rank 0 中断，发布清单时注入 ENOSPC/EACCES，或已发布后 latest 写入报错 | 重开目录并按 ID 验证 C5/C6；发布前拒绝 C6，发布后能扫描发现 C6 且重试不会重写分片 |
| F05 | 每例从完整 C5、C6 开始，单独删除优化器、等长篡改模型，或只改变 world_size、代码摘要、数据摘要、目标步 | 损坏检查给出具体文件；不兼容检查给出具体字段。完整 C6 通过预检，返回 `replay_from=7` |
| F04 / F08 真实 CPU | 两个 Ray Actor / Gloo；第 6 步部分保存，或 A0/7 收到错误 Attempt 的回执；相同配置和种子的独立 Run 作无注入对照 | 区分已提交步与可恢复步；从 C5 重做 6 直至 15，在隔离原 Run 后读取 ZIP，核对当前轨迹、A0/6 和 A0/7 失败事件 |

JUnit 的 `fault_timing` 属性随故障用例保存。进程内保存和预检可观察注入与拒绝；真实训练的测试进程每 50 ms 轮询运行状态，并在核实登记进程退出后记录清理观察时间。子进程内的注入和终止请求时间留空。该组验证覆盖受控系统调用错误、真实文件重开和进程恢复；掉电后的目录 fsync 持久性仍需单独实验。

[实测记录目录](evidence/storage-faults/)保存 F03、F04、F05 的协议与文件结果，以及 F04、F08 的独立双 Rank CPU 结果。各记录含测试提交、具体命令和计时所属用例；CPU 记录另含本次故障及对照的 Attempt 身份。

```sh
uv run --no-sync python -m nano_verl.evidence docs/evidence/storage-faults/*.json
```


## 运行时故障与停止验收

在已执行 `make setup` 的 Linux 仓库根目录运行以下检查。使用双 CPU Rank、内置 Tiny GRU 和种子 42，所有 Run 目录和 Ray 命名空间均由测试创建。

```sh
mkdir -p .local/test-results
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 CUDA_VISIBLE_DEVICES='' RAY_USAGE_STATS_ENABLED=0 \
  RAY_ENABLE_UV_RUN_RUNTIME_ENV=0 OMP_NUM_THREADS=1 uv run --no-sync pytest -q \
  tests/test_fault_runtime.py --junitxml=.local/test-results/fault-runtime.xml
```

- F01 在本次 Attempt 创建并登记 Rank 0 后注入 Rank 1 创建错误。用 GCS 查询 Rank 0 Actor 和 placement group 的清理终态。在同一共享 Ray 实例上运行无故障对照，核对独立命名空间中的 Actor 仍能应答。
- F02 分别终止真实 Rank 1，并在真实 Rank 1 更新时停滞。停滞用例设置阶段时限 7 秒、DDP 时限 60 秒，保持默认 2 秒心跳。观察心跳继续推进，用户 Stop 及时确认，随后阶段超时令 Run 失败，且该 Step 未提交。
- F06 分别在首次 rollout 后退出 Controller，以及在正常清理前登记一个受控的身份不匹配条目。核对独立 watcher 清理已登记的真实资源，身份不明的用例保留占用并拒绝新启动及恢复。
- 正常 Stop 检查停止确认与安全边界保存。独立进程接收 SIGTERM 后继续运行，用真实 SIGKILL 和 watcher 的发送记录核对默认 5 秒升级宽限。单步无故障对照核对两份不同 Rank 的回执与完整提交。

JUnit 的 `fault_timing` 由一个 pytest 进程用 `monotonic_ns` 每 25 ms 观察，记录第一次看到的边界。同一轮读到两项状态时，两项观察时间可能相同。清理才暴露的身份不匹配没有故障专属的终止请求，该项保留 null。独立的 `runtime_result` 和 `termination` 属性记录 Run/Attempt、阶段、Rank、故障原因、资源查询与 watcher 自身时钟。验收不跨观察者计算时间差。阶段停滞验证实际执行 7 秒配置，正式默认值仍为 300 秒。


[实测记录目录](evidence/runtime-faults/)保存 7 份已校验的证据，涵盖 F01、F02、F06、正常 Stop 和升级宽限。阶段停滞用例记录实际检测原因，更新阶段仍观察到连续心跳。独立 watcher 的健康心跳组件用例也通过。

```sh
uv run --no-sync python -m nano_verl.evidence docs/evidence/runtime-faults/*.json
```

## 界面性能与目标用户验收

#54 提供[HTTP/Chromium/追踪开销工具](interface-acceptance.md)，从干净源码提交执行并输出同 schema 证据；合成性能记录不作为训练历史。`tests/test_acceptance_tools.py` 包含阈值、夹具和真实 HTTP 服务器检查。证据 schema 接受基线已有的 NFR 标识（U01–04、C01–02、R01–05、P01–02、S01–02），不扩展未知验收编号。

#25 的至少 10 位非开发用户研究按负责人 2026-12-07 要求本轮暂缓；[规程](usability-study.md)保留供后续补测，不作为当前阻塞。空白、pilot 或不足人数的记录不得判为通过；代理和单元测试数据不能充当真实受试者。
