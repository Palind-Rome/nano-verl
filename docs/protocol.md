# 版本与提交协议

Issue [#8](https://github.com/Palind-Rome/nano-verl/issues/8) 的独立实现位于 `src/nano_verl/protocol.py`。
它只依赖 Python 标准库，当前未替换 Trainer/TrainingWorker 的生产调用链；真实接入由 #15 完成。

## 数据与入口

| API | 作用 |
| --- | --- |
| RequestToken | 不可变 Run/Attempt/Step/采样版本/request_id，强制 v=s−1 |
| UpdateAck | 不可变 Rank 回执，绑定完整令牌和候选版本；成功不能带错误，失败必须说明原因 |
| WorkerUpdateGuard.validate_rollout | 验证运行身份、当前本地版本、没有未完成或失败更新 |
| WorkerUpdateGuard.execute_update | 在副作用前验证并占用请求，成功返回原操作结果和绑定 Rank 的 ACK |
| StepCommit.receive | 全组收集、按 Rank 去重、隔离失效消息，并返回供调用者记录的判定 |
| StepCommit.commit | 通过持久写入函数提交记录，成功后才推进已提交版本 |
| StepCommit.next_token | 只有已提交状态才能取得下一 Step 的合法令牌 |
| StepCommit.abort | 超时或外部故障将本 Attempt 标为失败，阻止下一步 |

`RequestToken.from_dict` / `UpdateAck.from_dict` 严格校验字段与类型，不将字符串、浮点数或布尔值静默当作整数。
`to_dict` 返回独立的 JSON 兼容值。成功 ACK 的 candidate_version 必须由收集器核对为 step_num；失败 ACK 在无法确认参数状态时可为 null。
request_id 是一次逻辑调用的 ID，重发保留同值；采样和更新是不同调用，应使用不同 ID。Worker 在本 Attempt 内记录已接收的更新 request_id，不允许重用。

## Controller 提交边界

```mermaid
stateDiagram-v2
    [*] --> collecting
    collecting --> ready_to_commit: W 个不同 Rank 成功确认
    ready_to_commit --> persisting: 调用持久写入函数
    persisting --> committed: 写入函数成功返回
    collecting --> failed: 有效失败回执或超时
    ready_to_commit --> failed: 冲突回执或终止
    persisting --> failed: 写入异常或无法确认
    committed --> failed: 后续发现冲突或外部故障
```

完整 ACK 只改变准备状态，不改变 committed_version。持久写入函数抛错时，原始异常向上传播，版本保持原值，Attempt 失败；即使文件可能已经写入，也不自动重试或允许下一步。
重复调用已成功的 commit 返回同一版本，不再次写记录。后续矛盾 ACK 会停止该 Attempt，但不抹去已经持久提交的历史或降低已提交版本。
旧 Run/Attempt、错误 Step/request_id、未知 Rank 返回 IGNORED 和原因，调用者必须写诊断日志；合法的当前 Rank 失败或矛盾回执返回 FAILED。
截止时间和故障检测由 Controller/Supervisor 管理，本模块没有后台计时线程；超时后调用 abort。

写入函数接收不可变 StepCommitRecord。其 JSON 包含 schema_version=2、event=step_committed、完整 token、world_size、committed_version，以及按 Rank 排序的全部成功 acknowledgements。
#9 的 RecordStore / #15 的 Controller 须确保样本与指标及此提交记录的持久关系。函数只能在真实持久化成功后返回，不能吞掉写入错误。
Controller 应串行调用本对象；持久回调不得重入修改协议状态。协议对象不是磁盘日志或跨进程事务管理器。

## Worker 更新边界

execute_update 在调用实际更新函数前检查身份与版本，并登记请求；相同请求并发到达也只有一个能进入操作。
更新函数只有完全成功才可返回；失败必须抛出原始异常。失败可能已经改变参数，所以 guard 进入不可恢复的失败状态，不能再次执行更新或采样。
成功时本地版本先推进并产生 ACK；它不等于 Controller 已提交。下一次采样由 Controller 在持久提交后派发，不能只看 Worker 本地版本。
Guard 只提供内存内的请求保护。严禁为重试同一 Attempt 重建 Guard；恢复须用新 Attempt ID 和检查点版本重建全组。
当前 Ray 配置已使用 max_restarts=0、max_task_retries=0；本次不改变该配置。Actor 必须串行执行采样和更新，不能用一次入口校验代替整个操作的串行约束。

## 已验证与待接入

```sh
uv run --no-sync pytest tests/test_protocol.py -q
make check
```

确定性测试覆盖作业二的 36 种回执顺序，以及单 Rank、未知 Rank、错误令牌、冲突、超时、写入失败、写入后确认丢失和并发重复请求。
文件测试使用真实临时文件；更新副作用以真实文件计数验证，不伪装为模型训练。
真实 Ray/Gloo/NCCL、optimizer.step 的接入、进程崩溃恢复、持久存储协议和超时调度仍由 #9/#10/#14/#15 及集成验收任务完成。
