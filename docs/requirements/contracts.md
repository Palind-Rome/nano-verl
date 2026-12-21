# 实现交接契约

本文件把作业二 §2–6 转为四人可共同使用的实现契约。协议、存储、监督组件及主控接入按下述契约实现；详细交互验收仍需查看任务及实际测试证据。
实现可调整类名和内部目录；外部字段/语义变化必须同步消费者、测试和 Issue，完成自查和验证；其他成员可提供审查建议。

## 分阶段接入

#8/#9/#10/#11/#12/#14 先交付可独立测试的新协议、RecordStore、监督、组校验、序列化和 CheckpointStore。不要在依赖尚未合入时单独破坏现有 Trainer/Worker 调用签名。
新记录与检查点组件可分别放 record_store.py、checkpoint_store.py；旧 RunStore 保留为旧实现，不能让旧数据静默冒充 schema 2。
#15 在前置组件完成后统一切换真实训练调用链，删除或明确隔离旧 trim_after 路径，并替换相应旧断言。新组件的局部任务只验收其接口与测试，不提前宣称端到端已满足作业二。
每个合入 dev 的 PR 必须维持现有可运行基础；跨模块切换由同一个接入 PR 完成，避免要求某成员先合入破坏其他模块的半成品。

## 身份与版本

`RequestToken = {run_id, attempt_id, step_num, policy_version, request_id}`。
step_num 从 1 开始，采样 policy_version=step_num−1；request_id 在一次逻辑调用内唯一，重发保留同值。
`UpdateAck = {token, rank, candidate_version, success, error}`，成功回执的候选版本等于 step_num；失败时无法确定本地状态可为 null。
期望 Rank 集为 0…W−1。相同 ACK 不多计，冲突 ACK 失败；未知 Rank、旧 Attempt、错 Step/版本隔离。
同令牌的副作用更新不重复执行；超时/无法确认完成时终止 Attempt，不能通过重试求成功。

独立协议已由 [#8 实现说明](../protocol.md) 定义 RequestToken、UpdateAck、WorkerUpdateGuard 与 StepCommit；主控/Worker 调用链由 [运行说明](../controller.md) 接入；纯协议测试与真实生命周期测试分别保留。

## 样本记录 schema 2

| 字段 | 语义 |
| --- | --- |
| schema_version / run_id / attempt_id / step_num | 记录格式与复合身份 |
| group_id / sample_id / prompt_id | 当前 Step 内唯一；样本只能属于一个组 |
| sampling_version / rollout_rank / update_rank | 权重来源与物理位置分开 |
| token_ids / response_mask / old_logprob | 对齐原始完整序列；有效回答位置 mask=1 且概率存在 |
| reward / group_mean / group_std / advantage | 实际组统计，不在 UI 猜测或重新拟合 |
| sample_valid_tokens / rank_valid_tokens / global_valid_tokens / world_size | 解释计数与 W/M |
| record_status / missing_fields / failure_stage | complete / incomplete，缺失原因必须明确 |

为了与作业二全序列掩码一致，对外 token_ids、response_mask、old_logprob 长度均为 L。
序列首位置无前一 Token 可预测，old_logprob 为 null 且 mask=0；内部 causal 张量采用后三个字段的 `[1:]`，长度 L−1。
无效位置的概率可为空，有效回答位置不可为空；不能把空缺补成零来宣称采集成功。
示例 `[P,P,A,PAD]` 对外 mask `[0,0,1,0]`，内部 target mask `[0,1,0]`。实际代码的字段转换必须有可逆对齐测试。
记录补齐失败必须可观察；调试事件可有界丢弃并计数，FR06 必需样本字段不能静默丢失。

## 记录、查询与事件

RecordStore 接受不可变样本/指标、Step 提交事件、Attempt 来源和回滚事件。
持久提交前的记录不进入默认有效索引；索引是缓存，可从日志重建。恢复后保留 A0/6，当前查询选 A1/6，并沿 source_checkpoint 继承 A0 的 1…5。
只读 query 接受 run_id、attempt（current 或指定 ID）、step_num、group_id、sample_id、cursor、limit。
返回 `{schema_version, snapshot_id, records, next_cursor, validity, missing_reason}`；分页固定 snapshot_id。显式历史查询可用 include_uncommitted 检查失败采集，逐条标记 uncommitted；默认当前轨迹不包含这些记录。详见[查询说明](../query.md)。
导出绑定同一 snapshot_id，同时保留历史及其有效性。检查点权重不进默认归档。

独立 RecordStore 的 schema 2 日志、SQLite 可重建索引、查询选择器和快照规则见 [#9 实现说明](../record-store.md)。主控接入同一记录层；全组 ACK、真实检查点校验及资源清理确认分别由协议、检查点存储和监督组件提供。

阶段事件包含 `{run_id, attempt_id, step_num, request_id, rank, process_id, local_seq, monotonic_ns, event, stage}`。
event 为 stage_enter/stage_exit/fail；因果链接关联请求与响应，不直接比较不同进程单调时间的绝对值。
耗时在同进程配对；缺口记录 dropped_count。trace 支持摘要和 --json，Web 返回同一语义。

## 检查点与恢复

CheckpointManifest 包含 schema_version、checkpoint_id、source_run/attempt/step、policy_version、world_size、rank_states、data_cursor、模型/分词器/数据/训练配置/代码摘要。
每个 Rank 的条目有路径、SHA256 和必需状态清单：模型、优化器、Python/NumPy/Torch/CUDA RNG。
唯一目录内先写数据并同步，确认全部 Rank 后写临时清单并同步，最后同卷更名为 manifest.json，再同步目录及新建目录的父项。
discover 扫描并重新验证，不信任 latest；损坏/不兼容/未发布状态逐项解释。
resume preflight 返回选中检查点、completed_step、recoverable_step、replay_from、errors（每项含 field 和 message）、cleanup_status。返回 confirmation_token 绑定本次核对的 Attempt、检查点指纹和参数。
用户确认后锁内重检，通过才创建新 Attempt；恢复加载失败只终止新 Attempt并保留诊断。

## 生命周期与资源

Queued → Running → Stopping → Stopped；达到预算步数并保存清理后 Completed；失败进入 Failed，cleanup_status 独立为 pending/succeeded/failed。
Stop 2 秒内确认，不在信号回调中直接执行保存。超时仍按失败处理。
Supervisor 独立于 Controller，持有持久资源登记和心跳；登记每个已创建 Actor/进程/placement group，校验身份后终止。
cleanup 非 succeeded 不释放逻辑占用标记；即使 OS 文件锁随主控死亡释放，也不得绕过残余资源检查。
默认心跳 2 秒、失联 10 秒，故障检出后 2 秒内请求终止，SIGTERM 发出后至少 5 秒才升级，30 秒内确认清理结果。init/phase/save 默认超时分别为 120/300/120 秒。监督登记记录 watcher 的检出、终止请求、清理时点和逐进程信号。Actor 登记及故障诊断保留已知 Rank，运行状态读取监督结果。

## Web 与 CLI 共享服务

共享应用层提供 validate、start、status、stop、preflight_resume、resume_confirm、trace、export、derive。
Web 与 CLI 只做输入输出适配，不各自实现训练/恢复规则。异步写命令返回 Run/Attempt；状态通过查询获取。
CLI 已有 `--run-dir` 形式可保留；新增 trace 支持 --attempt/--step/--group/--sample/--json；参数细节以实现任务的接口测试为准。
HTTP 恢复分预检与确认。控制台读取 `GET /api/command-state` 的 `{blocker}`（可操作时为 null）控制启动和恢复按钮；写操作仍在锁内重新校验。状态含已知的 `failure_stage` 和 `failure_rank`；进程级故障没有可归属的 Rank 时，界面显示缺失。
发布前明确旧 schema 策略：只读历史或显式迁移/拒绝；不静默删除、修改旧记录。

## 可选详细阶段追踪

`detailed_tracing` 为布尔运行控制，默认 true；关闭仅省略可选 stage_enter/stage_exit/fail 诊断事件，状态明确保留开关值。必需样本、指标、版本提交、Supervisor 故障和恢复谱系继续持久化。预算耗尽计入 dropped_events，主动关闭不伪装为记录丢失。运行成本测量与真实用户研究见[界面验收](../interface-acceptance.md)。

### 失败事件定位（#62）
仅截点内已结束且失败的尝试返回 failure_event。查询限制在该尝试开始至结束之间，优先使用 ack_rejected，其次是带请求号或阶段耗时的 fail。只有收尾状态或注入计划时返回 null，不推断失败步。界面以该快照和尝试查询未提交样本与事件，不修改有效轨迹。
