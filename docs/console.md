# 本地实验控制台

Web 与 CLI 共用 Application 服务。页面读取持久记录，Controller、Ray Workers 和独立 Supervisor 在后台执行训练和清理；关闭页面不会发出停止命令。

```sh
uv run --no-sync nano-verl serve --root runs --port 8765
```

浏览器打开 `http://127.0.0.1:8765`。服务面向本机单用户，默认离线加载本地模型，不部署到公网。终端命令见[运行说明](controller.md)。

## 四个视图

1. 实验列表：状态、进度、阶段、创建时间；选择已有 Run。
2. 配置实验：模型/设备/P/G/W、奖励、采样和预算；检查全部输入后启动。
3. 训练过程：当前 Attempt、检查点来源、清理状态、事件丢失计数、指标曲线和表格。停止请求先确认“停止中”，终态等待保存及清理结果。
4. 结果与恢复：选择检查点，预检，核对来源、已完成步、可恢复步和重做范围，然后显式确认。算法变更通过配置草稿创建新 Run。下方按 Attempt/Step/组/样本检索，先看完整组，再看选中样本的 Token/mask/old_logprob、两个 Rank、组统计和 W/M。Attempt 历史表保留旧尝试的来源检查点、结束原因和有效性。

原始配置放在折叠区，恢复后的目标总步数来自当前 Attempt；保存的初始配置不因恢复而覆盖。查询默认选择当前有效轨迹，指定历史 Attempt 可查看被重做的记录。显式未提交诊断开关依赖 #18 的统一查询实现。

## 字段与交互契约

| 界面 | 持久字段或服务结果 |
| --- | --- |
| Run / Attempt / Step | run_id / attempt_id / step_num |
| 采样来源 | sampling_version；status.source_checkpoint |
| 组内比较 | reward / group_mean / group_std / advantage |
| Token 详情 | token_ids / attention_mask / response_mask / old_logprob |
| 物理去向 | rollout_rank / update_rank |
| 归一化 | sample_valid_tokens / rank_valid_tokens / global_valid_tokens / world_size / loss_scale |
| 记录有效性 | current / historical / uncommitted；record_status / missing_fields |
| 恢复方案 | checkpoint_id / source_attempt_id / completed_step / recoverable_step / replay_from / errors |
| 运行与连接 | state / cleanup_status，最近成功读取时间、记录更新时间与连接中断提示 |
| 阶段事件 | stage / event / request_id / rank / process_id / local_seq / duration_s |

必需数值缺失时显示“未记录”，不填零。mask=0 的概率位置显示不适用。阶段耗时采用记录器在同一进程内测得的 duration_s。页面不计算跨进程单调时钟差，事件表按持久日志顺序排列。

样本分页固定 snapshot_id，点击“刷新样本截点”才读取新记录。导出使用当前样本截点。事件表读取最新已记录事件，可按 `request_id` 查看同一请求在控制器和各 Rank 上的阶段链，也可从事件行定位同 Step 样本。训练运行时事件随轮询刷新。连接中断与“筛选下没有记录”分别提示。重连后页面重新读取已记录事件。事件缓冲上限、主控与 Worker 丢失计数、日志 warnings 和最近记录更新时间同时可见。所有样本、错误和标识用 textContent 渲染，不把模型输出当 HTML。

## 设计样例与截图

`tests/fixtures/console_design.json` 明确标为 design-fixture，不由生产页面加载。它对应作业二 §6 的 R1/A1/6/G2/S3（文件路径使用小写 r1）：组奖励 [1,1,0,0]，均值/总体标准差 0.5，S3 奖励 0、优势约 −1，采样 Rank 1、更新 Rank 0，样本/Rank/全局有效 Token 数 1/2/8，W/M=2/8。

![设计样例 S3；合成记录，未执行训练](images/console-design-s3.png)

![设计样例：C5 预检与确认；合成记录](images/console-design-recovery.png)

浏览器契约脚本对 API 使用显式设计夹具，检验字段、失败预检禁用、缺失提示和手机宽度；不把这些截图当作真实训练或故障证据。

```sh
# 开启上述本机服务后，在单独终端准备浏览器测试依赖；不全局安装：
npm install --prefix .local/browser --no-save playwright@1.62.1
.local/browser/node_modules/.bin/playwright install chromium
NODE_PATH="$PWD/.local/browser/node_modules" node scripts/check_console.cjs
```

已有浏览器依赖可通过 PLAYWRIGHT_MODULE 和 CHROMIUM_PATH 指定。截图输出到 `.local/test-results/`。

真实训练浏览器验收使用同一脚本启动一次 Tiny CPU Run，覆盖阶段事件、请求过滤、样本 Token、断连时训练继续、重连恢复和停止清理。脚本写出 Web 样本与截图，CLI 查询同一快照后由比较脚本核对。

```sh
NODE_PATH="$PWD/.local/browser/node_modules" \
  NANO_CONSOLE_URL=http://127.0.0.1:8765 \
  node scripts/check_trace_live.cjs

uv run --no-sync nano-verl trace --run-dir runs/<run_id> \
  --attempt <attempt_id> --step <step> --group <group> --sample <sample> \
  --snapshot <snapshot_id> --json > .local/test-results/cli-sample-page.json

python3 scripts/compare_trace_json.py \
  --web .local/test-results/web-sample.json \
  --cli .local/test-results/cli-sample-page.json \
  --output .local/test-results/trace-cli.json
```

真实浏览器截图：

![真实训练样本的 Token、掩码和同组比较](images/console-trace-live.png)

![真实训练阶段事件、请求过滤和事件缺口计数](images/console-trace-events.png)

![浏览器断连时训练继续，页面保留最近读取和记录更新时间](images/console-trace-offline.png)

[机器可读证据](evidence/trace-live-2026-12-06.json)记录 Run/Attempt、快照、请求和样本，不提交运行目录、权重或检查点。

## API 与边界

`GET /api/csrf` 返回当前会话令牌。所有修改请求携带 X-Nano-Verl-Token，Origin 必须与当前地址一致；Host 仅接受回环名称。配置请求限制 64 KiB，训练输入和硬件由共享服务全量检查。

只读接口包括 `/api/runs`、`/api/runs/{id}` 以及 samples/metrics/events/attempts/checkpoints/export。修改接口包括 validate、创建 Run、stop、preflight、resume、derive。恢复的确认令牌绑定预检方案，服务在命令锁内重新检查。

Run 路径必须是指定根目录的直接子目录，符号链接和路径穿越被拒绝。旧 schema 只读导出，不恢复旧权重。固定截点导出和派生的完整离线验收仍由 #21 完成。
