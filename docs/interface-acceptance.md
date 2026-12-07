# 本机界面与性能验收

#54 交付 #25 中可自动执行的部分，实际测量与限制见[结果索引](evidence/interface-acceptance/README.md)。以下命令运行本机 CPU、真实 HTTP 和 Chromium，不连接 GPU 服务器；真实参与者研究已按负责人要求本轮暂缓，保留[规程与工具](usability-study.md)供后续补测。所有测量前先提交代码，工具会拒绝未提交源码，避免证据 SHA 与执行内容不一致。

## 环境和证据

从仓库根目录运行，先 `uv sync --locked --extra cpu --group dev`。浏览器使用 Playwright 1.62.1 与其 Chromium，可安装到 `.local/browser`：

```sh
npm install --prefix .local/browser --no-save playwright@1.62.1
.local/browser/node_modules/.bin/playwright install chromium
export NODE_PATH="$PWD/.local/browser/node_modules"
```

已有本机浏览器依赖可通过 `PLAYWRIGHT_MODULE` 与 `CHROMIUM_PATH` 指定。每次选择新的输出目录；不覆盖旧结果。工具自动启动绑定 127.0.0.1 的服务并在结束后关闭，训练用独立运行根目录。它们不停止全局 Ray 或其他实验。

## 100 Run × 1000 Step 查询

```sh
uv run --no-sync python -m scripts.acceptance.performance generate --root .local/acceptance-scale
uv run --no-sync python -m scripts.acceptance.performance http --root .local/acceptance-scale --output .local/acceptance-http
uv run --no-sync python -m scripts.acceptance.browser performance --root .local/acceptance-scale --output .local/acceptance-browser
```

生成 100 个 Run，每个 1000 Step、每步 4 个样本、每样本默认 64 Token。所有数据显式标为合成；生成器批量写合法日志，再用生产 RecordStore 重建并验证索引。生成速度不代表生产提交或 fsync 可靠性。

HTTP 基准使用真实本机 TCP 服务，分别测并发 1 和 4；各预热 20 次、正式测量 500 个操作。操作均衡包含两页样本查询、指标页、request_id 事件过滤及完整 Run 列表。记录每个操作的耗时和错误，失败不从统计中删除。样本分页的一个操作包含两个 HTTP 请求，校验截点和样本身份。

浏览器基准使用真实 Chromium fetch：并发 4，预热 20 次、测量 200 个操作；另测 30 次实际填写 Step→查询→表格显示完成的交互。阈值对每类操作分别检查 P95≤2秒。P95 使用 nearest-rank；报告包含请求数、并发、机器、版本、脚本命令和计时范围。

测量前检查索引并预热，不清除操作系统页缓存。因此结论限于报告中的暖缓存、本机环回和给定记录宽度；不声称覆盖任意数据规模、网络或冷缓存。

## 真实断连与恢复历史

```sh
uv run --no-sync python -m scripts.acceptance.browser reconnect --root .local/acceptance-reconnect-runs --output .local/acceptance-reconnect
```

先真实训练完成 3 步，从第 2 步检查点恢复成新 Attempt；浏览器离线后等待断连提示，再由独立的 Node HTTP 请求观察训练步数严格增加。恢复网络后核对当前进度、当前 Attempt 的重做 Step 3、旧 Attempt 的历史 Step 3，并以同一快照与 CLI JSON 比较。最后请求停止，验证资源清理成功。

故障计时来自同一 Node 观察进程。断网不要求终止训练，因此 t_terminate/t_clean 为 null 并说明原因；正常停止的清理结果独立记录。没有使用 mock API 或虚构训练进程。

## 详细阶段追踪开销

```sh
uv run --no-sync python -m scripts.acceptance.tracing --output .local/acceptance-tracing
```

`detailed_tracing` 默认为 true，Web 配置页也可设置。false 仅关闭可选 stage_enter/stage_exit/fail 诊断事件；样本 Token/mask/old_logprob、指标、Step 提交、检查点、Supervisor 故障及 Attempt 历史继续保存。状态中保留开关值，页面明确提示阶段回放关闭。

使用 3 个固定种子，每个开/关各运行 20 步，交替执行顺序；先做一次不计入统计的预热。对比所有样本数值字段以及最终模型、优化器、Python/NumPy/Torch RNG 的精确一致性，报告实际事件数、丢失数、Step 时间、整次 Attempt 时间和观测内存峰值。

内存是每 50 ms 对已登记且身份仍匹配的进程 RSS 求和；共享页会重复计算，也可能漏掉采样间峰值。Step 指标不含提交/检查点/清理，整次耗时则包含启动和清理。小模型、短运行的测量用于描述，不推断统计显著性或 GPU 开销；没有预设追踪必须快于某百分比的门槛。

输出的 `*.evidence.json` 符合统一 schema；`*.raw.json`、日志和截图保存在独立输出目录。用 `python -m nano_verl.evidence <文件>` 复验。自动化通过完成对应技术检查；#25 的真人研究按负责人 2026-12-07 明确要求本轮暂缓，记为未实测，不作为本轮关闭条件。

真实浏览器视觉复核发现过重连后旧断连通知残留（#57）；回归同时检查连接状态条、过时通知清除及无关操作错误保留。
