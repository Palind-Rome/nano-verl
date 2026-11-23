> 本页记录作业二之前控制台的使用方式；Attempt、trace、恢复预检与事件回放正在按[任务计划](roadmap.md)改进。目标以[作业二基线](requirements/assignment2-baseline.md)为准。

# 本地实验控制台

控制台提供四个实际视图：实验列表、创建配置、训练过程、结果与恢复。网页和终端调用同一个 CLI；Web 进程不加载模型、不初始化 Ray，也不自行执行梯度更新。

## 启动

在安装项目及 Web 依赖后，用 Python 创建应用并将服务绑定到本地回环地址：

```python
from pathlib import Path
import uvicorn
from nano_verl.web import create_app

uvicorn.run(create_app(Path("runs")), host="127.0.0.1", port=8000)
```

浏览器打开 `http://127.0.0.1:8000`。控制台面向受信任的本机单用户；配置中的模型、数据路径只能由该用户填写。不要把此服务当作多租户托管平台开放到公网。训练子进程独立于浏览器标签页，关闭页面不会自动取消训练。

## 使用流程

1. **配置实验**：选择 Tiny 或本地 HF 模型、CPU 或 CUDA、进程数、采样和更新参数。先检查配置，再创建实验。
2. **训练过程**：查看阶段、累计步数、平均奖励与损失曲线。页面每 2.5 秒刷新，指标同时提供表格。停止请求通过运行目录内的 `stop.request` 交给训练器，在安全边界处理。
3. **结果与恢复**：对照样本的分组、奖励、优势、策略版本和 rank；查看完整检查点。恢复时填写累计目标总步数，例如从第 10 步继续到第 20 步，填写 20。
4. **导出实验**：下载配置、指标、样本、事件和完整检查点清单的 ZIP 快照。权重、控制文件、锁、控制台子进程日志和符号链接不打包。活跃实验的快照可能不包含尚未完成的检查点；需要固定结果时先等待结束。

界面没有自动加载任何历史示例或模拟曲线；没有运行记录时显示空状态。

## 进程与数据契约

入口是 `create_app(root: Path) -> FastAPI`。运行记录保存在 `root/run_id/`，包括 `config.json`、`status.json`、`metrics.jsonl`、`samples.jsonl` 和 `checkpoints/step_*/manifest.json`。

创建操作先保存规范化配置和 `queued` 状态，然后通过 `subprocess.Popen` 的参数列表执行当前 Python 解释器：

```text
python -m nano_verl.cli train --config <config.json> --output <root> --run-id <run-id>
python -m nano_verl.cli resume --run-dir <run-dir> --steps <target-total-steps>
```

不使用 shell。启动操作由进程内锁串行化；同一控制台只允许一个训练子进程处于活动状态。训练器负责跨 CLI/Web 入口的运行根目录锁。子进程异常退出且未写入最终状态时，监督器按启动尝试标识持久化失败状态。控制台重启后使用保存的 PID 与进程启动标记识别已经退出的启动尝试。

## HTTP 接口

| 方法与路径 | 内容 |
|---|---|
| `GET /api/csrf` | 当前控制台会话令牌 |
| `POST /api/validate` | `{ "config": {...} }`，调用 `TrainConfig.from_dict` 验证并返回规范化配置 |
| `GET /api/runs` | 实验列表 |
| `POST /api/runs` | `{ "config": {...} }`，启动并返回 `run_id`、`pid` |
| `GET /api/runs/{id}` | 配置与状态 |
| `GET /api/runs/{id}/metrics?limit=200` | 最近指标，最多 1,000 条 |
| `GET /api/runs/{id}/samples?limit=50` | 最近样本，最多 200 条 |
| `GET /api/runs/{id}/checkpoints` | 完整检查点清单 |
| `POST /api/runs/{id}/stop` | 请求在安全边界停止 |
| `POST /api/runs/{id}/resume` | `{ "steps": 20 }`，恢复到累计目标步数 |
| `GET /api/runs/{id}/export` | 下载 ZIP 快照 |

所有修改请求必须携带 `X-Nano-Verl-Token`；浏览器 Origin 如存在必须与请求地址完全相同，跨站请求被拒绝。未启用跨域资源共享。Host 只接受回环名称。网页 CSP 不允许内联脚本、外部脚本或被其他网页嵌入。

Web 入口强制使用本地模型文件、离线 SwanLab 记录，并拒绝远程 Ray 地址；需要远程执行或在线记录时，由本机用户使用 CLI 显式配置。

运行 ID 只允许小写字母、数字和连字符，运行路径必须是配置根目录的直接子目录。列表和归档跳过符号链接。网页渲染样本和错误时使用 `textContent`，样本中的 HTML 不会执行。

## Web 入口的资源上限

资源上限是请求边界，不代表硬件一定足以执行该配置；模型加载和实际设备检查由训练器负责。

| 参数 | 上限或范围 |
|---|---|
| 计算进程 | 1–8 |
| 累计训练步数 | 1–1,000 |
| 每步问题数 | 1–64 |
| 每个问题的回答数 | 2–32 |
| 单条回答生成 token | 1–1,024 |
| 每步 token 预算（问题数 × 回答数 × 生成长度） | ≤ 262,144 |
| 时间上限 | 0.1–240 分钟 |
| 通信超时 | 5–3,600 秒 |

`tests/test_web.py` 提供浏览器边界、路径与符号链接、记录读取、停止恢复、参数化子进程与归档测试；测试替换训练子进程，不会实际启动训练。
