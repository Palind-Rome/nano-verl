# 安装与 CPU 演示

本页记录 [#56](https://github.com/Palind-Rome/nano-verl/issues/56) 的安装和演示方法。最终双卡演示、课程材料核对与发布由 [#26](https://github.com/Palind-Rome/nano-verl/issues/26) 收尾。

## Linux 或 WSL2 安装

使用 Linux 或 WSL2、Python 3.11/3.12、uv 0.12.5、Git 和 Make。建议把 checkout 和运行目录放在 Linux 文件系统，尤其是 WSL2。Tiny 演示需要至少两个可用逻辑 CPU，使用 Ray、PyTorch Gloo 和内置算术数据。检出要复验的源码提交后，在仓库根目录执行：

```sh
make setup
make build
(cd dist && sha256sum --check SHA256SUMS)
```

`make setup` 从 `uv.lock` 安装 CPU extra 和开发依赖。首次安装可能需要下载锁定的 Python 依赖。构建产物为 wheel、sdist、`build-manifest.json` 和 `SHA256SUMS`。清单记录 `source_commit` 和源码是否有未提交改动。复验预建制品时，先检出清单里的提交以使用对应的锁文件。使用空输出目录保留每次复验的记录。

```sh
mkdir -p .local
out="$(mktemp -d "$PWD/.local/delivery-check.XXXXXX")"
uv run --no-sync python scripts/check_delivery.py --dist dist --output "$out"
```

复验脚本为 wheel 和 sdist 分别创建新环境，先按锁文件安装 CPU 依赖，再装指定制品。sdist 使用锁定的构建依赖。两套环境均从 checkout 之外执行已安装的 `nano-verl --help`，启动回环控制台，逐字节核对首页、JS 和 CSS，再运行下文的真实 Tiny CPU 演示。若使用代理，当前终端的 `NO_PROXY` 与 `no_proxy` 应包含 `127.0.0.1,localhost`。

结果在 `$out/verification.json`，包含构建提交、锁文件及制品哈希。 [#56 实测记录](evidence/delivery-install.json) · [两套安装的原始结果及 SHA256](evidence/delivery-install.raw.json)两套环境的 CLI、控制台、训练记录和导出 ZIP 各自在 `wheel/` 与 `sdist/` 下。训练目录可能含本地检查点和 Ray 认证文件，分享时使用验收 JSON 及脚本生成的导出 ZIP。

## 自备本地模型

只有运行实际 Hugging Face 模型时才需准备权重和分词器。选择已有的本地 causal LM 快照，固定版本或修订号，保留 `config.json`、可被分词器加载的文件、权重与分片索引。索引所引用的每个权重分片应在快照目录内。将 [HF 配置模板](../configs/hf-cuda.yaml) 复制到本地配置文件，填写 `model.path` 的绝对路径，设置 `model.kind: hf`、`model.local_files_only: true`。自备数据在 `data_path` 指向本地 JSON/JSONL，每条记录提供有效的 `prompt` 和 `answer`。模板默认使用 SwanLab。本地文件记录可设置 `logging: local`。如使用 SwanLab，在锁定环境同步时追加 `--extra swanlab`，并保持 `swanlab_mode: offline`。

在目标设备及相应锁定 extra 已就绪时运行 `nano-verl validate --config <本地配置>`。成功结果包括模型、分词器、数据、训练配置与代码摘要。进行后续验收时保存这些摘要以及配置、种子和提交。双 GPU 验收环境和获授权的运行方式由 [#16](https://github.com/Palind-Rome/nano-verl/issues/16) 确定。

## Tiny CPU 演示

也可单独运行演示。它自动提交 **本次演示** 的恢复确认，便于复现，不需要手动复制预检令牌。

```sh
mkdir -p .local
demo="$(mktemp -d "$PWD/.local/cpu-demo.XXXXXX")"
uv run --no-sync python scripts/demo_cpu.py --output "$demo"
uv run --no-sync nano-verl serve --root "$demo/runs" --port 8765
```

打开本机控制台的实验列表，选择 `cpu-baseline`。演示运行以 Step 7 旧回执注入失败，保留首次 Attempt 已完成的 Step 6。恢复预检指出 C5 可恢复且从 6 重做。确认后，新 Attempt 提交 Step 6–15，历史筛选可分别查看两个 Step 6。

在结果页按 `demo-summary.json` 给出的 `group_id` 和 `sample_id` 打开样本。也可读取 `sample-group.json` 查看完整的三个回答。用 `reward`、`group_mean`、`group_std` 解释优势。检查 `response_mask` 为真的位置所对应的 Token 和旧策略 logprob，并分别读采样 Rank 与更新 Rank。该记录的采样策略版本是 5。若同组奖励相同，标准差和组内优势均为 0。

`baseline.zip` 绑定一个固定快照。脚本使用 `nano-verl trace --archive` 分别比对历史和当前 Step 6。接着生成仅改变奖励规则的 `reward-format.json`，启动独立的 `cpu-reward-format`，并复核基线配置和快照。另一个两因素草稿用于展示提示字段。

## 证据索引与后续范围

- [AC 验收矩阵](requirements/traceability.md#ac-验收) 保留 Must、Should、验证范围与对应证据。
- [样本与断连复验](evidence/trace-live-2026-12-06.json) 记录 #19 的实际浏览器和 CLI 样本查询。 [启停和恢复 #20](https://github.com/Palind-Rome/nano-verl/pull/48) 记录真实浏览器与 CPU 结果。
- [运行时故障 #23](evidence/runtime-faults/) 与 [存储和恢复故障 #24](evidence/storage-faults/) 分别提供测试提交和故障实测。 [固定截点导出与派生 #21](https://github.com/Palind-Rome/nano-verl/pull/43) 提供集成依据。
- **双 GPU/NCCL 和数值一致性待实测**，由 #16 补 AC03/04 的实测提交、运行记录和容差摘要。CPU 演示只覆盖 Tiny CPU/Ray/Gloo。
- **HTTP/Chromium 性能、断连恢复和追踪开销已有本机实测**。在 100 Run × 1000 Step 的暖缓存合成记录上，并发 4 的完整列表 P95 为 HTTP 382.02 ms、Chromium 420.50 ms，真实 Step 筛选交互为 69.38 ms。 [#54 实测索引](evidence/interface-acceptance/README.md)
- **真人研究本轮暂缓，未实测**。 [#25](https://github.com/Palind-Rome/nano-verl/issues/25) 保留目标受试者、首次启动时间和解释样本的要求。 [研究状态和复测规程](usability-study.md)
