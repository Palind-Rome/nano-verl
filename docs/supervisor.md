# 独立监督与清理

`supervisor.py` 提供独立子进程，使用独立会话和持久登记文件；控制进程退出后仍继续工作。

每个 Attempt 有 supervisor.json、心跳序号、阶段截止时间、occupied.json 和日志。登记后不可替换资源身份。
普通进程必须位于创建者/Controller/Watcher 的进程树中；共享 Ray 的 Worker 由 Actor 自报身份与 namespace。
发送信号前核对 Linux boot_id、PID、启动 tick 和 UID，并通过 pidfd 再次确认，防止 PID 复用误杀。

默认心跳失联10秒、检测后立即发终止、5秒后升级SIGKILL、30秒内确认结果。阶段截止时间独立于心跳，健康心跳不能掩盖阶段挂起。
清理只针对登记的进程、Actor ID和placement group；Ray清理助手连接共享集群后仅断开自己的客户端，不能停止共享服务。
未知身份、注册冲突、占用标记不匹配、清理超时或助手失败均保留占用标记并记录失败。

正常结束时，owned Controller 应先提交结束意图再退出；Supervisor 确认它和所有计算进程退出后才释放占用。
组件测试中的外部调用者可标记 controller_owned=False，但生产启动器须使用True，不能借此绕过Controller退出确认。

核心接口：Supervisor.start、heartbeat、register_process、register_ray、register_actor、register_placement、finish、wait。
默认进程测试不启动训练；tests/test_supervisor_ray.py使用真实隔离namespace验证已登记资源清理及未登记Actor存活。

本项目是单机共享环境：CLI与集成测试显式禁用Ray的uv自动重打包，继续使用已经uv sync --locked安装的本地环境。没有放宽依赖或下载模型。
运行 `make check` 和 `make integration` 复验。训练状态、RecordStore终态、恢复前检查及Supervisor异常退出后的处理将在Controller接入中统一。
