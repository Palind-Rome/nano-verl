"""An owned local Ray host survives Controller death until Supervisor cleanup."""

import argparse
import os
import secrets
import signal
import subprocess
import sys
import threading
import time

from nano_verl.supervisor import ProcessIdentity, Supervisor, SupervisorError


def start_runtime(supervisor: Supervisor, config):
    if config.ray_address:
        supervisor.register_ray(
            address=config.ray_address, namespace=f"nano-{supervisor.read()['attempt_id']}"
        )
        return supervisor.read()["ray"]
    directory = supervisor.path.parent
    token_path = directory / "ray.auth"
    fd = os.open(token_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "w") as stream:
        stream.write(secrets.token_hex(32))
        stream.flush()
        os.fsync(stream.fileno())
    env = os.environ.copy()
    env.pop("RAY_AUTH_TOKEN", None)
    env.update(
        RAY_AUTH_TOKEN_PATH=str(token_path),
        RAY_AUTH_MODE="token",
        RAY_ENABLE_UV_RUN_RUNTIME_ENV="0",
        RAY_USAGE_STATS_ENABLED="0",
    )
    with (directory / "ray-host.log").open("ab") as log:
        process = subprocess.Popen(
            [
                sys.executable,
                "-m",
                "nano_verl.runtime_host",
                str(supervisor.path),
                supervisor.nonce,
                str(max(2, config.world_size * config.threads_per_worker)),
            ],
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=log,
            stderr=log,
            start_new_session=True,
        )
    supervisor.register_process("ray-host", process.pid, kind="ray-host")
    deadline = time.monotonic() + config.init_timeout_s
    while time.monotonic() < deadline:
        value = supervisor.read()
        if value.get("ray_init_error"):
            raise SupervisorError(value["ray_init_error"])
        if value["state"] != "monitoring":
            raise SupervisorError("Attempt ended during Ray initialization")
        if value["ray"] is not None:
            return value["ray"]
        if process.poll() is not None:
            raise SupervisorError("Ray host exited before readiness; see ray-host.log")
        time.sleep(0.05)
    raise TimeoutError("Ray initialization exceeded init_timeout_s")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("registry")
    parser.add_argument("nonce")
    parser.add_argument("cpus", type=int)
    args = parser.parse_args()
    supervisor = Supervisor(args.registry, args.nonce)
    stop = threading.Event()
    signal.signal(signal.SIGTERM, lambda *_: stop.set())
    signal.signal(signal.SIGINT, lambda *_: stop.set())
    identity = ProcessIdentity.capture(os.getpid())
    end = time.monotonic() + 10
    while time.monotonic() < end:
        value = supervisor.read()
        registered = value["processes"].get("ray-host")
        if registered and ProcessIdentity(**registered["identity"]) == identity:
            break
        if (
            value["state"] != "monitoring"
            or ProcessIdentity(**value["controller"]).status() != "running"
        ):
            return
        time.sleep(0.02)
    else:
        return  # No Ray resource may be created before registration.
    import ray

    try:
        ray.init(
            address="local",
            namespace=f"nano-{value['attempt_id']}",
            num_cpus=args.cpus,
            object_store_memory=128 * 1024 * 1024,
            include_dashboard=False,
            log_to_driver=False,
            _node_ip_address="127.0.0.1",
        )
        supervisor.register_ray(
            address=ray.get_runtime_context().gcs_address,
            namespace=f"nano-{value['attempt_id']}",
            owned=True,
            token_path=os.environ["RAY_AUTH_TOKEN_PATH"],
        )
        # Only processes created by this owned local Ray instance are recorded.
        node = ray._private.worker._global_node
        for kind, infos in node.all_processes.items():
            for index, info in enumerate(infos):
                if info.process.poll() is None:
                    supervisor.register_process(
                        f"ray-{kind}-{index}", info.process.pid, kind="ray-service"
                    )
        while not stop.wait(0.05):
            state = supervisor.read()
            if (
                state["state"] == "finished"
                or ProcessIdentity(**state["watcher"]).status() != "running"
            ):
                break
    except Exception as error:
        message = f"{type(error).__name__}: {error}"
        supervisor._change(lambda value: value.update(ray_init_error=message))
        raise
    finally:
        ray.shutdown()


if __name__ == "__main__":
    main()
