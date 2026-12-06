"""A real shared Ray runtime survives cleanup of one registered Attempt."""

import os
import subprocess
import sys
import uuid

import pytest

from nano_verl.supervisor import Supervisor, SupervisorPolicy

pytestmark = pytest.mark.integration


def test_registered_ray_resources_are_cleaned_without_stopping_shared_runtime(tmp_path):
    import ray
    from ray.util.placement_group import placement_group
    from ray.util.scheduling_strategies import PlacementGroupSchedulingStrategy

    namespace = "nano-supervisor-test-" + uuid.uuid4().hex
    ray.init(
        address="local",
        namespace=namespace,
        num_cpus=2,
        object_store_memory=128 * 1024 * 1024,
        include_dashboard=False,
        log_to_driver=False,
    )

    @ray.remote(num_cpus=0, max_restarts=0, max_task_retries=0)
    class Worker:
        def register(self, path, nonce, name):
            current = ray.get_runtime_context()
            handle = Supervisor(path, nonce)
            handle.register_actor(name, current.get_actor_id())
            handle.register_process(current.get_actor_id(), os.getpid(), kind="ray-worker")
            return os.getpid()

        def ping(self):
            return "alive"

    controller = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(90)"])
    supervisor = None
    try:
        supervisor = Supervisor.start(
            tmp_path,
            run_id="test",
            attempt_id="A0",
            controller_pid=controller.pid,
            policy=SupervisorPolicy(heartbeat_timeout_s=30),
        )
        supervisor.register_ray(address=ray.get_runtime_context().gcs_address, namespace=namespace)
        group = placement_group([{"CPU": 1}], name="owned-pg")
        supervisor.register_placement(group.id.hex())
        ray.get(group.ready(), timeout=15)
        worker = Worker.options(
            name="owned-worker",
            scheduling_strategy=PlacementGroupSchedulingStrategy(placement_group=group),
        ).remote()
        unrelated = Worker.options(name="unrelated-worker").remote()
        ray.get(
            worker.register.remote(str(supervisor.path), supervisor.nonce, "owned-worker"),
            timeout=15,
        )
        controller.kill()
        controller.wait(timeout=3)
        result = supervisor.wait(timeout=40)
        assert result["cleanup_status"] == "succeeded", (tmp_path / "ray-cleanup.log").read_text()
        assert result["reason"] == "controller_exited"
        assert ray.get(unrelated.ping.remote(), timeout=10) == "alive"
        assert ray.is_initialized()
    finally:
        if controller.poll() is None:
            controller.terminate()
        controller.wait(timeout=3)
        if supervisor is not None and supervisor.process.poll() is None:
            supervisor.process.kill()
            supervisor.process.wait(timeout=3)
        ray.shutdown()
