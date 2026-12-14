import pytest
import torch

from scripts.acceptance.dual import CASES, check_workers, compare


def test_duplicate_device_is_not_two_gpus():
    infos = [
        dict(rank=r, ddp=True, device="cuda", backend="nccl", gpu_uuid="same") for r in range(2)
    ]
    with pytest.raises(ValueError, match="distinct"):
        check_workers(infos, "cuda", 2)


def test_one_bad_element_on_second_rank_fails():
    def sample(n, d=0.0):
        return (dict(tokens=n, grad_norm=1, loss=0), {"grad": {"w": torch.tensor([100.0, d])}})

    one = [[sample(4)] for _ in CASES]
    two = [
        [sample(0 if empty else 1), sample(4 if empty else 3, delta)]
        for (_, empty), delta in zip(CASES, [0.0, 1e-6, 2e-5, 0.0], strict=True)
    ]
    assert [r["passed"] for r in compare(one, two)] == [True, True, False, True]
