import pytest

from nano_verl.config import TrainConfig


@pytest.mark.parametrize(
    "update",
    [
        {"group_size": 1},
        {"world_size": 3},
        {"device": "bad"},
        {"steps": True},
        {"temperature": float("nan")},
        {"clip_ratio": 0},
        {"typo": 4},
        {"model": {"kind": "hf"}},
        {"model": {"kind": "tiny", "hidden_size": -1}},
    ],
)
def test_invalid_configuration(update):
    with pytest.raises(ValueError):
        TrainConfig.from_dict(update)


def test_resume_only_relaxes_budgets():
    first = TrainConfig.from_dict({})
    second = TrainConfig.from_dict({"steps": 20, "max_minutes": 5})
    assert first.compatibility_hash() == second.compatibility_hash()
    assert (
        first.compatibility_hash() != TrainConfig.from_dict({"group_size": 8}).compatibility_hash()
    )


def test_relative_dataset_is_config_relative(tmp_path):
    config = tmp_path / "test.yaml"
    config.write_text("data_path: data/train.jsonl\n")
    assert TrainConfig.load(config).data_path == str(tmp_path / "data/train.jsonl")
