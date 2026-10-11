import json

import pytest

from nano_verl.data import load_dataset, reward_answer

pytestmark = pytest.mark.integration


def test_builtin_data_is_deterministic_and_well_formed():
    rows = load_dataset()
    assert rows == load_dataset()
    assert len({row["id"] for row in rows}) == len(rows)
    for row in rows:
        assert reward_answer(row["answer"], row["answer"]) == 1.0
        left, right = row["prompt"].rstrip("=").split("+")
        assert int(row["answer"]) == int(left) + int(right)


@pytest.mark.parametrize(
    "response", ["2", "2.0", "+2", "2e0", "work\n#### 2", "Final answer: 2.", r"\boxed{2}"]
)
def test_reward_accepts_numeric_equivalents_and_explicit_final_answers(response):
    assert reward_answer(response, "2") == 1.0


@pytest.mark.parametrize(
    "response",
    ["", "nan", "inf", "2 then 3", "2, 3", "2 2 2", "about 2", "2e1000", "2\nwrong"],
)
def test_reward_rejects_malformed_or_incorrect_answers(response):
    assert reward_answer(response, "2") == 0.0


def test_reward_does_not_use_float_tolerance():
    assert reward_answer("0.10000000000000000000001", "0.1") == 0.0
    assert reward_answer(None, "2") == 0.0
    assert reward_answer("2", None) == 0.0


@pytest.mark.parametrize("suffix", [".json", ".jsonl"])
def test_load_records_and_generate_missing_ids(tmp_path, suffix):
    rows = [{"id": "first", "prompt": "1+1=", "answer": "2"}, {"prompt": "2+1=", "answer": "3"}]
    path = tmp_path / f"dataset{suffix}"
    content = json.dumps(rows) if suffix == ".json" else "\n".join(map(json.dumps, rows))
    path.write_text(content, encoding="utf-8")
    assert load_dataset(str(path)) == [rows[0], {"id": "1", **rows[1]}]


@pytest.mark.parametrize(
    "rows",
    [
        [],
        {"prompt": "1+1=", "answer": "2"},
        ["not an object"],
        [{"prompt": "", "answer": "2"}],
        [{"prompt": "1+1=", "answer": 2}],
        [{"prompt": "1+1=", "answer": "nan"}],
        [{"id": "x", "prompt": "1+1=", "answer": "2"}] * 2,
    ],
)
def test_dataset_rejects_invalid_records(tmp_path, rows):
    path = tmp_path / "bad.json"
    path.write_text(json.dumps(rows), encoding="utf-8")
    with pytest.raises(ValueError):
        load_dataset(str(path))


def test_jsonl_error_identifies_line(tmp_path):
    path = tmp_path / "bad.jsonl"
    path.write_text('{"prompt":"1+1=", "answer":"2"}\nnot json', encoding="utf-8")
    with pytest.raises(ValueError, match="line 2"):
        load_dataset(str(path))
