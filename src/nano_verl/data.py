"""小型算术数据与可审计的规则奖励；不执行数据中的内容。"""

from __future__ import annotations

import json
import re
from decimal import Decimal, InvalidOperation
from pathlib import Path

_NUMBER = r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?"
_FINAL_NUMBER = re.compile(
    rf"(?:####\s*|(?:final\s+)?answer\s*[:=]\s*)?({_NUMBER})\s*[.!]?", re.IGNORECASE
)
_BOXED_NUMBER = re.compile(rf"\\boxed\{{\s*({_NUMBER})\s*\}}\s*[.!]?")


def _numeric_answer(value: str) -> Decimal | None:
    if not isinstance(value, str) or not value.strip() or len(value) > 100_000:
        return None
    # A final line must be a number or one explicit answer marker. Do not award
    # credit merely because the expected number appears somewhere in prose.
    line = value.strip().splitlines()[-1].strip()
    match = _FINAL_NUMBER.fullmatch(line) or _BOXED_NUMBER.fullmatch(line)
    if match is None:
        return None
    try:
        number = Decimal(match.group(1))
    except InvalidOperation:
        return None
    return number if number.is_finite() else None


def reward_answer(response: str, answer: str) -> float:
    """仅当最后一行给出与参考值精确数值相等的答案时奖励 1。"""
    predicted = _numeric_answer(response)
    expected = _numeric_answer(answer)
    return float(predicted is not None and expected is not None and predicted == expected)


def load_dataset(path: str | None = None, *, numeric_answers: bool = True) -> list[dict[str, str]]:
    """读取 JSON 数组或 JSONL；None 提供无需联网的确定性算术样例。

    每行需要非空字符串 prompt/answer；id 缺省时由行号生成。拒绝重复 ID、
    空数据和无法由规则奖励验证的参考答案，尽早暴露训练配置错误。
    """
    if path is None:
        return [
            {"id": f"add-{a}-{b}", "prompt": f"{a}+{b}=", "answer": str(a + b)}
            for a in range(5)
            for b in range(5)
        ]
    source = Path(path)
    if source.suffix.lower() not in {".json", ".jsonl"}:
        raise ValueError("dataset must be a .json array or .jsonl file")
    line_numbers = []
    with source.open(encoding="utf-8") as handle:
        if source.suffix.lower() == ".json":
            rows = json.load(handle)
        else:
            rows = []
            for line_number, line in enumerate(handle, 1):
                if line.strip():
                    try:
                        rows.append(json.loads(line))
                        line_numbers.append(line_number)
                    except json.JSONDecodeError as error:
                        raise ValueError(f"invalid JSON on line {line_number}") from error
    if not isinstance(rows, list) or not rows:
        raise ValueError("dataset must be a non-empty list of records")
    result: list[dict[str, str]] = []
    seen: set[str] = set()
    for index, row in enumerate(rows):
        location = f"dataset record {index}"
        line = f" (JSONL line {line_numbers[index]})" if line_numbers else ""
        if not isinstance(row, dict):
            raise ValueError(f"{location} must be an object{line}")
        identifier = row.get("id", str(index))
        prompt, answer = row.get("prompt"), row.get("answer")
        if not isinstance(identifier, str) or not identifier.strip() or identifier in seen:
            raise ValueError(f"{location} has an empty, invalid or duplicate id{line}")
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError(f"{location} needs a non-empty prompt string{line}")
        if (
            not isinstance(answer, str)
            or not answer.strip()
            or (numeric_answers and _numeric_answer(answer) is None)
        ):
            raise ValueError(
                f"{location} needs a {'numeric ' if numeric_answers else ''}answer string{line}"
            )
        seen.add(identifier)
        result.append({"id": identifier, "prompt": prompt, "answer": answer})
    return result
