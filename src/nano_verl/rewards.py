"""Explicit local reward registry; model output is data, never executable code."""

from nano_verl.data import _numeric_answer, reward_answer


def exact_match(response: str, answer: str) -> float:
    return float(response.strip() == answer.strip())


def numeric_format(response: str, answer: str) -> float:
    """Teaching alternative: score numeric format, not answer correctness."""
    return float(_numeric_answer(response) is not None)


REWARD_RULES = {
    "numeric_answer": reward_answer,
    "exact_match": exact_match,
    "numeric_format": numeric_format,
}


def reward_rule(name: str):
    if name not in REWARD_RULES:
        raise ValueError(f"unknown reward_rule: {name}")
    return REWARD_RULES[name]
