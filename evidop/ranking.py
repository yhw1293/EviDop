"""Arithmetic for combining a numerical score with AB/BA language scores."""

from decimal import Decimal

from .formulation import decimal

DEFAULT_LANGUAGE_WEIGHT = Decimal("0.20")
TIE_TOLERANCE = Decimal("1e-12")


def unit_score(value, name):
    number = decimal(value, name)
    if not 0 <= number <= 1:
        raise ValueError(f"{name} must be between 0 and 1")
    return number


def preference(pair_ids, scores):
    first, second = pair_ids
    difference = scores[first] - scores[second]
    if abs(difference) <= TIE_TOLERANCE:
        return None
    return first if difference > 0 else second


def fuse(record, language_weight=DEFAULT_LANGUAGE_WEIGHT):
    """Average AB/BA scores by candidate ID, then combine with numerical scores."""
    a, b = record["a"], record["b"]
    if not isinstance(a, str) or not isinstance(b, str) or not a or not b or a == b:
        raise ValueError("a and b must be distinct, nonempty candidate IDs")
    ids = (a, b)
    weight = unit_score(language_weight, "language_weight")
    arms = {}
    for name in ("numerical", "language_ab", "language_ba"):
        raw = record[name]
        if not isinstance(raw, dict) or set(raw) != set(ids):
            raise ValueError(f"{name} must contain one score for each candidate")
        arms[name] = {key: unit_score(raw[key], f"{name}.{key}") for key in ids}
    average = {
        key: (arms["language_ab"][key] + arms["language_ba"][key]) / 2
        for key in ids
    }
    fused = {
        key: (1 - weight) * arms["numerical"][key] + weight * average[key]
        for key in ids
    }
    return {
        "language_weight": float(weight),
        "language_mean": {key: float(average[key]) for key in ids},
        "fused_scores": {key: float(fused[key]) for key in ids},
        "numerical_preference": preference(ids, arms["numerical"]),
        "fused_preference": preference(ids, fused),
    }
