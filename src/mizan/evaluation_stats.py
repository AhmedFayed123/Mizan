"""Small, dependency-free statistics helpers for evaluation reports."""

import math
import random
from collections.abc import Sequence


def bootstrap_mean_interval(
    values: Sequence[float],
    *,
    seed: int = 42,
    samples: int = 1000,
    confidence: float = 0.95,
) -> dict[str, float | int]:
    """Return a percentile bootstrap interval for a case-level mean."""
    if not values:
        raise ValueError("values must not be empty")
    if any(
        not isinstance(value, (int, float))
        or isinstance(value, bool)
        or not math.isfinite(value)
        for value in values
    ):
        raise ValueError("values must contain only finite numbers")
    if not isinstance(samples, int) or isinstance(samples, bool) or samples < 1:
        raise ValueError("samples must be a positive integer")
    if not 0 < confidence < 1:
        raise ValueError("confidence must be between 0 and 1")

    randomizer = random.Random(seed)
    count = len(values)
    estimates = sorted(
        sum(values[randomizer.randrange(count)] for _ in range(count)) / count
        for _ in range(samples)
    )
    tail = (1 - confidence) / 2
    lower_index = max(0, math.floor(tail * samples))
    upper_index = min(samples - 1, math.ceil((1 - tail) * samples) - 1)
    return {
        "mean": sum(values) / count,
        "lower": estimates[lower_index],
        "upper": estimates[upper_index],
        "confidence": confidence,
        "samples": samples,
        "n": count,
    }


def cohens_kappa(left: Sequence[str], right: Sequence[str]) -> float:
    """Compute unweighted Cohen's kappa for two same-length label vectors."""
    if not left or len(left) != len(right):
        raise ValueError("label vectors must have equal, non-zero length")
    observed = sum(a == b for a, b in zip(left, right)) / len(left)
    categories = set(left) | set(right)
    expected = sum(
        (sum(label == category for label in left) / len(left))
        * (sum(label == category for label in right) / len(right))
        for category in categories
    )
    if expected == 1:
        return 1.0 if observed == 1 else 0.0
    return (observed - expected) / (1 - expected)


def paired_bootstrap_difference(
    baseline: Sequence[float],
    candidate: Sequence[float],
    *,
    seed: int = 42,
    samples: int = 1000,
    confidence: float = 0.95,
) -> dict[str, float | int]:
    """Bootstrap the mean candidate-minus-baseline difference by case."""
    if not baseline or len(baseline) != len(candidate):
        raise ValueError("paired inputs must have equal, non-zero length")
    differences = [new - old for old, new in zip(baseline, candidate)]
    return bootstrap_mean_interval(
        differences,
        seed=seed,
        samples=samples,
        confidence=confidence,
    )
