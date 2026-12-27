"""Exact statistics on failure counts for ``ldpc.recommended.tune`` and ``benchmarks/run.py``.

``mcnemar_exact`` compares two settings on the same shots, ``clopper_pearson`` bounds a single failure rate and
``paired_ratio`` bounds the failure ratio of two settings on the same shots. Uses only the standard library.
"""

from __future__ import annotations

import math
import operator
from collections.abc import Callable
from typing import Any


def _lower_tail(x: int, n: int, lp: float, lq: float) -> float:
    """Return ``P(X <= x)`` for a binomial at or below its mean, given ``log(p)`` and ``log(1 - p)``.

    Terms decrease below ``x``, so the sum runs downward from ``x`` and stops when terms are negligible.
    """
    odds, term, total = math.exp(lq - lp), 1.0, 1.0
    for i in range(x, 0, -1):
        term *= i / (n - i + 1) * odds
        total += term
        if term < 1e-19 * total:
            break
    return math.exp(math.lgamma(n + 1) - math.lgamma(x + 1) - math.lgamma(n - x + 1) + x * lp + (n - x) * lq
                    + math.log(total))


def binom_cdf(x: int, n: int, p: float) -> float:
    """P(X <= x) for X ~ Binomial(n, p)."""
    if x < 0:
        return 0.0
    if x >= n or p <= 0.0:
        return 1.0
    if p >= 1.0:
        return 0.0
    lp, lq = math.log(p), math.log1p(-p)
    if x == 0:
        return math.exp(n * lq)
    if x <= n * p:
        return min(1.0, _lower_tail(x, n, lp, lq))
    return max(0.0, 1.0 - _lower_tail(n - x - 1, n, lq, lp))


def _solve(f: Callable[[float], float], target: float) -> float:
    """Use bisection to find ``p`` in ``(0, 1)`` where the decreasing function ``f(p)`` crosses ``target``."""
    lo, hi = 0.0, 1.0
    for _ in range(80):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if f(mid) > target else (lo, mid)
    return (lo + hi) / 2


def clopper_pearson(x: int, n: int, conf: float = 0.95) -> tuple[float, float]:
    """Return the exact Clopper-Pearson interval for a binomial proportion with x successes in n trials."""
    a = (1 - conf) / 2
    lo = 0.0 if x == 0 else _solve(lambda p: binom_cdf(x - 1, n, p), 1 - a)
    hi = 1.0 if x == n else _solve(lambda p: binom_cdf(x, n, p), a)
    return lo, hi


def paired_ratio(both: int, only_new: int, only_old: int, conf: float = 0.95) -> tuple[float, float, float]:
    """Return ``(ratio, low, high)`` for new over old failures on the same shots.

    Splits ``1 - conf`` between two Clopper-Pearson intervals, covering the discordant share of failed shots and the
    new setting's share of discordant shots. ``low`` and ``high`` are the smallest and largest ratios consistent with
    both.
    """
    alone = only_new + only_old
    ratio = (both + only_new) / (both + only_old) if both + only_old else math.inf if only_new else 1.0
    shares = clopper_pearson(alone, both + alone, (1 + conf) / 2)
    low, high = clopper_pearson(only_new, alone, (1 + conf) / 2)
    return ratio, min(_ratio(share, low) for share in shares), max(_ratio(share, high) for share in shares)


def _ratio(alone: float, new: float) -> float:
    return (1 - alone + alone * new) / (1 - alone * new) if alone * new < 1 else math.inf


# Up to this many discordant pairs the exact McNemar tail is summed in integers, beyond it in floating point.
_INTEGER_MCNEMAR_LIMIT = 1_000


def mcnemar_exact(b: int, c: int) -> dict[str, Any]:
    """Return the two-sided exact McNemar p-value for discordant counts ``b`` and ``c``.

    ``b`` counts shots where only the first arm fails, and ``c`` counts the reverse.
    Under the null, discordant pairs follow Binomial(b + c, 1/2), so the two-sided
    p-value is twice the lower tail at ``min(b, c)``, capped at 1. Up to 1,000
    discordant pairs, the tail is summed in integers. Above 1,000, it is summed in
    floating point from the largest term, matching the exact tail up to rounding
    without a normal approximation.
    """
    b, c = operator.index(b), operator.index(c)
    if b < 0 or c < 0:
        raise ValueError("discordant counts must be nonnegative")
    total = b + c
    if total == 0:
        return {"b": b, "c": c, "n_discordant": 0, "p_value": 1.0, "method": "no_discordant_pairs"}
    smaller = min(b, c)
    if total <= _INTEGER_MCNEMAR_LIMIT:
        from fractions import Fraction

        tail = sum(math.comb(total, index) for index in range(smaller + 1))
        return {"b": b, "c": c, "n_discordant": total,
                "p_value": min(1.0, float(Fraction(2 * tail, 2**total))), "method": "exact"}
    half = math.log(0.5)
    return {"b": b, "c": c, "n_discordant": total,
            "p_value": min(1.0, 2 * _lower_tail(smaller, total, half, half)), "method": "exact_log_space"}
