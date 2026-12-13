"""Family-level 5,000x paired bootstrap confidence intervals (SPEC.md & 2-day plan)."""

from __future__ import annotations

import math
import random
from collections.abc import Mapping


def paired_family_bootstrap(
    left_by_family: Mapping[int, float],
    right_by_family: Mapping[int, float],
    *,
    n_resamples: int = 5000,
    seed: int = 17,
    alpha: float = 0.05,
) -> dict[str, float | int | bool]:
    """Compute paired (left - right) difference and percentile 95% CI by resampling families with replacement."""
    if n_resamples <= 0 or not 0 < alpha < 1:
        raise ValueError("Require positive n_resamples and 0 < alpha < 1.")
    if left_by_family.keys() != right_by_family.keys():
        raise ValueError("Paired bootstrap requires identical family_ids on both sides.")
    common_fids = sorted(left_by_family)
    n = len(common_fids)
    if n == 0:
        raise ValueError("No overlapping family_ids for paired bootstrap.")

    diffs = [float(left_by_family[f]) - float(right_by_family[f]) for f in common_fids]
    if not all(map(math.isfinite, diffs)):
        raise ValueError("Paired differences must be finite.")
    observed_diff = sum(diffs) / n

    rng = random.Random(seed)
    boot_means: list[float] = []
    for _ in range(n_resamples):
        acc = 0.0
        for _ in range(n):
            acc += diffs[rng.randrange(n)]
        boot_means.append(acc / n)

    boot_means.sort()
    lo_idx = max(0, math.floor((alpha / 2.0) * n_resamples))
    hi_idx = min(n_resamples - 1, math.ceil((1.0 - alpha / 2.0) * n_resamples) - 1)
    ci_low = boot_means[lo_idx]
    ci_high = boot_means[hi_idx]
    crosses_zero = ci_low <= 0.0 <= ci_high

    return {
        "n_families": n,
        "diff_left_minus_right": observed_diff,
        "ci95_low": ci_low,
        "ci95_high": ci_high,
        "crosses_zero": crosses_zero,
    }


def family_bootstrap_mean(
    values_by_family: Mapping[int, float],
    *,
    n_resamples: int = 5000,
    seed: int = 17,
    alpha: float = 0.05,
) -> dict[str, float | int | bool]:
    """Compute single-sample family-level mean and percentile 95% CI by resampling families."""
    if n_resamples <= 0 or not 0 < alpha < 1:
        raise ValueError("Require positive n_resamples and 0 < alpha < 1.")
    fids = sorted(values_by_family)
    n = len(fids)
    if n == 0:
        raise ValueError("No families supplied for bootstrap mean.")

    vals = [float(values_by_family[f]) for f in fids]
    if not all(map(math.isfinite, vals)):
        raise ValueError("Family values must be finite.")
    observed = sum(vals) / n

    rng = random.Random(seed)
    boot_means: list[float] = []
    for _ in range(n_resamples):
        acc = 0.0
        for _ in range(n):
            acc += vals[rng.randrange(n)]
        boot_means.append(acc / n)

    boot_means.sort()
    lo_idx = max(0, math.floor((alpha / 2.0) * n_resamples))
    hi_idx = min(n_resamples - 1, math.ceil((1.0 - alpha / 2.0) * n_resamples) - 1)
    ci_low = boot_means[lo_idx]
    ci_high = boot_means[hi_idx]
    return {
        "n_families": n,
        "mean": observed,
        "ci95_low": ci_low,
        "ci95_high": ci_high,
        "crosses_zero": ci_low <= 0.0 <= ci_high,
    }
