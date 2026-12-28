"""Monitoring maths for /api/stats: latency percentiles, distribution drift,
and chance-corrected agreement.

Standard library only - these run inside a request handler on a few thousand
rows, so there is no reason to pull numpy into the serving path.

Every function is null-safe by design. The telemetry columns they read were
added after the table already had rows, so a column is routinely missing for
part of the history; the honest answer there is None, not zero.
"""

import math
from collections import Counter
from typing import Dict, Optional, Sequence

# PSI convention, as used by most drift tooling.
PSI_STABLE = 0.10
PSI_MODERATE = 0.25

# Probability mass substituted for an empty bin. Without it a single empty bin
# makes the log term infinite and the whole PSI meaningless.
_EPSILON = 1e-6


def percentile(values: Sequence[float], q: float) -> Optional[float]:
    """Linear-interpolated percentile, matching numpy's default method.

    `q` is a fraction: 0.95 for p95.
    """
    clean = sorted(v for v in values if v is not None)
    if not clean:
        return None
    if len(clean) == 1:
        return float(clean[0])

    pos = (len(clean) - 1) * q
    low = math.floor(pos)
    high = math.ceil(pos)
    if low == high:
        return float(clean[int(pos)])
    return float(clean[low] + (clean[high] - clean[low]) * (pos - low))


def latency_summary(values: Sequence[float]) -> Dict[str, Optional[float]]:
    """p50/p95/p99 plus the count they are based on.

    Percentiles over a handful of samples are not meaningful, so `n` travels
    with them - a p99 over 7 requests is just the maximum.
    """
    clean = [v for v in values if v is not None]
    if not clean:
        return {"n": 0, "p50": None, "p95": None, "p99": None, "max": None}
    return {
        "n": len(clean),
        "p50": round(percentile(clean, 0.50), 2),
        "p95": round(percentile(clean, 0.95), 2),
        "p99": round(percentile(clean, 0.99), 2),
        "max": round(max(clean), 2),
    }


def psi(
    expected: Sequence[float],
    actual: Sequence[float],
    bins: int = 10,
    lower: float = 0.0,
    upper: float = 1.0,
) -> Optional[Dict[str, object]]:
    """Population Stability Index between a reference and a current sample.

        PSI = sum over bins of (actual_share - expected_share)
                               * ln(actual_share / expected_share)

    Fixed-width bins over a known range, not quantile bins: the reference
    distribution here is a previous time window rather than a fixed training
    set, and quantile edges that move with it would mask the very shift this
    is meant to detect.

    Returns None when either sample is too small to say anything.
    """
    expected_clean = [v for v in expected if v is not None]
    actual_clean = [v for v in actual if v is not None]
    if len(expected_clean) < bins or len(actual_clean) < bins:
        return None

    width = (upper - lower) / bins

    def shares(sample):
        counts = [0] * bins
        for value in sample:
            idx = int((min(max(value, lower), upper) - lower) / width)
            counts[min(idx, bins - 1)] += 1
        return [c / len(sample) for c in counts]

    expected_shares = shares(expected_clean)
    actual_shares = shares(actual_clean)

    total = 0.0
    breakdown = []
    for i, (e, a) in enumerate(zip(expected_shares, actual_shares)):
        e_adj = max(e, _EPSILON)
        a_adj = max(a, _EPSILON)
        contribution = (a_adj - e_adj) * math.log(a_adj / e_adj)
        total += contribution
        breakdown.append(
            {
                "bin": f"{lower + i * width:.2f}-{lower + (i + 1) * width:.2f}",
                "expected_share": round(e, 4),
                "actual_share": round(a, 4),
                "contribution": round(contribution, 5),
            }
        )

    if total < PSI_STABLE:
        interpretation = "stable"
    elif total < PSI_MODERATE:
        interpretation = "moderate shift"
    else:
        interpretation = "significant shift"

    return {
        "psi": round(total, 4),
        "interpretation": interpretation,
        "thresholds": {"stable_below": PSI_STABLE, "significant_above": PSI_MODERATE},
        "n_expected": len(expected_clean),
        "n_actual": len(actual_clean),
        "bins": breakdown,
    }


def cohens_kappa(rater_a: Sequence[str], rater_b: Sequence[str]) -> Optional[float]:
    """Chance-corrected agreement between two raters over the same items.

    Raw agreement flatters any task with an imbalanced label mix: if 80% of
    reviewed items are FAKE, two raters who both guess FAKE every time agree
    80% of the time while sharing no judgement at all. Kappa removes the
    agreement expected from the marginals; 0 is chance, 1 is perfect.
    """
    pairs = [
        (a, b) for a, b in zip(rater_a, rater_b) if a is not None and b is not None
    ]
    if not pairs:
        return None

    n = len(pairs)
    observed = sum(1 for a, b in pairs if a == b) / n

    counts_a = Counter(a for a, _ in pairs)
    counts_b = Counter(b for _, b in pairs)
    expected = sum(
        (counts_a[label] / n) * (counts_b[label] / n)
        for label in set(counts_a) | set(counts_b)
    )

    if expected >= 1.0:
        # Both raters used a single identical label throughout: there is no
        # chance-corrected signal to report.
        return None
    return round((observed - expected) / (1 - expected), 4)


def rate(numerator: int, denominator: int) -> Optional[float]:
    """Share, or None when there is nothing to divide by."""
    if not denominator:
        return None
    return round(numerator / denominator, 4)


def distribution(values: Sequence[Optional[str]]) -> Dict[str, int]:
    """Counts by value, skipping rows where the field was never recorded."""
    return dict(Counter(v for v in values if v is not None))


def cache_savings(cache_stats_blob: Dict[str, Dict]) -> Dict[str, object]:
    """Turn per-layer hit rates into the figure that actually gets quoted:
    the share of work the cache avoided."""
    hits = sum(layer.get("hits", 0) for layer in cache_stats_blob.values())
    misses = sum(layer.get("misses", 0) for layer in cache_stats_blob.values())
    lookups = hits + misses
    return {
        "lookups": lookups,
        "hits": hits,
        "misses": misses,
        "hit_rate": rate(hits, lookups),
        "work_avoided": rate(hits, lookups),
        "by_layer": {
            name: layer.get("hit_rate") for name, layer in cache_stats_blob.items()
        },
    }
