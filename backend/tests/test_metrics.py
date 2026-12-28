"""Unit tests for the monitoring maths behind /api/stats.

These are pure functions over numbers, so they are tested directly rather than
through the API - the endpoint tests cover the wiring.
"""

from app.utils.metrics import (
    cache_savings,
    cohens_kappa,
    distribution,
    latency_summary,
    percentile,
    psi,
    rate,
)

# --- percentile --------------------------------------------------------------


def test_percentile_matches_linear_interpolation():
    values = [1, 2, 3, 4, 5]
    assert percentile(values, 0.50) == 3.0
    # pos = 4 * 0.95 = 3.8 -> 4 + (5 - 4) * 0.8
    assert percentile(values, 0.95) == 4.8
    assert percentile(values, 0.0) == 1.0
    assert percentile(values, 1.0) == 5.0


def test_percentile_handles_unsorted_and_single_values():
    assert percentile([9, 1, 5], 0.50) == 5.0
    assert percentile([42], 0.99) == 42.0


def test_percentile_is_none_when_nothing_to_measure():
    assert percentile([], 0.5) is None
    assert percentile([None, None], 0.5) is None


def test_percentile_skips_nulls_rather_than_counting_them():
    # Rows written before duration_ms existed must not drag the percentile down.
    assert percentile([None, 10, None, 20], 0.5) == 15.0


# --- latency summary ---------------------------------------------------------


def test_latency_summary_reports_n_alongside_percentiles():
    summary = latency_summary([100, 200, 300, 400, 500])
    assert summary["n"] == 5
    assert summary["p50"] == 300.0
    assert summary["max"] == 500.0


def test_latency_summary_empty_is_null_not_zero():
    summary = latency_summary([])
    assert summary["n"] == 0
    assert summary["p50"] is None
    assert summary["p95"] is None


# --- PSI ---------------------------------------------------------------------


def test_psi_is_near_zero_for_an_unchanged_distribution():
    sample = [i / 100 for i in range(100)]
    result = psi(sample, sample)
    assert result["psi"] < 0.01
    assert result["interpretation"] == "stable"


def test_psi_flags_a_clear_shift():
    # Confidence collapses from the high band into the low band.
    expected = [0.85 + (i % 10) / 100 for i in range(200)]
    actual = [0.15 + (i % 10) / 100 for i in range(200)]
    result = psi(expected, actual)
    assert result["psi"] > 0.25
    assert result["interpretation"] == "significant shift"


def test_psi_reports_the_moderate_band():
    # 15% of the mass moves into the top bin: enough to notice, not enough to
    # alarm. This lands between the 0.10 and 0.25 thresholds.
    expected = [(i % 100) / 100 for i in range(500)]
    moved = int(500 * 0.15)
    actual = [0.95] * moved + [(i % 100) / 100 for i in range(500 - moved)]
    result = psi(expected, actual)
    assert 0.10 <= result["psi"] < 0.25
    assert result["interpretation"] == "moderate shift"


def test_psi_returns_none_when_the_sample_is_too_small():
    assert psi([0.5, 0.6], [0.5, 0.7]) is None


def test_psi_survives_an_empty_bin():
    # Every value in one bin would make ln(0) blow up without the epsilon floor.
    expected = [0.05] * 50
    actual = [0.95] * 50
    result = psi(expected, actual)
    assert result is not None
    assert result["psi"] > 0


def test_psi_bins_sum_to_one():
    sample_a = [i / 200 for i in range(200)]
    sample_b = [i / 300 for i in range(300)]
    result = psi(sample_a, sample_b)
    assert abs(sum(b["expected_share"] for b in result["bins"]) - 1.0) < 1e-6
    assert abs(sum(b["actual_share"] for b in result["bins"]) - 1.0) < 1e-6


# --- Cohen's kappa -----------------------------------------------------------


def test_kappa_is_one_for_perfect_agreement():
    a = ["Fake", "Real", "Fake", "Real"]
    assert cohens_kappa(a, a) == 1.0


def test_kappa_corrects_for_an_imbalanced_label_mix():
    # 80% raw agreement, but both raters answer Fake 80% of the time, so most of
    # that agreement is chance. Hand-computed: (0.80 - 0.68) / (1 - 0.68).
    a = ["Fake"] * 70 + ["Real"] * 10 + ["Fake"] * 10 + ["Real"] * 10
    b = ["Fake"] * 70 + ["Real"] * 10 + ["Real"] * 10 + ["Fake"] * 10
    raw_agreement = sum(1 for x, y in zip(a, b) if x == y) / len(a)
    assert raw_agreement == 0.80
    assert cohens_kappa(a, b) == 0.375


def test_kappa_is_none_when_both_raters_used_one_label():
    # No chance-corrected signal exists here; reporting 1.0 would be a lie.
    assert cohens_kappa(["Fake"] * 10, ["Fake"] * 10) is None


def test_kappa_is_none_without_pairs():
    assert cohens_kappa([], []) is None


def test_kappa_can_be_negative_for_worse_than_chance():
    a = ["Fake", "Real"] * 10
    b = ["Real", "Fake"] * 10
    assert cohens_kappa(a, b) < 0


# --- small helpers -----------------------------------------------------------


def test_rate_guards_the_zero_denominator():
    assert rate(3, 4) == 0.75
    assert rate(0, 0) is None


def test_distribution_skips_unrecorded_rows():
    assert distribution(["low", "high", None, "low"]) == {"low": 2, "high": 1}


def test_cache_savings_aggregates_every_layer():
    blob = {
        "url_cache": {"hits": 30, "misses": 10, "hit_rate": 0.75},
        "classify_cache": {"hits": 10, "misses": 50, "hit_rate": 0.1667},
    }
    savings = cache_savings(blob)
    assert savings["lookups"] == 100
    assert savings["hits"] == 40
    assert savings["work_avoided"] == 0.4
    assert savings["by_layer"]["url_cache"] == 0.75


def test_cache_savings_on_a_cold_cache_is_null_not_zero():
    blob = {"url_cache": {"hits": 0, "misses": 0, "hit_rate": 0}}
    assert cache_savings(blob)["hit_rate"] is None
