"""End-to-end checks for the monitoring blocks on /api/stats.

The maths is unit-tested in test_metrics.py; this covers the wiring - that the
telemetry columns are queried, aggregated and shaped correctly, and that the
endpoint stays honest when the data behind a metric is missing.

Rows are built with the same generator the demo seeder uses, so the two cannot
drift apart.
"""

import random
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

from sqlmodel import Session

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scripts.seed_demo_data import build_rows  # noqa: E402

from app.models.db import AnalysisResult  # noqa: E402


def _populate(engine, rows):
    with Session(engine) as session:
        session.add_all(rows)
        session.commit()


def _seeded(engine, n=400, seed=7):
    """Insert generated rows and return a plain summary of them.

    The summary is taken before the session closes: the ORM instances detach on
    commit, so reading an attribute off one afterwards raises.
    """
    rows = build_rows(n, random.Random(seed))
    summary = {
        "n": len(rows),
        "fallback_used": sum(1 for r in rows if r.fallback_used),
        "reviewed": sum(1 for r in rows if r.review_status == "reviewed"),
        "pending": sum(1 for r in rows if r.review_status == "pending"),
    }
    _populate(engine, rows)
    return summary


# --- shape -------------------------------------------------------------------


def test_stats_on_empty_db_reports_nulls_not_zeros(isolated_client):
    body = isolated_client.get("/api/stats").json()

    assert body["total_analyses"] == 0
    assert body["latency_ms"]["p95"] is None
    assert body["reliability"]["fallback_rate"] is None
    assert body["drift"] is None
    assert body["review_queue"]["cohens_kappa"] is None
    # A rate of None means "not measured". Zero would claim the fallback never
    # fired, which is a different and wrong statement.
    assert body["reliability"]["fallback_rate"] != 0


def test_stats_exposes_every_monitoring_block(isolated_client, isolated_db):
    _seeded(isolated_db)
    body = isolated_client.get("/api/stats").json()

    for block in (
        "latency_ms",
        "reliability",
        "hallucination_risk",
        "drift",
        "cache_savings",
        "review_queue",
    ):
        assert block in body, f"missing {block}"


# --- latency -----------------------------------------------------------------


def test_latency_percentiles_are_ordered(isolated_client, isolated_db):
    _seeded(isolated_db)
    latency = isolated_client.get("/api/stats").json()["latency_ms"]

    assert latency["n"] > 0
    assert latency["p50"] <= latency["p95"] <= latency["p99"] <= latency["max"]


def test_latency_ignores_rows_without_timing(isolated_client, isolated_db):
    # Rows predating the duration_ms column must not be counted as 0ms.
    _populate(
        isolated_db,
        [
            AnalysisResult(
                text="legacy row",
                input_type="text",
                label="Real",
                confidence=0.8,
                explanation="-",
            )
        ],
    )
    rows = build_rows(60, random.Random(3))
    _populate(isolated_db, rows)

    body = isolated_client.get("/api/stats").json()
    assert body["total_analyses"] == 61
    assert body["latency_ms"]["n"] == 60
    assert body["latency_ms"]["p50"] > 0


# --- reliability -------------------------------------------------------------


def test_reliability_rates_are_fractions_with_their_denominator(
    isolated_client, isolated_db
):
    seeded = _seeded(isolated_db)
    reliability = isolated_client.get("/api/stats").json()["reliability"]

    assert reliability["measured_over"] == seeded["n"]
    for key in (
        "fallback_rate",
        "degraded_rate",
        "guardrail_violation_rate",
        "escalation_rate",
    ):
        assert 0.0 <= reliability[key] <= 1.0


def test_fallback_rate_matches_the_underlying_rows(isolated_client, isolated_db):
    seeded = _seeded(isolated_db)
    expected = seeded["fallback_used"] / seeded["n"]

    reported = isolated_client.get("/api/stats").json()["reliability"]["fallback_rate"]
    assert abs(reported - expected) < 0.0001


# --- hallucination risk ------------------------------------------------------


def test_hallucination_risk_distribution_counts_every_row(isolated_client, isolated_db):
    seeded = _seeded(isolated_db)
    reported = isolated_client.get("/api/stats").json()["hallucination_risk"]

    assert sum(reported.values()) == seeded["n"]
    assert set(reported) <= {"low", "medium", "high", "unknown"}


# --- drift -------------------------------------------------------------------


def test_drift_reports_psi_between_the_two_windows(isolated_client, isolated_db):
    # The seeder deliberately shifts confidence downward in the most recent
    # week, so this must register rather than report "stable".
    _seeded(isolated_db, n=600)
    drift = isolated_client.get("/api/stats").json()["drift"]

    assert drift is not None
    assert drift["metric"] == "confidence"
    assert drift["psi"] > 0
    assert drift["n_expected"] > 0 and drift["n_actual"] > 0
    assert drift["interpretation"] in {
        "stable",
        "moderate shift",
        "significant shift",
    }


def test_drift_is_none_without_enough_history(isolated_client, isolated_db):
    now = datetime.now(timezone.utc)
    _populate(
        isolated_db,
        [
            AnalysisResult(
                text=f"row {i}",
                input_type="text",
                label="Real",
                confidence=0.7,
                explanation="-",
                created_at=now - timedelta(hours=i),
            )
            for i in range(5)
        ],
    )
    assert isolated_client.get("/api/stats").json()["drift"] is None


# --- review queue ------------------------------------------------------------


def test_review_queue_reports_kappa_beside_raw_agreement(isolated_client, isolated_db):
    _seeded(isolated_db)
    queue = isolated_client.get("/api/stats").json()["review_queue"]

    assert queue["reviewed"] > 0
    assert 0.0 <= queue["agreement_rate"] <= 1.0
    # Kappa corrects for chance, so it should sit below raw agreement on this
    # imbalanced verdict mix.
    assert queue["cohens_kappa"] < queue["agreement_rate"]


def test_time_to_review_is_measured_only_over_reviewed_rows(
    isolated_client, isolated_db
):
    seeded = _seeded(isolated_db)
    reviewed = seeded["reviewed"]

    queue = isolated_client.get("/api/stats").json()["review_queue"]
    assert queue["time_to_review_ms"]["n"] == reviewed
    assert queue["time_to_review_ms"]["p50"] > 0


# --- cache -------------------------------------------------------------------


def test_cache_savings_is_null_on_a_cold_cache(isolated_client, isolated_db):
    _seeded(isolated_db, n=60)
    savings = isolated_client.get("/api/stats").json()["cache_savings"]

    assert savings["lookups"] == 0
    assert savings["hit_rate"] is None
