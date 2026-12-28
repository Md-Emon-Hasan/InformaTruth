from typing import Optional
from datetime import datetime, timezone
from sqlmodel import Field, SQLModel


class AnalysisResult(SQLModel, table=True):
    id: Optional[int] = Field(default=None, primary_key=True)
    text: str = Field(index=True)  # Store the input text (or a snippet if too long)
    input_type: str
    label: str
    confidence: float
    explanation: str
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))

    # Human-in-the-loop review queue. `human_verdict` is recorded alongside
    # the model's own `label`/`confidence` - it never overwrites them.
    needs_review: bool = Field(default=False, index=True)
    review_status: str = Field(default="none")  # "none" | "pending" | "reviewed"
    human_verdict: Optional[str] = Field(default=None)
    reviewed_at: Optional[datetime] = Field(default=None)

    # Operational telemetry. The graph already computes all of this per request
    # (see AgentState); persisting it is what makes /api/stats able to report
    # latency percentiles, fallback rate and guardrail rate instead of only
    # counts. All nullable: rows written before these columns existed keep NULL,
    # which the aggregates skip rather than counting as zero.
    duration_ms: Optional[float] = Field(default=None)
    fallback_used: Optional[bool] = Field(default=None)
    guardrail_violation_count: Optional[int] = Field(default=None)
    hallucination_risk: Optional[str] = Field(default=None, index=True)
    degraded: Optional[bool] = Field(default=None)
