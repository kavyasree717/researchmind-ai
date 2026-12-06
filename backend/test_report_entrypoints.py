from types import SimpleNamespace
from typing import cast
from unittest.mock import patch
from uuid import uuid4

import pytest
from fastapi import HTTPException

from app.api.agents import EvidenceItem, ReportRequest, report
from app.models.user import User


def _report_request(judge_results: dict) -> ReportRequest:
    return ReportRequest(
        query="What is agentic AI?",
        domain="technology",
        evidence=[
            EvidenceItem(
                evidence_id="E1",
                source_type="web",
                title="Accepted source",
                url="https://example.org/accepted",
                content="Accepted evidence text.",
            ),
            EvidenceItem(
                evidence_id="E2",
                source_type="web",
                title="Rejected source",
                url="https://example.org/rejected",
                content="Rejected evidence text.",
            ),
        ],
        critic_results={},
        trend_results={},
        verification_results={},
        judge_results=judge_results,
    )


def test_legacy_report_endpoint_uses_only_judge_accepted_evidence():
    request = _report_request({
        "accepted_evidence_ids": ["e1"],
        "rejected_evidence_ids": ["E2"],
    })
    current_user = cast(User, SimpleNamespace(id=uuid4()))

    with (
        patch(
            "app.api.agents.generate_research_report",
            return_value={"title": "Generated"},
        ) as generate_report,
    ):
        response = report(request, current_user=current_user)

    assert response["report"]["title"] == "Generated"
    accepted_evidence = [request.evidence[0].model_dump()]
    generate_report.assert_called_once()
    assert generate_report.call_args.kwargs["evidence"] == accepted_evidence


def test_legacy_report_endpoint_withholds_report_without_judge_decision():
    request = _report_request({
        "accepted_evidence_ids": [],
        "rejected_evidence_ids": [],
    })
    current_user = cast(User, SimpleNamespace(id=uuid4()))

    with patch(
        "app.api.agents.generate_research_report",
        return_value={"sources": [], "report_markdown": "Insufficient evidence"},
    ) as generate_report:
        response = report(request, current_user=current_user)

    report_data = response["report"]
    assert report_data["sources"] == []
    assert report_data["report_markdown"] == "Insufficient evidence"
    assert generate_report.call_args.kwargs["evidence"] == []


def test_legacy_report_endpoint_rejects_unknown_judge_evidence_ids():
    request = _report_request({
        "accepted_evidence_ids": ["UNKNOWN"],
        "rejected_evidence_ids": [],
    })
    current_user = cast(User, SimpleNamespace(id=uuid4()))

    with (
        patch("app.api.agents.generate_research_report") as generate_report,
        pytest.raises(HTTPException) as exc_info,
    ):
        report(request, current_user=current_user)

    assert exc_info.value.status_code == 422
    generate_report.assert_not_called()
