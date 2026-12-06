"""Phase 9 end-to-end system tests covering the full LangGraph 6-agent pipeline across domains and edge cases."""

import json
from types import SimpleNamespace
from uuid import uuid4

from app.services import (
    critic_agent,
    embeddings,
    fact_verification_agent,
    judge_agent,
    query_analyzer,
    report_agent,
    research_agent,
    research_graph,
    trend_agent,
)


def _llm_resp(payload: dict):
    return SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=json.dumps(payload)))],
        model="phase9-test-model",
        usage=None,
    )


def _fake_embed(texts):
    return [[1.0, 0.0, 0.0, 0.0] for _ in texts]


def _stub_memory_empty(monkeypatch):
    monkeypatch.setattr("app.services.embeddings.embed_texts", _fake_embed)
    monkeypatch.setattr(research_agent, "embed_texts", _fake_embed)
    monkeypatch.setattr(query_analyzer, "_SEM_VECTORS", None)
    monkeypatch.setattr(query_analyzer, "_SEM_LABELS", None)
    monkeypatch.setattr(
        research_agent,
        "cached_provider_call",
        lambda _provider, _key, fn, **_kw: fn(),
    )
    monkeypatch.setattr(
        research_graph,
        "inspect_research_memory",
        lambda **_kwargs: {
            "action": "RESEARCH",
            "memory": {"found": False, "evidence_count": 0},
            "evidence": [],
        },
    )
    monkeypatch.setattr(
        research_graph,
        "search_relevant_memory_evidence",
        lambda **_kwargs: [],
    )


def test_full_six_agent_workflow_end_to_end_healthcare_and_technology(monkeypatch):
    """Run all 6 agents + LangGraph orchestration from query analysis to validated 4-section report."""
    _stub_memory_empty(monkeypatch)

    monkeypatch.setattr(
        research_agent,
        "search_web",
        lambda *_args, **_kwargs: [
            {
                "title": "AI Radiology Triage Clinical Benchmark",
                "url": "https://nature.com/articles/ai-radiology-2025",
                "content": (
                    "Deep learning triage reduced urgent chest CT review latency by 27% "
                    "across four academic hospitals in 2025 while preserving clinician sign-off."
                ),
                "published_date": "2025-03-10",
            },
            {
                "title": "Hospital EHR Integration Bottlenecks",
                "url": "https://who.int/publications/ehr-ai-integration",
                "content": (
                    "Hospitals deploying AI imaging tools cite PACS interoperability and "
                    "alert fatigue as primary rollout barriers."
                ),
                "published_date": "2025-02-18",
            },
        ],
    )
    monkeypatch.setattr(
        research_agent,
        "search_open_academic",
        lambda *_args, **_kwargs: [
            {
                "title": "Prospective Sensitivity of Thoracic AI Screening",
                "url": "https://openalex.org/W9001",
                "content": (
                    "A 2025 peer-reviewed study reported 94% nodule detection sensitivity "
                    "for combined radiologist-plus-AI screening versus 86% standalone."
                ),
                "published_date": "2025-01-20",
                "authors": ["L. Chen", "R. Nair"],
                "venue": "Lancet Digital Health",
                "doi": "10.1016/test-9001",
            }
        ],
    )
    monkeypatch.setattr(
        research_agent,
        "search_domain_sources",
        lambda *_args, **_kwargs: ([], {"queries_attempted": 1, "candidates": 0, "providers_used": []}),
    )
    monkeypatch.setattr(
        research_agent,
        "_collect_documents",
        lambda *_args, **_kwargs: (
            [
                {
                    "source_type": "document",
                    "document_id": "doc-1",
                    "title": "Uploaded Clinical Audit PDF",
                    "url": "",
                    "content": (
                        "Internal hospital audit confirmed radiology turnaround improved after "
                        "embedding PACS triage flags without replacing attending physicians."
                    ),
                    "published_date": "2025-02-01",
                    "freshness_status": "fresh",
                    "relevance_score": 0.91,
                }
            ],
            {"requested": True, "retrieved": 1, "accepted": 1, "fresh_count": 1, "stale_count": 0},
        ),
    )

    monkeypatch.setattr(
        query_analyzer,
        "create_chat_completion",
        lambda **_kwargs: _llm_resp({
            "domain": "healthcare",
            "domains": ["healthcare", "technology"],
            "intent": "trend_analysis",
            "complexity": "broad",
            "research_focus": "Evaluate clinical effectiveness, workflow adoption, and emerging trends of AI in medical imaging.",
            "query_interpretation": "Assess diagnostic accuracy, deployment barriers, and recent clinical trends of AI medical imaging.",
            "material_ambiguities": [],
            "missing_context": ["specific hospital budget tier"],
            "assumptions": ["clinical diagnostic imaging scope"],
            "expected_answer_type": "comprehensive research synthesis",
            "research_dimensions": [
                "diagnostic sensitivity and clinical accuracy",
                "hospital workflow and PACS integration",
                "emerging deployment trends",
            ],
            "search_queries": [
                "AI medical imaging clinical sensitivity benchmark 2025",
                "hospital AI radiology PACS integration barriers",
            ],
            "needs_latest": True,
        }),
    )

    monkeypatch.setattr(
        critic_agent,
        "create_chat_completion",
        lambda **_kwargs: _llm_resp({
            "overall_assessment": "Strong multi-source coverage across peer-reviewed imaging metrics, web reports, and internal audit documents.",
            "evidence_strength": "strong",
            "evidence_coverage": [
                "Diagnostic sensitivity gains supported by scholarly study [E3] and web benchmark [E2].",
                "PACS integration and alert fatigue documented across WHO web source and uploaded audit PDF.",
            ],
            "background_needed": [
                "Briefly explain how clinician-in-the-loop triage differs from autonomous diagnosis."
            ],
            "weaknesses": ["Limited longitudinal outpatient cost data."],
            "missing_dimensions": [],
            "missing_information": ["long-term reimbursement economics"],
            "unsupported_claims": [],
            "recommendations": ["Connect sensitivity improvements to real-world PACS workflow constraints."],
            "follow_up_search_queries": [],
            "needs_more_research": False,
        }),
    )

    monkeypatch.setattr(
        trend_agent,
        "create_chat_completion",
        lambda **_kwargs: _llm_resp({
            "overall_assessment": "Clinical AI is shifting from standalone evaluation models to workflow-embedded triage.",
            "trends": [
                {
                    "trend": "Workflow-embedded PACS triage adoption",
                    "development_kind": "emerging",
                    "description": "Hospitals increasingly prioritize direct PACS integration over standalone inference dashboards.",
                    "supporting_evidence_ids": ["E1", "E2"],
                    "confidence": "high",
                }
            ],
            "emerging_patterns": ["Human-plus-AI collaborative screening outperforms standalone readers."],
            "future_directions": ["Standardized interoperability protocols for radiology alert governance."],
            "research_gaps": ["Multi-year outpatient outcome tracking."],
        }),
    )

    monkeypatch.setattr(
        fact_verification_agent,
        "create_chat_completion",
        lambda **_kwargs: _llm_resp({
            "overall_assessment": "Core diagnostic and workflow claims are well supported across independent sources.",
            "verified_claims": [
                {
                    "claim": "Combined radiologist-plus-AI screening reached 94% nodule sensitivity versus 86% standalone.",
                    "supporting_evidence_ids": ["E1", "E2", "E3", "E4"],
                    "confidence": "high",
                    "verification_status": "Verified",
                },
                {
                    "claim": "AI triage reduced urgent chest CT review latency by 27% across four academic hospitals.",
                    "supporting_evidence_ids": ["E1", "E2"],
                    "confidence": "high",
                    "verification_status": "Verified",
                },
            ],
            "contradicted_claims": [],
            "insufficient_evidence_claims": [
                {
                    "claim": "AI triage reduces multi-year hospital operating expenditures by half.",
                    "reason": "No longitudinal financial evidence retrieved.",
                    "verification_status": "Unverified",
                }
            ],
            "requires_judge": True,
        }),
    )

    monkeypatch.setattr(
        judge_agent,
        "create_chat_completion",
        lambda **_kwargs: _llm_resp({
            "conflict_decisions": [],
            "preferred_evidence": ["E1", "E2", "E3", "E4"],
            "unresolved_conflicts": [],
            "accepted_evidence_ids": ["E1", "E2", "E3", "E4"],
            "rejected_evidence_ids": [],
            "reasoning": "All four evidence sources are consistent and complementary across accuracy and operational workflow.",
            "confidence": "high",
        }),
    )

    def fake_report_completion(**kwargs):
        system_msg = kwargs["messages"][0]["content"]
        if "citation-support auditor" in system_msg:
            # Parse statements sent to auditor and classify accurately
            user_prompt = kwargs["messages"][-1]["content"]
            marker = "STATEMENTS:\n"
            start = user_prompt.index(marker) + len(marker)
            end = user_prompt.index("\n\nSOURCES:")
            stmts = json.loads(user_prompt[start:end])
            return _llm_resp({
                "decisions": [
                    {
                        "statement_index": s["statement_index"],
                        "classification": "source_supported" if s["citation_ids"] else "background_context",
                        "supported_source_ids": s["citation_ids"],
                        "redundant": False,
                    }
                    for s in stmts
                ]
            })
        return _llm_resp({
            "title": "AI in Medical Imaging: Clinical Accuracy and Hospital Integration",
            "explanation": [
                "Clinician-in-the-loop triage prioritizes urgent scans for human review rather than replacing physician sign-off. "
                "Deep learning triage cut urgent chest CT review latency by 27% across four academic hospitals [E2].",
                "Peer-reviewed prospective screening recorded 94% lung nodule sensitivity when radiologists worked alongside AI versus 86% standalone [E3].",
                "Hospital rollouts still face PACS interoperability constraints and clinician alert fatigue [E4]. "
                "Internal hospital audit data reinforces that embedding flags directly into PACS improves turnaround while retaining attending review [E1].",
            ],
            "key_points": [
                "Urgent chest CT triage latency dropped 27% across four academic hospitals [E2].",
                "Combined radiologist-plus-AI screening achieved 94% nodule sensitivity compared with 86% standalone [E3].",
                "PACS interoperability limits and alert fatigue remain primary deployment bottlenecks [E4].",
                "Internal hospital audits verify faster radiology turnaround without removing attending physician sign-off [E1].",
            ],
            "conclusion": (
                "AI imaging tools measurably improve diagnostic sensitivity and urgent scan turnaround [E2] [E3], "
                "while sustainable hospital adoption depends on PACS workflow integration and alert governance [E1] [E4]."
            ),
            "uncertainties": ["Long-term outpatient reimbursement economics were not established in retrieved studies."],
        })

    monkeypatch.setattr(report_agent, "create_chat_completion", fake_report_completion)

    state = {
        "query": "What are the latest advances and challenges of AI in medical imaging?",
        "domain": None,
        "user": SimpleNamespace(id=uuid4(), email="test@example.com"),
        "db": None,
        "use_web": True,
        "use_documents": True,
    }
    result = research_graph.research_workflow.invoke(state)

    trace = result["trace"]
    for agent_name in ("research", "critic", "trend", "fact_verification", "judge", "report"):
        assert trace[agent_name]["executed"] is True, f"{agent_name} did not execute"
        assert trace[agent_name]["succeeded"] is True, f"{agent_name} did not succeed"

    assert result["critic_results"]["evidence_coverage"]
    assert result["critic_results"]["background_needed"]
    assert result["trend_results"]["trends"][0]["development_kind"] == "emerging"

    report = result["report"]
    assert report["evidence_status"]["output_validation_issues"] == []
    assert "## 1. Clear Explanation" in report["report_markdown"]
    assert "## 2. Key Insights" in report["report_markdown"]
    assert "## 3. Conclusion" in report["report_markdown"]
    assert "## 4. References" in report["report_markdown"]
    assert "Scope note:" not in report["report_markdown"]
    assert "Context:" not in report["report_markdown"]
    assert "Evidence quality notice" not in report["report_markdown"]
    assert len(report["sources"]) >= 3


def test_historical_review_workflow_routes_trend_and_chronology(monkeypatch):
    """Historical review queries automatically select trend_agent and preserve historical kind."""
    _stub_memory_empty(monkeypatch)

    monkeypatch.setattr(
        research_agent,
        "search_web",
        lambda *_args, **_kwargs: [
            {
                "title": "Evolution of Electric Vehicle Batteries",
                "url": "https://energy.gov/eere/ev-battery-history",
                "content": (
                    "Lead-acid packs dominated early 1990s prototypes before nickel-metal hydride "
                    "and lithium-ion cells enabled modern highway-range EVs in the 2010s."
                ),
                "published_date": "2024-11-01",
            }
        ],
    )
    monkeypatch.setattr(research_agent, "search_open_academic", lambda *_args, **_kwargs: [])
    monkeypatch.setattr(
        research_agent,
        "search_domain_sources",
        lambda *_args, **_kwargs: ([], {"queries_attempted": 1, "candidates": 0, "providers_used": []}),
    )
    monkeypatch.setattr(research_agent, "_collect_documents", lambda *_args, **_kwargs: ([], {"requested": True, "accepted": 0}))

    monkeypatch.setattr(
        query_analyzer,
        "create_chat_completion",
        lambda **_kwargs: _llm_resp({
            "domain": "automotive",
            "domains": ["automotive"],
            "intent": "historical_review",
            "complexity": "moderate",
            "research_focus": "Trace the historical evolution of EV battery chemistries.",
            "research_dimensions": ["early lead-acid era", "nickel-metal hydride transition", "lithium-ion dominance"],
            "search_queries": ["history of electric vehicle battery technologies"],
            "needs_latest": False,
        }),
    )
    monkeypatch.setattr(
        critic_agent,
        "create_chat_completion",
        lambda **_kwargs: _llm_resp({
            "overall_assessment": "Core historical stages are covered.",
            "evidence_strength": "moderate",
            "evidence_coverage": ["Chronology from lead-acid to lithium-ion documented."],
            "background_needed": ["Explain why gravimetric energy density drove chemistry transitions."],
            "weaknesses": [],
            "missing_dimensions": [],
            "missing_information": [],
            "unsupported_claims": [],
            "recommendations": [],
            "follow_up_search_queries": [],
            "needs_more_research": False,
        }),
    )
    monkeypatch.setattr(
        trend_agent,
        "create_chat_completion",
        lambda **_kwargs: _llm_resp({
            "overall_assessment": "Clear multi-decade progression toward higher energy density.",
            "trends": [
                {
                    "trend": "Transition from lead-acid to lithium-ion chemistries",
                    "development_kind": "historical",
                    "description": "Chemically denser packs replaced legacy lead-acid designs by the 2010s.",
                    "supporting_evidence_ids": ["E1"],
                    "confidence": "high",
                }
            ],
            "emerging_patterns": [],
            "future_directions": [],
            "research_gaps": [],
        }),
    )
    monkeypatch.setattr(
        fact_verification_agent,
        "create_chat_completion",
        lambda **_kwargs: _llm_resp({
            "overall_assessment": "Historical progression confirmed.",
            "verified_claims": [{
                "claim": "EV packs moved from lead-acid to NiMH and lithium-ion by the 2010s.",
                "supporting_evidence_ids": ["E1"],
                "confidence": "high",
                "verification_status": "Verified",
            }],
            "contradicted_claims": [],
            "insufficient_evidence_claims": [],
            "requires_judge": False,
        }),
    )
    monkeypatch.setattr(
        judge_agent,
        "create_chat_completion",
        lambda **_kwargs: _llm_resp({
            "conflict_decisions": [],
            "preferred_evidence": ["E1"],
            "unresolved_conflicts": [],
            "accepted_evidence_ids": ["E1"],
            "rejected_evidence_ids": [],
            "reasoning": "Single primary government source accepted.",
            "confidence": "moderate",
        }),
    )
    monkeypatch.setattr(
        report_agent,
        "request_report_json",
        lambda _prompt: {
            "title": "Historical Evolution of Electric Vehicle Batteries",
            "explanation": [
                "Gravimetric energy density determines how far an electric vehicle can travel per unit of battery mass. "
                "Early 1990s prototypes relied on lead-acid packs before nickel-metal hydride and lithium-ion cells enabled highway range in the 2010s [E1]."
            ],
            "key_points": [
                "EV battery architectures progressed chronologically from lead-acid through NiMH to lithium-ion by the 2010s [E1]."
            ],
            "conclusion": "Decades of electrochemical progress moved EVs from heavy lead-acid prototypes to highway-capable lithium-ion packs [E1].",
            "uncertainties": [],
        },
    )
    monkeypatch.setattr(
        report_agent,
        "_request_citation_support_decisions",
        lambda stmts, _srcs: (
            {
                s["statement_index"]: {
                    "classification": "source_supported" if s["citation_ids"] else "background_context",
                    "supported_source_ids": s["citation_ids"],
                    "redundant": False,
                }
                for s in stmts
            },
            "completed",
        ),
    )

    result = research_graph.research_workflow.invoke({
        "query": "Trace the history of electric vehicle batteries",
        "domain": None,
        "user": SimpleNamespace(id=uuid4(), email="test@example.com"),
        "db": None,
        "use_web": True,
        "use_documents": True,
    })

    assert "trend" in research_graph.get_selected_agents(result["analysis"])
    assert result["trace"]["trend"]["executed"] is True
    assert result["trend_results"]["trends"][0]["development_kind"] == "historical"
    assert result["report"]["evidence_status"]["output_validation_issues"] == []


def test_zero_evidence_workflow_returns_clean_context_fallback_without_leaks(monkeypatch):
    """When all retrieval providers return empty, workflow finishes cleanly with zero diagnostic leaks."""
    _stub_memory_empty(monkeypatch)
    monkeypatch.setattr(research_agent, "search_web", lambda *_args, **_kwargs: [])
    monkeypatch.setattr(research_agent, "search_open_academic", lambda *_args, **_kwargs: [])
    monkeypatch.setattr(
        research_agent,
        "search_domain_sources",
        lambda *_args, **_kwargs: ([], {"queries_attempted": 1, "candidates": 0, "providers_used": []}),
    )
    monkeypatch.setattr(research_agent, "_collect_documents", lambda *_args, **_kwargs: ([], {"requested": True, "accepted": 0}))

    monkeypatch.setattr(
        query_analyzer,
        "create_chat_completion",
        lambda **_kwargs: _llm_resp({
            "domain": "scientific_research",
            "domains": ["scientific_research"],
            "intent": "explanation",
            "complexity": "simple",
            "research_focus": "Explain CRISPR-Cas9 gene editing mechanism.",
            "research_dimensions": ["guide RNA targeting", "Cas9 cleavage"],
            "search_queries": ["CRISPR Cas9 mechanism"],
            "needs_latest": False,
        }),
    )
    monkeypatch.setattr(
        report_agent,
        "request_report_json",
        lambda _prompt: {
            "title": "How CRISPR-Cas9 Gene Editing Works",
            "explanation": [
                "CRISPR-Cas9 pairs a programmable guide RNA sequence with the Cas9 endonuclease to target specific DNA loci.",
                "Once bound next to a PAM motif, Cas9 introduces a double-strand break that cellular repair pathways resolve.",
            ],
            "key_points": [
                "Guide RNA complementarity directs Cas9 to a chosen genomic target.",
                "Cellular NHEJ and HDR pathways determine whether edits disrupt or rewrite sequences.",
            ],
            "conclusion": "Programmable guide RNA and site-specific cleavage make CRISPR-Cas9 a versatile molecular editing platform.",
            "uncertainties": ["Live source retrieval was unavailable during this run."],
        },
    )

    result = research_graph.research_workflow.invoke({
        "query": "How does CRISPR-Cas9 gene editing work?",
        "domain": None,
        "user": SimpleNamespace(id=uuid4(), email="test@example.com"),
        "db": None,
        "use_web": True,
        "use_documents": True,
    })

    report = result["report"]
    assert report["answer_grounded"] is False
    assert report["evidence_sufficient"] is False
    assert report["sources"] == []
    assert report["evidence_status"]["output_validation_issues"] == []
    assert "Context:" not in report["report_markdown"]
    assert "Context only" not in report["report_markdown"]
    assert "Scope note:" not in report["report_markdown"]
    assert "CRISPR-Cas9 pairs a programmable guide RNA" in report["report_markdown"]


def test_judge_rejection_excludes_unreliable_source_from_final_report(monkeypatch):
    """Rejected evidence IDs from Judge must never appear in report sources or citations."""
    _stub_memory_empty(monkeypatch)
    monkeypatch.setattr(
        research_agent,
        "search_web",
        lambda *_args, **_kwargs: [
            {
                "title": "Central Bank Inflation Brief",
                "url": "https://imf.org/en/Publications/inflation-2025",
                "content": "Core services inflation moderated to 2.9% across advanced economies in early 2025.",
                "published_date": "2025-02-01",
            },
            {
                "title": "Unverified Blog Speculation",
                "url": "https://reddit.com/r/economy/post123",
                "content": "Inflation hit 40% overnight everywhere.",
                "published_date": "2025-02-02",
            },
        ],
    )
    monkeypatch.setattr(research_agent, "search_open_academic", lambda *_args, **_kwargs: [])
    monkeypatch.setattr(
        research_agent,
        "search_domain_sources",
        lambda *_args, **_kwargs: ([], {"queries_attempted": 1, "candidates": 0, "providers_used": []}),
    )
    monkeypatch.setattr(research_agent, "_collect_documents", lambda *_args, **_kwargs: ([], {"requested": True, "accepted": 0}))

    monkeypatch.setattr(
        query_analyzer,
        "create_chat_completion",
        lambda **_kwargs: _llm_resp({
            "domain": "economics",
            "domains": ["economics"],
            "intent": "fact_check",
            "complexity": "moderate",
            "research_focus": "Assess 2025 inflation trends across advanced economies.",
            "research_dimensions": ["core services inflation", "macroeconomic indicators"],
            "search_queries": ["advanced economies inflation 2025 IMF"],
            "needs_latest": True,
        }),
    )
    monkeypatch.setattr(
        critic_agent,
        "create_chat_completion",
        lambda **_kwargs: _llm_resp({
            "overall_assessment": "One authoritative IMF source contrasts with an unreliable social post.",
            "evidence_strength": "moderate",
            "evidence_coverage": ["IMF brief provides official 2025 core services inflation figure."],
            "background_needed": ["Distinguish headline from core services inflation."],
            "weaknesses": ["Social post lacks empirical support."],
            "missing_dimensions": [],
            "missing_information": [],
            "unsupported_claims": ["Inflation hit 40% overnight everywhere."],
            "recommendations": ["Rely on institutional macroeconomic reporting."],
            "follow_up_search_queries": [],
            "needs_more_research": False,
        }),
    )
    monkeypatch.setattr(
        trend_agent,
        "create_chat_completion",
        lambda **_kwargs: _llm_resp({
            "overall_assessment": "Gradual services disinflation across advanced economies.",
            "trends": [{
                "trend": "Services disinflation in 2025",
                "development_kind": "emerging",
                "description": "Core services inflation moderated to 2.9%.",
                "supporting_evidence_ids": ["E1"],
                "confidence": "high",
            }],
            "emerging_patterns": [],
            "future_directions": [],
            "research_gaps": [],
        }),
    )
    monkeypatch.setattr(
        fact_verification_agent,
        "create_chat_completion",
        lambda **_kwargs: _llm_resp({
            "overall_assessment": "IMF figure verified; blog claim contradicted.",
            "verified_claims": [{
                "claim": "Core services inflation moderated to 2.9% across advanced economies in early 2025.",
                "supporting_evidence_ids": ["E1"],
                "confidence": "high",
                "verification_status": "Verified",
            }],
            "contradicted_claims": [{
                "claim": "Inflation hit 40% overnight everywhere.",
                "contradicting_evidence_ids": ["E1"],
                "explanation": "Contradicted by IMF institutional data.",
                "verification_status": "Contradicted",
            }],
            "insufficient_evidence_claims": [],
            "requires_judge": True,
        }),
    )
    monkeypatch.setattr(
        judge_agent,
        "create_chat_completion",
        lambda **_kwargs: _llm_resp({
            "conflict_decisions": [{
                "claim": "2025 inflation magnitude",
                "preferred_source": "E1",
                "resolution": "Institutional IMF data supersedes unverified social commentary.",
            }],
            "preferred_evidence": ["E1"],
            "unresolved_conflicts": [],
            "accepted_evidence_ids": ["E1"],
            "rejected_evidence_ids": ["E2"],
            "reasoning": "Rejected E2 as unverified social post contradicting primary institutional data.",
            "confidence": "high",
        }),
    )
    monkeypatch.setattr(
        report_agent,
        "request_report_json",
        lambda _prompt: {
            "title": "Advanced Economy Inflation in Early 2025",
            "explanation": [
                "Core inflation excludes volatile food and energy prices to track underlying price momentum. "
                "Core services inflation moderated to 2.9% across advanced economies in early 2025 [E1]."
            ],
            "key_points": [
                "Core services inflation slowed to 2.9% across advanced economies in early 2025 [E1]."
            ],
            "conclusion": "Institutional macroeconomic data confirms gradual core services disinflation in early 2025 [E1].",
            "uncertainties": [],
        },
    )
    monkeypatch.setattr(
        report_agent,
        "_request_citation_support_decisions",
        lambda stmts, _srcs: (
            {
                s["statement_index"]: {
                    "classification": "source_supported" if s["citation_ids"] else "background_context",
                    "supported_source_ids": s["citation_ids"],
                    "redundant": False,
                }
                for s in stmts
            },
            "completed",
        ),
    )

    result = research_graph.research_workflow.invoke({
        "query": "What is the 2025 inflation trend in advanced economies?",
        "domain": "economics",
        "user": SimpleNamespace(id=uuid4(), email="test@example.com"),
        "db": None,
        "use_web": True,
        "use_documents": True,
    })

    accepted_ids = [item["evidence_id"] for item in result["accepted_evidence"]]
    assert accepted_ids == ["E1"]
    report = result["report"]
    assert [src["id"] for src in report["sources"]] == ["E1"]
    assert "[E2]" not in report["report_markdown"]
    assert report["evidence_status"]["output_validation_issues"] == []
