"""Phase 7 tests: report synthesis, citation audit balance, 4-section format, and zero diagnostic leaks."""

import json
from types import SimpleNamespace

from app.services import report_agent


def test_report_prompt_surfaces_all_agent_signals_and_role_routing(monkeypatch):
    captured = {}

    def fake_completion(**kwargs):
        captured["kwargs"] = kwargs
        payload = {
            "title": "AI Diagnostics: Evidence and Practice",
            "explanation": [
                "Deep learning models analyze medical scans across radiology and pathology workflows [E1]. "
                "Conceptual interpretability bridges statistical pattern matching with clinician review."
            ],
            "key_points": [
                "AI screening tools improve nodule detection sensitivity on retrospective chest CT cohorts [E1].",
                "Hospital deployment lags lab accuracy due to EHR integration friction [M1].",
            ],
            "conclusion": (
                "AI diagnostics augment clinician screening performance [E1], though real-world "
                "deployment requires resolving workflow integration gaps [M1]."
            ),
            "uncertainties": ["Prospective multi-center randomized trials remain limited in primary care."],
        }
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=json.dumps(payload)))],
            model="test-model",
            usage=None,
        )

    monkeypatch.setattr(report_agent, "create_chat_completion", fake_completion)

    evidence = [
        {
            "id": "E1",
            "source_type": "scholarly",
            "title": "Chest CT AI Screening Meta-Analysis",
            "url": "https://openalex.org/W123",
            "published_date": "2025-02-01",
            "venue": "Radiology AI",
            "authors": ["A. Patel"],
            "tier": "primary",
            "content": "AI screening tools improve nodule detection sensitivity on retrospective chest CT cohorts across multiple hospitals.",
        },
        {
            "id": "M1",
            "source_type": "research_memory",
            "title": "Prior Clinical Workflow Audit",
            "url": "",
            "published_date": "2025-01-10",
            "tier": "secondary",
            "content": "Hospital deployment lags lab accuracy due to EHR integration friction and alert fatigue.",
        },
    ]
    critic_results = {
        "evidence_coverage": ["Retrospective imaging metrics are covered by E1."],
        "background_needed": ["Explain why sensitivity-specificity tradeoffs matter in clinical triage."],
        "weaknesses": ["Limited prospective trial data."],
        "missing_dimensions": ["cost_effectiveness"],
        "recommendations": ["Contrast lab benchmarks with hospital workflow integration."],
    }
    trend_results = {
        "trends": [
            {
                "trend": "Shift from standalone models to workflow-embedded triage",
                "development_kind": "emerging",
                "description": "PACS integration is emerging across pilot sites.",
            }
        ],
        "research_gaps": ["Longitudinal outcomes outside tertiary centers."],
    }
    verification_results = {
        "verified_claims": [
            {
                "claim": "AI improves nodule detection sensitivity on retrospective chest CT cohorts.",
                "supporting_evidence_ids": ["E1"],
                "verification_status": "Verified",
            }
        ],
        "contradicted_claims": [
            {
                "claim": "AI replaces radiologist sign-off without human oversight.",
                "contradicting_evidence_ids": ["M1"],
                "explanation": "Clinical workflows keep human sign-off mandatory.",
                "verification_status": "Contradicted",
            }
        ],
        "insufficient_evidence_claims": [],
    }
    judge_results = {
        "conflict_decisions": [
            {
                "claim": "Hospital rollout speed vs lab benchmarks",
                "preferred_source": "M1",
                "resolution": "Operational latency offsets model sensitivity gains.",
            }
        ],
        "unresolved_conflicts": ["Cost recovery across public vs private clinics remains disputed."],
        "accepted_evidence_ids": ["E1", "M1"],
        "rejected_evidence_ids": [],
    }
    analysis = {
        "intent": "explanation",
        "complexity": "moderate",
        "missing_context": ["target healthcare system or country"],
        "assumptions": ["general diagnostic imaging context"],
        "research_dimensions": ["diagnostic_accuracy", "workflow_integration"],
    }

    # Stub citation audit to complete cleanly without an extra LLM call
    monkeypatch.setattr(
        report_agent,
        "_request_citation_support_decisions",
        lambda stmts, srcs: (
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

    report = report_agent.generate_research_report(
        query="How effective is AI in medical diagnostics?",
        domain="healthcare",
        evidence=evidence,
        critic_results=critic_results,
        trend_results=trend_results,
        verification_results=verification_results,
        judge_results=judge_results,
        analysis=analysis,
        research_results={"evidence_count": 2},
    )

    prompt_sent = captured["kwargs"]["messages"][-1]["content"]
    assert captured["kwargs"]["role"] == "report"
    assert "evidence_coverage" in prompt_sent
    assert "background_needed" in prompt_sent
    assert "contradicted_claims" in prompt_sent
    assert "conflict_decisions" in prompt_sent
    assert "development_kind" in prompt_sent
    assert "Scope note:" not in report["report_markdown"]
    assert "Context:" not in report["report_markdown"]
    assert "Evidence quality notice" not in report["report_markdown"]
    assert report["metadata"]["assumptions"] == ["general diagnostic imaging context"]
    assert "Scope note:" in report["metadata"]["scope_note"]
    assert report["evidence_status"]["output_validation_issues"] == []


def test_real_citation_audit_preserves_balanced_background_and_cites_sources(monkeypatch):
    def fake_completion(**kwargs):
        messages = kwargs["messages"]
        system_msg = messages[0]["content"]
        if "citation-support auditor" in system_msg:
            decisions = {
                "decisions": [
                    {
                        "statement_index": 0,
                        "classification": "source_supported",
                        "supported_source_ids": ["E1"],
                        "redundant": False,
                    },
                    {
                        "statement_index": 1,
                        "classification": "background_context",
                        "supported_source_ids": [],
                        "redundant": False,
                    },
                    {
                        "statement_index": 2,
                        "classification": "source_supported",
                        "supported_source_ids": ["E1"],
                        "redundant": False,
                    },
                    {
                        "statement_index": 3,
                        "classification": "background_context",
                        "supported_source_ids": [],
                        "redundant": False,
                    },
                ]
            }
            return SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content=json.dumps(decisions)))],
            )
        report_payload = {
            "title": "Battery Chemistry Tradeoffs",
            "explanation": [
                "LFP cathodes offer high thermal stability [E1]. "
                "For context, lithium-ion batteries trade gravimetric density against cycle life."
            ],
            "key_points": ["LFP cells resist thermal runaway longer than NMC cells [E1]."],
            "conclusion": "Material selection balances thermal safety with energy density.",
            "uncertainties": [],
        }
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=json.dumps(report_payload)))],
        )

    monkeypatch.setattr(report_agent, "create_chat_completion", fake_completion)

    report = report_agent.generate_research_report(
        query="Compare LFP and NMC batteries",
        domain="automotive",
        evidence=[{
            "id": "E1",
            "source_type": "web",
            "title": "EV Battery Thermal Study",
            "url": "https://nature.com/articles/ev-battery",
            "published_date": "2025-01-15",
            "tier": "primary",
            "content": "LFP cathodes offer high thermal stability and resist thermal runaway longer than NMC cells.",
        }],
        critic_results={},
        trend_results={},
        verification_results={},
        judge_results={},
        analysis={"intent": "comparison", "complexity": "moderate"},
    )

    assert "Lithium-ion batteries trade gravimetric density against cycle life." in report["explanation"][0]
    assert "Context:" not in report["explanation"][0]
    assert "Context:" not in report["report_markdown"]
    assert report["conclusion"] == "Material selection balances thermal safety with energy density."
    assert report["evidence_status"]["output_validation_issues"] == []


def test_validate_report_output_detects_leaks_or_citation_mismatch():
    bad_report = {
        "explanation": ["Scope note: The query does not specify location. Answer [E9]."],
        "key_points": ["Context: ungrounded filler."],
        "conclusion": "Summary.",
        "sources": [{"id": "E1"}],
        "report_markdown": "# Title\n\n## 1. Clear Explanation\n\nScope note: leak [E9]\n\n## 2. Key Insights\n\n• Context: filler\n\n## 3. Conclusion\n\nSummary.\n\n## 4. References\n\n1. [E1] Ref",
    }
    issues = report_agent.validate_report_output(bad_report)
    assert "citation_reference_mismatch" in issues
    assert any(issue.startswith("diagnostic_leak:") for issue in issues)


def test_15_to_20_insights_preserved_when_evidence_supports_it(monkeypatch):
    topics = [
        ("radiology imaging", "Thoracic CT screening accelerates early lung nodule detection by 18% [E1]."),
        ("battery chemistry", "Silicon-graphite anodes expand reversible lithium storage capacity across charge cycles [E2]."),
        ("soil microbiome", "Cover cropping increases nitrogen-fixing rhizosphere bacteria in temperate farmland [E3]."),
        ("compiler optimization", "Profile-guided inlining cuts tail latency for microservice request routing [E4]."),
        ("grid storage", "Vanadium flow batteries decouple energy reservoir volume from stack power output [E5]."),
        ("seawater desalination", "Thin-film polyamide membranes reject divalent ions under lower hydraulic pressure [E6]."),
        ("urban transit", "Signal priority corridors raise bus schedule adherence during peak commuter hours [E7]."),
        ("steel decarbonization", "Direct hydrogen reduction lowers blast furnace carbon emissions during ironmaking [E8]."),
        ("coral restoration", "Thermally selected symbiont algae bolster reef bleaching tolerance under heatwaves [E9]."),
        ("fraud telemetry", "Graph neural networks flag synthetic identity rings across cross-bank transfers [E10]."),
        ("cement curing", "Carbonate mineralization sequesters captured flue gas within precast concrete blocks [E11]."),
        ("cold-chain logistics", "Phase-change thermal liners stabilize vaccine vials during multi-day rail transit [E12]."),
        ("photovoltaic recycling", "Delamination solvents recover high-purity silver contacts from decommissioned solar panels [E13]."),
        ("speech pathology", "Acoustic formant tracking quantifies vowel articulation recovery following stroke therapy [E14]."),
        ("precision irrigation", "Sap-flow sapwood sensors schedule orchard watering cycles without deep percolation loss [E15]."),
        ("maritime propulsion", "Rotor sail aerodynamics trim heavy fuel consumption along steady trade-wind lanes [E16]."),
    ]
    sources = [
        {
            "id": f"E{i}",
            "source_type": "web" if i % 2 else "scholarly",
            "title": f"Distinct {label.title()} Study",
            "url": f"https://nature.com/articles/item-{i}",
            "published_date": "2025-03-01",
            "tier": "primary",
            "content": statement.replace(f" [E{i}].", "."),
        }
        for i, (label, statement) in enumerate(topics, start=1)
    ]
    insights = [statement for _, statement in topics]

    monkeypatch.setattr(
        report_agent,
        "request_report_json",
        lambda _prompt: {
            "title": "Comprehensive Cross-Sector Advances",
            "explanation": [
                "Healthcare imaging and pathology telemetry show rapid diagnostic gains [E1] [E14].",
                "Industrial energy, steelmaking, and desalination technologies lower resource intensity [E5] [E6] [E8].",
                "Agricultural monitoring and ecological restoration strengthen environmental resilience [E3] [E9] [E15].",
                "Distributed computing, transit, and freight infrastructure improve operational efficiency [E4] [E7] [E12] [E16].",
            ],
            "key_points": insights,
            "conclusion": "Empirical evaluations confirm distinct domain-level improvements across sixteen independent studies [E1] [E16].",
            "uncertainties": [],
        },
    )
    monkeypatch.setattr(
        report_agent,
        "_request_citation_support_decisions",
        lambda stmts, srcs: (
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

    report = report_agent.generate_research_report(
        query="What are the latest advances across cohorts?",
        domain="technology",
        evidence=sources,
        critic_results={},
        trend_results={},
        verification_results={},
        judge_results={},
        analysis={"intent": "trend_analysis", "complexity": "broad", "needs_latest": True},
    )

    assert 15 <= len(report["key_points"]) <= 20
    assert len(report["sources"]) == 16
    assert report["evidence_status"]["insight_target_met"] is True
    assert report["evidence_status"]["output_validation_issues"] == []


def test_clean_audited_content_does_not_drop_distinct_insights_sharing_paragraph_vocabulary():
    long_paragraph = (
        "Electric vehicle battery selection weighs lithium iron phosphate (LFP) against nickel manganese cobalt (NMC) "
        "chemistries across cost, energy density, thermal stability, cold-weather performance, and cycle life. "
        "LFP packs eliminate cobalt and nickel feedstocks, reducing pack manufacturing cost by roughly 30 to 40 percent [E1], "
        "while NMC cathodes achieve higher gravimetric energy density for long-range highway vehicles [E2]. "
        "Thermal runaway onset occurs at substantially higher temperatures in LFP cells than in NMC packs [E3]."
    )
    insights = [
        "LFP pack manufacturing avoids cobalt and nickel, lowering battery pack cost by 30-40% [E1].",
        "NMC cathodes deliver higher gravimetric energy density for long-range EV models [E2].",
        "LFP cells exhibit higher thermal runaway onset temperatures than NMC chemistries [E3].",
    ]
    cleaned, _ = report_agent._clean_audited_content(
        {
            "explanation": [long_paragraph],
            "key_points": insights,
            "conclusion": "LFP prioritizes lower cost and thermal safety [E1] [E3], whereas NMC maximizes range [E2].",
            "uncertainties": [],
        },
        {"E1", "E2", "E3"},
    )
    assert len(cleaned["key_points"]) == 3
    assert cleaned["conclusion"]


def test_twenty_five_source_prompt_stays_within_provider_budget():
    sources = [
        {
            "id": f"E{i}",
            "source_type": "scholarly" if i % 4 == 0 else "web",
            "title": f"Battery Chemistry Comparison Source {i}",
            "url": f"https://example.org/battery-{i}",
            "published_date": "2025-03-01",
            "tier": "primary",
            "content": ("LFP and NMC cell testing metrics and lifecycle evaluation data. " * 25),
        }
        for i in range(1, 26)
    ]
    prompt = report_agent._build_report_prompt(
        query="Compare LFP and NMC lithium-ion batteries for electric vehicles",
        domain="automotive",
        sources=sources,
        claims=[],
        gaps=[],
        research_context={
            "research_plan": {"intent": "comparison", "complexity": "moderate"},
            "collection": {"retrieval_metrics": {"sources": ["web", "academic"], "query_coverage": {"q": ["E1"] * 50}}},
        },
        missing_dimensions=[],
    )
    assert "[E1]" in prompt and "[E25]" in prompt
    assert len(prompt) < 18000


def test_failed_citation_audit_preserves_lexically_grounded_citations_and_drops_unsupported(monkeypatch):
    monkeypatch.setattr(
        report_agent,
        "_request_citation_support_decisions",
        lambda _stmts, _srcs: ({}, "failed"),
    )
    audit = report_agent._audit_report_citations(
        explanation=[
            "PostgreSQL pgvector stores vector embeddings inside relational tables for similarity search [E1]. "
            "Unrelated fabricated quantum teleporter assertion [E1]."
        ],
        key_points=[
            "pgvector executes vector similarity queries directly within PostgreSQL relational databases [E1]."
        ],
        conclusion="Vector indexing integrates directly into PostgreSQL workflows [E1].",
        uncertainties=[],
        sources=[{
            "id": "E1",
            "title": "PostgreSQL pgvector Guide",
            "url": "https://example.org/pgvector",
            "source_type": "web",
            "published_date": "2025-01-01",
            "content": "PostgreSQL pgvector stores vector embeddings inside relational tables and executes vector similarity search queries directly in databases.",
        }],
    )
    assert audit["citation_support_status"] == "failed"
    assert audit["unsupported_statement_count"] == 1
    assert len(audit["key_points"]) == 1
    assert "[E1]" in audit["key_points"][0]
    assert "PostgreSQL pgvector stores vector embeddings" in audit["explanation"][0]
    assert "quantum teleporter" not in audit["explanation"][0]


def test_clean_source_title_fixes_template_tokens_and_garbled_pdf_metadata():
    cleaned_template = report_agent._clean_source_title(
        "Telangana Department-wise Schemes Update 2026 - %sitename",
        url="https://www.impriindia.com/insights/policy-update/telanganadeprtmentwiseschemeupdate2026",
    )
    assert cleaned_template == "Telangana Department-wise Schemes Update 2026"

    cleaned_garbled = report_agent._clean_source_title(
        "8©onn @a3L83=",
        url="https://law.telangana.gov.in/fileShow?fileName=%2FUploads%2FLawDepartment%2FpdfNew%2F2+of+2026.pdf",
    )
    assert "8©onn" not in cleaned_garbled
    assert "law.telangana.gov.in" in cleaned_garbled
    assert "2 of 2026" in cleaned_garbled



