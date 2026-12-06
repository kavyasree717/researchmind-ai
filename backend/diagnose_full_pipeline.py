import json

from app.services.query_analyzer import analyze_query
from app.services.research_agent import run_research
from app.services.report_agent import generate_research_report


def main():
    query = (
        "What is agentic AI, what are its core mechanisms, and "
        "what significant developments occurred in 2026?"
    )
    analysis = analyze_query(query)
    research = run_research(
        query=query,
        domain=analysis.domain,
        user=None,
        db=None,
        use_web=True,
        use_documents=False,
        analysis_result=analysis,
    )
    report = generate_research_report(
        query=query,
        domain=analysis.domain,
        evidence=research.get("evidence", []),
        critic_results={},
        trend_results={},
        verification_results={},
        judge_results={},
        analysis=analysis,
        research_results=research,
    )

    print(f"Domain: {analysis.domain}")
    print(f"Evidence count: {len(research.get('evidence', []))}")
    print(f"Retrieval metrics: {research.get('retrieval_metrics', {})}")
    print(report.get("report_markdown", "No report was generated."))
    print("\nReport payload:")
    print(json.dumps(report, indent=2, default=str)[:4000])


if __name__ == "__main__":
    main()
