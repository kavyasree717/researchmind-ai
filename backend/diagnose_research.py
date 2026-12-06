from app.services.query_analyzer import analyze_query
from app.services.research_graph import research_workflow_invoke


def main():
    query = (
        "What is agentic AI, what are its core mechanisms, and "
        "what significant developments occurred in 2026?"
    )
    analysis = analyze_query(query)
    result = research_workflow_invoke({
        "query": query,
        "domain": None,
        "user": None,
        "db": None,
        "use_web": True,
        "use_documents": False,
        "session_id": None,
        "planned_analysis": analysis.model_dump(mode="json"),
    })

    trace = result.get("trace", {})
    report = result.get("report") or {}
    evidence = result.get("evidence", [])
    print(f"Domain: {analysis.domain}")
    print(f"Intent: {analysis.intent}")
    print(f"Selected agents: {analysis.selected_agents}")
    print(f"Evidence count: {len(evidence)}")
    print(f"Report status: {trace.get('report', {}).get('status')}")
    print(report.get("report_markdown", "No report was generated."))


if __name__ == "__main__":
    main()
