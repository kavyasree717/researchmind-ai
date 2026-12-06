from app.services.research_graph import research_workflow_invoke


def main():
    query = "Research recent developments in quantum physics and suggest project ideas."
    result = research_workflow_invoke({
        "query": query,
        "domain": None,
        "user": None,
        "db": None,
        "use_web": True,
        "use_documents": False,
        "session_id": None,
    })

    analysis = result.get("analysis")
    if hasattr(analysis, "model_dump"):
        analysis = analysis.model_dump(mode="json")
    if not isinstance(analysis, dict):
        analysis = {}

    trace = result.get("trace") or {}
    report = result.get("report") or {}
    evidence = result.get("evidence") or []
    print("=== ANALYZER DECISIONS ===")
    for key in (
        "domain",
        "intent",
        "complexity",
        "needs_latest",
        "selected_agents",
        "search_queries",
        "research_dimensions",
    ):
        print(f"{key}: {analysis.get(key)}")

    print("\n=== EVIDENCE RETRIEVED ===")
    for item in evidence[:8]:
        print(
            f"[{item.get('id')}] {item.get('title', '')[:70]} "
            f"({item.get('source_type')})"
        )

    print("\n=== REPORT NODE ===")
    print(f"Status: {trace.get('report', {}).get('status')}")
    print(f"Report: {report.get('report_markdown', 'No report was generated.')}")


if __name__ == "__main__":
    main()
