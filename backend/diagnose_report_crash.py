import logging, traceback
logging.basicConfig(level=logging.INFO)

from app.services.research_graph import research_workflow_invoke
from app.services.llm import get_quota_status, get_degradation_status

q = "What is agentic AI, what are its core mechanisms, and what significant developments occurred in 2026?"

print("=== PROVIDER STATE BEFORE RUN ===")
print("quota:", get_quota_status())
print("degradation:", get_degradation_status())

state = {"query": q, "domain": None, "user": None, "db": None,
         "use_web": True, "use_documents": False, "session_id": None}
result = research_workflow_invoke(state)

print("\n=== REPORT NODE TRACE ===")
rt = (result.get("trace") or {}).get("report", {})
for k in ("status", "succeeded", "error", "duration_ms", "fallback"):
    print(f"  {k}: {rt.get(k)}")

print("\n=== REPORT PAYLOAD KEYS ===")
rep = result.get("report") or {}
print(" ", sorted(rep.keys()))
print("  error field:", rep.get("error"))

print("\n=== EVIDENCE REACHED REPORT? ===")
print("  evidence count:", len(result.get("evidence") or []))
print("  research status:", ((result.get("trace") or {}).get("research") or {}).get("status"))
print("  verification status:", ((result.get("trace") or {}).get("fact_verification") or {}).get("status"))

print("\n=== DIRECT REPORT CALL (surfaces real traceback) ===")
from app.services.report_agent import generate_research_report
try:
    generate_research_report(
        query=q, domain=result.get("domain") or "general",
        evidence=result.get("evidence") or [],
        critic_results=result.get("critic_results") or {},
        trend_results=result.get("trend_results") or {},
        verification_results=result.get("verification_results") or {},
        judge_results=result.get("judge_results") or {},
        analysis=result.get("analysis"),
        research_results=result.get("research") or {},
    )
    print("  direct call SUCCEEDED")
except Exception:
    traceback.print_exc()
