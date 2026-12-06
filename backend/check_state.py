from pathlib import Path
import re

src = Path("app/services/report_agent.py").read_text(encoding="utf-8-sig")

print("=== proposal/budget patch status ===")
print("  _is_proposal_statement present:      ", "_is_proposal_statement" in src)
print("  INTENT_OUTPUT_GUIDANCE present:      ", "INTENT_OUTPUT_GUIDANCE" in src)
print("  _compact_context_for_prompt present: ", "_compact_context_for_prompt" in src)
print("  reasoned_proposal refs:              ", src.count("reasoned_proposal"))

print("\n=== previously confirmed fixes still in place ===")
print("  audit_note leak present:             ", "audit_note" in src)
print("  _report_targets count (must be 1):   ", len(re.findall(r"^def _report_targets\(", src, re.M)))
print("  MAX_REPORT_TOKENS line:              ",
      next((l.strip() for l in src.splitlines() if l.strip().startswith("MAX_REPORT_TOKENS")), "missing"))

try:
    compile(src, "report_agent.py", "exec")
    print("\n  COMPILES: yes")
except SyntaxError as e:
    print(f"\n  COMPILES: NO -> {e.msg} at line {e.lineno}")
