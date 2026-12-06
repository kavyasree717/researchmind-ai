from pathlib import Path
import shutil

path = Path("app/services/report_agent.py")
source = path.read_text(encoding="utf-8")
lines = source.splitlines()

shutil.copy(path, path.with_suffix(".py.bak"))
print("backup -> app/services/report_agent.py.bak")

# Locate the corruption by pattern, not fixed line numbers.
bad_start = None
for i, line in enumerate(lines):
    if "for value def _report_targets(" in line:
        bad_start = i
        break

context_defs = [i for i, line in enumerate(lines) if line.startswith("def _report_context(")]

if bad_start is None:
    print("Corruption marker not found - file may already be repaired.")
    raise SystemExit(0)
if len(context_defs) < 2:
    print(f"Expected 2 _report_context defs, found {len(context_defs)}. Stopping.")
    raise SystemExit(1)

bad_end = context_defs[1]   # keep this line and everything after it

print(f"replacing lines {bad_start+1}..{bad_end} (keeping line {bad_end+1} onward)")
print(f"  first  corrupt: {lines[bad_start][:70]}")
print(f"  resume at     : {lines[bad_end][:70]}")

repair = '''            for value in _as_list(data.get(key)):
                if isinstance(value, dict):
                    value = value.get("claim") or value.get("description") or value.get("text")
                text = _text(value, 500)
                if text and text not in gaps:
                    gaps.append(text)
    return gaps[:12]


def _report_targets(research_context: dict, claims_count: int = 0) -> dict[str, int]:
    """
    Adaptive targets driven by dimension count (breadth), with evidence
    availability modulating depth. Dimension count is not capped by the
    number of verified claims, so sparse verification does not force a
    shallow report.
    """
    plan = research_context.get("research_plan", {})
    dimension_count = max(1, len(plan.get("research_dimensions") or []))
    return {
        "paragraphs": max(2, min(6, dimension_count + 1)),
        "words": max(250, min(600, dimension_count * 80)),
        "insights": max(3, min(20, dimension_count * 3)),
    }

'''

new_lines = lines[:bad_start] + repair.splitlines() + [""] + lines[bad_end:]
new_source = "\n".join(new_lines) + "\n"

# Verify before writing.
try:
    compile(new_source, str(path), "exec")
except SyntaxError as exc:
    print(f"\nREPAIR WOULD STILL FAIL: line {exc.lineno}: {exc.msg}")
    lo = max(0, (exc.lineno or 1) - 6)
    hi = min(len(new_lines), (exc.lineno or 1) + 5)
    for i in range(lo, hi):
        print(f"{i+1:4d} | {new_lines[i]}")
    print("\nFile NOT modified. Paste this output.")
    raise SystemExit(1)

path.write_text(new_source, encoding="utf-8")
print("\ncompiles clean - file written")

# Structural sanity checks.
import re
for name in ("_known_gaps", "_report_targets", "_report_context", "_build_report_prompt"):
    n = len(re.findall(rf"^def {name}\(", new_source, re.MULTILINE))
    print(f"  def {name}: {n}")
