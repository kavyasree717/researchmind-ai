from pathlib import Path
import re

p = Path("app/services/report_agent.py")
raw = p.read_bytes()
src = raw.decode("utf-8-sig")

print("BOM present:", raw.startswith(b"\xef\xbb\xbf"))
print("lines:", len(src.splitlines()))

try:
    compile(src, str(p), "exec")
    print("COMPILES: yes")
except SyntaxError as e:
    print(f"COMPILES: NO -> line {e.lineno}: {e.msg}")
    lines = src.splitlines()
    for i in range(max(0,(e.lineno or 1)-6), min(len(lines),(e.lineno or 1)+4)):
        print(f"{i+1:4d} | {lines[i]}")
    raise SystemExit(1)

print("\nfunction counts (each must be 1):")
for n in ("_known_gaps","_report_targets","_report_context","_unique_points",
          "_report_draft_fields","_build_expansion_prompt","generate_research_report"):
    print(f"  {n}: {len(re.findall('^def '+n+r'\(', src, re.M))}")

print("\ncorruption markers (all must be False):")
for m in ("for value def _report_targets", "verif    Adaptive", "onclusion = _text", 'hts"])'):
    print(f"  {m!r}: {m in src}")

print("\nleak + sizing:")
print("  audit_note present:", "audit_note" in src)
for line in src.splitlines():
    if line.startswith(("MAX_REPORT_TOKENS","MAX_CITATION_AUDIT_TOKENS","MAX_EVIDENCE_CHARS")):
        print("  " + line)
