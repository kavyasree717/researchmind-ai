from pathlib import Path

p = Path("app/services/report_agent.py")
lines = p.read_text(encoding="utf-8").splitlines()

print(f"TOTAL LINES: {len(lines)}\n")
print("=== LINES 455-500 ===")
for i in range(454, min(500, len(lines))):
    print(f"{i+1:4d} | {lines[i]}")

print("\n=== ALL triple-quote occurrences ===")
for i, line in enumerate(lines, 1):
    if '"""' in line:
        print(f"{i:4d} | {line.strip()[:100]}")

print("\n=== def _build_report_prompt region ===")
for i, line in enumerate(lines, 1):
    if "def _build_report_prompt" in line or "def request_report_json" in line:
        print(f"{i:4d} | {line}")
