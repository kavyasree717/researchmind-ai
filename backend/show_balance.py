from pathlib import Path

lines = Path("app/services/report_agent.py").read_text(encoding="utf-8").splitlines()

print("=== LINES 310-440 ===")
for i in range(309, min(440, len(lines))):
    print(f"{i+1:4d} | {lines[i]}")

print("\n=== TRIPLE-QUOTE BALANCE WALK ===")
inside = False
opened_at = None
for n, line in enumerate(lines, 1):
    count = line.count('"""')
    for _ in range(count):
        if not inside:
            inside, opened_at = True, n
        else:
            inside = False
    if count and n <= 500:
        state = "OPEN " if inside else "close"
        print(f"{n:4d} | {state} | opened_at={opened_at} | {line.strip()[:70]}")
    if n == 500:
        break
print(f"\nStill inside a string at line 500: {inside} (opened at {opened_at})")
