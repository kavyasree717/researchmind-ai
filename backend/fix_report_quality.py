from pathlib import Path

path = Path("app/services/report_agent.py")
content = path.read_text(encoding="utf-8")
changes = 0

# ============================================================
# FIX 1: _report_targets — dimension-driven, not claims-capped
# ============================================================
old_targets = '''def _report_targets(research_context: dict, claims_count: int = 0) -> dict[str, int]:
    """
    Adaptive targets based on evidence density AND dimension count.
    Prevents forcing padding when evidence is sparse.
    """
    plan = research_context.get("research_plan", {})
    dimension_count = max(1, len(plan.get("research_dimensions") or []))
    evidence_density = min(claims_count, dimension_count * 3)
    return {
        "paragraphs": max(2, min(5, dimension_count + 1)),
        "words": max(200, min(500, evidence_density * 40)),
        "insights": max(3, min(18, evidence_density * 2)),
    }'''

new_targets = '''def _report_targets(research_context: dict, claims_count: int = 0) -> dict[str, int]:
    """
    Adaptive targets driven by dimension count (breadth) with
    claims_count modulating depth. Background knowledge fills gaps
    when verified claims are sparse; dimension count is not capped
    by evidence density.
    """
    plan = research_context.get("research_plan", {})
    dimension_count = max(1, len(plan.get("research_dimensions") or []))
    return {
        "paragraphs": max(2, min(6, dimension_count + 1)),
        "words": max(250, min(600, dimension_count * 80)),
        "insights": max(3, min(20, dimension_count * 3)),
    }'''

if old_targets in content:
    content = content.replace(old_targets, new_targets)
    changes += 1
    print("✓ Fixed _report_targets")
else:
    print("⚠ Could not find _report_targets pattern")

# ============================================================
# FIX 2: _build_report_prompt — quality rules first, gaps before sources
# ============================================================
old_prompt_start = '''    return f"""
You are ResearchMind AI\'s report writer. Produce a clear, substantial
research explanation for a reader who asked the question below.

WRITING QUALITY RULES (HIGHEST PRIORITY):
- Write naturally and directly. Never begin sentences or paragraphs with
  repetitive transitional phrases like "For context," "It is important to note,"
  "In today\'s world," or similar filler. Each sentence must advance understanding.
- Vary sentence structure and openings organically. Do not use a rigid template.
- Each paragraph must introduce new information or a new perspective.
  Never restate the same idea in different words across paragraphs.
- Prefer concrete explanations over abstract generalizations.
- Adapt tone and depth to the specific question and domain.

RESEARCH QUESTION:
{query}

DOMAIN:
{domain}

SOURCE-ANCHORED FINDINGS (verification status is a supporting signal):
{chr(10).join(claim_lines) or "No verifier-approved claims were supplied. Relevant retrieved source passages may still support useful findings."}

RELEVANT RETRIEVED SOURCE PASSAGES:
{chr(10).join(source_blocks)}

KNOWN EVIDENCE GAPS:
{json.dumps(gaps, ensure_ascii=False)}
{gap_instructions}
RESEARCH CONTEXT:'''

new_prompt_start = '''    return f"""
You are ResearchMind AI\'s report writer. Produce a clear, substantial
research explanation for a reader who asked the question below.

WRITING QUALITY RULES (ABSOLUTE HIGHEST PRIORITY — OVERRIDE ALL OTHER INSTRUCTIONS):
- Write naturally and directly. NEVER begin any sentence or paragraph with
  "For context," "It is important to note," "In today\'s world," "Furthermore,"
  "Moreover," "Additionally," "It should be noted," or any similar filler phrase.
  If you catch yourself writing one of these, DELETE IT and rewrite the sentence.
- Each sentence MUST advance the reader\'s understanding with new information.
- Vary sentence structure and openings organically. No rigid templates.
- Each paragraph MUST introduce a genuinely new perspective or piece of information.
  Never restate the same idea in different words.
- Prefer concrete, specific explanations over abstract generalizations.
- Adapt tone and depth to the specific question and domain.
{gap_instructions}
RESEARCH QUESTION:
{query}

DOMAIN:
{domain}

KNOWN EVIDENCE GAPS:
{json.dumps(gaps, ensure_ascii=False)}

SOURCE-ANCHORED FINDINGS (verification status is a supporting signal):
{chr(10).join(claim_lines) or "No verifier-approved claims were supplied. Relevant retrieved source passages may still support useful findings."}

RELEVANT RETRIEVED SOURCE PASSAGES:
{chr(10).join(source_blocks)}

RESEARCH CONTEXT:'''

if old_prompt_start in content:
    content = content.replace(old_prompt_start, new_prompt_start)
    changes += 1
    print("✓ Fixed _build_report_prompt structure")
else:
    print("⚠ Could not find prompt start pattern")

# ============================================================
# FIX 3: _build_expansion_prompt — focused, no full prompt resend
# ============================================================
old_expansion = '''def _build_expansion_prompt(
    original_prompt: str,
    generated: dict,
    missing_dimensions: list[str],
) -> str:
    """Focused gap-repair prompt. Does NOT re-send the full original prompt."""
    dimension_note = "\\n".join(f"- {dimension}" for dimension in missing_dimensions)
    return f"""
BOUNDED REPORT EXPANSION:
The current draft misses coverage of these research dimensions:
{dimension_note}

Using ONLY the source passages and research context from the original prompt,
add content that addresses these specific gaps. Preserve all existing
supported content. Do not repeat existing paragraphs or insights. Do not
add filler to satisfy a length target. Do not use repetitive transitional
phrases. Return the same JSON shape.

CURRENT DRAFT:
{json.dumps(generated, ensure_ascii=False)}
""".strip()'''

new_expansion = '''def _build_expansion_prompt(
    original_prompt: str,
    generated: dict,
    missing_dimensions: list[str],
) -> str:
    """Focused gap-repair prompt. Sends ONLY the gap context, not the full prompt."""
    dimension_note = "\\n".join(f"- {dimension}" for dimension in missing_dimensions)
    return f"""
BOUNDED REPORT EXPANSION — ADDRESS MISSING DIMENSIONS ONLY:

The current report draft fails to cover these research dimensions:
{dimension_note}

YOUR TASK: Add NEW content that addresses ONLY these missing dimensions.
- Use the source passages and research context already provided.
- Preserve ALL existing supported content unchanged.
- Do NOT repeat, rephrase, or regenerate existing paragraphs or insights.
- Do NOT add filler, generic statements, or repetitive transitional phrases.
- Each new sentence MUST advance understanding of the missing dimensions.
- Cite sources where supported; use stable background knowledge where appropriate.

Return the same JSON shape with updated explanation, key_points, and conclusion.

CURRENT DRAFT (preserve all supported content):
{json.dumps(generated, ensure_ascii=False)}
""".strip()'''

if old_expansion in content:
    content = content.replace(old_expansion, new_expansion)
    changes += 1
    print("✓ Fixed _build_expansion_prompt")
else:
    print("⚠ Could not find expansion prompt pattern")

# ============================================================
# Write changes
# ============================================================
if changes > 0:
    path.write_text(content, encoding="utf-8")
    print(f"\n✓ Applied {changes} fix(es) to report_agent.py")
else:
    print("\n✗ No changes applied — patterns not found")
