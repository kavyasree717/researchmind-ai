from pathlib import Path
import shutil, re

path = Path("app/services/report_agent.py")
src = path.read_text(encoding="utf-8")
shutil.copy(path, path.with_suffix(".py.bak"))
print("backup -> report_agent.py.bak")

# ---------- A + B : restore _known_gaps tail, one _report_targets ----------
a = src.find("            for value def _report_targets(")
ctx = [m.start() for m in re.finditer(r"^def _report_context\(", src, re.M)]
assert a != -1 and len(ctx) >= 2, "A/B markers not found"
b = ctx[1]

fix_ab = """            for value in _as_list(data.get(key)):
                if isinstance(value, dict):
                    value = value.get("claim") or value.get("description") or value.get("text")
                text = _text(value, 500)
                if text and text not in gaps:
                    gaps.append(text)
    return gaps[:12]


def _report_targets(research_context: dict, claims_count: int = 0) -> dict[str, int]:
    \"\"\"
    Breadth follows the question's dimensions; evidence availability modulates
    depth. Dimension count is not capped by the number of verified claims, so
    sparse verification does not force a shallow report.
    \"\"\"
    plan = research_context.get("research_plan", {})
    dimension_count = max(1, len(plan.get("research_dimensions") or []))
    return {
        "paragraphs": max(2, min(6, dimension_count + 1)),
        "words": max(250, min(600, dimension_count * 80)),
        "insights": max(3, min(MAX_INSIGHTS, dimension_count * 3)),
    }


"""
src = src[:a] + fix_ab + src[b:]
print("[A+B] restored _known_gaps tail; single _report_targets")

# ---------- C : close expansion f-string, restore two destroyed functions ----------
c = src.find("CURRENT DRAFT (preserve all supported content):")
d = src.find("def _clean_audited_content(")
assert c != -1 and d != -1 and d > c, "C markers not found"

fix_c = '''CURRENT DRAFT (preserve all supported content):
{json.dumps(generated, ensure_ascii=False)}
""".strip()


def _unique_points(
    values: Any,
    source_ids: set[str],
    excluded_texts: list[str] | None = None,
) -> list[str]:
    result = []
    seen = set()
    existing_texts = list(excluded_texts or [])
    for value in _as_list(values):
        raw_point = _text(value, 1500)
        if any(source_id not in source_ids for source_id in _citations(raw_point)):
            continue
        point = _valid_citations(raw_point, source_ids)
        key = re.sub(r"\\W+", " ", CITATION_RE.sub("", point).lower()).strip()
        if (
            point
            and key not in seen
            and not _is_redundant_text(point, existing_texts + result)
        ):
            seen.add(key)
            result.append(point)
        if len(result) >= MAX_INSIGHTS:
            break
    return result


def _report_draft_fields(
    generated: dict,
    claims: list[dict],
    source_ids: set[str],
) -> dict:
    explanation = _paragraphs(
        generated.get("explanation") or generated.get("clear_explanation")
    )
    if not explanation:
        explanation = [" ".join(_claim_sentence(claim) for claim in claims[:5])]
    key_points = _unique_points(generated.get("key_points"), source_ids)
    if not key_points:
        key_points = [_claim_sentence(claim) for claim in claims[:MAX_INSIGHTS]]
    conclusion = _text(generated.get("conclusion"), 6000)
    if not conclusion:
        conclusion = (
            "Overall, the available retrieved sources support these findings: "
            + " ".join(_claim_sentence(claim) for claim in claims[:3])
        )
    uncertainties = [
        _text(value, 1000)
        for value in _as_list(generated.get("uncertainties"))
        if _text(value, 1000)
    ]
    return {
        "explanation": explanation,
        "key_points": key_points,
        "conclusion": conclusion,
        "uncertainties": uncertainties[:12],
    }


'''
src = src[:c] + fix_c + src[d:]
print("[C] closed expansion prompt; restored _unique_points + _report_draft_fields")

# ---------- D + E : remove duplicated tail and the audit_note leak ----------
e = src.find("    # FIX: Store audit diagnostics ONLY in metadata")
f = src.find("    conflicts = [", e)
assert e != -1 and f != -1, "D/E markers not found"

fix_de = '''    explanation = _deduplicate_paragraphs(citation_audit["explanation"])
    key_points = _unique_points(
        citation_audit["key_points"], allowed_ids, excluded_texts=explanation
    )
    conclusion = citation_audit["conclusion"]
    uncertainties = _deduplicate_paragraphs(citation_audit["uncertainties"])
    unsupported_statement_count = citation_audit["unsupported_statement_count"]

    # Internal audit diagnostics live in evidence_status only. They are never
    # appended to explanation, key_points, conclusion or uncertainties.
    if not explanation:
        explanation = [
            "The retrieved passages did not establish a source-supported "
            "explanation for this question."
        ]
    if not conclusion:
        conclusion = (
            "The available research does not establish a source-supported "
            "answer to this question."
        )

'''
src = src[:e] + fix_de + src[f:]
print("[D+E] removed duplicated tail and audit_note leak")

# ---------- Runtime: fit provider capacity ----------
src = src.replace("MAX_REPORT_TOKENS = 7000", "MAX_REPORT_TOKENS = 3000")
src = src.replace("MAX_CITATION_AUDIT_TOKENS = 2500", "MAX_CITATION_AUDIT_TOKENS = 2000")
src = src.replace("MAX_EVIDENCE_CHARS = 4500", "MAX_EVIDENCE_CHARS = 1600")
print("[F] output 7000->3000, audit 2500->2000, passage cap 4500->1600")

try:
    compile(src, str(path), "exec")
except SyntaxError as exc:
    print(f"\\nSTILL BROKEN line {exc.lineno}: {exc.msg}")
    lines = src.splitlines()
    for i in range(max(0,(exc.lineno or 1)-8), min(len(lines),(exc.lineno or 1)+6)):
        print(f"{i+1:4d} | {lines[i]}")
    print("\\nFile NOT modified.")
    raise SystemExit(1)

path.write_text(src, encoding="utf-8")
print("\\ncompiles clean; file written")
for name in ("_known_gaps","_report_targets","_report_context","_unique_points",
             "_report_draft_fields","_build_expansion_prompt","generate_research_report"):
    print("  def " + name + ": " + str(len(re.findall("^def "+name+r"\(", src, re.M))))
print("  audit_note present:", "audit_note" in src)
