from pathlib import Path

path = Path("app/services/query_analyzer.py")
content = path.read_text(encoding="utf-8")
changes = 0

# ============================================================
# FIX 1: Add proposal_generation intent
# ============================================================
old_intents = '''INTENT_DESCRIPTIONS = {
    "research": "Investigate a topic broadly and report what the evidence shows.",
    "comparison": "Evaluate two or more alternatives against each other and contrast their properties.",
    "explanation": "Explain what something is or how it works, for a reader seeking understanding.",
    "trend_analysis": "Report recent, current, or emerging developments and where things are heading.",
    "problem_solving": "Find practical ways to fix, reduce, prevent, or improve a real-world problem.",
    "historical_review": "Trace how something developed or changed over time, in chronological order.",
}'''

new_intents = '''INTENT_DESCRIPTIONS = {
    "research": "Investigate a topic broadly and report what the evidence shows.",
    "comparison": "Evaluate two or more alternatives against each other and contrast their properties.",
    "explanation": "Explain what something is or how it works, for a reader seeking understanding.",
    "trend_analysis": "Report recent, current, or emerging developments and where things are heading.",
    "problem_solving": "Find practical ways to fix, reduce, prevent, or improve an existing real-world problem.",
    "historical_review": "Trace how something developed or changed over time, in chronological order.",
    "proposal_generation": "Generate new project ideas, research proposals, study designs, experiments, recommendations, or actionable suggestions that the reader could pursue. The reader wants concrete options to act on, not only a description of what already exists.",
}'''

if old_intents in content:
    content = content.replace(old_intents, new_intents)
    changes += 1
    print("[1/6] Added proposal_generation intent")

# ============================================================
# FIX 2: Add generic discourse markers (language-level only)
# ============================================================
old_markers = '''    "explanation": ["what is", "what are", "explain", "how does", "how do",
                    "why does", "why do", "define", "meaning of"],
}
INTENT_MARKER_PRIORITY = [
    "comparison", "trend_analysis",
    "problem_solving", "historical_review", "explanation",
]'''

new_markers = '''    "explanation": ["what is", "what are", "explain", "how does", "how do",
                    "why does", "why do", "define", "meaning of"],
    "proposal_generation": [
        "project ideas", "projects ideas", "idea for", "ideas for",
        "give me ideas", "give new", "give some ideas", "suggest",
        "suggestions", "propose", "proposals", "proposal", "recommend",
        "recommendations", "what could we", "what studies could",
        "design a study", "design an experiment", "experiments to",
        "studies to", "possible approaches", "potential projects",
        "research directions", "research opportunities", "future work",
        "innovative", "novel approach", "new approach",
    ],
}
# proposal_generation is checked FIRST: a request for new proposals must not
# be reduced to a description of existing work by a weaker marker.
INTENT_MARKER_PRIORITY = [
    "proposal_generation", "comparison", "trend_analysis",
    "problem_solving", "historical_review", "explanation",
]'''

if old_markers in content:
    content = content.replace(old_markers, new_markers)
    changes += 1
    print("[2/6] Added generic proposal discourse markers")

# ============================================================
# FIX 3: Add query suffix + Literal type
# ============================================================
old_suffix = '''INTENT_QUERY_SUFFIX = {
    "research": "research overview",
    "comparison": "comparison",
    "explanation": "explained",
    "trend_analysis": "latest developments",
    "problem_solving": "solutions",
    "historical_review": "history",
}'''

new_suffix = '''INTENT_QUERY_SUFFIX = {
    "research": "research overview",
    "comparison": "comparison",
    "explanation": "explained",
    "trend_analysis": "latest developments",
    "problem_solving": "solutions",
    "historical_review": "history",
    "proposal_generation": "project ideas and proposals",
}'''

if old_suffix in content:
    content = content.replace(old_suffix, new_suffix)
    changes += 1
    print("[3/6] Added proposal query suffix")

old_literal = '''    intent: Literal["research", "comparison", "explanation", "trend_analysis",
                    "problem_solving", "historical_review"]'''
new_literal = '''    intent: Literal["research", "comparison", "explanation", "trend_analysis",
                    "problem_solving", "historical_review", "proposal_generation"]'''

if old_literal in content:
    content = content.replace(old_literal, new_literal)
    changes += 1
    print("[4/6] Updated QueryAnalysis intent Literal")

# ============================================================
# FIX 4: Agent selection — proposals need critic + trend + verification
# ============================================================
old_critic = '''    if domain in CRITIC_DOMAINS:
        chosen.add("critic"); reasons["critic"] = f"selected: high-stakes domain '{domain}'"
    elif complexity in CRITIC_COMPLEXITY:'''

new_critic = '''    is_proposal = intent == "proposal_generation"

    if domain in CRITIC_DOMAINS:
        chosen.add("critic"); reasons["critic"] = f"selected: high-stakes domain '{domain}'"
    elif is_proposal:
        chosen.add("critic"); reasons["critic"] = "selected: proposals require feasibility and coverage review"
    elif complexity in CRITIC_COMPLEXITY:'''

if old_critic in content:
    content = content.replace(old_critic, new_critic)
    changes += 1
    print("[5/6] Critic now selected for proposal generation")

old_trend = '''    if needs_latest:
        chosen.add("trend"); reasons["trend"] = "selected: needs_latest"
    elif intent == "trend_analysis":
        chosen.add("trend"); reasons["trend"] = "selected: trend_analysis intent"
    else:
        reasons["trend"] = "skipped: no recency requirement"'''

new_trend = '''    if needs_latest:
        chosen.add("trend"); reasons["trend"] = "selected: needs_latest"
    elif intent == "trend_analysis":
        chosen.add("trend"); reasons["trend"] = "selected: trend_analysis intent"
    elif is_proposal:
        chosen.add("trend"); reasons["trend"] = "selected: novel proposals require awareness of current research directions"
    else:
        reasons["trend"] = "skipped: no recency requirement"'''

if old_trend in content:
    content = content.replace(old_trend, new_trend)
    changes += 1
    print("[6/6] Trend now selected for proposal generation")

old_fact = '''    requires_fact_check = (
        domain in FACT_CHECK_DOMAINS
        or complexity == "complex"
        or intent in {"research", "comparison", "historical_review"}
        or asks_about_conflict
    )'''

new_fact = '''    requires_fact_check = (
        domain in FACT_CHECK_DOMAINS
        or complexity == "complex"
        or intent in {"research", "comparison", "historical_review", "proposal_generation"}
        or asks_about_conflict
    )'''

if old_fact in content:
    content = content.replace(old_fact, new_fact)
    print("[+] Fact verification now selected for proposal generation")

# ============================================================
# FIX 5: Domain disambiguation rule in analyzer prompt
# ============================================================
old_prompt_head = '''Domains (choose exactly one): {", ".join(KNOWN_DOMAINS)}
Intents (choose exactly one): {", ".join(INTENT_DESCRIPTIONS)}'''

new_prompt_head = '''Domains (choose exactly one): {", ".join(KNOWN_DOMAINS)}
Intents (choose exactly one): {", ".join(INTENT_DESCRIPTIONS)}

DOMAIN SELECTION RULE (subject, not deliverable):
- Choose the domain of the SUBJECT being investigated, not the domain of the
  requested output format, deliverable, or audience.
- A request for project ideas, proposals, experiments, or recommendations ABOUT
  a scientific, technical, agricultural, legal, or policy subject belongs to that
  subject's domain.
- Use "education" ONLY when the question is genuinely about teaching, learning
  processes, curriculum, pedagogy, or educational institutions themselves.
- Words such as "student", "undergraduate", "course", "class", or "project"
  describe an audience or deliverable. They do NOT by themselves make the
  domain "education".

INTENT SELECTION RULE (requested outcome):
- Use "proposal_generation" when the reader asks for NEW ideas, projects,
  proposals, study designs, experiments, or recommendations to pursue.
- Use "research" or "explanation" only when the reader wants to understand
  what already exists or how something works.
- A question may ask for both background AND proposals. When the reader
  explicitly requests ideas or proposals, choose "proposal_generation" and
  include the necessary background as a research dimension.'''

if old_prompt_head in content:
    content = content.replace(old_prompt_head, new_prompt_head)
    print("[+] Added domain + intent disambiguation rules to analyzer prompt")

# ============================================================
# FIX 6: Tell analyzer to plan proposal dimensions
# ============================================================
old_structure = '''- "expected_answer_type": a short description of the answer form requested
  (for example an explanation, comparison, chronology, or recommendation).'''

new_structure = '''- "expected_answer_type": a short description of the answer form requested
  (for example an explanation, comparison, chronology, or set of proposals).
- When the intent is "proposal_generation", "research_dimensions" must name
  the distinct areas in which concrete proposals are needed, plus the
  feasibility, method, or resource considerations that make them actionable.
  Do not plan dimensions about how the subject is taught unless the user
  asked about teaching.'''

if old_structure in content:
    content = content.replace(old_structure, new_structure)
    print("[+] Analyzer now plans proposal-specific dimensions")

if changes > 0:
    path.write_text(content, encoding="utf-8")
    print(f"\nApplied {changes} core fixes to query_analyzer.py")
else:
    print("\nNo changes applied - patterns not found")
