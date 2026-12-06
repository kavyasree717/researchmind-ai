from app.services.query_analyzer import analyze_query, discourse_intent

cases = [
    ("research about quantum physics? and give new project ideas", "proposal_generation"),
    ("suggest experiments to test protein folding", "proposal_generation"),
    ("recommend crop rotation strategies for degraded soil", "proposal_generation"),
    ("propose policy interventions for urban air quality", "proposal_generation"),
    ("how does photosynthesis work", "explanation"),
    ("compare solar and wind energy costs", "comparison"),
    ("how did the steam engine evolve", "historical_review"),
    ("how can I reduce soil erosion", "problem_solving"),
]

print("Intent detection:")
ok = 0
for q, expected in cases:
    detected, note = discourse_intent(q)
    match = (detected == expected)
    ok += match
    print(f"{'PASS' if match else 'FAIL'} | {q[:52]}")
    print(f"       expected={expected} detected={detected}")
print(f"\n{ok}/{len(cases)} correct")

print("\nFull analysis for the reported failure:")
a = analyze_query("research about quantum physics? and give new project ideas")
print(f"  domain:          {a.domain}")
print(f"  intent:          {a.intent}")
print(f"  complexity:      {a.complexity}")
print(f"  selected_agents: {a.selected_agents}")
print(f"  dimensions:      {a.research_dimensions}")
print(f"  search_queries:  {a.search_queries}")
