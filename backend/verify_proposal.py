from app.services.report_agent import (
    _is_proposal_statement, _compact_context_for_prompt, INTENT_OUTPUT_GUIDANCE,
)

keep = [
    "A low-cost Stern-Gerlach demonstration could be built from available magnets.",
    "An irrigation trial could compare deficit scheduling against moisture-triggered watering.",
    "A feasible study would randomise classrooms and measure delayed transfer.",
    "A viable policy pilot would pair fare subsidies with service-frequency increases.",
    "Draft a model clause that caps liability at the fee value and test it against disputes.",
]
drop = [
    "A project could show that 75% of students improve.",
    "According to a 2023 survey, this approach is most effective.",
    "Research demonstrates this design outperforms all alternatives.",
    "The latest results confirm this design works.",
    "Quantum entanglement occurs when particles share a joint state.",
]
a = sum(_is_proposal_statement(s) for s in keep)
b = sum(not _is_proposal_statement(s) for s in drop)
print(f"proposals accepted {a}/{len(keep)}   non-proposals rejected {b}/{len(drop)}")

big = {"research_plan": {"intent": "proposal_generation",
                         "research_dimensions": ["x"*500]*20},
       "collection": {"retrieval_metrics": {"query_coverage": {f"q{i}": ["E1"] for i in range(30)},
                                            "huge_blob": "y"*20000}},
       "critical_review": {"missing_dimensions": ["z"*400]*15}}
import json
raw = len(json.dumps(big))
compact = len(json.dumps(_compact_context_for_prompt(big)))
print(f"context chars {raw} -> {compact}  (reduction {100-100*compact//raw}%)")
print("intents covered:", len(INTENT_OUTPUT_GUIDANCE))
