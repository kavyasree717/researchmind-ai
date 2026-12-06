from uuid import uuid4

import pytest

from app.core.security import (
    create_research_plan_token,
    verify_research_plan_token,
)


def test_research_plan_token_reuses_the_user_query_and_retrieval_decisions():
    user_id = str(uuid4())
    query = "Compare solar and wind energy"
    analysis = {
        "domain": "scientific",
        "intent": "comparison",
        "selected_agents": ["research", "critic", "fact_verification", "judge", "report"],
    }
    token = create_research_plan_token(
        user_id=user_id,
        query=query,
        domain="scientific",
        use_web=True,
        use_documents=False,
        analysis=analysis,
    )

    verified = verify_research_plan_token(
        token=token,
        user_id=user_id,
        query=query,
        domain="scientific",
        use_web=True,
        use_documents=False,
    )

    assert verified == analysis


def test_research_plan_token_cannot_be_reused_for_another_query():
    token = create_research_plan_token(
        user_id=str(uuid4()),
        query="What is photosynthesis?",
        domain="scientific",
        use_web=True,
        use_documents=False,
        analysis={"selected_agents": ["research"]},
    )

    with pytest.raises(ValueError, match="does not match"):
        verify_research_plan_token(
            token=token,
            user_id=str(uuid4()),
            query="What is climate change?",
            domain="scientific",
            use_web=True,
            use_documents=False,
        )
