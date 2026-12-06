import logging
from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field, field_validator
from sqlalchemy.orm import Session

from app.database import get_db
from app.core.security import get_current_user
from app.models.user import User
from app.services.query_analyzer import analyze_query, normalize_domain
from app.core.security import create_research_plan_token

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/analyzer", tags=["Query Analyzer"])


class AnalyzeRequest(BaseModel):
    query: str = Field(min_length=3, max_length=2000)
    domain: str | None = Field(default=None, max_length=80)
    use_web: bool | None = None
    use_documents: bool | None = None
    @field_validator("domain", mode="before")
    @classmethod
    def _normalize_domain(cls, value: object) -> str | None:
        normalized = normalize_domain(value)
        if normalized is not None or value is None:
            return normalized
        if str(value).strip().lower() in {
            "", "auto", "automatic", "none", "null", "detect", "auto_detect",
        }:
            return None
        return str(value)


@router.post("/analyze")
def analyze(
    request: AnalyzeRequest,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    try:
        result = analyze_query(
            request.query,
            selected_domain=request.domain,
            use_web=request.use_web,
            use_documents=request.use_documents,
        )
        analysis = result.model_dump()
        return {
            **analysis,
            "analysis_token": create_research_plan_token(
                user_id=str(current_user.id),
                query=request.query,
                domain=request.domain,
                use_web=request.use_web,
                use_documents=request.use_documents,
                analysis=analysis,
            ),
        }

    except Exception:
        logger.exception("Query Analyzer failed")
        raise HTTPException(
            status_code=502,
            detail="Query analysis failed. Check backend logs.",
        )