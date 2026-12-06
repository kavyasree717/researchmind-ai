from datetime import datetime, timedelta, timezone
import hashlib
from uuid import UUID

import jwt
from jwt.exceptions import InvalidTokenError

from pwdlib import PasswordHash
from sqlalchemy.orm import Session
from fastapi import Depends, HTTPException, status
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials

from app.config import settings
from app.database import get_db
from app.models.user import User


password_hash = PasswordHash.recommended()

ALGORITHM = "HS256"

bearer_scheme = HTTPBearer()


def hash_password(password: str) -> str:
    return password_hash.hash(password)


def verify_password(password: str, hashed_password: str) -> bool:
    return password_hash.verify(password, hashed_password)


def create_access_token(user_id: str) -> str:
    expires_at = datetime.now(timezone.utc) + timedelta(
        minutes=settings.access_token_expire_minutes
    )

    payload = {
        "sub": user_id,
        "type": "access",
        "exp": expires_at,
    }

    return jwt.encode(
        payload,
        settings.secret_key,
        algorithm=ALGORITHM,
    )


def create_refresh_token(
    user_id: str,
    remember_me: bool = True,
) -> str:
    expires_at = datetime.now(timezone.utc) + timedelta(
        days=settings.refresh_token_expire_days
    )

    payload = {
        "sub": user_id,
        "type": "refresh",
        "remember_me": remember_me,
        "exp": expires_at,
    }

    return jwt.encode(
        payload,
        settings.secret_key,
        algorithm=ALGORITHM,
    )


def decode_token(token: str) -> dict:
    return jwt.decode(
        token,
        settings.secret_key,
        algorithms=[ALGORITHM],
    )


def create_research_plan_token(
    user_id: str,
    query: str,
    domain: str | None,
    use_web: bool | None,
    use_documents: bool | None,
    analysis: dict,
) -> str:
    payload = {
        "sub": str(user_id),
        "type": "research_plan",
        "query_hash": hashlib.sha256(query.encode("utf-8")).hexdigest(),
        "domain": domain,
        "use_web": use_web,
        "use_documents": use_documents,
        "analysis": analysis,
        "exp": datetime.now(timezone.utc) + timedelta(minutes=10),
    }
    return jwt.encode(payload, settings.secret_key, algorithm=ALGORITHM)


def verify_research_plan_token(
    token: str,
    user_id: str,
    query: str,
    domain: str | None,
    use_web: bool | None,
    use_documents: bool | None,
) -> dict:
    try:
        payload = decode_token(token)
    except InvalidTokenError as exc:
        raise ValueError("Research plan is invalid or expired.") from exc
    expected_hash = hashlib.sha256(query.encode("utf-8")).hexdigest()
    token_docs = payload.get("use_documents")
    docs_matches = (
        token_docs == use_documents
        if (token_docs is None or use_documents is None)
        else bool(token_docs) == bool(use_documents)
    )
    if (
        payload.get("type") != "research_plan"
        or payload.get("sub") != str(user_id)
        or payload.get("query_hash") != expected_hash
        or payload.get("domain") != domain
        or payload.get("use_web") != use_web
        or not docs_matches
    ):
        raise ValueError("Research plan does not match this request.")

    analysis = payload.get("analysis")
    if not isinstance(analysis, dict):
        raise ValueError("Research plan contains invalid analysis.")
    return analysis


def get_current_user(
    credentials: HTTPAuthorizationCredentials = Depends(bearer_scheme),
    db: Session = Depends(get_db),
) -> User:

    token = credentials.credentials

    try:
        payload = decode_token(token)

        # Existing access tokens without a type are accepted
        # during the transition to the new implementation.
        if payload.get("type", "access") != "access":
            raise InvalidTokenError("Incorrect token type")

        user_id = UUID(payload["sub"])

    except (InvalidTokenError, ValueError, KeyError, TypeError):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or expired authentication token",
            headers={"WWW-Authenticate": "Bearer"},
        )

    user = db.get(User, user_id)

    if user is None or not user.is_active:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="User not found or inactive",
        )

    return user