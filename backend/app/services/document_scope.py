from uuid import UUID

from sqlalchemy import or_

from app.models.document import Document


def document_access_scope(user_id: UUID):
    """Include the user's documents and the shared licensed corpus."""
    return or_(
        Document.user_id == user_id,
        Document.is_public.is_(True),
    )


def document_session_scope(session_id: UUID | None):
    """Include shared uploads and uploads explicitly attached to this session."""
    if session_id is None:
        return None
    return or_(
        Document.session_id.is_(None),
        Document.session_id == session_id,
    )
