import re
from typing import Any


_STOPWORDS = {
    "about", "after", "also", "and", "are", "because", "before", "between",
    "could", "does", "for", "from", "how", "into", "is", "its", "more",
    "most", "that", "the", "their", "these", "this", "those", "through",
    "using", "was", "were", "what", "when", "where", "which", "while",
    "with", "would",
}


def document_query_terms(query: str, limit: int = 8) -> list[str]:
    raw_terms = re.findall(r"[a-z0-9]{2,}", query.lower())
    expanded_terms = []
    for term in raw_terms:
        if term == "ev":
            expanded_terms.extend(("electric", "vehicle"))
        else:
            expanded_terms.append(term)
    terms = [
        term
        for term in expanded_terms
        if term not in _STOPWORDS and len(term) >= 3
    ]
    return list(dict.fromkeys(terms))[:limit]


def lexical_relevance(query: str, content: str) -> float:
    query_terms = set(document_query_terms(query))
    if not query_terms:
        return 0.0
    content_terms = set(re.findall(r"[a-z0-9]{3,}", content.lower()))
    return len(query_terms & content_terms) / len(query_terms)


PUBLIC_MIN_SEMANTIC = 0.40
PUBLIC_MIN_LEXICAL = 0.30
PUBLIC_MIN_COMBINED = 0.42


def hybrid_rank_document_candidates(
    query: str,
    candidates: list[tuple[Any, Any, float]],
    *,
    limit: int,
    minimum_score: float,
) -> list[tuple[Any, Any, float, float, float]]:
    ranked = []
    seen_chunk_ids = set()

    for chunk, document, distance in candidates:
        chunk_id = str(getattr(chunk, "id", ""))
        if chunk_id and chunk_id in seen_chunk_ids:
            continue
        if chunk_id:
            seen_chunk_ids.add(chunk_id)

        semantic_score = max(0.0, min(1.0, 1.0 - float(distance)))
        lexical_score = lexical_relevance(query, str(chunk.content or ""))
        combined_score = 0.6 * semantic_score + 0.4 * lexical_score
        if getattr(document, "is_public", False) is True:
            # Short abstracts in the licensed public corpus score lower with
            # MiniLM, so require both semantic AND keyword agreement instead.
            if (
                semantic_score < PUBLIC_MIN_SEMANTIC
                or lexical_score < PUBLIC_MIN_LEXICAL
                or combined_score < PUBLIC_MIN_COMBINED
            ):
                continue
        elif (
            semantic_score < minimum_score
            and (lexical_score < 0.75 or combined_score < 0.5)
        ):
            continue

        ranked.append((
            chunk,
            document,
            combined_score,
            semantic_score,
            lexical_score,
        ))

    ranked.sort(key=lambda result: result[2], reverse=True)
    return ranked[:max(0, limit)]
