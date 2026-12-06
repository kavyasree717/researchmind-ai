import json
import logging
import math
import re
import threading
import time
from datetime import datetime, timezone
from typing import Literal

from pydantic import BaseModel, Field, ValidationError, field_validator

from app.config import settings
from app.services.llm import create_chat_completion
from app.services.research_quality import get_contextual_verification_criteria
from app.services.research_information import CANONICAL_DOMAINS

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Controlled vocabularies: definitions of FIELDS, never topic keywords.
# ---------------------------------------------------------------------------

KNOWN_DOMAINS: list[str] = list(CANONICAL_DOMAINS)

DOMAIN_DESCRIPTIONS = {
    "scientific_research": "Basic and applied natural science: physics, chemistry, biology, astronomy, ecology, materials science, genetics, geology, and pure or experimental investigation of natural phenomena. Use for research papers, experiments, theoretical models, and laboratory studies. Prefer technology when the topic is primarily engineered systems, machines, software, or computing.",
    "healthcare": "Human health, disease, diagnosis, treatment, clinical practice, drugs, patient care, public health, medical research, hospitals, and healthcare systems.",
    "agriculture": "Farming, crops, soil, livestock, irrigation, harvest, and food production practice.",
    "government_policy": "Public policy, government programmes, regulation, taxation, public spending, and their implementation by public authorities. Prefer law when the topic is primarily legal rules, court cases, judicial decisions, or contracts.",
    "education": "Teaching, learning, schools, universities, curriculum, pedagogy, and student outcomes.",
    "law": "Legal rules, statutes, courts, judicial decisions, rights, contracts, and legal procedure.",
    "automotive": "Vehicles, cars, trucks, automotive engineering, electric vehicles, batteries, powertrains, vehicle safety, transport systems, and mobility.",
    "technology": "Technology and engineering, including computing, machines, devices, software, networks, robotics, artificial intelligence (AI), and applied technical systems built by humans. Prefer scientific_research when the topic is primarily natural phenomena, experiments, or theory rather than engineered artifacts.",
    "general": "A general question that does not belong to a specific specialist field.",
}

INTENT_DESCRIPTIONS = {
    "research": "Investigate a topic broadly and report what the evidence shows.",
    "comparison": "Evaluate two or more alternatives against each other and contrast their properties.",
    "explanation": "Explain what something is or how it works, for a reader seeking understanding.",
    "trend_analysis": "Report recent, current, or emerging developments and where things are heading.",
    "problem_solving": "Find practical ways to fix, reduce, prevent, or improve an existing real-world problem.",
    "historical_review": "Trace how something developed or changed over time, in chronological order.",
    "proposal_generation": "Generate new project ideas, research proposals, study designs, experiments, recommendations, or actionable suggestions that the reader could pursue. The reader wants concrete options to act on, not only a description of what already exists.",
}

DOMAIN_ALIASES = {
    "scientific": "scientific_research", "science": "scientific_research",
    "health": "healthcare", "healthcare": "healthcare", "health tech": "healthcare",
    "health_tech": "healthcare", "medicine": "healthcare", "medical": "healthcare",
    "government": "government_policy", "policy": "government_policy",
    "legal": "law", "law": "law",
    "agriculture": "agriculture", "farming": "agriculture",
    "education": "education", "school": "education", "university": "education",
    "history": "general", "historical": "general",
    "technology": "technology", "tech": "technology",
    "automotive": "automotive", "vehicle": "automotive",
    "economics": "general", "economy": "general",
    "jobs": "general", "employment": "general",
    "general": "general", "other": "general", "business": "general",
}

DOMAIN_MARKERS = {
    "scientific_research": (
        "scientific research", "research paper", "scientific study",
        "scientific studies", "experiment", "laboratory", "crispr",
        "quantum", "physics", "chemistry", "biology", "genetics",
        "astronomy", "neuroscience", "photosynthesis",
    ),
    "agriculture": (
        "agriculture", "agricultural", "farming", "farmer", "farmers",
        "crop", "crops", "soil", "irrigation", "livestock",
    ),
    "government_policy": (
        "government policy", "public policy", "policy intervention",
        "tax policy", "climate policy", "government",
        "public administration", "regulation", "regulations", "ministry",
        "government programme", "government program",
    ),
    "education": (
        "education", "educational", "teaching", "learning process",
        "student learning", "school curriculum", "school system",
        "curriculum", "pedagogy", "classroom", "student outcomes",
        "university education",
    ),
    "law": (
        "law", "legal", "legislation", "statute", "court", "courts",
        "rights", "contract", "legal status", "legal implications",
    ),
    "healthcare": (
        "healthcare", "health care", "public health", "medical",
        "medicine", "disease", "patient", "clinical", "diagnosis",
        "cancer", "clinical trial", "medical treatment", "clinical treatment",
    ),
    "technology": (
        "technology", "software", "computing", "computer",
        "artificial intelligence", "ai", "machine learning", "cybersecurity",
        "algorithm", "large language model", "large language models", "llm",
        "retrieval-augmented", "rag", "vector database", "vector databases",
        "postgresql", "pgvector", "pinecone", "database", "databases",
        "cloud computing", "multi-cloud", "cloud",
        "ev battery", "electric vehicle battery", "battery management",
    ),
    "automotive": (
        "automotive", "vehicle", "vehicles", "electric vehicle", "ev",
        "car", "cars", "truck", "trucks", "engine", "powertrain",
        "battery management", "ev battery",
    ),
}

GENERAL_TOPIC_MARKERS = (
    "job", "jobs", "employment", "career", "careers",
    "labour market", "labor market", "wages",
)

AUTO_DOMAIN_VALUES = {"", "auto", "automatic", "none", "null", "detect", "auto_detect"}

# ---------------------------------------------------------------------------
# LANGUAGE-LEVEL lists: closed-class English, never subject vocabulary.
# ---------------------------------------------------------------------------

FUNCTION_STOPWORDS = {
    "the", "a", "an", "and", "or", "but", "if", "then", "than", "that", "this",
    "these", "those", "is", "are", "was", "were", "be", "been", "being", "am",
    "do", "does", "did", "doing", "have", "has", "had", "having", "will",
    "would", "shall", "should", "can", "could", "may", "might", "must",
    "of", "in", "on", "at", "by", "for", "with", "about", "against", "between",
    "into", "through", "during", "before", "after", "above", "below", "to",
    "from", "up", "down", "out", "off", "over", "under", "again", "further",
    "once", "here", "there", "when", "where", "why", "how", "what", "which",
    "who", "whom", "whose", "all", "any", "both", "each", "few", "more",
    "most", "other", "some", "such", "no", "nor", "not", "only", "own",
    "same", "so", "too", "very", "just", "also", "as", "it", "its", "they",
    "them", "their", "we", "us", "our", "you", "your", "i", "me", "my",
    "he", "him", "his", "she", "her", "hers", "because", "while", "until",
    "modern", "new", "old", "many", "much", "less", "least",
}

GENERIC_PROCESS_NOUNS = {
    "evolution", "evolve", "evolved", "history", "historical", "development",
    "develop", "developed", "progress", "progression", "change", "changes",
    "growth", "impact", "impacts", "effect", "effects", "analysis", "overview",
    "study", "studies", "research", "comparison", "compare", "comparative",
    "trend", "trends", "future", "importance", "role", "roles", "use", "usage",
    "application", "applications", "benefit", "benefits", "challenge",
    "challenges", "advantage", "advantages", "disadvantage", "disadvantages",
    "difference", "differences", "example", "examples", "way", "ways",
    "method", "methods", "process", "processes", "system", "systems",
    "type", "types", "kind", "kinds", "aspect", "aspects", "factor", "factors",
    "issue", "issues", "timeline", "origin", "origins", "background",
    "introduction", "summary", "generation", "generations", "findings",
}

INTENT_DISCOURSE_MARKERS = {
    "comparison": ["compare", "compared", "versus", " vs ", "difference between",
                   "differences between", "contrast", "better than", "which is better"],
    "trend_analysis": ["latest", "newest", "recent", "recently", "emerging",
                       "upcoming", "trend", "trends", "state of the art",
                       "what's new", "what is new", "what new", "new in",
                       "new advances", "new developments"],
    "problem_solving": ["how can", "how to", "how do i", "reduce", "prevent",
                        "mitigate", "solve", "fix", "improve", "best way to"],
    "historical_review": ["evolve", "evolved", "evolving", "evolution",
                          "history", "historical", "origin", "over time",
                          "how did", "timeline", "changed over"],
    "explanation": ["what is", "what are", "explain", "how does", "how do",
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
]

RECENCY_ADJECTIVES = [
    "latest", "newest", "recent", "recently", "emerging", "upcoming",
    "this year", "current trends", "state of the art", "what's new",
    "today", "today's", "nowadays", "now a days", "right now",
    "as of now", "currently", "this month", "this week",
]

INTENT_QUERY_SUFFIX = {
    "research": "research overview",
    "comparison": "comparison",
    "explanation": "explained",
    "trend_analysis": "latest developments",
    "problem_solving": "solutions",
    "historical_review": "history",
    "proposal_generation": "project ideas and proposals",
}

# UNCALIBRATED. Set from calibration_results.json produced by
# calibrate_analyzer.py. Do not treat these as validated until then.
MIN_DOMAIN_SCORE = 0.25  # calibrated on 60 labeled queries; 0.25 beats 0.20 and 0.30
DOMAIN_OVERRIDE_MARGIN = 0.05
MIN_INTENT_SCORE = 0.20
# Disabled (None) until calibrated. Retrieval/reranking owns semantic
# relevance; the analyzer only records these scores for observability.
MIN_SEARCH_QUERY_SCORE = None

SEM_RETRY_BASE = 60.0
SEM_RETRY_MAX = 300.0
QUERY_EMBED_RETRY = 30.0
SCORE_CACHE_TTL = 300.0
SCORE_CACHE_MAX = 256

_IRREGULAR_STEMS = {
    "went": "go", "gone": "go", "goes": "go",
    "was": "be", "were": "be", "is": "be", "are": "be", "been": "be",
    "had": "have", "has": "have", "having": "have",
    "did": "do", "does": "do", "done": "do", "doing": "do",
    "made": "make", "making": "make",
    "took": "take", "taken": "take", "taking": "take",
    "children": "child", "men": "man", "women": "woman",
}


# ---------------------------------------------------------------------------
# Text helpers
# ---------------------------------------------------------------------------

def _tokens(text: str) -> list[str]:
    return re.findall(r"[a-z0-9][a-z0-9\-']*", str(text or "").lower())


def _stem(word: str) -> str:
    """
    Lightweight matcher, NOT a linguistic authority. Known collision:
    'training'->'train' vs 'trains'->'train'. Semantic scoring is the
    primary correctness signal; stemming only anchors lexical checks.
    """
    w = re.sub(r"[^a-z0-9]", "", str(word or "").lower())
    if not w:
        return ""
    if w in _IRREGULAR_STEMS:
        return _IRREGULAR_STEMS[w]
    if w.endswith("ies") and len(w) > 4:
        return w[:-3] + "y"
    if w.endswith("ing") and len(w) > 5:
        base = w[:-3]
        if len(base) >= 3 and base[-1] == base[-2] and base[-1] not in "aeiou":
            base = base[:-1]
        return base
    if w.endswith("ed") and len(w) > 4:
        base = w[:-2]
        if len(base) >= 3 and base[-1] == base[-2] and base[-1] not in "aeiou":
            base = base[:-1]
        return base
    if w.endswith("es") and len(w) > 4:
        return w[:-2]
    if w.endswith("s") and len(w) > 3 and not w.endswith("ss"):
        return w[:-1]
    return w


def _query_stems(query: str) -> set:
    return {_stem(t) for t in _tokens(query)}


def _content_words(text: str) -> list[str]:
    return [
        w for w in _tokens(text)
        if w not in FUNCTION_STOPWORDS and w not in GENERIC_PROCESS_NOUNS
    ]


def _explicit_domain_matches(query: str) -> set[str]:
    normalized_query = f" {_norm_phrase(query)} "
    return {
        domain
        for domain, markers in DOMAIN_MARKERS.items()
        if any(f" {_norm_phrase(marker)} " in normalized_query for marker in markers)
    }


def _domain_marker_scores(query: str) -> dict[str, int]:
    normalized_query = f" {_norm_phrase(query)} "
    return {
        domain: sum(
            1
            for marker in markers
            if f" {_norm_phrase(marker)} " in normalized_query
        )
        for domain, markers in DOMAIN_MARKERS.items()
    }


def _has_general_topic_marker(query: str) -> bool:
    normalized_query = f" {_norm_phrase(query)} "
    return any(
        f" {_norm_phrase(marker)} " in normalized_query
        for marker in GENERAL_TOPIC_MARKERS
    )


def _is_grounded(phrase: str, q_stems: set) -> bool:
    """Stem-level anchor check. Used for SUBJECT TERMS only."""
    for w in _tokens(phrase):
        if w in FUNCTION_STOPWORDS:
            continue
        if _stem(w) in q_stems:
            return True
    return False


def _norm_phrase(text: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9\s]", " ", str(text or "").lower())).strip()


def _phrase_verbatim(phrase: str, query: str) -> bool:
    """
    Issue 6: evidence must be an actual contiguous span of the question,
    not a single overlapping word. Prevents fabricated justification.
    """
    p = _norm_phrase(phrase)
    if not p:
        return False
    return p in _norm_phrase(query)


def normalize_domain(value: object | None) -> str | None:
    """Alias lookup BEFORE underscore substitution. Unknown -> None."""
    if value is None:
        return None
    text = str(value).strip().lower()
    if text in AUTO_DOMAIN_VALUES:
        return None
    if text in DOMAIN_ALIASES:
        return DOMAIN_ALIASES[text]
    text = text.replace("-", "_").replace(" ", "_")
    if text in AUTO_DOMAIN_VALUES:
        return None
    if text in DOMAIN_ALIASES:
        return DOMAIN_ALIASES[text]
    if text in KNOWN_DOMAINS:
        return text
    return None


def detect_domains(
    query: str,
    primary_domain: object | None = None,
    dom_scores: dict[str, float] | None = None,
) -> list[str]:
    """Return canonical research domains, keeping an explicit primary first."""
    primary = normalize_domain(primary_domain)
    if primary == "general":
        return ["general"]

    marker_scores = _domain_marker_scores(query)
    explicit = [
        domain
        for domain in KNOWN_DOMAINS
        if marker_scores.get(domain, 0) > 0
    ]
    explicit.sort(
        key=lambda domain: (-marker_scores[domain], KNOWN_DOMAINS.index(domain))
    )

    if explicit:
        domains = explicit
    elif _has_general_topic_marker(query):
        return ["general"]
    else:
        canonical_scores = {
            domain: score
            for domain, score in (dom_scores or {}).items()
            if domain in KNOWN_DOMAINS
        }
        ranked = sorted(
            canonical_scores,
            key=lambda domain: canonical_scores[domain],
            reverse=True,
        )
        domains = (
            [ranked[0]]
            if ranked and canonical_scores[ranked[0]] >= MIN_DOMAIN_SCORE
            else []
        )

    if primary:
        domains = [primary] + [domain for domain in domains if domain != primary]
    return domains or ["general"]


# ---------------------------------------------------------------------------
# Semantic layer: transient vs permanent failure, cooldown retry, one embed
# ---------------------------------------------------------------------------

_SEM_LOCK = threading.Lock()
_SEM_VECTORS = None
_SEM_LABELS = None
_SEM_PERMANENT_REASON = ""
_SEM_RETRY_AT = 0.0
_SEM_FAILURES = 0

_QVEC_LOCK = threading.Lock()
_QVEC_CACHE: dict[str, tuple[float, list]] = {}
_Q_RETRY_AT = 0.0

_SCORE_LOCK = threading.Lock()
_SCORE_CACHE: dict[str, tuple[float, dict, dict]] = {}


def get_semantic_status() -> dict:
    now = time.time()
    return {
        "available": _SEM_VECTORS is not None,
        "permanent_reason": _SEM_PERMANENT_REASON,
        "description_cooldown_s": round(max(0.0, _SEM_RETRY_AT - now), 1),
        "query_cooldown_s": round(max(0.0, _Q_RETRY_AT - now), 1),
        "failures": _SEM_FAILURES,
    }


def reset_semantic_state():
    """Test/calibration hook: clears permanent flag, cooldowns and caches."""
    global _SEM_VECTORS, _SEM_LABELS, _SEM_PERMANENT_REASON
    global _SEM_RETRY_AT, _SEM_FAILURES, _Q_RETRY_AT
    with _SEM_LOCK:
        _SEM_VECTORS = None
        _SEM_LABELS = None
        _SEM_PERMANENT_REASON = ""
        _SEM_RETRY_AT = 0.0
        _SEM_FAILURES = 0
    with _QVEC_LOCK:
        _QVEC_CACHE.clear()
        _Q_RETRY_AT = 0.0
    with _SCORE_LOCK:
        _SCORE_CACHE.clear()


def _cosine(a, b) -> float:
    num = na = nb = 0.0
    for x, y in zip(a, b):
        x = float(x); y = float(y)
        num += x * y; na += x * x; nb += y * y
    if na <= 0 or nb <= 0:
        return 0.0
    return num / (math.sqrt(na) * math.sqrt(nb))


def _semantic_vectors():
    """
    Issue 2: ImportError (module absent) is PERMANENT. Any runtime/network
    failure is TRANSIENT -> exponential cooldown, then retry. Never a
    permanent disable on a temporary outage.
    """
    global _SEM_VECTORS, _SEM_LABELS, _SEM_PERMANENT_REASON
    global _SEM_RETRY_AT, _SEM_FAILURES

    if _SEM_VECTORS is not None:
        return _SEM_VECTORS, _SEM_LABELS
    if _SEM_PERMANENT_REASON:
        return None, None
    if time.time() < _SEM_RETRY_AT:
        return None, None

    with _SEM_LOCK:
        if _SEM_VECTORS is not None:
            return _SEM_VECTORS, _SEM_LABELS
        if _SEM_PERMANENT_REASON or time.time() < _SEM_RETRY_AT:
            return None, None

        try:
            from app.services.embeddings import embed_texts
        except ImportError as e:
            _SEM_PERMANENT_REASON = f"embeddings module unavailable: {e}"
            logger.error("Semantic verification PERMANENTLY disabled: %s", _SEM_PERMANENT_REASON)
            return None, None

        try:
            labels = [("domain", d) for d in DOMAIN_DESCRIPTIONS] + \
                     [("intent", i) for i in INTENT_DESCRIPTIONS]
            texts = [DOMAIN_DESCRIPTIONS[d] for d in DOMAIN_DESCRIPTIONS] + \
                    [INTENT_DESCRIPTIONS[i] for i in INTENT_DESCRIPTIONS]
            vecs = embed_texts(texts)
            if not vecs or len(vecs) != len(labels):
                raise ValueError("embedding count mismatch")
            _SEM_VECTORS, _SEM_LABELS = vecs, labels
            _SEM_FAILURES = 0
            _SEM_RETRY_AT = 0.0
            logger.info("Semantic verification enabled (%d descriptions embedded).", len(labels))
        except Exception as e:
            _SEM_FAILURES += 1
            delay = min(SEM_RETRY_MAX, SEM_RETRY_BASE * (2 ** (_SEM_FAILURES - 1)))
            _SEM_RETRY_AT = time.time() + delay
            logger.warning(
                "Semantic description embedding failed (transient, attempt %d): %s. "
                "Retrying in %.0fs; lexical grounding meanwhile.",
                _SEM_FAILURES, e, delay,
            )
            return None, None

    return _SEM_VECTORS, _SEM_LABELS


def _question_vector(query: str):
    global _Q_RETRY_AT  # Added to fix UnboundLocalError
    """One embedding per question, cached. Fixes the double-embed call."""
    key = _norm_phrase(query)
    now = time.time()
    with _QVEC_LOCK:
        hit = _QVEC_CACHE.get(key)
        if hit and hit[0] > now:
            return hit[1]
    if now < _Q_RETRY_AT:
        return None
    vecs, _ = _semantic_vectors()
    if vecs is None:
        return None
    try:
        from app.services.embeddings import embed_texts
        out = embed_texts([query])
        if not out:
            raise ValueError("empty question embedding")
        vec = out[0]
        with _QVEC_LOCK:
            if len(_QVEC_CACHE) >= SCORE_CACHE_MAX:
                _QVEC_CACHE.clear()
            _QVEC_CACHE[key] = (now + SCORE_CACHE_TTL, vec)
        return vec
    except Exception as e:
        _Q_RETRY_AT = time.time() + QUERY_EMBED_RETRY
        logger.warning("Question embedding failed (transient): %s. Cooling %.0fs.", e, QUERY_EMBED_RETRY)
        return None


def semantic_scores(query: str) -> tuple[dict, dict]:
    key = _norm_phrase(query)
    now = time.time()
    with _SCORE_LOCK:
        hit = _SCORE_CACHE.get(key)
        if hit and hit[0] > now:
            return dict(hit[1]), dict(hit[2])

    vecs, labels = _semantic_vectors()
    if vecs is None:
        return {}, {}
    q = _question_vector(query)
    if q is None:
        return {}, {}

    dom, intent = {}, {}
    for (kind, name), vec in zip(labels, vecs):
        score = _cosine(q, vec)
        if kind == "domain":
            dom[name] = score
        else:
            intent[name] = score

    with _SCORE_LOCK:
        if len(_SCORE_CACHE) >= SCORE_CACHE_MAX:
            _SCORE_CACHE.clear()
        _SCORE_CACHE[key] = (now + SCORE_CACHE_TTL, dom, intent)
    return dict(dom), dict(intent)


def score_search_queries(queries: list, query: str) -> list[dict]:
    """
    Issue 5: record semantic proximity for observability. Rejection stays
    lexical here; real semantic reranking belongs to retrieval (Step 3c).
    """
    out = []
    if not queries:
        return out
    q = _question_vector(query)
    if q is None:
        return [{"query": s, "score": None} for s in queries]
    try:
        from app.services.embeddings import embed_texts
        vecs = embed_texts(list(queries))
        if not vecs or len(vecs) != len(queries):
            raise ValueError("query embedding count mismatch")
        for s, v in zip(queries, vecs):
            out.append({"query": s, "score": round(_cosine(q, v), 4)})
    except Exception as e:
        logger.warning("Search-query scoring unavailable: %s", e)
        out = [{"query": s, "score": None} for s in queries]
    return out


def resolve_domain(
    llm_domain: object,
    evidence: list[str] | None,
    query: str,
    selected_domain: object | None = None,
    dom_scores: dict[str, float] | None = None,
) -> tuple[str, float, str, str]:
    """Returns (domain, confidence, resolution, note)."""
    if selected_domain:
        return normalize_domain(selected_domain) or "general", 1.0, "user_selected", "user-selected domain"

    llm_domain = normalize_domain(llm_domain) or "general"
    explicit_domains = _explicit_domain_matches(query)
    if explicit_domains:
        if llm_domain in explicit_domains:
            domain = llm_domain
        else:
            scores = _domain_marker_scores(query)
            domain = max(
                explicit_domains,
                key=lambda candidate: (
                    scores[candidate],
                    -KNOWN_DOMAINS.index(candidate),
                ),
            )
        resolution = "detected_lexical" if len(explicit_domains) == 1 else "detected_lexical_multi"
        return domain, 1.0, resolution, "query contains explicit field terms"
    if _has_general_topic_marker(query):
        return "general", 1.0, "neutral_fallback", "query belongs to general career or employment context"

    verbatim = any(_phrase_verbatim(p, query) for p in (evidence or []))

    if dom_scores is None:
        dom_scores, _ = semantic_scores(query)

    canonical_scores = {
        domain: score
        for domain, score in (dom_scores or {}).items()
        if domain in KNOWN_DOMAINS
    }
    if canonical_scores:
        best = max(canonical_scores, key=canonical_scores.get)
        best_score = canonical_scores[best]
        llm_score = canonical_scores.get(llm_domain, 0.0)
        if best_score < MIN_DOMAIN_SCORE:
            return "general", best_score, "neutral_fallback", "no field matches clearly"
        if llm_domain == best:
            return llm_domain, llm_score, "detected_verified", "semantic agreement"
        if verbatim and llm_score >= best_score - DOMAIN_OVERRIDE_MARGIN:
            return llm_domain, llm_score, "detected_verified", "close semantic match + verbatim evidence"
        return best, best_score, "detected_overridden", f"semantics favour '{best}' over '{llm_domain}'"

    if verbatim and llm_domain != "general":
        return llm_domain, 0.0, "detected_lexical", "verbatim evidence only (semantics unavailable)"
    return "general", 0.0, "neutral_fallback", "no verbatim evidence and no semantic check"


def discourse_intent(query: str) -> tuple[str | None, str]:
    q = " " + str(query or "").lower() + " "
    proposal_markers = INTENT_DISCOURSE_MARKERS["proposal_generation"]
    if _is_evolution_request(query) and not any(
        marker in q for marker in proposal_markers
    ):
        return "historical_review", "evolution wording"
    hits = {
        intent: sum(1 for m in markers if m in q)
        for intent, markers in INTENT_DISCOURSE_MARKERS.items()
    }
    hits = {k: v for k, v in hits.items() if v > 0}
    if not hits:
        return None, ""
    top = max(hits.values())
    for intent in INTENT_MARKER_PRIORITY:
        if hits.get(intent, 0) == top:
            return intent, f"discourse marker ({top} hit(s))"
    return None, ""


def resolve_intent(llm_intent, evidence, query, intent_scores=None):
    marker_intent, marker_note = discourse_intent(query)
    if marker_intent:
        return marker_intent, 1.0, marker_note

    if intent_scores is None:
        _, intent_scores = semantic_scores(query)

    if intent_scores:
        best = max(intent_scores, key=intent_scores.get)
        best_score = intent_scores[best]
        if best_score >= MIN_INTENT_SCORE:
            return best, best_score, "semantic match"

    verbatim = any(_phrase_verbatim(p, query) for p in (evidence or []))
    if verbatim and llm_intent in INTENT_DESCRIPTIONS:
        return llm_intent, 0.0, "verbatim evidence only"
    return "research", 0.0, "no reliable intent signal; neutral"


def _is_evolution_request(query: str) -> bool:
    return bool(
        re.search(
            r"\b(?:evolv(?:e|ed|ing)|evolution)\b",
            str(query or ""),
            re.IGNORECASE,
        )
    )


def detect_recency(needs_latest: bool, query: str, current_year: int) -> bool:
    # Treat the model flag as advisory; recency must be explicit in the query.
    q = str(query or "").lower()
    if _is_evolution_request(q):
        return True
    if re.search(
        r"\bwhat(?:'s| is)?\s+new\b|\bnew\s+in\b|"
        r"\bnew\s+(?:advances|developments)\b",
        q,
    ):
        return True
    if any(a in q for a in RECENCY_ADJECTIVES):
        return True
    return any(str(y) in q for y in (current_year, current_year - 1))


# ---------------------------------------------------------------------------
# Subject terms / queries / sections
# ---------------------------------------------------------------------------

def clean_subject_terms(terms: list, query: str, limit: int = 8) -> list[str]:
    q_stems = _query_stems(query)
    cleaned, seen = [], set()

    for raw in terms or []:
        term = str(raw or "").strip().lower()
        if not term:
            continue
        words = _tokens(term)
        if not words:
            continue
        start, end = 0, len(words)
        while start < end and (
            words[start] in FUNCTION_STOPWORDS or words[start] in GENERIC_PROCESS_NOUNS
        ):
            start += 1
        while end > start and (
            words[end - 1] in FUNCTION_STOPWORDS or words[end - 1] in GENERIC_PROCESS_NOUNS
        ):
            end -= 1
        core = words[start:end]
        if not core:
            continue
        rebuilt = " ".join(core)
        if rebuilt in seen:
            continue
        seen.add(rebuilt)
        cleaned.append(rebuilt)

    anchored = [t for t in cleaned if _is_grounded(t, q_stems)]
    expansions = [t for t in cleaned if t not in anchored]

    if not anchored:
        derived = []
        for w in _content_words(query):
            if len(w) >= 3 and w not in derived:
                derived.append(w)
        anchored = derived[:3]

    return (anchored + expansions)[:limit]


def _anchor_stems(subject_terms: list) -> set:
    stems = set()
    for term in subject_terms or []:
        for w in _content_words(term):
            stems.add(_stem(w))
    return stems


def validate_search_queries(
    queries,
    subject_terms,
    query,
    intent,
    current_year,
    limit=3,
    synthesize_fallback=True,
):
    anchors = _anchor_stems(subject_terms)
    kept, rejected = [], []

    for raw in queries or []:
        q = str(raw or "").strip()
        if not q:
            continue
        content = _content_words(q)
        if not content:
            rejected.append({"query": q, "reason": "only framing words"})
            continue
        if anchors and not any(_stem(w) in anchors for w in content):
            rejected.append({"query": q, "reason": "no subject anchor"})
            continue
        content_set = set(content)
        normalized = _norm_phrase(q)
        near_duplicate = any(
            normalized == _norm_phrase(previous)
            or len(content_set & set(_content_words(previous)))
            / max(1, len(content_set | set(_content_words(previous))))
            >= 0.85
            for previous in kept
        )
        if near_duplicate:
            rejected.append({
                "query": q,
                "reason": "duplicate or near-duplicate research angle",
            })
            continue
        kept.append(q)

    if not kept:
        if not synthesize_fallback:
            return [], rejected
        core = " ".join(subject_terms[:3]) or " ".join(_content_words(query)[:3])
        suffix = INTENT_QUERY_SUFFIX.get(intent, "research overview")
        if intent == "trend_analysis":
            suffix = f"{suffix} {current_year}"
        # CRITICAL FIX: Add specific proposal queries if intent is proposal_generation
        if intent == "proposal_generation":
            kept = [
                f"{core} fundamental mechanisms",
                f"recent advances in {core} {current_year}",
                f"novel project ideas and experimental proposals in {core}",
                f"future directions in {core} research"
            ]
        else:
            kept = [f"{core} {suffix}".strip()]
        rejected.append({"query": "(none valid)", "reason": "synthesized from subject anchors"})

    if _is_evolution_request(query):
        core = " ".join(subject_terms[:3]) or " ".join(_content_words(query)[:3])
        history_query = next(
            (
                item for item in kept
                if re.search(
                    r"\b(?:evolv\w*|histor\w*|timeline|origins?|milestones?)\b",
                    item,
                    re.IGNORECASE,
                )
            ),
            f"{core} historical development timeline",
        )
        current_query = next(
            (
                item for item in kept
                if re.search(
                    r"\b(?:current|latest|recent|trends?|20\d{2})\b",
                    item,
                    re.IGNORECASE,
                )
            ),
            f"{core} current developments {current_year}",
        )
        if current_query == history_query:
            current_query = f"{core} current developments {current_year}"
        elif str(current_year) not in current_query:
            current_query = f"{current_query} {current_year}"
        ordered = [history_query, current_query]
        ordered.extend(item for item in kept if item not in ordered)
        return ordered[:max(2, limit)], rejected

    if intent == "trend_analysis" and detect_recency(False, query, current_year):
        core = " ".join(subject_terms[:3]) or " ".join(_content_words(query)[:3])
        current_query = next(
            (
                item for item in kept
                if re.search(
                    r"\b(?:latest|recent|current|new|trends?|20\d{2})\b",
                    item,
                    re.IGNORECASE,
                )
            ),
            f"{core} latest developments {current_year}",
        )
        if str(current_year) not in current_query:
            current_query = f"{current_query} {current_year}"
        ordered = [current_query]
        ordered.extend(item for item in kept if item not in ordered)
        return ordered[:limit], rejected

    return kept[:limit], rejected


def validate_research_dimensions(values, query, subject_terms, limit=6):
    anchors = _anchor_stems(subject_terms) | _query_stems(query)
    dimensions, seen = [], set()

    for value in values or []:
        if not isinstance(value, str):
            continue
        text = " ".join(value.split()).strip()
        normalized = _norm_phrase(text)
        if (
            not normalized
            or normalized in seen
            or len(text) > 240
            or not any(_stem(word) in anchors for word in _content_words(text))
        ):
            continue
        dimensions.append(text)
        seen.add(normalized)
        if len(dimensions) >= limit:
            break

    return dimensions


def validate_scope_constraints(values, query, limit=8):
    constraints, seen = [], set()

    for value in values or []:
        if not isinstance(value, str):
            continue
        text = " ".join(value.split()).strip()
        normalized = _norm_phrase(text)
        if (
            not text
            or len(text) > 160
            or normalized in seen
            or not _phrase_verbatim(text, query)
        ):
            continue
        constraints.append(text)
        seen.add(normalized)
        if len(constraints) >= limit:
            break

    return constraints


def validate_followup_queries(
    queries,
    subject_terms,
    query,
    existing_queries,
    limit=2,
):
    anchors = _anchor_stems(subject_terms) | _query_stems(query)
    existing = [
        set(_content_words(item))
        for item in (existing_queries or [])
        if isinstance(item, str)
    ]
    validated = []
    seen = set()

    for raw in queries or []:
        if not isinstance(raw, str):
            continue
        candidate = " ".join(raw.split()).strip()
        words = set(_content_words(candidate))
        normalized = _norm_phrase(candidate)
        if (
            not candidate
            or len(candidate) > 240
            or len(words) < 2
            or not any(_stem(word) in anchors for word in words)
            or normalized in seen
        ):
            continue
        if any(
            len(words & previous) / max(1, len(words | previous)) >= 0.85
            for previous in existing
        ):
            continue
        validated.append(candidate)
        seen.add(normalized)
        if len(validated) >= limit:
            break

    return validated


def validate_sections(sections, subject_terms, query, research_focus, intent, limit=6):
    anchors = _anchor_stems(subject_terms)
    context = _query_stems(query) | _query_stems(research_focus)
    kept, rejected = [], []

    for raw in sections or []:
        heading = str(raw or "").strip()
        if not heading:
            continue
        content = _content_words(heading)
        if not content:
            rejected.append({"heading": heading, "reason": "only framing words"})
            continue
        if any(_stem(w) in anchors or _stem(w) in context for w in content):
            if heading not in kept:
                kept.append(heading)
        else:
            rejected.append({"heading": heading, "reason": "no subject anchor"})

    if len(kept) < 3:
        subject = (subject_terms[0] if subject_terms else "the subject").title()
        suffix = INTENT_QUERY_SUFFIX.get(intent, "overview")
        for template in (
            f"{subject} {suffix}",
            f"{subject} evidence and findings",
            f"{subject} limitations and open questions",
        ):
            if template not in kept:
                kept.append(template)
            if len(kept) >= 3:
                break

    return kept[:limit], rejected


def validate_focus(focus, subject_terms, query, intent) -> str:
    anchors = _anchor_stems(subject_terms)
    content = _content_words(focus)
    if content and any(_stem(w) in anchors or _stem(w) in _query_stems(query) for w in content):
        return str(focus).strip()
    subject = " ".join(subject_terms[:3]) or " ".join(_content_words(query)[:3])
    return f"{INTENT_QUERY_SUFFIX.get(intent, 'analysis')} of {subject}".strip()


# ---------------------------------------------------------------------------
# Deterministic allocation
# ---------------------------------------------------------------------------

ALWAYS_ON_AGENTS = ("research", "report")
CRITIC_DOMAINS = {
    "healthcare",
    "scientific_research",
    "law",
    "government_policy",
}
CRITIC_COMPLEXITY = {"moderate", "complex"}
CANONICAL_AGENT_ORDER = ("research", "critic", "trend", "fact_verification", "judge", "report")
FACT_CHECK_DOMAINS = CRITIC_DOMAINS | {"agriculture"}
CONFLICT_MARKERS = (
    "conflict", "conflicting", "disagree", "disputed", "contradict",
    "inconsistent", "controvers", "debate",
    "pros and cons", "for and against", "mixed evidence",
    "myth", "myths", "safe or harmful", "safe and effective",
    "harmful or", "critics", "skeptics", "actually work",
    "viable compared",
)


def select_agents(
    domain: object,
    intent: object,
    complexity: object,
    needs_latest: bool,
    query: str = "",
    dimension_count: int = 0,
    domains: list[str] | None = None,
) -> tuple[list[str], dict[str, str]]:
    domain = normalize_domain(domain) or "general"
    domain_set = {domain}
    for value in domains or []:
        normalized = normalize_domain(value)
        if normalized:
            domain_set.add(normalized)
    intent = str(intent or "").strip().lower()
    complexity = str(complexity or "").strip().lower()
    needs_latest = bool(needs_latest)

    reasons = {
        "research": "always-on: retrieval",
        "report": "always-on: generation",
    }
    chosen: set[str] = set(ALWAYS_ON_AGENTS)

    is_proposal = intent == "proposal_generation"

    high_stakes_domains = domain_set & CRITIC_DOMAINS
    if high_stakes_domains:
        high_stakes_domain = sorted(high_stakes_domains)[0]
        chosen.add("critic"); reasons["critic"] = f"selected: high-stakes domain '{high_stakes_domain}'"
    elif is_proposal:
        chosen.add("critic"); reasons["critic"] = "selected: proposals require feasibility and coverage review"
    elif complexity in CRITIC_COMPLEXITY:
        chosen.add("critic"); reasons["critic"] = f"selected: complexity '{complexity}'"
    elif intent == "comparison":
        chosen.add("critic"); reasons["critic"] = "selected: comparison intent"
    elif dimension_count >= 3:
        chosen.add("critic"); reasons["critic"] = "selected: broad research plan"
    else:
        reasons["critic"] = "skipped: simple query in low-risk domain"

    if needs_latest:
        chosen.add("trend"); reasons["trend"] = "selected: needs_latest"
    elif intent == "trend_analysis":
        chosen.add("trend"); reasons["trend"] = "selected: trend_analysis intent"
    elif intent == "historical_review":
        chosen.add("trend"); reasons["trend"] = "selected: historical_review requires tracing developments over time"
    elif is_proposal:
        chosen.add("trend"); reasons["trend"] = "selected: novel proposals require awareness of current research directions"
    else:
        reasons["trend"] = "skipped: no recency requirement"

    normalized_query = str(query or "").casefold()
    asks_about_conflict = any(marker in normalized_query for marker in CONFLICT_MARKERS)
    requires_fact_check = (
        bool(domain_set & FACT_CHECK_DOMAINS)
        or complexity == "complex"
        or needs_latest
        or intent in {
            "research",
            "comparison",
            "historical_review",
            "proposal_generation",
            "trend_analysis",
        }
        or asks_about_conflict
    )
    if requires_fact_check:
        chosen.add("fact_verification")
        reasons["fact_verification"] = (
            "selected: current or trend claims require fact verification"
            if needs_latest or intent == "trend_analysis"
            else "selected: factual verification is relevant"
        )
    else:
        reasons["fact_verification"] = "skipped: low-risk explanatory query"

    if asks_about_conflict:
        chosen.add("judge")
        reasons["judge"] = "selected: query asks about disputed or conflicting information"
    else:
        reasons["judge"] = "skipped: no known source conflict to resolve"

    return [a for a in CANONICAL_AGENT_ORDER if a in chosen], reasons


AgentName = Literal["research", "critic", "trend", "fact_verification", "judge", "report"]


class QueryAnalysis(BaseModel):
    normalized_query: str
    domain: str = Field(min_length=1, max_length=100)
    domains: list[str] = Field(default_factory=list)
    domain_detected: bool = False
    domain_evidence: list[str] = Field(default_factory=list)
    domain_confidence: float = 0.0
    domain_resolution: str = ""
    domain_note: str = ""
    invalid_domain_input: str = ""
    intent: Literal["research", "comparison", "explanation", "trend_analysis",
                    "problem_solving", "historical_review", "proposal_generation"]
    intent_evidence: list[str] = Field(default_factory=list)
    intent_confidence: float = 0.0
    intent_note: str = ""
    query_interpretation: str = ""
    material_ambiguities: list[str] = Field(default_factory=list)
    missing_context: list[str] = Field(default_factory=list)
    assumptions: list[str] = Field(default_factory=list)
    requires_web: bool = True
    requires_documents: bool = False
    web_decision_source: str = ""
    documents_decision_source: str = ""
    retrieval_warning: str = ""
    needs_latest: bool = False
    complexity: Literal["simple", "moderate", "complex"] = "moderate"
    selected_agents: list[AgentName] = Field(default_factory=list)
    search_queries: list[str] = Field(default_factory=list)
    research_dimensions: list[str] = Field(default_factory=list)
    scope_constraints: list[str] = Field(default_factory=list)
    expected_answer_type: str = ""
    rejected_search_queries: list[dict] = Field(default_factory=list)
    search_query_scores: list[dict] = Field(default_factory=list)
    research_focus: str = ""
    suggested_sections: list[str] = Field(default_factory=list)
    rejected_sections: list[dict] = Field(default_factory=list)
    subject_terms: list[str] = Field(default_factory=list)
    allocation_reasons: dict[str, str] = Field(default_factory=dict)
    semantic_available: bool = False
    analyzer_fallback: bool = False
    fallback_reason: str = ""
    contextual_criteria: list[str] = Field(default_factory=list)

    @field_validator("domain", mode="before")
    @classmethod
    def _normalize_domain_field(cls, value):
        return normalize_domain(value) or "general"

    @field_validator(
        "research_dimensions",
        "suggested_sections",
        "scope_constraints",
        "subject_terms",
        "material_ambiguities",
        "missing_context",
        "assumptions",
        mode="before",
    )
    @classmethod
    def _coerce_string_list_fields(cls, value):
        if isinstance(value, str):
            value = [value]
        if not isinstance(value, list):
            return []
        coerced = []
        for item in value:
            if isinstance(item, str):
                text = item.strip()
            elif isinstance(item, dict):
                text = str(
                    item.get("dimension")
                    or item.get("section_title")
                    or item.get("title")
                    or item.get("name")
                    or item.get("text")
                    or item.get("description")
                    or ""
                ).strip()
            else:
                text = str(item or "").strip()
            if text:
                coerced.append(text)
        return coerced

    @field_validator("search_queries", mode="before")
    @classmethod
    def _normalize_query_fields(cls, value):
        if isinstance(value, str):
            value = [value]
        if not isinstance(value, list):
            return []

        normalized = []
        for item in value:
            if isinstance(item, str):
                query = item
            elif isinstance(item, dict):
                query = (
                    item.get("query")
                    or item.get("search_query")
                    or item.get("text")
                )
            else:
                continue
            if isinstance(query, str) and query.strip():
                normalized.append(query.strip())
        return normalized


    @field_validator(
        "material_ambiguities",
        "missing_context",
        "assumptions",
        mode="before",
    )
    @classmethod
    def _normalize_context_notes(cls, value):
        if isinstance(value, str):
            value = [value]
        if not isinstance(value, list):
            return []
        return [
            item.strip()[:240]
            for item in value
            if isinstance(item, str) and item.strip()
        ][:8]


def normalize_complexity(value) -> str:
    if isinstance(value, str):
        value = value.strip().lower()
    mapping = {
        1: "simple", 2: "moderate", 3: "complex",
        "1": "simple", "2": "moderate", "3": "complex",
        "simple": "simple", "low": "simple", "easy": "simple",
        "moderate": "moderate", "medium": "moderate", "medium complexity": "moderate",
        "complex": "complex", "high": "complex", "difficult": "complex",
    }
    return mapping.get(value, "moderate")


def infer_fallback_complexity(query: str) -> str:
    words = _content_words(query)
    if len(words) >= 28:
        return "complex"
    if len(words) >= 14 or any(
        marker in str(query or "").casefold()
        for marker in ("compare", "contrast", "trade-off", "tradeoff")
    ):
        return "moderate"
    return "simple"


def _resolve_retrieval_flags(use_web, use_documents, llm_web, llm_docs):
    """
    Issues 3 & 4: explicit caller flags OVERRIDE the LLM proposal.
    use_web=None means 'not specified' -> LLM proposal (default True).
    use_documents=None means 'auto' (check stored RAG if available);
    explicit True/False overrides.
    """
    warning = ""
    if use_web is None:
        web = True if llm_web is None else bool(llm_web)
        web_src = "llm_proposal"
    else:
        web = bool(use_web)
        web_src = "user_flag"

    if use_documents is None:
        docs = bool(llm_docs)
        docs_src = "auto"
    else:
        docs = bool(use_documents)
        docs_src = "user_flag"
        if docs and not bool(llm_docs):
            docs_src = "user_flag (llm disagreed)"

    if not web and use_documents is False:
        warning = "no retrieval source enabled; report will state insufficient evidence"

    return web, docs, web_src, docs_src, warning


def _finalize(analysis: "QueryAnalysis", query: str, current_year: int) -> "QueryAnalysis":
    """Shared validation path for both the LLM and fallback branches."""
    dom_scores, intent_scores = semantic_scores(query)

    domain, dconf, resolution, dnote = resolve_domain(
        analysis.domain, analysis.domain_evidence, query,
        selected_domain=None, dom_scores=dom_scores,
    )
    analysis.domain = domain
    analysis.domain_confidence = round(float(dconf), 4)
    analysis.domain_resolution = resolution
    analysis.domain_note = dnote

    analysis.domains = detect_domains(query, domain, dom_scores)
    analysis.contextual_criteria = get_contextual_verification_criteria(
        analysis.domains
    )

    intent, iconf, inote = resolve_intent(
        analysis.intent, analysis.intent_evidence, query, intent_scores=intent_scores
    )
    analysis.intent = intent
    analysis.intent_confidence = round(float(iconf), 4)
    analysis.intent_note = inote
    analysis.query_interpretation = (
        str(analysis.query_interpretation or "").strip()[:500]
        or query.strip()[:500]
    )
    for field_name in (
        "material_ambiguities",
        "missing_context",
        "assumptions",
    ):
        values = getattr(analysis, field_name, [])
        if not isinstance(values, list):
            values = []
        setattr(
            analysis,
            field_name,
            list(dict.fromkeys(
                item.strip()[:240]
                for item in values
                if isinstance(item, str) and item.strip()
            ))[:8],
        )

    analysis.needs_latest = detect_recency(analysis.needs_latest, query, current_year)
    analysis.subject_terms = clean_subject_terms(analysis.subject_terms, query)
    analysis.research_dimensions = validate_research_dimensions(
        analysis.research_dimensions, query, analysis.subject_terms,
    )
    analysis.scope_constraints = validate_scope_constraints(analysis.scope_constraints, query)
    analysis.expected_answer_type = (
        str(analysis.expected_answer_type or "").strip()[:120] or analysis.intent
    )
    if analysis.intent == "historical_review" and _is_evolution_request(query):
        dimensions = list(analysis.research_dimensions)
        required_dimensions = []
        if not any(
            re.search(r"\b(?:histor|evolv|timeline|milestone|origin)\w*\b", item, re.I)
            for item in dimensions
        ):
            required_dimensions.append(
                f"historical stages and key transitions in {' '.join(analysis.subject_terms[:3])}"
            )
        if not any(
            re.search(r"\b(?:current|present|latest|recent|trend)\w*\b", item, re.I)
            for item in dimensions
        ):
            required_dimensions.append(
                f"current state and emerging trends in {' '.join(analysis.subject_terms[:3])}"
            )
        if required_dimensions:
            dimensions = dimensions[:max(0, 6 - len(required_dimensions))]
            analysis.research_dimensions = dimensions + required_dimensions
        analysis.expected_answer_type = (
            "chronological development from past milestones to current trends"
        )

    query_limit = {"simple": 2, "moderate": 3, "complex": 4}.get(analysis.complexity, 3)
    analysis.search_queries, analysis.rejected_search_queries = validate_search_queries(
        analysis.search_queries, analysis.subject_terms, query, analysis.intent, current_year, limit=query_limit,
    )
    analysis.search_query_scores = score_search_queries(analysis.search_queries, query)

    if 'MIN_SEARCH_QUERY_SCORE' in globals() and MIN_SEARCH_QUERY_SCORE is not None:
        low = [s for s in analysis.search_query_scores if s.get("score") is not None and s["score"] < MIN_SEARCH_QUERY_SCORE]
        for s in low:
            analysis.rejected_search_queries.append({"query": s["query"], "reason": f"semantic score {s['score']} below floor"})
        analysis.search_queries = [q for q in analysis.search_queries if q not in {s["query"] for s in low}]

    analysis.research_focus = validate_focus(analysis.research_focus, analysis.subject_terms, query, analysis.intent)
    if not analysis.research_dimensions:
        analysis.research_dimensions = [analysis.research_focus]
    analysis.suggested_sections, analysis.rejected_sections = validate_sections(
        analysis.suggested_sections, analysis.subject_terms, query, analysis.research_focus, analysis.intent,
    )

    agents, reasons = select_agents(
        analysis.domain,
        analysis.intent,
        analysis.complexity,
        analysis.needs_latest,
        query,
        dimension_count=len(analysis.research_dimensions),
        domains=analysis.domains,
    )
    analysis.selected_agents = agents
    analysis.allocation_reasons = reasons
    return analysis



def _fallback_dimensions(terms: list[str], focus: str, intent: str) -> list[str]:
    subject = " ".join(terms[:3]) or focus
    if intent == "comparison":
        return [
            f"{subject} key differences and trade-offs",
            f"{subject} strengths, limitations, and use cases",
        ]
    if intent == "historical_review":
        return [
            f"historical origins and milestones in {subject}",
            f"current state and emerging trends in {subject}",
        ]
    if intent == "problem_solving":
        return [
            f"root causes and constraints in {subject}",
            f"practical interventions and evidence-backed solutions for {subject}",
        ]
    if intent == "proposal_generation":
        return [
            f"background and open gaps in {subject}",
            f"actionable proposals and feasibility for {subject}",
        ]
    if intent == "trend_analysis":
        return [
            f"current developments and breakthroughs in {subject}",
            f"emerging patterns and future outlook for {subject}",
        ]
    return [focus]


def fallback_analysis(query, selected_domain=None, reason="", *,
                      use_web=None, use_documents: bool | None = False) -> QueryAnalysis:
    """Deterministic, usable analysis. Always populates terms + queries."""
    cy = datetime.now(timezone.utc).year
    terms = clean_subject_terms([], query)
    intent, conf, note = resolve_intent("research", [], query)
    complexity = infer_fallback_complexity(query)
    web, docs, wsrc, dsrc, warn = _resolve_retrieval_flags(use_web, use_documents, True, False)
    latest = detect_recency(False, query, cy)
    queries, rej_q = validate_search_queries([], terms, query, intent, cy)
    focus = validate_focus("", terms, query, intent)
    sections, rej_s = validate_sections([], terms, query, focus, intent)
    dimensions = _fallback_dimensions(terms, focus, intent)

    dom_scores, _ = semantic_scores(query)
    if selected_domain:
        domain, dconf, resolution, dnote = (
            normalize_domain(selected_domain) or "general",
            1.0,
            "user_selected",
            "user-selected domain",
        )
    else:
        domain, dconf, resolution, dnote = resolve_domain(
            "general", [], query, dom_scores=dom_scores
        )
    domains = detect_domains(query, domain, dom_scores)
    agents, reasons = select_agents(
        domain, intent, complexity, latest, query, dimension_count=len(dimensions), domains=domains
    )

    return QueryAnalysis(
        normalized_query=query.strip(),
        domain=domain,
        domains=domains,
        domain_detected=(selected_domain is None and domain != "general"),
        domain_confidence=round(float(dconf), 4),
        domain_resolution=resolution, domain_note=dnote,
        intent=intent, intent_confidence=round(float(conf), 4), intent_note=note,
        requires_web=web, requires_documents=docs,
        web_decision_source=wsrc, documents_decision_source=dsrc,
        retrieval_warning=warn,
        needs_latest=latest, complexity=complexity,
        selected_agents=agents, search_queries=queries,
        research_dimensions=dimensions,
        expected_answer_type=intent,
        query_interpretation=query.strip()[:500],
        rejected_search_queries=rej_q,
        research_focus=focus, suggested_sections=sections, rejected_sections=rej_s,
        subject_terms=terms, allocation_reasons=reasons,
        semantic_available=bool(dom_scores),
        analyzer_fallback=True, fallback_reason=reason[:300],
        contextual_criteria=get_contextual_verification_criteria(domains),
    )


def analyze_query(
    query: str,
    selected_domain: str | None = None,
    *,
    use_web: bool | None = None,
    use_documents: bool | None = False,
) -> QueryAnalysis:
    """
    use_web / use_documents come from the execution request, NOT from the
    question's wording. They override the LLM proposal.
    """
    cy = datetime.now(timezone.utc).year
    py = cy - 1

    # Issue 7: an INVALID user domain must not silently become auto-detection.
    raw_domain = selected_domain
    selected_domain = normalize_domain(selected_domain)
    invalid_domain_input = ""
    forced_general = False
    if raw_domain is not None and str(raw_domain).strip().lower() not in AUTO_DOMAIN_VALUES:
        if selected_domain is None:
            invalid_domain_input = str(raw_domain)[:100]
            selected_domain = "general"
            forced_general = True
            logger.warning(
                "Invalid user-selected domain '%s'; using controlled 'general' fallback.",
                invalid_domain_input,
            )

    domain_instruction = (
        f"The user selected this domain: {selected_domain}. Use it exactly."
        if selected_domain
        else "No domain was selected. Detect it from the question."
    )
    scope_instruction = (
        "Uploaded documents ARE available and web search is "
        f"{'ENABLED' if use_web is not False else 'DISABLED'}."
        if use_documents is True else
        f"Web search is {'ENABLED' if use_web is not False else 'DISABLED'}; "
        f"document RAG is {'DISABLED' if use_documents is False else 'AUTO (checked if stored documents exist)'}."
    )

    prompt = f"""
You are the Query Analyzer for a research platform. Current year: {cy}.
Analyze ANY research question. Return valid JSON.

Domains (choose exactly one): {", ".join(KNOWN_DOMAINS)}
Intents (choose exactly one): {", ".join(INTENT_DESCRIPTIONS)}

DOMAIN SELECTION RULE (CRITICAL: Subject over Deliverable):
- The domain is determined SOLELY by the SUBJECT MATTER of the question, NEVER by the requested output format (e.g., "project ideas", "report", "essay").
- Example: "Project ideas for quantum physics" -> Domain: scientific_research (Subject is quantum physics).
- Example: "Project ideas for sustainable farming" -> Domain: agriculture (Subject is farming).
- Example: "Best jobs for software engineers" -> Domain: technology only if the question is about software engineering; otherwise use general, NOT education.
- Use "education" ONLY when the core subject is genuinely about teaching, learning processes, curriculum, pedagogy, or educational institutions themselves.

INTENT SELECTION RULE (requested outcome):
- Use "proposal_generation" when the reader asks for NEW ideas, projects, proposals, study designs, experiments, or recommendations to pursue.
- Use "research" or "explanation" only when the reader wants to understand what already exists or how something works.
- If a question asks for both background AND proposals, choose "proposal_generation" and ensure the research dimensions include both the background context and the feasibility of the proposals.

RETRIEVAL SCOPE (already decided by the user, do not override):
{scope_instruction}

JUSTIFICATION (checked programmatically for VERBATIM occurrence):
- "domain_evidence": 1-3 phrases COPIED EXACTLY from the question that justify
  the domain. They must appear as contiguous text in the question.
- "intent_evidence": 1-3 phrases COPIED EXACTLY from the question.

SUBJECT TERMS:
- 3-6 terms naming the SUBJECT ENTITY, plus standard synonyms for that entity.
- Do NOT return words describing only the question's shape (change over time,
  past, effects, comparison). They are stripped automatically.
- At least one term must appear in the user's own wording.

SEARCH QUERIES:
- "search_queries" must be a JSON array of strings, not objects or records
  with extra metadata.
- Plan a number of distinct targeted queries suited to complexity: 1-2 for
  simple questions, 2-3 for moderate questions, and up to 4 for complex ones.
  EVERY query must contain a subject term.
- For multi-part questions, cover distinct requested aspects instead of
  paraphrasing the same aspect. Each query should investigate a different
  research dimension when the question has multiple material dimensions.
- For a definition plus a dated-development question, include an evergreen
  definition/how-it-works query without a year and a separate query about
  developments that includes {cy} or {py}.
- If needs_latest is true, date-scope the development query; do not make
  evergreen background queries time-bound.
- For a question asking how a subject evolved, use a historical query for its
  origins and major transitions plus a separate current-year query for its
  present state or trends. Preserve the chronological answer type.
- If intent is "proposal_generation", you MUST include queries specifically
  looking for "project ideas", "experimental proposals", "future directions",
  and "novel approaches".
- Use queries that can retrieve relevant, accessible web sources. For current
  laws or policies, include official government, legislature, or gazette
  sources and separate evidence of actual implementation from announcements,
  proposals, passage, enactment, notification, and effective dates.

STRUCTURE:
- "research_focus": one phrase describing the angle of THIS question.
- "research_dimensions": 1-6 concise, question-specific aspects that a useful
  answer needs to cover. For simple questions, use only the necessary
  dimension(s); do not apply a fixed template.
- "scope_constraints": only explicit time, geography, population, or context
  phrases copied exactly from the user's question. Return [] when none apply.
- "expected_answer_type": a short description of the answer form requested
  (for example an explanation, comparison, chronology, or set of proposals).
- "query_interpretation": a concise, faithful reading of the subject and
  intent. Do not silently resolve wording that has materially different
  meanings.
- "material_ambiguities": only ambiguities whose alternatives could change
  the research or answer; name the plausible readings and leave them
  unresolved when the question does not choose between them.
- "missing_context": internal planning notes only when a jurisdiction,
  timeframe, or population materially alters factual lookup. Return [] for
  general/conceptual questions; do NOT complain that location or audience
  was not specified.
- "assumptions": only internal assumptions needed to proceed; return [] when
  none are needed.
- When the intent is "proposal_generation", "research_dimensions" must name
  the distinct areas in which concrete proposals are needed, plus the
  feasibility, method, or resource considerations that make them actionable.
  Do not plan dimensions about how the subject is taught unless the user
  asked about teaching.
- "suggested_sections": 4-7 headings about THIS subject.

AGENTS: you do NOT choose them. Return "selected_agents": [].

{domain_instruction}

Return ONLY JSON with: normalized_query, domain, domain_evidence, intent,
intent_evidence, requires_web, requires_documents, needs_latest, complexity,
selected_agents, search_queries, research_focus, research_dimensions,
scope_constraints, expected_answer_type,
query_interpretation, material_ambiguities, missing_context, assumptions,
suggested_sections, subject_terms.

User question:
{query}
"""

    try:
        response = create_chat_completion(
            role="analyzer",
            messages=[
                {"role": "system", "content": "You are a structured query analyzer. Return valid JSON only."},
                {"role": "user", "content": prompt},
            ],
            temperature=0,
            response_format={"type": "json_object"},
            max_tokens=1200,
        )
        content = response.choices[0].message.content
        if not content:
            raise ValueError("empty analyzer response")
        data = json.loads(content)
        if not isinstance(data, dict):
            raise ValueError("analyzer response is not an object")

        if str(data.get("intent", "")).strip().lower() not in INTENT_DESCRIPTIONS:
            data["intent"] = "research"
        data["complexity"] = normalize_complexity(data.get("complexity"))
        data["selected_agents"] = []
        data.setdefault("normalized_query", query.strip())
        analysis = QueryAnalysis.model_validate(data)

    except Exception as exc:
        logger.error("Query Analyzer failed (%s); deterministic fallback.", exc)
        fb = fallback_analysis(
            query, selected_domain,
            f"{type(exc).__name__}: {exc}",
            use_web=use_web, use_documents=use_documents,
        )
        fb.invalid_domain_input = invalid_domain_input
        if forced_general:
            fb.domain = "general"
            fb.domains = ["general"]
            fb.domain_resolution = "invalid_user_domain"
            fb.domain_note = f"user domain '{invalid_domain_input}' not recognised"
            fb.domain_detected = False
            fb.contextual_criteria = get_contextual_verification_criteria(fb.domains)
        return fb

    llm_web, llm_docs = analysis.requires_web, analysis.requires_documents
    analysis = _finalize(analysis, query, cy)

    web, docs, wsrc, dsrc, warn = _resolve_retrieval_flags(
        use_web, use_documents, llm_web, llm_docs
    )
    analysis.requires_web = web
    analysis.requires_documents = docs
    analysis.web_decision_source = wsrc
    analysis.documents_decision_source = dsrc
    analysis.retrieval_warning = warn
    analysis.invalid_domain_input = invalid_domain_input
    if selected_domain:
        dom_scores, _ = semantic_scores(query)
        analysis.domain = selected_domain
        analysis.domains = detect_domains(query, selected_domain, dom_scores=dom_scores)
        analysis.contextual_criteria = get_contextual_verification_criteria(
            analysis.domains
        )
        analysis.domain_confidence = 1.0
        analysis.domain_resolution = "invalid_user_domain" if forced_general else "user_selected"
        analysis.domain_note = (
            f"user domain '{invalid_domain_input}' not recognised; controlled general fallback"
            if forced_general else "user-selected domain"
        )
        analysis.domain_detected = False
        agents, reasons = select_agents(
            analysis.domain,
            analysis.intent,
            analysis.complexity,
            analysis.needs_latest,
            query,
            dimension_count=len(analysis.research_dimensions),
            domains=analysis.domains,
        )
        analysis.selected_agents = agents
        analysis.allocation_reasons = reasons
    else:
        analysis.domain_detected = analysis.domain != "general"

    return analysis