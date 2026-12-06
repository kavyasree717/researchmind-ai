# 🔬 ResearchMind AI

### A Domain-Adaptive, Multi-Agent Research & RAG Platform

**ResearchMind AI** is a full-stack AI research platform that combines **LangGraph multi-agent orchestration**, **PostgreSQL `pgvector` Retrieval-Augmented Generation (RAG)**, **cross-session Research Memory**, **free domain-specific open APIs**, and **strict citation-support auditing** to generate balanced, well-cited, publication-ready research reports across nine canonical domains.

Instead of returning a single unverified LLM response or a fragmented list of web snippets, ResearchMind AI analyzes the user's question, dynamically allocates only the specialized agents needed for that task, retrieves evidence from stored documents, prior research memory, open scholarly/domain databases, and live web search, verifies claims, resolves conflicts when needed, and synthesizes a clean four-section report.

---

## Table of Contents

1. [Core Capabilities](#core-capabilities)
2. [Supported Research Domains](#supported-research-domains)
3. [System Architecture & Workflow](#system-architecture--workflow)
4. [Dynamic Multi-Agent Allocation](#dynamic-multi-agent-allocation)
5. [Multi-Source Retrieval & Self-Building RAG](#multi-source-retrieval--self-building-rag)
6. [LLM Routing & Resilience](#llm-routing--resilience)
7. [Report Format & Quality Guarantees](#report-format--quality-guarantees)
8. [Tech Stack](#tech-stack)
9. [Project Structure](#project-structure)
10. [Step-by-Step Setup & Running Locally](#step-by-step-setup--running-locally)
11. [API Reference](#api-reference)
12. [Testing & Verification](#testing--verification)

---

## Core Capabilities

- **Adaptive Query Analysis:** Detects domain, intent (`explanation`, `research`, `comparison`, `historical_review`, `trend_analysis`, `problem_solving`, `proposal_generation`), complexity, recency needs, research dimensions, and targeted sub-queries.
- **Dynamic 6-Agent Pipeline:** Runs between **2 and 6 agents** depending on the query (always-on `Research` + `Report`, plus on-demand `Critic`, `Trend`, `Fact Verification`, and `Judge`).
- **3-Tier Grounded Knowledge Layer:**
  1. **Private User PDF RAG** (uploaded documents embedded in `pgvector`)
  2. **Shared Public Domain RAG Corpus** (`is_public = true`, seeded across all 9 domains and auto-growing from explicitly open-licensed records)
  3. **Cross-Session Research Memory** (reuses fresh, semantically relevant evidence `[M1]`, `[M2]` across repeated and related queries)
- **Domain-Specific Free Open APIs:** Queries authoritative keyless databases tailored to each domain (`ERIC`, `ClinicalTrials.gov v2`, `NCBI PubMed`, `DOAJ`, `World Bank`, `U.S. Federal Register`, `OpenAlex`, `arXiv`, `Europe PMC`, `Crossref`, `Wikipedia Extracts`, `HN Algolia`) alongside `Tavily` web search (with keyless `Wikipedia + Google News RSS` fallback).
- **Strict Citation-Support Auditing:** Every factual citation is audited against retrieved source passages before rendering; clean 4-section user-facing reports with zero internal diagnostic clutter.
- **Full-Stack Web App:** FastAPI backend + React 19 / Vite frontend with JWT auth + refresh cookies, interactive research planning, PDF uploads, numbered Key Insights UI, clickable inline citations, Markdown export, print/PDF styling, and run history.

---

## Supported Research Domains

ResearchMind AI normalizes and routes queries across **9 canonical domains**, each with domain-aware retrieval connectors, freshness thresholds, and verification criteria:

| Domain | Typical Topics | Dedicated Free Domain Sources |
|---|---|---|
| `technology` | AI/LLMs, distributed systems, cloud, databases, cybersecurity | arXiv (`cs`), DOAJ, Wikipedia Extracts, HN Algolia |
| `scientific_research` | Physics, biology, climate science, materials, quantum computing | arXiv, OpenAlex, DOAJ, PubMed, Europe PMC, Crossref |
| `healthcare` | Clinical trials, pharmacology, diagnostics, public health | ClinicalTrials.gov v2, NCBI PubMed, Europe PMC, DOAJ |
| `automotive` | EV batteries (LFP/NMC/solid-state), ADAS, safety standards | DOAJ, Federal Register (NHTSA/emissions), arXiv, Wikipedia |
| `agriculture` | Precision farming, IoT irrigation, soil science, crop yields | DOAJ, World Bank Documents, Crossref, Wikipedia |
| `education` | Pedagogy, AI tutoring, higher education, learning outcomes | ERIC (US Dept. of Education), DOAJ, World Bank |
| `government_policy` | Legislation, public programs, regulation, governance | World Bank Documents, Federal Register, DOAJ, Google News RSS |
| `law` | Statutes, intellectual property, data privacy, legal analysis | Federal Register, DOAJ Law, Crossref, Wikipedia |
| `general` | Economics, supply chains, business strategy, cross-domain topics | World Bank Open Knowledge, DOAJ, Wikipedia, Crossref |

---

## System Architecture & Workflow

```mermaid
flowchart TD
    U["User Query + Optional Domain / PDFs"] --> QA["1. Query Analyzer<br/>Domain, Intent, Complexity, Sub-Queries, Agent Plan"]
    QA --> MEM["2. Research Memory Check<br/>pgvector Cosine Search + Freshness Policy"]

    MEM -->|All fresh & exact match| REUSE["Reuse Verified Memory"]
    MEM -->|New / Related / Partial| RET["3. Multi-Source Research Agent"]

    subgraph Retrieval ["RAG-First + Live Multi-Source Retrieval"]
        DOC["Private PDF RAG +<br/>Public Domain RAG (pgvector)"]
        REL["Related Memory Evidence [M*]"]
        DOM["Free Domain APIs<br/>(ERIC, PubMed, ClinicalTrials, DOAJ, World Bank, FedReg)"]
        ACAD["Open Academic Search<br/>(OpenAlex -> arXiv / Europe PMC / Crossref)"]
        WEB["Web Search<br/>(Tavily -> Wikipedia + Google News RSS)"]
    end

    RET --> Retrieval
    Retrieval --> RANK["Dedupe, Hybrid Semantic Rerank,<br/>Auto-Index Open-License Docs to Public RAG"]

    REUSE --> CRIT["4. Critic Agent (Selectable)<br/>Evidence Coverage & Background Gaps"]
    RANK --> CRIT

    CRIT -->|Coverage gap| COV["Targeted Follow-up Retrieval (1 Pass)"]
    COV --> CRIT
    CRIT --> TREND["5. Trend Agent (Selectable)<br/>Historical vs Emerging Signals"]
    TREND --> VER["6. Fact Verification Agent (Selectable)<br/>Claim Support & Contradiction Check"]
    VER --> JUDGE["7. Judge Agent (Selectable / Auto on Conflict)<br/>Resolve Disputed Evidence"]
    JUDGE --> REP["8. Report Agent<br/>Synthesize + Strict Citation-Support Audit"]
    REP --> DB["9. Atomic Persistence<br/>PostgreSQL (Runs, Sources, Evidence Vectors, Reports)"]
    DB --> UI["React Report View<br/>4 Sections + Numbered Key Insights + Export"]
```

---

## Dynamic Multi-Agent Allocation

Agents are allocated dynamically by [`query_analyzer.py`](backend/app/services/query_analyzer.py) (and enforced in [`research_graph.py`](backend/app/services/research_graph.py)) based on query complexity, domain risk, recency, and controversy:

| Agent | Mode | When Allocated |
|---|---|---|
| **Research** | Always-on | Every run — executes RAG-first, memory merge, domain APIs, academic search, and web search. |
| **Critic** | Selectable | High-stakes domains (`healthcare`, `scientific_research`, `law`, `government_policy`), `moderate`/`complex` queries, comparisons, proposals, or `>= 3` research dimensions. |
| **Trend** | Selectable | Recency-sensitive queries (`needs_latest`), `trend_analysis`, `historical_review`, or `proposal_generation`. |
| **Fact Verification** | Selectable | High-stakes domains + `agriculture`, `complex` queries, recency-sensitive queries, research/comparison/historical/proposal/trend intents, or disputed topics. |
| **Judge** | Selectable + Runtime Auto-Trigger | Pre-selected for disputed/controversial/two-sided queries (e.g., *debate, conflicting, pros and cons, safe and effective, viable compared*), **or** automatically activated at runtime if `Fact Verification` finds contradictions. |
| **Report** | Always-on | Every run — synthesizes multi-agent outputs, runs strict citation-support auditing, and formats the 4-section report. |

**Examples of dynamic scaling:**
- Simple definition (*"What is a REST API?"*) → **2 agents** (`research`, `report`)
- Neutral comparison (*"Compare SQL and NoSQL databases"*) → **4 agents** (`research`, `critic`, `fact_verification`, `report`)
- Latest / historical query (*"Latest 2026 breakthroughs in solid-state batteries"*) → **5 agents** (`research`, `critic`, `trend`, `fact_verification`, `report`)
- Disputed evaluation (*"Is intermittent fasting safe and effective or are there risks?"*) → **5 agents** (`research`, `critic`, `fact_verification`, **`judge`**, `report`)
- Current + disputed (*"Current 2026 debate on AI coding assistants and software security"*) → **6 agents** (all 6)

---

## Multi-Source Retrieval & Self-Building RAG

1. **Private Document RAG (`documents.is_public = false`)**
   - Users upload PDFs via `POST /documents/upload`.
   - [`pdf_processor.py`](backend/app/services/pdf_processor.py) extracts text with PyMuPDF (`fitz`), splits into overlapping chunks, embeds with `sentence-transformers/all-MiniLM-L6-v2` (384-dim, lazy-loaded), and stores vectors in PostgreSQL `pgvector`.
   - Retrieved via hybrid semantic + lexical ranking in [`document_retrieval.py`](backend/app/services/document_retrieval.py).

2. **Shared Public Domain RAG Corpus (`documents.is_public = true`)**
   - Enforces strict per-record open-license provenance (`CC-BY-4.0`, `CC0-1.0`, `PDM-1.0`) defined in [`public_sources.json`](backend/app/data/public_sources.json) and validated by [`public_corpus.py`](backend/app/services/public_corpus.py).
   - Seeded across all 9 domains via `python seed_domain_corpus.py` and **automatically grows** during live research runs (`auto_ingest_public_candidates`) whenever verified open-licensed articles/records are retrieved.

3. **Cross-Session Research Memory**
   - Every completed run embeds its query and evidence (`title + content`) in PostgreSQL `pgvector`.
   - Re-running the same query or asking a related question retrieves relevant prior evidence (`[M1]`, `[M2]`, …) via [`research_memory.py`](backend/app/services/research_memory.py), checks domain freshness policies ([`source_freshness.py`](backend/app/services/source_freshness.py)), and skips redundant external sub-queries when fresh stored evidence already covers them.

4. **External Free & Commercial Retrieval Lanes**
   - **Web Search** ([`web_search.py`](backend/app/services/web_search.py)): `Tavily` primary → keyless `Wikipedia Action API + Google News RSS` fallback (no DuckDuckGo/CAPTCHA failures).
   - **Open Academic Search** ([`open_academic_search.py`](backend/app/services/open_academic_search.py)): `OpenAlex` (with 429 budget cooldown + optional `OPENALEX_API_KEY`) → automatic keyless fallback to `arXiv`, `Europe PMC`, and `Crossref`.
   - **Domain Open APIs** ([`domain_sources.py`](backend/app/services/domain_sources.py)): Parallel domain-routed connectors (`ERIC`, `ClinicalTrials.gov v2`, `PubMed`, `DOAJ`, `World Bank`, `Federal Register`, `Wikipedia Extracts`, `HN Algolia`).

---

## LLM Routing & Resilience

Configured in [`config.py`](backend/app/config.py) and orchestrated by [`llm.py`](backend/app/services/llm.py):

- **Provider Fallback Priority:** **Google Gemini** (primary when `GEMINI_API_KEY` is set) → **Groq** → **OpenRouter**.
- **Per-Role Strong / Fast Routing:**
  - Heavy reasoning & synthesis roles (`report`, `critic`, `fact_verification`, `judge`, `analyzer`) route to the strong model (`gemini-3.5-flash-lite` with `reasoning_effort="low"`, falling back to `openai/gpt-oss-120b` / `openai/gpt-oss-20b`).
  - Lightweight roles (`trend`, `research`) route to the fast model (`gemini-flash-lite-latest`, falling back to `allam-2-7b` / `openai/gpt-oss-20b`).
- **Resilience Built In:**
  - Per-model and per-provider circuit breakers for HTTP `429` (RPM/TPD/free-tier daily limits), `503`/`529` overload spikes (45s cooldown), and `402` credit caps.
  - Automatic capacity-aware `max_tokens` clamping and context trimming on `400`/`413` responses.
  - `<think>...</think>` stripping and empty-response rejection for reasoning models.

---

## Report Format & Quality Guarantees

Every user-facing report adheres strictly to **4 clean sections**:

1. **1. Clear Explanation** — Developed multi-paragraph synthesis combining domain background with inline-cited evidence (`[E1]`, `[M1]`).
2. **2. Key Insights** — Distinct, evidence-grounded findings displayed in the UI as clean numbered cards (`1.`, `2.`, `3.`, …) with citations across the full retrieved source pool.
3. **3. Conclusion** — Cohesive overarching synthesis and future outlook without repeating the explanation verbatim.
4. **4. References** — Only sources actually cited in the report, with sanitized titles (strips leaked `%sitename` tags and garbled PDF metadata), authors, venues, dates, and clickable URLs.

Internal quality metadata (`citation_support_status`, `report_validation_issues`, `scope_note`, `trace`) is persisted in JSON metadata and **never leaked** into user-facing prose or UI banners.

---

## Tech Stack

- **Backend:** Python 3.11+, FastAPI, LangGraph, SQLAlchemy 2.0, Alembic, Pydantic v2, OpenAI SDK (for Gemini/Groq/OpenRouter OpenAI-compatible APIs), PyMuPDF, `sentence-transformers` (`all-MiniLM-L6-v2`).
- **Database:** PostgreSQL 16 + `pgvector` extension (via Docker Compose).
- **Frontend:** React 19, Vite 8, React Router 7, Axios, Lucide React, `react-markdown`, `oxlint`.

---

## Project Structure

```text
researchmind ai/
├── README.md
├── backend/
│   ├── docker-compose.yml            # PostgreSQL 16 + pgvector container
│   ├── requirements.txt              # Python dependencies
│   ├── alembic.ini                   # Database migration config
│   ├── .env.example                  # Environment variable template
│   ├── seed_domain_corpus.py         # 9-domain public RAG starter seeder
│   ├── ingest_public_corpus.py       # Manual licensed public-text ingestion CLI
│   ├── migrations/                   # Alembic schema migrations
│   ├── app/
│   │   ├── main.py                   # FastAPI entrypoint & router registration
│   │   ├── config.py                 # Pydantic settings & LLM/retrieval defaults
│   │   ├── database.py               # SQLAlchemy engine & SessionLocal
│   │   ├── core/security.py          # JWT access/refresh token & password hashing
│   │   ├── models/                   # User, Document, DocumentChunk, ResearchSession, ResearchRun, Source, Evidence, AgentOutput, Report
│   │   ├── schemas/                  # Pydantic request/response schemas
│   │   ├── data/public_sources.json  # Approved public-corpus license manifest
│   │   ├── api/                      # REST endpoints (auth, documents, analyzer, research_execution, research_history, rag, health, ...)
│   │   └── services/
│   │       ├── llm.py                # Gemini -> Groq -> OpenRouter router & circuit breakers
│   │       ├── query_analyzer.py     # Domain/intent detection & dynamic agent allocation
│   │       ├── research_graph.py     # LangGraph stateful multi-agent workflow
│   │       ├── research_agent.py     # RAG-first + memory + web/academic/domain retrieval
│   │       ├── domain_sources.py     # Free keyless domain API connectors (9 domains)
│   │       ├── open_academic_search.py # OpenAlex + arXiv + Europe PMC + Crossref
│   │       ├── web_search.py         # Tavily + Wikipedia/Google News RSS fallback
│   │       ├── public_corpus.py      # Licensed public RAG validation & auto-ingestion
│   │       ├── document_retrieval.py # Hybrid semantic + lexical RAG ranking
│   │       ├── research_memory.py    # Cross-session pgvector memory search
│   │       ├── source_freshness.py   # Domain-specific freshness & reuse policies
│   │       ├── research_persistence.py # Atomic persistence of runs, vectors, reports
│   │       ├── critic_agent.py       # Evidence coverage & background-gap critic
│   │       ├── trend_agent.py        # Historical vs emerging trend analysis
│   │       ├── fact_verification_agent.py # Claim verification & contradiction detection
│   │       ├── judge_agent.py        # Disputed-evidence conflict resolution
│   │       └── report_agent.py       # 4-section synthesis + citation-support auditing
│   └── test_*.py                     # Comprehensive automated pytest suite (189+ tests)
└── frontend/
    ├── package.json
    ├── vite.config.js
    └── src/
        ├── App.jsx                   # Routes & auth layout
        ├── services/api.js           # Axios client with refresh-token handling
        ├── components/Sidebar.jsx    # Navigation sidebar
        └── pages/
            ├── Landing.jsx           # Landing page
            ├── Login.jsx / Register.jsx
            ├── Dashboard.jsx         # Overview & recent activity
            ├── Research.jsx          # Query input, domain chips, PDF toggle, plan & execute
            ├── Report.jsx / Report.css # 4-section academic view, numbered Key Insights, export/print
            ├── History.jsx           # Saved research runs
            └── Settings.jsx          # User settings
```

---

## Step-by-Step Setup & Running Locally

### Prerequisites
- **Python 3.11+**
- **Node.js 20+** and **npm**
- **Docker Desktop** (for PostgreSQL 16 + `pgvector`)
- At least one LLM API key (**Gemini** recommended as primary, plus optional **Groq** and **OpenRouter** fallbacks) and optionally a **Tavily** API key for web search.

### 1. Start PostgreSQL with `pgvector`
```powershell
cd backend
docker compose up -d
```

### 2. Configure Backend Environment
```powershell
copy .env.example .env
```
Edit `backend/.env` and set your keys:
```env
DATABASE_URL=postgresql://researchmind:researchmind_dev_password@localhost:5432/researchmind
SECRET_KEY=replace-with-a-strong-random-secret

# LLM Providers (Priority: Gemini -> Groq -> OpenRouter)
GEMINI_API_KEY=your_gemini_api_key
GROQ_API_KEY=your_groq_api_key
OPENROUTER_API_KEY=your_openrouter_api_key

# Web & Academic Search (Tavily recommended; keyless fallbacks work automatically)
TAVILY_API_KEY=your_tavily_api_key
OPENALEX_API_KEY=
```

### 3. Install Backend Dependencies & Run Migrations
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
alembic upgrade head
```

### 4. Seed the 9-Domain Public RAG Corpus (Recommended)
Populates your PostgreSQL `pgvector` database with open-licensed (`CC-BY-4.0` / `CC0-1.0` / `PDM-1.0`) starter documents across all 9 domains (idempotent — safe to re-run anytime):
```powershell
python seed_domain_corpus.py
```

### 5. Start the Backend API Server
```powershell
uvicorn app.main:app --reload
```
- API root: `http://127.0.0.1:8000`
- Interactive Swagger docs: `http://127.0.0.1:8000/docs`

### 6. Install & Start the Frontend
Open a second terminal:
```powershell
cd frontend
npm install
npm run dev
```
- Web app: `http://localhost:5173`

---

## API Reference

| Group | Endpoint | Description |
|---|---|---|
| **Health** | `GET /health` | Service health check |
| **Auth** | `POST /auth/register`, `POST /auth/login`, `POST /auth/refresh`, `POST /auth/logout`, `GET /auth/me` | User registration, JWT login, HttpOnly refresh cookies, profile |
| **Documents (RAG)** | `POST /documents/upload`, `GET /documents`, `GET /documents/search`, `DELETE /documents/{id}` | PDF upload & chunk embedding, hybrid search (user + public RAG), delete user docs |
| **Analyzer** | `POST /analyzer/analyze` | Analyze query, detect domain/intent, select agents, issue signed plan token |
| **Research** | `POST /research/execute`, `POST /research/memory-check` | Execute full LangGraph multi-agent workflow or check prior research memory |
| **History** | `GET /research/history`, `GET /research/history/{run_id}` | List past research runs and fetch saved reports & traces |

---

## Testing & Verification

### Backend Offline Test Suite
From the repository root:
```powershell
.\backend\.venv\Scripts\python.exe -m pytest backend\ -k "not fallback_uses_query and not multi_domain_context" --tb=short -q
```

### Frontend Lint & Production Build
```powershell
npm --prefix frontend run lint
npm --prefix frontend run build
```

---

## License & Data Attribution

- Public RAG corpus ingestion strictly enforces per-record open licenses (`CC-BY-4.0`, `CC0-1.0`, `PDM-1.0`) with stored source URLs, license URLs, and attribution strings.
- Private user-uploaded PDFs remain strictly scoped to the owning user (`user_id`) and are never exposed to other accounts.
