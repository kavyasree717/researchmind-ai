# 🔬 ResearchMind AI
### A Domain-Adaptive Multi-Agent Research Platform

**ResearchMind AI** is an AI-powered research platform that combines Retrieval-Augmented Generation (RAG), web-based information retrieval, vector-based research memory, and multi-agent collaboration to conduct systematic research across multiple domains.

Unlike traditional AI tools that generate answers using a single model response, ResearchMind AI follows a structured research workflow. It retrieves relevant information, coordinates specialized AI agents, evaluates findings, verifies claims against available evidence, and generates organized research reports.

The platform is designed to make AI-assisted research more evidence-oriented, adaptable, and transparent.

---

## 📌 Problem Statement

Traditional AI research tools can produce incomplete information, outdated findings, unsupported claims, and one-sided answers. They may also lack the ability to incorporate information from a user's own documents or reuse relevant findings from previous research.

Users often have to search multiple sources, read documents, compare findings, and manually verify information.

ResearchMind AI addresses these challenges through an integrated architecture combining document-based RAG, external web retrieval, persistent research memory, domain-aware processing, and specialized AI agents.

---

## 🎯 Objectives

- Develop a domain-adaptive AI research platform.
- Integrate Retrieval-Augmented Generation for document-based research.
- Retrieve relevant information from external web sources.
- Maintain reusable research knowledge through vector-based memory.
- Coordinate multiple specialized AI agents.
- Improve research quality through evidence evaluation and fact verification.
- Identify emerging trends and recent developments.
- Generate structured research reports with supporting evidence.

---

## 🌐 Supported Research Domains

ResearchMind AI supports five research domains.

| Domain | Research Focus |
|---|---|
| Scientific Research | Scientific studies, discoveries, and research topics |
| Agriculture | Agricultural technologies, practices, and developments |
| Government Policy | Government initiatives, policies, and regulations |
| Education | Educational systems, learning methods, and technologies |
| Law | Legal topics, legislation, and regulatory developments |

Domain selection helps the platform adapt its research process and apply relevant research and verification requirements.

---

## 🏗️ System Architecture

ResearchMind AI follows a domain-aware, query-adaptive, multi-agent architecture.

The architecture consists of five major stages:

1. User Input
2. Query Analysis
3. Information Retrieval
4. Dynamic Agent Selection and Processing
5. Structured Report Generation

Supporting these stages are three important components:

- Document-based RAG
- Research Memory
- Domain-Specific Policies

A feedback mechanism is also included in the proposed architecture to support continuous improvement.

### Architecture Overview

```mermaid
flowchart TD
    A["User Input<br/>Research Question + Domain"] --> B["Query Analyzer"]

    B --> C["Understand Intent"]
    C --> D["Identify Domain"]
    D --> E["Select Required Agents"]

    E --> F["Information Retrieval"]

    F --> G["Web Search"]
    F --> H["Document RAG"]

    G --> I["Research Memory"]
    H --> I

    I --> J["Retrieve Relevant Evidence<br/>and Previous Research"]

    J --> K["Dynamic Agent Selection"]

    K --> L["Research Agent"]
    K --> M["Critic Agent"]
    K --> N["Trend Agent"]
    K --> O["Fact Verification Agent"]

    L --> P["Judge Agent"]
    M --> P
    N --> P
    O --> P

    P --> Q["Report Agent"]

    Q --> R["Structured Research Report"]

    R --> S["Feedback and Continuous Improvement"]
    S --> B

    T["Domain-Specific Policies"] -.-> B
    T -.-> J
    T -.-> P
```

*The diagram represents the proposed logical workflow. Individual agent execution and retrieval operations depend on the configured application pipeline.*

---

## 🧠 Retrieval-Augmented Generation (RAG)

RAG is an important component of ResearchMind AI because it allows the platform to retrieve information from external knowledge sources instead of relying exclusively on the knowledge stored in an LLM.

It connects document retrieval with language model generation.

### Why RAG?

A language model may not have access to the contents of a user's uploaded research documents or other private knowledge sources.

RAG addresses this limitation by retrieving relevant document information and supplying it as context during response generation.

This helps the model produce responses grounded in the available research material.

### Document RAG Workflow

ResearchMind AI uses the following conceptual document retrieval pipeline:

```mermaid
flowchart TD
    A["Upload PDF Documents"] --> B["Document Processing"]
    B --> C["Text Extraction"]
    C --> D["Text Chunking"]
    D --> E["Embedding Generation"]
    E --> F["Vector Storage<br/>PostgreSQL + pgvector"]

    G["User Research Query"] --> H["Query Embedding"]
    H --> I["Similarity Search"]

    F --> I
    I --> J["Retrieve Relevant Chunks"]
    J --> K["Construct Research Context"]
    K --> L["LLM / Research Agents"]
    L --> M["Evidence-Based Findings"]
```

### RAG Processing Stages

| Stage | Responsibility |
|---|---|
| Document Upload | Accepts research documents such as PDFs |
| Text Extraction | Extracts readable content from documents |
| Chunking | Divides document content into smaller sections |
| Embedding Generation | Converts text into vector representations |
| Vector Storage | Stores embeddings and associated metadata |
| Query Embedding | Represents the research query as a vector |
| Similarity Search | Identifies semantically relevant document sections |
| Context Construction | Organizes retrieved information for the research workflow |
| Response Generation | Uses retrieved context to support research findings |

### Role of pgvector

ResearchMind AI uses PostgreSQL with the pgvector extension for vector-based similarity search.

Instead of searching only through exact keyword matches, vector retrieval helps identify semantically related information.

For example:

A user uploads a document discussing artificial intelligence in education.

Later, the user asks:

**"How is AI changing classroom learning?"**

Even if the exact wording does not appear in the document, semantic retrieval can identify relevant passages discussing AI-assisted teaching, personalized learning, and classroom technologies.

The retrieved passages can then be supplied to the research workflow as supporting context.

---

## 🗄️ Research Memory

Research Memory is a separate architectural component designed to make previous research reusable.

Unlike document RAG, which retrieves relevant content from uploaded documents, Research Memory focuses on previously conducted research and its associated findings and metadata.

It uses vector-based retrieval and stored metadata to identify potentially relevant previous research.

### Research Memory Workflow

1. Store previous research findings and associated information.
2. Generate or maintain vector representations for retrieval.
3. Search for relevant previous research when a new query arrives.
4. Evaluate the relevance of retrieved findings.
5. Check the freshness of previously stored information.
6. Reuse relevant evidence when appropriate.
7. Revalidate or replace information when it is outdated or no longer suitable.

### Research Memory Components

| Component | Responsibility |
|---|---|
| Research Storage | Stores previous research and results |
| Vector Database | Supports semantic retrieval |
| Metadata | Maintains information associated with stored research |
| Freshness Checking | Evaluates the age and relevance of previous information |
| Evidence Reuse | Identifies reusable research findings |
| Revalidation | Helps identify information that requires updated evidence |

### Document RAG vs Research Memory

| Aspect | Document RAG | Research Memory |
|---|---|---|
| Primary Purpose | Retrieve document evidence | Retrieve previous research |
| Input | Uploaded documents | Previously conducted research |
| Retrieval | Relevant document chunks | Relevant research records and findings |
| Usage | Supports current research | Supports research continuity |
| Main Benefit | Document-grounded responses | Knowledge reuse and freshness awareness |

Both components contribute to the evidence retrieval process but solve different problems.

---

## 🤖 Multi-Agent Architecture

ResearchMind AI uses six specialized AI agents. Each agent performs a specific research responsibility.

| Agent | Responsibility |
|---|---|
| Research Agent | Collects and organizes relevant information from available research sources |
| Critic Agent | Evaluates findings and identifies weaknesses, missing evidence, and research gaps |
| Trend Agent | Identifies emerging trends and recent developments |
| Fact Verification Agent | Checks research claims against available supporting evidence |
| Judge Agent | Evaluates agent outputs and helps assess conflicting findings |
| Report Agent | Combines research findings into a structured report |

### Agent Coordination

The Query Analyzer determines the research requirements and identifies the agents needed for a particular query.

This allows the platform to select agents according to the research task rather than treating every query as requiring an identical workflow.

For example:

A question about recent agricultural technology developments may require the Research Agent, Trend Agent, Fact Verification Agent, Judge Agent, and Report Agent.

A question requiring critical evaluation of an existing research topic may place greater emphasis on the Critic Agent.

The selected agents contribute their findings to the overall research process.

---

## ⚙️ How ResearchMind AI Works

### 1. User Input

The user enters a research question and optionally selects a research domain.

Example:

`What is the impact of AI on education in 2025?`

### 2. Query Analysis

The Query Analyzer evaluates the research question to understand:

- Research intent
- Selected domain
- Research requirements
- Required agents

It determines the appropriate research workflow.

### 3. Information Retrieval

ResearchMind AI collects relevant information using available retrieval mechanisms.

**Web Search:** Retrieves relevant information from external web sources, including articles, research papers, and other accessible publications.

**Document RAG:** Retrieves relevant content from uploaded documents using document processing, embeddings, and vector similarity search.

**Research Memory:** Identifies relevant findings from previously conducted research.

These retrieval mechanisms provide supporting information to the research workflow.

### 4. Dynamic Agent Selection

The platform selects the required agents based on the query analysis.

Each selected agent performs its assigned responsibility.

### 5. Evaluation and Verification

The Critic Agent evaluates the quality and completeness of findings.

The Fact Verification Agent checks claims against available evidence.

The Trend Agent identifies recent developments where applicable.

The Judge Agent evaluates the combined findings and helps assess conflicting information.

### 6. Report Generation

The Report Agent organizes the available findings into a structured research report.

### 7. Result Presentation

The generated report is presented through the frontend with relevant research findings, supporting sources, verification results, and limitations.

---

## 🛡️ Domain-Specific Policies

ResearchMind AI incorporates domain-specific policies into its proposed architecture.

Different research domains require different evidence standards and source preferences.

For example, a scientific research question and a government policy question should not necessarily use identical source evaluation requirements.

The domain-specific policy component considers:

| Policy | Purpose |
|---|---|
| Source Priority Rules | Determines which source categories should receive priority |
| Freshness Requirements | Establishes appropriate information recency requirements |
| Verification Rules | Defines domain-relevant evidence evaluation requirements |
| Domain-Specific Weightage | Supports domain-aware evaluation of research evidence |

These policies help adapt the research process to the selected domain.

---

## ✨ Key Features

### 1. Domain-Adaptive Research
Supports research across five different domains with domain-aware processing.

### 2. Retrieval-Augmented Generation
Retrieves relevant information from uploaded PDF documents to support research generation.

### 3. Web-Based Research
Uses external web information retrieval to obtain relevant research material.

### 4. Persistent Research Memory
Uses vector-based retrieval and metadata to identify relevant previous research.

### 5. Dynamic Agent Selection
Selects specialized agents according to research requirements.

### 6. Multi-Agent Collaboration
Uses six specialized agents to perform different research responsibilities.

### 7. Evidence-Based Verification
Evaluates research claims against available supporting evidence.

### 8. Research Trend Identification
Identifies emerging trends and recent developments where applicable.

### 9. Structured Research Reports
Organizes research findings, supporting sources, verification results, conflicts, and limitations.

### 10. PostgreSQL and Vector Search
Uses PostgreSQL and pgvector to support structured data storage and vector similarity retrieval.

---

## 🛠️ Technology Stack

| Category | Technologies |
|---|---|
| Frontend | React.js, Vite, CSS |
| Backend | Python, FastAPI |
| Database | PostgreSQL |
| Vector Database | pgvector |
| ORM | SQLAlchemy |
| AI Integration | Groq, OpenRouter |
| AI Models | Configurable LLM models |
| RAG | Document Processing, Embeddings, Vector Similarity Retrieval |
| Agent Workflow | Custom Multi-Agent Architecture |
| API Communication | REST API |
| Containerization | Docker |

---

## 📂 Project Structure

The project follows a separated frontend and backend architecture.

```text
researchmind-ai/
│
├── backend/
│   ├── app/
│   │   ├── api/
│   │   ├── agents/
│   │   ├── models/
│   │   ├── services/
│   │   └── main.py
│   │
│   ├── .env.example
│   └── requirements.txt
│
├── frontend/
│   ├── src/
│   ├── public/
│   └── package.json
│
├── .gitignore
└── README.md
```

*Note: This is a high-level structural overview. Refer to the actual repository for the complete implementation and current file organization.*

---

## 🚀 Installation and Setup

### Prerequisites

Make sure the following are installed:

- Python
- Node.js and npm
- PostgreSQL
- pgvector extension
- Groq or OpenRouter API credentials
- Docker (if using the Docker-based database setup)

### 1. Clone the Repository

```bash
git clone https://github.com/kavyasree717/researchmind-ai.git

cd researchmind-ai
```

### 2. Backend Setup

Navigate to the backend:

```bash
cd backend
```

Create a virtual environment:

```bash
python -m venv .venv
```

Activate the environment.

**Windows:**

```powershell
.venv\Scripts\Activate.ps1
```

**macOS / Linux:**

```bash
source .venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

### 3. Environment Configuration

Create a `.env` file inside the backend directory using `.env.example` as a reference.

Configure the required environment variables, including:

- Database connection settings
- AI provider API credentials
- Model configuration
- Other application-specific settings

Do not commit API keys or other sensitive credentials to GitHub.

### 4. Database Setup

Create a PostgreSQL database and ensure that the pgvector extension is available.

The extension can be enabled in the database using:

```sql
CREATE EXTENSION IF NOT EXISTS vector;
```

Configure the database connection using the environment variables required by the application.

Apply the database initialization or migration steps provided by the project before starting the backend.

### 5. Start the Backend

```bash
uvicorn app.main:app --reload --port 8000
```

Backend API documentation:

http://localhost:8000/docs

### 6. Frontend Setup

Open another terminal and navigate to the project frontend:

```bash
cd frontend
```

Install dependencies:

```bash
npm install
```

Start the development server:

```bash
npm run dev
```

Frontend:

http://localhost:5173

---

## 📊 Expected Output

Given a research question and selected domain, ResearchMind AI produces a structured research report.

The report is designed to organize:

- Clear explanation of the research topic
- Relevant research findings
- Supporting sources and evidence
- Verification results
- Identified conflicts, where applicable
- Research trends, where applicable
- Limitations and research gaps

The available output depends on the evidence retrieved and the agents executed for the query.

---

## ⚠️ Limitations

ResearchMind AI depends on the quality, availability, and relevance of retrieved information. External sources may contain outdated or incomplete information, while uploaded documents may have extraction or content-quality limitations.

Similarly, multi-agent collaboration and fact verification do not guarantee that every generated claim is correct. Verification depends on the available evidence, retrieval quality, and model capabilities. Research Memory also requires appropriate relevance and freshness checks before previously stored findings can be reused.

---

## 🔮 Future Enhancements

- Improve conflict detection and resolution between agents.
- Enhance source credibility and evidence quality assessment.
- Improve document retrieval relevance and RAG evaluation.
- Strengthen research freshness monitoring.
- Expand domain-specific research policies.
- Improve research memory and evidence revalidation.
- Enhance agent coordination and execution efficiency.
- Improve report export and visualization.
- Introduce more comprehensive evaluation of research accuracy and reliability.

---

## 🎯 Project Goal

The goal of ResearchMind AI is to make AI-assisted research more systematic, evidence-oriented, and transparent.

By combining Retrieval-Augmented Generation, external information retrieval, persistent research memory, domain-specific policies, and six specialized AI agents, the platform aims to provide a more organized approach to researching complex topics.

**ResearchMind AI — Retrieve. Analyze. Verify. Research.**
