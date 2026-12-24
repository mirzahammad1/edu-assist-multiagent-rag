# Technical & Operational Project Documentation: KIET EDU Assist

**Project Name:** KIET EDU Assist  
**Project Lead:** User (Lead Developer / Project Lead)  
**Organization / Domain:** Higher Education (KIET University)  
**Deployment Profile:** Dedicated On-Premise University Server  
**Target Audience:** Technical Handover, Academic Leadership, and IT Systems Administration  
**Date of Documentation:** 15/11/2026  

---

## 1. Executive Summary

**KIET EDU Assist** is an enterprise-grade, multi-agent AI assistant engineered to resolve high-volume student and faculty inquiries across university campus environments. Designed to eliminate common Large Language Model (LLM) hallucinations and stale information, the system employs an 8-stage Retrieval-Augmented Generation (RAG) architecture combining dynamic caching, pre-compiled institutional FAQs, local vector search, and real-time university website scraping. 

The platform delivers factual, strictly grounded answers regarding admissions, degree programs, fee structures, academic calendars, and campus facilities. Delivered via a high-performance **FastAPI** backend with real-time Server-Sent Events (SSE) streaming and accompanied by an administrative control portal, KIET EDU Assist significantly reduces repetitive manual helpdesk workloads while guaranteeing reliable university communication on a dedicated on-premise server.

---

## 2. Architecture Overview and Flow Diagram

The system follows a modular, decoupled architecture where autonomous agents perform targeted tasks under the supervision of a central orchestrator. When an inquiry is submitted, it is processed through layered validation, multi-turn context enrichment, caching, and a tri-tier retrieval hierarchy before answer synthesis and strict hallucination verification.

### End-to-End Control and Data Flow

```mermaid
flowchart TD
    User([Student / Client Browser]) -->|HTTP POST /api/ask| Main["API Gateway (main.py)"]
    
    subgraph Ingestion_and_Context ["1. Ingestion & Pre-Processing"]
        Main --> RateLimit["Rate Limiter & Input Validator"]
        RateLimit --> Enrich["Context Enrichment (utils/ui_helpers.py)"]
    end
    
    subgraph Tier1_Lookup ["2. Fast Path / Immediate Retrieval"]
        Enrich --> CacheCheck{"Answer Cache Hit?\n(Memory / Shelve)"}
        CacheCheck -- Yes --> StreamDone["Format & Stream Response"]
        CacheCheck -- No --> FAQCheck{"FAQ Match?\n(Score >= 82)"}
        FAQCheck -- Yes --> StreamDone
    end
    
    subgraph Tier2_Retrieval ["3. Retrieval & Grounding"]
        FAQCheck -- No --> Router["Smart Router (agents/orchestrator_agent.py)"]
        Router --> VectorDB["FAISS Semantic Search\n+ Cross-Encoder Rerank"]
        Router --> WebScraper["Live Crawl4AI Web Scraper\n(*.kiet.edu.pk Whitelisted)"]
        VectorDB --> Gate{"Relevance Gate\n(Score >= 35)"}
        WebScraper --> Gate
    end
    
    subgraph Tier3_Synthesis ["4. Synthesis & Verification"]
        Gate -- Fail --> HardFallback["Smart Fallback & Contact Channels"]
        Gate -- Pass --> LLM["LLM Generation Agent (Llama-3.2-1B)"]
        LLM --> Consistency{"Consistency Check Agent\n(Keyword Overlap >= 35%)"}
        Consistency -- Fail --> HardFallback
        Consistency -- Pass --> Summarizer["Summarizing Agent & Link Appender"]
    end
    
    subgraph Persistence ["5. Storage & Observability"]
        Summarizer --> AutoFAQ["Auto-Store Grounded Q&A to MongoDB"]
        Summarizer --> CacheStore["Update Persistent Cache"]
        Summarizer --> Analytics["Log Query & Latency (admin/logger.py)"]
        Summarizer --> StreamDone
        HardFallback --> Analytics
        HardFallback --> StreamDone
    end
```

### Flow Sequence
1. **Intake & Protection:** User queries are received via `POST /api/ask`. Session tokens are validated, and MongoDB-backed rate limiters inspect the submission window.
2. **Context Resolution:** Multi-turn queries (e.g., *"What is its fee?"* following *"Tell me about BS CS"*) are enriched by inspecting prior conversation turns.
3. **Cache & Instant FAQ Inspection:** The query is checked against an in-memory/disk cache, followed by an in-memory RapidFuzz index of the MongoDB FAQ repository.
4. **Targeted Retrieval & Reranking:** If unindexed, the query is routed based on content (e.g., time-sensitive queries prioritize the whitelisted live web crawler; static institutional policies prioritize FAISS document vector stores).
5. **Relevance Gating:** Retrieved chunks must pass a minimum token similarity threshold before being sent to the LLM. Irrelevant chunks immediately route to fallback contacts.
6. **Constrained Generation:** The local causal LLM processes the validated chunks under zero-temperature greedy decoding and strict instructions to return a `NOT_FOUND` sentinel if evidence is missing.
7. **Consistency Verification:** The generated response is cross-checked against source chunks. If ungrounded assertions are detected, the response is discarded and university contact channels are presented.
8. **Summarization & Analytics:** Grounded responses are converted to concise bullet points, appended with official hyperlinks, cached, recorded in MongoDB analytics, and streamed to the user via SSE.

---

## 3. Module Summary Table

| Module | Location | Primary Responsibility | Inputs | Outputs | Depends On |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **API Server** | [main.py](file:///D:/FYP/Phase%205,6/main.py) | Exposes HTTP routes, manages SSE streaming, and controls admin endpoints | HTTP Requests, JSON payloads | SSE streams, JSON payloads, static files | `pipeline.py`, `utils/`, `admin/logger.py` |
| **Pipeline Lifecycle** | [pipeline.py](file:///D:/FYP/Phase%205,6/pipeline.py) | Initializes Orchestrator singleton and triggers FAISS document indexing | `urls.txt`, `.env` parameters, document files | Instantiated `OrchestratorAgent` | `agents/orchestrator_agent.py`, `config/settings.py` |
| **Orchestrator Agent** | [agents/orchestrator_agent.py](file:///D:/FYP/Phase%205,6/agents/orchestrator_agent.py) | Coordinates agent execution order, answer caching, links, and FAQ writes | Enriched user question, history | Complete answer dictionary, links, confidence | All specialized agent modules |
| **FAQ Agent** | [agents/faq_agent.py](file:///D:/FYP/Phase%205,6/agents/faq_agent.py) | Performs fast-path fuzzy and core-topic matching over MongoDB FAQs | User question string | Matched FAQ answer, similarity score | `utils/db.py`, `config/settings.py` |
| **VectorDB Agent** | [agents/vectordb_agent.py](file:///D:/FYP/Phase%205,6/agents/vectordb_agent.py) | Indexes PDFs/TXTs into FAISS and conducts cross-encoder reranked searches | Query string, raw document files | Ranked context chunks | `langchain`, `faiss`, `sentence_transformers` |
| **Web Scraper Agent** | [agents/webscraper_agent.py](file:///D:/FYP/Phase%205,6/agents/webscraper_agent.py) | Crawls whitelisted university domains for dynamic and real-time website content | Query string, seed URLs | Scraped textual chunks with source URLs | `crawl4ai`, `httpx`, `bs4`, `rapidfuzz` |
| **LLM Agent** | [agents/llm_agent.py](file:///D:/FYP/Phase%205,6/agents/llm_agent.py) | Runs grounded answer generation using a local causal transformer model | Query, context chunks, dialogue history | Synthesized raw answer text | `transformers`, `torch`, `config/settings.py` |
| **Consistency Agent** | [agents/consistency_check_agent.py](file:///D:/FYP/Phase%205,6/agents/consistency_check_agent.py) | Validates factual claims against context via keyword overlap and retries | Generated answer, source context, query | Grounded answer string, verification boolean | `rapidfuzz`, `agents/llm_agent.py` |
| **Summarizing Agent** | [agents/summarizing_agent.py](file:///D:/FYP/Phase%205,6/agents/summarizing_agent.py) | Formats complex narrative answers into concise, student-friendly bullet points | Raw verified answer string | Bullet-pointed text summary | `agents/llm_agent.py` (optional path) |
| **Analytics Logger** | [admin/logger.py](file:///D:/FYP/Phase%205,6/admin/logger.py) | Logs user interactions, response times, and routing telemetry to MongoDB | Query execution metrics | Persisted MongoDB records, KPI summaries | `utils/db.py` |
| **Database Utilities** | [utils/db.py](file:///D:/FYP/Phase%205,6/utils/db.py), `db_settings.py`, `db_sessions.py` | Manages connection pooling, dynamic setting caches, and admin sessions | MongoDB URI, update payloads, auth tokens | Client objects, configuration dicts, booleans | `pymongo`, `config/settings.py` |
| **UI & Context Helpers** | [utils/ui_helpers.py](file:///D:/FYP/Phase%205,6/utils/ui_helpers.py) | Performs input hygiene, multi-turn context enrichment, and fallback routing | Raw query, conversation history | Cleaned string, enriched question, suggestions | `utils/db_settings.py`, `rapidfuzz` |
| **Static Web UI** | [static/](file:///D:/FYP/Phase%205,6/static/) | Provides browser-based user chat and administrative operations dashboard | User inputs, administrative actions | Rendered DOM elements, SSE event consumption | Client browser JavaScript/CSS |
| **Settings Configuration** | [config/settings.py](file:///D:/FYP/Phase%205,6/config/settings.py) | Centralizes environment configuration and provides fail-fast validation | `.env` variables | Exported configuration constants | `python-dotenv` |

---

## 4. Detailed Module Sections

### 4.1. Core API Server (`main.py`)
- **Location:** [main.py](file:///D:/FYP/Phase%205,6/main.py)
- **Responsibility:** Exposes REST and Server-Sent Events (SSE) endpoints for user chat interactions, serves static web assets, and provides administrative controls.
- **How It Works:** Built on FastAPI, the module exposes `/api/ask` which streams Server-Sent Events (`pipeline_step`, `token`, `done`) using an asynchronous generator. It coordinates request validation, background LLM thread execution via `ThreadPoolExecutor`, session-based cookie authentication, dynamic settings ingestion, and real-time vector reindexing updates.
- **Inputs and Outputs:** Consumes `AskRequest` JSON models (question, history, session ID) and returns SSE text streams. Consumes admin operations (file uploads, FAQ mutations) and returns structured JSON responses.
- **Dependencies:** Imports [pipeline.py](file:///D:/FYP/Phase%205,6/pipeline.py), [utils/ui_helpers.py](file:///D:/FYP/Phase%205,6/utils/ui_helpers.py), [admin/logger.py](file:///D:/FYP/Phase%205,6/admin/logger.py), and `utils/db_*` modules. Called directly by ASGI servers (Uvicorn).
- **Reusability:** High. Serves as a standard blueprint for streaming multi-agent RAG endpoints with admin controls.

### 4.2. Pipeline Lifecycle & Indexing Manager (`pipeline.py`)
- **Location:** [pipeline.py](file:///D:/FYP/Phase%205,6/pipeline.py)
- **Responsibility:** Manages startup environment validation, seed URL loading, thread-safe Orchestrator singleton construction, and vector index synchronization.
- **How It Works:** Validates configuration via `validate_settings()`. Reads target URLs from `urls.txt`. Manages a double-checked locking mechanism (`threading.Lock`) to instantiate `_bot`. Inspects document directory signatures (file size, modification timestamp) against `.index_meta.json` to trigger FAISS reindexing only when changes occur.
- **Inputs and Outputs:** Reads filesystem metadata and `config/urls.txt`; returns the initialized `OrchestratorAgent` singleton.
- **Dependencies:** Calls [agents/orchestrator_agent.py](file:///D:/FYP/Phase%205,6/agents/orchestrator_agent.py) and [config/settings.py](file:///D:/FYP/Phase%205,6/config/settings.py). Called by [main.py](file:///D:/FYP/Phase%205,6/main.py) and test harnesses.
- **Reusability:** High. The file signature change-detection and thread-safe builder can be applied to any FAISS-based backend.

### 4.3. Multi-Agent Orchestrator (`agents/orchestrator_agent.py`)
- **Location:** [agents/orchestrator_agent.py](file:///D:/FYP/Phase%205,6/agents/orchestrator_agent.py)
- **Responsibility:** Serves as the central coordinator routing requests across specialized agents, managing persistence, and assembling verified results.
- **How It Works:** Implements dual-layer caching (in-memory plus Python `shelve` on disk) with a 3600-second TTL. Evaluates questions for smart routing (e.g., date-sensitive terms route to WebScraper first). Appends official university URLs via keyword mapping and persists validated high-confidence Q&A pairs into MongoDB using upsert operations.
- **Inputs and Outputs:** Accepts enriched user query strings and conversation history; outputs structured dictionaries containing answer text, source flags, confidence scores, and action links.
- **Dependencies:** Coordinates all agents (`FAQAgent`, `VectorDBAgent`, `WebScraperAgent`, `LLMAgent`, `ConsistencyCheckAgent`, `SummarizingAgent`). Invoked by [main.py](file:///D:/FYP/Phase%205,6/main.py).
- **Reusability:** Moderate to High. The routing and caching logic is easily adapted to other domain-specific multi-agent pipelines.

### 4.4. FAQ Agent (`agents/faq_agent.py`)
- **Location:** [agents/faq_agent.py](file:///D:/FYP/Phase%205,6/agents/faq_agent.py)
- **Responsibility:** Delivers sub-second answers for recurring institutional queries and filters conversational greetings.
- **How It Works:** Connects to the MongoDB `FAQs` collection and caches records in-memory using a thread-safe sentinel pattern with a 300-second TTL. Uses RapidFuzz (`token_set_ratio` and `token_sort_ratio`) after stripping extraneous question words to perform core-topic matching above a threshold of 82. Smalltalk inquiries are intercepted with pre-defined greetings.
- **Inputs and Outputs:** Receives user query strings; outputs answer strings accompanied by debug scores, or `None`.
- **Dependencies:** Imports [utils/db.py](file:///D:/FYP/Phase%205,6/utils/db.py) and [config/settings.py](file:///D:/FYP/Phase%205,6/config/settings.py). Called by `OrchestratorAgent`.
- **Reusability:** High. Can be plugged into any customer support or helpdesk application utilizing MongoDB.

### 4.5. Vector Database Retrieval Agent (`agents/vectordb_agent.py`)
- **Location:** [agents/vectordb_agent.py](file:///D:/FYP/Phase%205,6/agents/vectordb_agent.py)
- **Responsibility:** Indexes institutional PDF/TXT documentation and retrieves semantically relevant context chunks.
- **How It Works:** Parses documents using PyMuPDF (`fitz`) or PyPDF2, applying `RecursiveCharacterTextSplitter` (1800 character chunk size, 300 overlap). Generates vector representations using `intfloat/e5-base-v2` embeddings stored in a local FAISS index. At query time, retrieves candidate chunks and reranks them via a lazy-loaded cross-encoder (`ms-marco-MiniLM-L-6-v2`) before filtering on distance.
- **Inputs and Outputs:** Ingests raw directory paths containing documents; accepts query strings and returns lists of reranked context text chunks.
- **Dependencies:** LangChain FAISS community packages, HuggingFace embeddings, SentenceTransformers. Called by `OrchestratorAgent`.
- **Reusability:** High. Functions as a standalone, production-grade semantic document retrieval module.

### 4.6. Web Scraper Agent (`agents/webscraper_agent.py`)
- **Location:** [agents/webscraper_agent.py](file:///D:/FYP/Phase%205,6/agents/webscraper_agent.py)
- **Responsibility:** Performs targeted, real-time scraping of official university websites for dynamic announcements and event information.
- **How It Works:** Uses `Crawl4AI` (`AsyncWebCrawler`) with fallback to `httpx` and `BeautifulSoup4`. Maps query terms to target subdomains (`kiet.edu.pk`, `cocis.kiet.edu.pk`, etc.) via predefined keyword hints. Cleans HTML, extracts relevant text, scores candidate sections with RapidFuzz against the question, and caches page results in-memory. Operating from an IT-whitelisted server IP ensures uninterrupted data ingestion.
- **Inputs and Outputs:** Receives query strings and seed URLs; returns structured text chunks containing source URL headers.
- **Dependencies:** Depends on `crawl4ai`, `httpx`, `bs4`, and `rapidfuzz`. Called by `OrchestratorAgent`.
- **Reusability:** Moderate. Core scraping and scoring mechanisms are reusable; domain whitelists and keyword mappings require configuration.

### 4.7. LLM Generation Agent (`agents/llm_agent.py`)
- **Location:** [agents/llm_agent.py](file:///D:/FYP/Phase%205,6/agents/llm_agent.py)
- **Responsibility:** Generates natural language responses strictly constrained to retrieved context chunks.
- **How It Works:** Loads `meta-llama/Llama-3.2-1B-Instruct` via HuggingFace `transformers`. Configures PyTorch CPU thread pools optimized for multi-core hardware. Formats queries into a prompt containing explicit grounding instructions, conversation history, and context chunks. Employs greedy decoding (temperature 0.0) and repetition penalty (1.3) to prevent hallucination loops.
- **Inputs and Outputs:** Receives questions, context chunk strings, and dialogue history; outputs generated answer strings.
- **Dependencies:** `torch`, `transformers`, `huggingface_hub`, and [config/settings.py](file:///D:/FYP/Phase%205,6/config/settings.py). Called by `OrchestratorAgent` and `ConsistencyCheckAgent`.
- **Reusability:** High. Represents an optimized CPU inference pattern for gated or open HuggingFace causal models.

### 4.8. Consistency Check Agent (`agents/consistency_check_agent.py`)
- **Location:** [agents/consistency_check_agent.py](file:///D:/FYP/Phase%205,6/agents/consistency_check_agent.py)
- **Responsibility:** Evaluates generated answers against source chunks to detect hallucinations and trigger retries.
- **How It Works:** Evaluates the generated text against the source context using a tokenized keyword overlap algorithm (excluding stop words). If overlap falls below the grounding threshold (0.35), it executes a bounded regeneration loop (`max_retries=1`) utilizing an alternative prompt. Unverifiable answers are flagged as failed to prevent display.
- **Inputs and Outputs:** Takes the query, generated answer, and context chunks; returns a tuple of `(final_answer, passed_boolean, debug_dict)`.
- **Dependencies:** Uses `rapidfuzz` and references [agents/llm_agent.py](file:///D:/FYP/Phase%205,6/agents/llm_agent.py). Called by [main.py](file:///D:/FYP/Phase%205,6/main.py) and `OrchestratorAgent`.
- **Reusability:** High. Can be adapted as a standalone validation gate in any RAG application.

### 4.9. Summarizing Agent (`agents/summarizing_agent.py`)
- **Location:** [agents/summarizing_agent.py](file:///D:/FYP/Phase%205,6/agents/summarizing_agent.py)
- **Responsibility:** Standardizes output structure into student-friendly, bullet-point summaries.
- **How It Works:** Implements a deterministic decision tree. If an answer is already bulleted, trivial (<10 characters), or indicates missing information, it is preserved. Short-to-medium prose (≤120 words) is converted using regex sentence boundary splitting. Lengthy unstructured text (>120 words) is summarized via the LLM with a 6-bullet constraint.
- **Inputs and Outputs:** Accepts unformatted answer strings; returns formatted, bullet-pointed strings.
- **Dependencies:** References [agents/llm_agent.py](file:///D:/FYP/Phase%205,6/agents/llm_agent.py). Called by `OrchestratorAgent` and [main.py](file:///D:/FYP/Phase%205,6/main.py).
- **Reusability:** High. The heuristic decision tree prevents unnecessary LLM compute overhead in text formatting pipelines.

### 4.10. Query Analytics Logger (`admin/logger.py`)
- **Location:** [admin/logger.py](file:///D:/FYP/Phase%205,6/admin/logger.py)
- **Responsibility:** Records query telemetry and aggregates operational KPIs in MongoDB.
- **How It Works:** Operates in an isolated database (`EDU_ANALYTICS`) to safeguard core application collections. Records timestamped logs including raw questions, enriched queries, retrieval sources, confidence classifications, and response latencies. Includes non-throwing exceptions to ensure query execution is never interrupted by logging failures.
- **Inputs and Outputs:** Accepts operational metadata from request pipelines; outputs persistent MongoDB documents and statistical summaries for the admin UI.
- **Dependencies:** Uses [utils/db.py](file:///D:/FYP/Phase%205,6/utils/db.py) and [config/settings.py](file:///D:/FYP/Phase%205,6/config/settings.py). Called by [main.py](file:///D:/FYP/Phase%205,6/main.py).
- **Reusability:** High. Suitable for tracking usage metrics in production conversational interfaces.

### 4.11. Database & Security Utilities (`utils/`)
- **Location:** [utils/db.py](file:///D:/FYP/Phase%205,6/utils/db.py), [utils/db_settings.py](file:///D:/FYP/Phase%205,6/utils/db_settings.py), [utils/db_sessions.py](file:///D:/FYP/Phase%205,6/utils/db_sessions.py)
- **Responsibility:** Manages database connection pooling, administrative session lifecycles, rate limiting, and dynamic runtime configuration.
- **How It Works:** `db.py` maintains a singleton `MongoClient` connection pool. `db_settings.py` manages dynamic runtime settings (e.g., toggling the WebScraper or VectorDB) with an in-memory 60-second TTL cache. `db_sessions.py` provides cryptographically secure token generation (`secrets.token_hex`) and implements rate-limiting using MongoDB native TTL expiry indexes.
- **Inputs and Outputs:** Processes connection strings, authorization tokens, and configuration dictionaries; outputs database handles and validation states.
- **Dependencies:** Depends on `pymongo` and [config/settings.py](file:///D:/FYP/Phase%205,6/config/settings.py). Called across `main.py` and agents.
- **Reusability:** High. Standard, modular utility services for database-backed web applications.

### 4.12. UI & Context Helpers (`utils/ui_helpers.py`)
- **Location:** [utils/ui_helpers.py](file:///D:/FYP/Phase%205,6/utils/ui_helpers.py)
- **Responsibility:** Sanitizes user inputs, resolves conversational multi-turn context, and generates follow-up recommendations.
- **How It Works:** Validates inputs against minimum length and consecutive duplicate submissions. Context enrichment identifies follow-up pronouns or incomplete sentences, extracting relevant topic entities from preceding user and assistant messages. Maps unmatched inquiries to designated contact channels and synthesizes dynamic follow-up recommendations.
- **Inputs and Outputs:** Accepts raw text and dialogue history arrays; outputs cleaned queries, enriched query strings, and suggestion lists.
- **Dependencies:** Imports [utils/db_settings.py](file:///D:/FYP/Phase%205,6/utils/db_settings.py) and `rapidfuzz`. Called by [main.py](file:///D:/FYP/Phase%205,6/main.py).
- **Reusability:** High. Clean abstraction for handling multi-turn conversational history in chat interfaces.

### 4.13. Web Frontend & Admin Portal (`static/`)
- **Location:** [static/](file:///D:/FYP/Phase%205,6/static/)
- **Responsibility:** Delivers the client-facing chat interface, public landing page, and administrative control dashboard.
- **How It Works:** Implemented in pure HTML5, vanilla JavaScript, and modern CSS without heavy frontend frameworks. `chat.html` manages real-time EventSource/SSE streams, displaying pipeline progress badges. `admin.html` provides administrative oversight, including real-time vector reindexing progress, query log inspection, agent toggles, and FAQ database CRUD operations.
- **Inputs and Outputs:** Consumes user keystrokes and SSE event streams; renders DOM updates and issues administrative REST calls.
- **Dependencies:** Served by FastAPI static file mounting in [main.py](file:///D:/FYP/Phase%205,6/main.py).
- **Reusability:** High. Lightweight, self-contained UI requiring zero build or bundling steps.

---

## 5. Setup and How to Run

### 5.1. System Requirements & On-Premise Host Profile
- **Target Host:** Dedicated University On-Premise Application Server
- **Operating System:** Ubuntu Server 22.04 LTS / Windows Server 2022 / Windows 10/11 Workstation
- **Runtime:** Python 3.10 – 3.12
- **Database Service:** MongoDB Community Server (v6.0+) running locally on port `27017`
- **Network Whitelisting:** Server static IP address whitelisted by University IT on institutional firewalls for outbound requests to `*.kiet.edu.pk`
- **Compute Specs:** Multi-core x86_64 CPU (≥8 cores, 16–32 GB RAM) or optional NVIDIA GPU (12+ GB VRAM).

### 5.2. Environment Configuration
Configure the `.env` file in the project root:

```ini
# Server Configuration
PORT=8000
HOST=0.0.0.0
DEBUG_MODE=0

# Database Configuration
MONGO_URI=mongodb://localhost:27017
DB_NAME=FAQ_AGENT
FAQ_COLLECTION=FAQs
ANALYTICS_DB_NAME=EDU_ANALYTICS

# Model & HuggingFace
HUGGINGFACE_TOKEN=your_huggingface_read_token_here
LLM_MODEL=meta-llama/Llama-3.2-1B-Instruct
LLM_MAX_TOKENS=256
LLM_TEMPERATURE=0.0

# Storage Paths
DOCUMENT_FOLDER=data/documents
VECTOR_DB_FOLDER=data/vectorstore
URLS_FILE=config/urls.txt
BASE_DOMAIN=kiet.edu.pk

# Security
ADMIN_PASSWORD=your_secure_admin_password
SESSION_SECRET_KEY=your_random_secret_key
```

### 5.3. Installation and Production Launch Steps

1. **Create and Activate Virtual Environment:**
   ```powershell
   python -m venv venv
   .\venv\Scripts\activate
   # (On Linux: source venv/bin/activate)
   ```

2. **Install Dependencies:**
   ```powershell
   pip install --upgrade pip
   pip install -r requirements.txt
   ```

3. **Verify Pipeline Integrity:**
   ```powershell
   python test_pipeline.py
   ```

4. **Launch Application Service:**
   ```powershell
   uvicorn main:app --host 0.0.0.0 --port 8000 --workers 2
   ```

5. **Operational Endpoints:**
   - Public Landing Page: `http://<server-ip>:8000/`
   - Interactive Chat UI: `http://<server-ip>:8000/chat`
   - Administrative Dashboard: `http://<server-ip>:8000/admin`

---

## 6. Business & Institutional Contribution

### 6.1. Stakeholders and Decision Support
- **Prospective and Current Students:** Receive instant answers regarding eligibility criteria, admission deadlines, fee structures, and course offerings at all hours.
- **University Helpdesk & Admissions Office:** Eliminates routine phone and email backlogs, freeing staff to handle complex inquiries and manual document processing.
- **Academic Administration:** Real-time analytics surface high-frequency student queries, highlighting ambiguous institutional policies, syllabus confusion, or outdated web pages.

### 6.2. Operational Improvements
- **Elimination of Hallucinations:** Multi-tiered verification (relevance gates, grounding prompts, consistency scoring) ensures unverified information is never displayed.
- **Response Speed and Cost Efficiency:** The answer cache and MongoDB FAQ engine bypass the LLM for repeated queries, providing sub-second responses with zero inference latency.
- **Network Resilience:** Operating from an IT-whitelisted on-premise IP ensures real-time website crawling is never throttled or blocked during peak admission cycles.

### 6.3. Advantages of the Modular Architecture
- **Maintainability:** Individual agents (e.g., swapping `crawl4ai` or upgrading the vector embedding model) can be modified without altering the surrounding pipeline.
- **Testability:** Each retrieval agent and validator can be benchmarked independently via unit tests.
- **Fault Tolerance:** If live web scraping fails or encounters timeouts, the orchestrator gracefully switches to FAISS documents or pre-configured fallback contacts.

---

## 7. Limitations, Risks, and Roadmap Enhancements

### 7.1. Current Technical Boundaries
1. **Model Parameter Trade-off:** The default LLM is `Llama-3.2-1B-Instruct`. While suitable for on-premise CPU inference, 1B models exhibit lower complex reasoning capabilities compared to larger models.
2. **Local Vector Storage:** FAISS vector indices are stored on the local filesystem (`data/vectorstore`). Running across multi-instance or containerized environments will require distributed vector storage (e.g., Qdrant or MongoDB Atlas Vector Search).
3. **Single Admin Credential:** The administrative portal currently validates against a single shared environment secret.

### 7.2. Confirmed Roadmap Improvements
1. **Role-Based Access Control (RBAC):** Implementing multi-tier user authentication (Super Admin, Admissions Officer, Departmental Content Manager) to allow department heads to manage their own FAQs and documents independently.
2. **Quantized 3B/8B Model Deployment:** Upgrading to a 4-bit quantized (GGUF/AWQ) 3B or 8B model to improve reasoning without exceeding on-premise server memory limits.
3. **Automated Crawl Scheduling:** Adding a cron-based ingestion job to periodically crawl whitelisted university subdomains, keeping the knowledge base continuously up to date without manual admin triggers.

---

## 8. Operational Confirmation Status

| Operational Parameter | Status | Details |
| :--- | :--- | :--- |
| **Deployment Environment** | **Confirmed** | Dedicated on-premise university server running local services and filesystem storage. |
| **Network & Firewall Policy** | **Confirmed** | Server IP address is whitelisted by University IT, permitting live crawling of `*.kiet.edu.pk`. |
| **Multi-User Admin RBAC** | **Approved Roadmap** | Multi-role administrative access control confirmed for subsequent system iterations. |

