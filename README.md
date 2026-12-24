![EDU Assist Multi-Agent RAG](assets/banner.png)

# 🎓 KIET EDU Assist

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB.svg)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-SSE%20Streaming-009688.svg)](https://fastapi.tiangolo.com/)
[![Docker](https://img.shields.io/badge/Docker-Compose-2496ED.svg)](Dockerfile)

<div align="center">
  <h3>Intelligent Multi-Agent AI Assistant for University Campus Environments</h3>
  <p>Context-aware, hallucination-resistant, real-time streaming — powered by RAG + multi-agent orchestration.</p>
</div>

---

## 📖 Overview

**KIET EDU Assist** is a production-grade AI chatbot for KIET University students and faculty. It runs a hardened 8-step RAG pipeline across multiple autonomous agents to deliver grounded, verified answers about admissions, fees, programs, events, and more.

Built on **FastAPI**, **LangChain**, and **FAISS**, the system has been through an 8-iteration refinement cycle that addressed every major hallucination pathway, tightened all retrieval thresholds, and added a comprehensive Admin Dashboard for live analytics and configuration.

---

## ✅ What Was Fixed (Iterations 5–8)

| # | Issue | Fix Applied |
|---|-------|------------|
| ISSUE-001 | LLM hallucinated from training data when context was weak | RAG prompt rewritten with hard grounding: outputs `NOT_FOUND` sentinel, never fabricates |
| ISSUE-002 | Consistency checker passed hallucinated answers (20% overlap threshold) | `keyword_overlap_threshold=0.35`, `enable_llm_verify=False` (optimized for 1B CPU model) |
| ISSUE-003 | `passed=False` only changed badge label — answer still shown | `passed=False` now returns fallback; hallucinated answer never displayed |
| ISSUE-004 | FAISS retrieval accepted noisy chunks without reranking | Tuned to `max_distance=0.90`, `min_keyword_score=30` with cross-encoder reranker (`ms-marco-MiniLM-L-6-v2`) |
| ISSUE-005 | `top_chunks=5` created noisy LLM context | Reduced to `top_chunks=4` after cross-encoder reranking |
| ISSUE-006 | User saw streamed tokens before NOT_FOUND detection | LLM output buffered before streaming; invalid answers never reach browser |
| ISSUE-007 | Hallucinated answers auto-stored to FAQ as high-confidence | Quality gate: only store grounded, substantive, phrase-clean answers |
| ISSUE-008 | `_index_ready` flag prevented re-indexing after admin file upload | Flag removed; `docs_changed()` is the sole guard |
| ISSUE-009 | 1B model poor instruction-following | `repetition_penalty` raised to 1.3; upgrade path to 3B documented |
| ISSUE-010 | FAQ cache race condition under concurrent load | Double-check sentinel pattern inside lock |
| ISSUE-011 | Settings cached indefinitely — admin toggles took effect on restart only | 60-second TTL added |
| ISSUE-012 | Web chunks noisy | Tuned to `top_chunks=2`, `min_page_score=35` |
| ISSUE-013 | Admin API key hardcoded in `admin.html` source | Key removed from frontend; browser uses `HttpOnly` session cookie only, with per-IP login rate limiting and `COOKIE_SECURE` env option |
| ISSUE-014 | Cache key included conversation history — near-zero hit rate in multi-turn | Cache key based on enriched question only |
| ISSUE-015 | LLM summarizer ran on all long answers — doubled latency | Gated behind `llm_summarize` admin toggle; sentence-split fallback always available |

---

## 🌟 Key Features

- **⚡ Real-Time SSE Streaming** — Tokens are buffered, validated, then streamed. No hallucinated content ever reaches the browser.
- **🤖 8-Agent Pipeline** — FAQ Agent → VectorDB Agent → WebScraper Agent → LLM Agent → Consistency Agent → Summarizer → Link Appender → FAQ Storage.
- **🛡️ Hallucination-Resistant** — Hard-grounding prompt + keyword overlap (`keyword_overlap_threshold=0.35`, `enable_llm_verify=False` optimized for 1B CPU model) + `NOT_FOUND` sentinel + fallback on fail.
- **📡 Hybrid Retrieval** — FAISS semantic search (`max_distance=0.90`, `min_keyword_score=30`, `top_chunks=4`) with cross-encoder reranking (`ms-marco-MiniLM-L-6-v2`) over indexed documents + live KIET website crawl (`top_chunks=2`, `min_page_score=35`) as fallback.
- **🔁 Context-Aware Multi-Turn** — Follow-up questions ("what documents are required?" after "tell me about admissions") are automatically enriched with prior topic context.
- **📊 Admin Dashboard** — Real-time analytics, FAQ CRUD, URL manager, VectorDB reindexing, agent toggles, `HttpOnly` session-cookie auth (no hardcoded API key) with per-IP login rate limiting and `COOKIE_SECURE` env option.
- **⚙️ Live Agent Toggles** — FAQ, VectorDB, WebScraper, Consistency Check, LLM Summarize can all be toggled from the admin UI without restart.

---

## 🛠️ Technology Stack

| Category | Technology |
|----------|------------|
| Web Framework | FastAPI, Uvicorn, SSE (Server-Sent Events) |
| AI / Orchestration | LangChain, HuggingFace Transformers, PyTorch |
| Vector Database | FAISS (CPU/GPU) + intfloat/e5-base-v2 embeddings + ms-marco-MiniLM-L-6-v2 cross-encoder reranker |
| Persistent Storage | MongoDB (Analytics, FAQs, Sessions, Settings) |
| Web Scraping | Crawl4AI, BeautifulSoup4, httpx |
| Document Parsing | PyMuPDF (fitz), PyPDF2 (fallback) |
| Fuzzy Matching | RapidFuzz (FAQ matching, chunk relevance gating) |

---

## 📂 Project Structure

```text
├── agents/
│   ├── orchestrator_agent.py     # 8-step pipeline coordinator
│   ├── faq_agent.py              # MongoDB fuzzy + core-topic match
│   ├── vectordb_agent.py         # FAISS semantic search (max_distance=0.90, min_keyword_score=30, top_chunks=4, ms-marco-MiniLM-L-6-v2 reranker)
│   ├── webscraper_agent.py       # Live KIET crawl (top_chunks=2, min_page_score=35)
│   ├── llm_agent.py              # Strict grounding-only LLM generation + streaming
│   ├── consistency_check_agent.py # Keyword overlap (keyword_overlap_threshold=0.35, enable_llm_verify=False for 1B CPU)
│   └── summarizing_agent.py      # Bullet-point formatting (LLM only when toggled + >120 words)
├── admin/
│   └── logger.py                 # Query analytics logger (EDU_ANALYTICS MongoDB DB)
├── config/
│   ├── settings.py               # All config via .env — no hardcoded secrets
│   └── urls.txt                  # Target URLs for web scraping
├── static/
│   ├── index.html                # Landing page
│   ├── chat.html                 # Chat UI (SSE streaming, multi-turn history)
│   ├── admin.html                # Admin dashboard (HttpOnly session cookie auth)
│   ├── admin_login.html          # Admin login page
│   └── assets/style.css          # Shared stylesheet (dark/light theme)
├── utils/
│   ├── db.py                     # Shared MongoDB client
│   ├── db_settings.py            # Dynamic app settings with 60s TTL cache
│   ├── db_sessions.py            # MongoDB-backed admin sessions + per-IP login rate limiting
│   └── ui_helpers.py             # Context enrichment, smart fallback, follow-up suggestions
├── main.py                       # FastAPI app + all API endpoints
├── pipeline.py                   # Bot singleton builder + VectorDB indexing
├── requirements.txt
└── README.md
```

---

## 🚀 Getting Started

### Prerequisites

- Python 3.9+
- MongoDB running on `localhost:27017` (or set `MONGO_URI` in `.env`)
- 8 GB+ RAM (16 GB recommended for the 3B model)
- *(Optional)* CUDA GPU for faster LLM inference

### 1. Clone & Virtual Environment

```bash
git clone <repository_url>
cd <repository_directory>

python -m venv venv
# Windows:
venv\Scripts\activate
# Linux / Mac:
source venv/bin/activate
```

### 2. Install Dependencies

```bash
# CPU-only (default):
pip install -r requirements.txt

# GPU — CUDA 11.8:
pip install torch --index-url https://download.pytorch.org/whl/cu118
pip install -r requirements.txt

# GPU — CUDA 12.1:
pip install torch --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
```

### 3. Environment Variables

Create `.env` in the project root:

```ini
# MongoDB
MONGO_URI=mongodb://localhost:27017
DB_NAME=FAQ_AGENT
FAQ_COLLECTION=FAQs

# HuggingFace (required for gated models like Llama)
HUGGINGFACE_TOKEN=hf_your_token_here

# LLM — 1B default (fastest); 3B recommended for better grounding
LLM_MODEL=meta-llama/Llama-3.2-1B-Instruct
# LLM_MODEL=meta-llama/Llama-3.2-3B-Instruct
LLM_MAX_TOKENS=256
LLM_TEMPERATURE=0.0

# Paths
DOCUMENT_FOLDER=data/documents
VECTOR_DB_FOLDER=data/vectorstore
URLS_FILE=config/urls.txt
BASE_DOMAIN=kiet.edu.pk

# Admin credentials & session security — CHANGE IN PRODUCTION
ADMIN_USERNAME=admin
ADMIN_PASSWORD=change_this_to_a_strong_password
ADMIN_SESSION_TTL=28800
COOKIE_SECURE=false

# Optional
LOG_LEVEL=INFO
RATE_LIMIT_PER_MINUTE=10
DEBUG_MODE=0
BUILD_INDEX_ON_START=1
```

### 4. Run

```bash
uvicorn main:app --host 0.0.0.0 --port 8000 --reload
```

| URL | Description |
|-----|-------------|
| http://localhost:8000 | Landing page |
| http://localhost:8000/chat | Chat interface |
| http://localhost:8000/admin | Admin dashboard (login required) |
| http://localhost:8000/docs | FastAPI auto-docs |

---

## 🐳 Docker Deployment

```bash
# Build and start (app + MongoDB)
docker-compose up --build -d

# View logs
docker-compose logs -f app
```

The `data/` and `config/` directories are volume-mounted for persistence across restarts.

---

## 👥 Admin Portal

Navigate to `/admin` and log in with the credentials from your `.env` file.

**Dashboard sections:**
- **Overview** — Questions today, total, avg response time, fallback rate, daily volume chart, source distribution, top questions, unanswered questions (add to FAQ directly)
- **Vector DB Files** — Upload documents, view indexing status, trigger reindex
- **FAQ Manager** — Add / edit / delete FAQ entries; auto-populated from verified answers
- **Agent Analytics** — Per-agent answer counts and success rate charts
- **Query Logs** — Full query history with source, confidence, response time
- **Hourly Heatmap** — Activity patterns by day and hour
- **URL Manager** — Add / remove KIET URLs for the web scraper
- **Settings** — Agent toggles (FAQ, VectorDB, WebScraper, Consistency, LLM Summarize), pipeline thresholds, model config

---

## 🧠 LLM Model Recommendations

| Model | RAM | Speed (CPU) | Grounding Quality | Recommended For |
|-------|-----|-------------|-------------------|-----------------|
| Llama-3.2-1B-Instruct | ~3 GB | Fast (~15s) | Adequate | Dev / low-RAM servers |
| Llama-3.2-3B-Instruct | ~7 GB | Moderate (~35s) | Good | **Production recommended** |
| Mistral-7B-Instruct-v0.2 | ~14 GB | Slow (~90s) | Excellent | GPU servers only |

To switch models, update `LLM_MODEL` in `.env` and restart. No other changes needed.

---

## 🤝 Contributing

- New capabilities → create a new agent in `agents/`, wire it into `OrchestratorAgent._decide_order()`
- New admin settings → add to `DEFAULT_SETTINGS` in `db_settings.py` + add toggle in `admin.html`
- New smart fallbacks → add to `DEFAULT_SETTINGS["smart_fallbacks"]` — no code changes needed
- New follow-up suggestion topics → add to `DEFAULT_SETTINGS["followup_map"]`

---

<div align="center">
  <i>Built with ❤️ for KIET University — Iteration 8 Final</i>
</div>