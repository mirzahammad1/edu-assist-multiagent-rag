"""
main.py — EDU Assist FastAPI Server (Iteration 7)

Project structure:
  main.py, pipeline.py         → project root
  agents/                      → all agent modules
  config/settings.py           → configuration
  config/urls.txt              → crawl URL list
  static/                      → HTML pages
  utils/ui_helpers.py          → input helpers
  admin/logger.py              → query analytics

Endpoints:
  GET    /                     → static/index.html
  GET    /chat                 → static/chat.html
  GET    /admin                → static/admin.html  (Admin Dashboard)
  POST   /api/ask              → SSE stream
  GET    /api/health           → bot readiness

  Admin (require X-Admin-Key header):
  GET    /api/admin/stats      → dashboard KPIs
  GET    /api/admin/logs       → query logs
  GET    /api/admin/faqs       → list FAQs
  POST   /api/admin/faqs       → add FAQ
  DELETE /api/admin/faqs/{id}  → delete FAQ
  GET    /api/admin/urls       → list URLs
  POST   /api/admin/urls       → add URL
  DELETE /api/admin/urls       → remove URL
  GET    /api/admin/vectordb   → indexed files
  POST   /api/admin/reindex    → trigger reindex

Run:
  uvicorn main:app --host 0.0.0.0 --port 8000 --reload
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import re
import secrets
import time
import uuid
import concurrent.futures
from collections import defaultdict
from contextlib import asynccontextmanager
from functools import partial
from pathlib import Path
from typing import AsyncIterator, Optional

from fastapi import FastAPI, Header, HTTPException, Request, Cookie
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from pipeline import get_bot
from utils.ui_helpers import (
    enrich_with_context,
    get_followup_suggestions,
    validate_input,
    get_smart_fallback,
)
from admin.logger import query_logger, ANALYTICS_DB, LOGS_COLLECTION
from utils.db_sessions import is_rate_limited as db_is_rate_limited
from utils.db_sessions import create_admin_session as db_create_admin_session
from utils.db_sessions import is_valid_session as db_is_valid_session
from utils.db_sessions import logout_session as db_logout_session
from utils.db_settings import get_cached_settings, update_app_settings, invalidate_settings_cache

_llm_executor = concurrent.futures.ThreadPoolExecutor(max_workers=4)

# ── Reindex progress tracker ─────────────────────────────────
# Holds live status so the SSE /api/admin/reindex/status endpoint
# can stream real log lines to the browser instead of fake animations.
import queue as _queue

class _ReindexState:
    """Thread-safe state bag for a single reindex run."""
    def __init__(self):
        self.running   = False
        self.finished  = False
        self.success   = False
        self.log_queue = _queue.Queue()          # lines emitted by the worker
        self.progress  = 0                       # 0-100
        self.total_files  = 0
        self.done_files   = 0
        self.total_chunks = 0
        self.elapsed_s    = 0.0
        self.reindex_type = ""

    def reset(self, rtype: str):
        self.running   = True
        self.finished  = False
        self.success   = False
        self.log_queue = _queue.Queue()
        self.progress  = 0
        self.total_files  = 0
        self.done_files   = 0
        self.total_chunks = 0
        self.elapsed_s    = 0.0
        self.reindex_type = rtype

    def emit(self, msg: str, pct: int = -1):
        """Push a log line (and optional progress %) into the queue."""
        if pct >= 0:
            self.progress = min(100, int(pct))
        self.log_queue.put({"msg": msg, "pct": self.progress})

    def finish(self, success: bool, elapsed: float):
        self.running    = False
        self.finished   = True
        self.success    = success
        self.elapsed_s  = elapsed
        self.progress   = 100 if success else self.progress
        self.log_queue.put(None)   # sentinel — tells SSE stream to close

_reindex_state = _ReindexState()


# ── Logging ────────────────────────────────────────────────
logging.basicConfig(
    level=os.getenv("LOG_LEVEL", "INFO").upper(),
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("eduassist.main")

# ── Bot singleton ────────────────────────────────────────────
_bot = None

def _get_bot():
    global _bot
    if _bot is None:
        logger.info("🚀 Loading EDU Assist pipeline...")
        _bot = get_bot()
        logger.info("✅ Pipeline ready.")
    return _bot


# ── Rate limiter (MongoDB-backed) ──────────────────────────
_RATE_LIMIT = int(os.getenv("RATE_LIMIT_PER_MINUTE", "10"))

def _is_rate_limited(session_id: str) -> bool:
    """Returns True if this session has exceeded RATE_LIMIT_PER_MINUTE requests."""
    return db_is_rate_limited(session_id, _RATE_LIMIT, 60)


# ── Admin auth ───────────────────────────────────────────────
_ADMIN_KEY      = os.getenv("ADMIN_API_KEY", "")
_ADMIN_USERNAME = os.getenv("ADMIN_USERNAME", "admin")
_ADMIN_PASSWORD = os.getenv("ADMIN_PASSWORD", "").strip()
_COOKIE_SECURE  = os.getenv("COOKIE_SECURE", "false").lower() in {"1", "true", "yes"}

# ── Session store (MongoDB-backed) ──────
_SESSION_TTL    = int(os.getenv("ADMIN_SESSION_TTL", str(8 * 3600)))  # seconds

def _create_session() -> str:
    """Generate a new session token and store it."""
    return db_create_admin_session(_SESSION_TTL)

def _is_valid_session(token: str | None) -> bool:
    """Return True if the token exists and has not expired."""
    return db_is_valid_session(token)

async def verify_admin(
    admin_session: str | None = Cookie(default=None),
    x_admin_key: str | None = Header(default=None)
):
    """Dependency to verify admin via session cookie or API key."""
    if _ADMIN_KEY and x_admin_key and secrets.compare_digest(x_admin_key, _ADMIN_KEY):
        return True
    if _is_valid_session(admin_session):
        return True
    raise HTTPException(status_code=403, detail="Unauthorized")



# ── Lifespan (replaces deprecated @app.on_event) ─────────────
@asynccontextmanager
async def lifespan(app: FastAPI):
    """Pre-load the bot so the first request is not slow."""
    logger.info("🚀 EDU Assist starting up...")
    try:
        await asyncio.to_thread(_get_bot)
        logger.info("✅ Bot pre-loaded successfully.")
    except Exception as e:
        logger.error("❌ Bot pre-load failed: %s", e)
    yield
    # ── Graceful shutdown — close connections ──
    logger.info("🛑 EDU Assist shutting down...")
    try:
        bot = _get_bot()
        bot.close()
    except Exception:
        pass
    try:
        query_logger.close()
    except Exception:
        pass
    logger.info("🛑 Shutdown complete.")


# ── App ─────────────────────────────────────────────────────
app = FastAPI(
    title="EDU Assist",
    description="KIET University AI Chatbot — Iteration 8",
    version="8.0.0",
    lifespan=lifespan,
)

# ── CORS — configurable via .env ─────────────────────────────
# Local dev:  CORS_ORIGINS=*
# Production: CORS_ORIGINS=https://kiet.edu.pk,https://chat.kiet.edu.pk
_raw_origins = os.getenv("CORS_ORIGINS", "http://localhost:8000,http://127.0.0.1:8000")
CORS_ORIGINS = (
    ["*"] if _raw_origins.strip() == "*"
    else [o.strip() for o in _raw_origins.split(",") if o.strip()]
)
logger.info("CORS origins: %s", CORS_ORIGINS)

app.add_middleware(
    CORSMiddleware,
    allow_origins=CORS_ORIGINS,
    allow_methods=["GET", "POST", "DELETE"],
    allow_headers=["Content-Type", "X-Admin-Key"],
)

# ── Static files ────────────────────────────────────────────
STATIC_DIR = Path(__file__).parent / "static"
ASSETS_DIR = STATIC_DIR / "assets"
if ASSETS_DIR.exists():
    app.mount("/assets", StaticFiles(directory=str(ASSETS_DIR)), name="assets")


# ════════════════════════════════════════════════════════════
# Page routes — serve HTML files
# ════════════════════════════════════════════════════════════

@app.get("/", include_in_schema=False)
async def home():
    return FileResponse(STATIC_DIR / "index.html")

@app.get("/chat", include_in_schema=False)
async def chat_page():
    return FileResponse(STATIC_DIR / "chat.html")

@app.get("/admin/login", include_in_schema=False)
async def admin_login_page():
    """Serve the admin login page."""
    return FileResponse(STATIC_DIR / "admin_login.html")


@app.get("/admin", include_in_schema=False)
async def admin_page(admin_session: str | None = Cookie(default=None)):
    """
    Serve the admin dashboard.
    Redirects to /admin/login if the session cookie is missing or expired.
    """
    if not _is_valid_session(admin_session):
        return RedirectResponse(url="/admin/login", status_code=302)
    return FileResponse(STATIC_DIR / "admin.html")


# ════════════════════════════════════════════════════════════
# Admin — Login / Logout
# ════════════════════════════════════════════════════════════

class LoginRequest(BaseModel):
    username: str
    password: str


@app.post("/api/admin/login")
async def admin_login(body: LoginRequest, request: Request):
    """
    Validate admin credentials and issue a session cookie.
    Credentials are set via ADMIN_USERNAME and ADMIN_PASSWORD in .env.
    """
    client_ip = request.client.host if request.client else "unknown"
    if db_is_rate_limited(f"admin_login:{client_ip}", 5, 60):
        raise HTTPException(status_code=429, detail="Too many login attempts. Please wait a minute.")

    if not _ADMIN_PASSWORD:
        raise HTTPException(status_code=503, detail="Admin password is not configured on server.")

    username_ok = secrets.compare_digest(body.username, _ADMIN_USERNAME)
    password_ok = secrets.compare_digest(body.password, _ADMIN_PASSWORD)
    if not (username_ok and password_ok):
        raise HTTPException(status_code=401, detail="Invalid username or password.")

    token = _create_session()
    response = JSONResponse({"success": True})
    response.set_cookie(
        key="admin_session",
        value=token,
        httponly=True,          # not accessible via JS — XSS safe
        secure=_COOKIE_SECURE,
        samesite="lax",         # CSRF protection
        max_age=_SESSION_TTL,
        path="/",
    )
    logger.info("Admin login successful — session issued.")
    return response


# ════════════════════════════════════════════════════════════
# Admin — Settings Management
# ════════════════════════════════════════════════════════════

class AppSettingsUpdate(BaseModel):
    agents: Optional[dict[str, bool]] = None
    llm_summarize: Optional[bool] = None
    smart_fallbacks: Optional[list] = None
    followup_map: Optional[list] = None


@app.get("/api/admin/settings")
async def get_admin_settings(admin_session: str | None = Cookie(default=None), x_admin_key: str | None = Header(default=None)):
    await verify_admin(admin_session, x_admin_key)
    return get_cached_settings()

@app.post("/api/admin/settings")
async def update_admin_settings_endpoint(payload: AppSettingsUpdate, admin_session: str | None = Cookie(default=None), x_admin_key: str | None = Header(default=None)):
    await verify_admin(admin_session, x_admin_key)
    success = update_app_settings(payload.model_dump(exclude_none=True))
    if success:
        invalidate_settings_cache()
        return {"success": True}
    raise HTTPException(status_code=500, detail="Database error")


@app.post("/api/admin/logout")
async def admin_logout(admin_session: str | None = Cookie(default=None)):
    """Invalidate the current session and clear the cookie."""
    if admin_session:
        db_logout_session(admin_session)
    response = JSONResponse({"success": True})
    response.delete_cookie(key="admin_session", path="/")
    logger.info("Admin logged out.")
    return response


@app.get("/api/admin/session")
async def admin_session_check(admin_session: str | None = Cookie(default=None)):
    """
    Called by admin.html on load to verify session is still valid.
    Returns 200 if valid, 401 if not.
    """
    if not _is_valid_session(admin_session):
        raise HTTPException(status_code=401, detail="Session expired or not found.")
    return JSONResponse({"valid": True})


@app.get("/api/admin/stats")
async def admin_stats(admin_session: str | None = Cookie(default=None), x_admin_key: str | None = Header(default=None)):
    """Protected admin analytics endpoint."""
    await verify_admin(admin_session, x_admin_key)
    return JSONResponse({
        "total_questions":   query_logger.get_total_questions(),
        "questions_today":   query_logger.get_questions_today(),
        "avg_response_ms":   query_logger.get_avg_response_time_ms(),
        "source_distribution": query_logger.get_source_distribution(),
        "confidence_distribution": query_logger.get_confidence_distribution(),
        "top_questions":     query_logger.get_top_questions(10),
        "unanswered":        query_logger.get_unanswered_questions(10),
        "daily_counts":      query_logger.get_daily_counts(14),
    })


# ════════════════════════════════════════════════════════════
# Admin — Query Logs
# ════════════════════════════════════════════════════════════

@app.get("/api/admin/logs")
async def admin_logs(
    limit: int = 100,
    source: str = "",
    admin_session: str | None = Cookie(default=None),
    x_admin_key: str | None = Header(default=None),
):
    """Recent query logs from MongoDB, newest first. Optional ?source= filter."""
    await verify_admin(admin_session, x_admin_key)

    if not query_logger._db_ready or not query_logger._client:
        return JSONResponse([])

    try:
        col = query_logger._client[ANALYTICS_DB][LOGS_COLLECTION]
        filt = {}
        if source:
            filt["source"] = {"$regex": re.escape(source), "$options": "i"}
        docs = list(
            col.find(filt, {"_id": 0})
               .sort("timestamp", -1)
               .limit(max(1, min(limit, 500)))
        )
        for d in docs:
            if "timestamp" in d:
                d["timestamp"] = d["timestamp"].strftime("%H:%M:%S")
        return JSONResponse(docs)
    except Exception as e:
        logger.warning("admin_logs error: %s", e)
        return JSONResponse([])


# ════════════════════════════════════════════════════════════
# Admin — FAQ Manager
# ════════════════════════════════════════════════════════════

class FAQCreateRequest(BaseModel):
    question: str
    answer:   str
    category: str = "General"


@app.get("/api/admin/faqs")
async def admin_faqs_list(admin_session: str | None = Cookie(default=None), x_admin_key: str | None = Header(default=None)):
    """Return all FAQ entries from MongoDB."""
    await verify_admin(admin_session, x_admin_key)
    bot = _get_bot()
    try:
        docs = list(bot.faq_agent.collection.find(
            {}, {"_id": 1, "question": 1, "answer": 1, "category": 1}
        ))
        for d in docs:
            d["id"] = str(d.pop("_id"))
        return JSONResponse(docs)
    except Exception as e:
        logger.warning("admin_faqs_list error: %s", e)
        return JSONResponse([])


@app.post("/api/admin/faqs")
async def admin_faqs_create(body: FAQCreateRequest, admin_session: str | None = Cookie(default=None), x_admin_key: str | None = Header(default=None)):
    """Add a new FAQ entry to MongoDB and invalidate the in-memory cache."""
    await verify_admin(admin_session, x_admin_key)

    q = (body.question or "").strip()
    a = (body.answer   or "").strip()
    if not q or not a:
        raise HTTPException(status_code=422, detail="question and answer are required")

    bot = _get_bot()
    try:
        existing = bot.faq_agent.collection.find_one({"question": q}, {"_id": 1})
        if existing:
            raise HTTPException(status_code=409, detail="FAQ with this question already exists")
        result = bot.faq_agent.collection.insert_one({
            "question": q,
            "answer":   a,
            "category": body.category or "General",
        })
        bot.faq_agent.invalidate_cache()
        bot.clear_answer_cache()
        return JSONResponse({"id": str(result.inserted_id), "question": q, "answer": a})
    except HTTPException:
        raise
    except Exception as e:
        logger.error("admin_faqs_create error: %s", e)
        raise HTTPException(status_code=500, detail=str(e))


@app.delete("/api/admin/faqs/{faq_id}")
async def admin_faqs_delete(faq_id: str, admin_session: str | None = Cookie(default=None), x_admin_key: str | None = Header(default=None)):
    """Delete a FAQ entry by MongoDB _id."""
    await verify_admin(admin_session, x_admin_key)

    bot = _get_bot()
    try:
        from bson import ObjectId   # deferred — avoids crash if pymongo<4
        if not ObjectId.is_valid(faq_id):
            raise HTTPException(status_code=400, detail="Invalid FAQ ID")
        result = bot.faq_agent.collection.delete_one({"_id": ObjectId(faq_id)})
        if result.deleted_count == 0:
            raise HTTPException(status_code=404, detail="FAQ entry not found")
        bot.faq_agent.invalidate_cache()
        bot.clear_answer_cache()
        return JSONResponse({"deleted": faq_id})
    except HTTPException:
        raise
    except Exception as e:
        logger.error("admin_faqs_delete error: %s", e)
        raise HTTPException(status_code=500, detail=str(e))


# ════════════════════════════════════════════════════════════
# Admin — URL Manager
# ════════════════════════════════════════════════════════════

# Resolve urls.txt path from config (matches config/urls.txt in project structure)
from config import settings as _cfg

_URLS_FILE = Path(__file__).parent / _cfg.URLS_FILE
if not _URLS_FILE.exists():
    _URLS_FILE = Path(_cfg.URLS_FILE)   # fallback: relative to cwd


def _read_urls() -> list:
    if not _URLS_FILE.exists():
        return []
    return [
        ln.strip() for ln in _URLS_FILE.read_text(encoding="utf-8").splitlines()
        if ln.strip() and not ln.strip().startswith("#") and ln.strip().startswith("http")
    ]


def _write_urls(urls: list) -> None:
    _URLS_FILE.parent.mkdir(parents=True, exist_ok=True)
    seen: set = set()
    out = []
    for u in urls:
        u = u.strip()
        if u and u not in seen:
            seen.add(u)
            out.append(u)
    _URLS_FILE.write_text("\n".join(out) + "\n", encoding="utf-8")


class URLRequest(BaseModel):
    url: str


@app.get("/api/admin/urls")
async def admin_urls_list(admin_session: str | None = Cookie(default=None), x_admin_key: str | None = Header(default=None)):
    """Return all URLs from urls.txt with domain info."""
    await verify_admin(admin_session, x_admin_key)
    from urllib.parse import urlparse
    return JSONResponse([
        {"url": u, "domain": urlparse(u).netloc, "status": "ok"}
        for u in _read_urls()
    ])


@app.post("/api/admin/urls")
async def admin_urls_add(body: URLRequest, admin_session: str | None = Cookie(default=None), x_admin_key: str | None = Header(default=None)):
    """Append a URL to urls.txt."""
    await verify_admin(admin_session, x_admin_key)
    url = (body.url or "").strip()
    if not url.startswith("http"):
        raise HTTPException(status_code=422, detail="URL must start with http/https")
    urls = _read_urls()
    if url in urls:
        raise HTTPException(status_code=409, detail="URL already exists")
    urls.append(url)
    _write_urls(urls)
    _get_bot().update_seed_urls(urls)
    return JSONResponse({"added": url, "total": len(urls)})


@app.delete("/api/admin/urls")
async def admin_urls_delete(body: URLRequest, admin_session: str | None = Cookie(default=None), x_admin_key: str | None = Header(default=None)):
    """Remove a URL from urls.txt."""
    await verify_admin(admin_session, x_admin_key)
    url = (body.url or "").strip()
    urls = _read_urls()
    if url not in urls:
        raise HTTPException(status_code=404, detail="URL not found")
    updated_urls = [u for u in urls if u != url]
    _write_urls(updated_urls)
    _get_bot().update_seed_urls(updated_urls)
    return JSONResponse({"deleted": url, "total": len(updated_urls)})


# ════════════════════════════════════════════════════════════
# Admin — VectorDB file list
# ════════════════════════════════════════════════════════════

@app.get("/api/admin/vectordb")
async def admin_vectordb(admin_session: str | None = Cookie(default=None), x_admin_key: str | None = Header(default=None)):
    """List all document files and their indexing status."""
    await verify_admin(admin_session, x_admin_key)

    import json as _json
    from config import settings as _s

    doc_folder    = Path(_s.DOCUMENT_FOLDER)
    vector_folder = Path(_s.VECTOR_DB_FOLDER)
    state_file    = vector_folder / "_index_state.json"

    indexed_state: dict = {}
    try:
        if state_file.exists():
            indexed_state = _json.loads(state_file.read_text())
    except Exception:
        pass

    files = []
    if doc_folder.exists():
        for f in sorted(doc_folder.rglob("*")):
            if f.is_file() and f.suffix.lower() in {".pdf", ".txt", ".docx", ".html", ".md"}:
                try:
                    st  = f.stat()
                    sig = f"{st.st_mtime_ns}-{st.st_size}"
                    files.append({
                        "name":   f.name,
                        "path":   str(f.relative_to(doc_folder)),
                        "type":   f.suffix.lstrip(".").lower(),
                        "size":   f"{st.st_size / 1024 / 1024:.1f} MB",
                        "date":   time.strftime("%Y-%m-%d", time.localtime(st.st_mtime)),
                        "status": "indexed" if indexed_state.get(str(f)) == sig else "pending",
                    })
                except Exception:
                    continue

    return JSONResponse({
        "files":   files,
        "total":   len(files),
        "indexed": sum(1 for f in files if f["status"] == "indexed"),
        "pending": sum(1 for f in files if f["status"] == "pending"),
    })


# ════════════════════════════════════════════════════════════
# Admin — Trigger Reindex
# ════════════════════════════════════════════════════════════

class ReindexRequest(BaseModel):
    type: str = "incremental"   # "incremental" | "full"


@app.post("/api/admin/reindex")
async def admin_reindex(body: ReindexRequest, admin_session: str | None = Cookie(default=None), x_admin_key: str | None = Header(default=None)):
    """
    Trigger a background reindex (incremental or full).
    Progress is streamed via GET /api/admin/reindex/status (SSE).
    """
    await verify_admin(admin_session, x_admin_key)

    import threading
    import time as _time
    from config import settings as _s

    if _reindex_state.running:
        return JSONResponse({"status": "already_running", "type": _reindex_state.reindex_type})

    bot           = _get_bot()
    vector_folder = _s.VECTOR_DB_FOLDER
    rtype         = body.type   # "full" | "incremental"

    _reindex_state.reset(rtype)

    def _run():
        t0 = _time.perf_counter()
        try:
            _reindex_state.emit("🔍 Scanning document folder…", 5)

            from config import settings as _cfg
            doc_folder = _cfg.DOCUMENT_FOLDER

            if not Path(doc_folder).exists():
                _reindex_state.emit("⚠️ Document folder not found — nothing to index.", 100)
                _reindex_state.finish(False, _time.perf_counter() - t0)
                return

            # ── Collect files ──────────────────────────────────────────
            import os as _os
            all_files = []
            for root, _, names in _os.walk(doc_folder):
                for name in names:
                    if _os.path.splitext(name)[1].lower() in (".pdf", ".txt"):
                        all_files.append(_os.path.join(root, name))

            _reindex_state.total_files = len(all_files)
            _reindex_state.emit(f"📂 Found {len(all_files)} document(s) in {doc_folder}", 8)

            if not all_files:
                _reindex_state.emit("ℹ️ No PDF/TXT files found — index is empty.", 100)
                _reindex_state.finish(True, _time.perf_counter() - t0)
                return

            # ── Wipe state files so reindex actually runs ──────────────
            if rtype == "full":
                _reindex_state.emit("🗑 Preparing full rebuild (serving live index during build)…", 10)
                for fname in ("_index_state.json", ".index_meta.json"):
                    p = Path(vector_folder) / fname
                    if p.exists():
                        p.unlink()
                        _reindex_state.emit(f"   Deleted {fname}")
            else:
                # Incremental: only wipe .index_meta.json so docs_changed() fires
                meta_p = Path(vector_folder) / ".index_meta.json"
                if meta_p.exists():
                    meta_p.unlink()
                    _reindex_state.emit("   Deleted .index_meta.json → forcing change detection", 10)

            # ── Figure out which files actually need indexing ──────────
            if bot.vector_agent:
                state = bot.vector_agent._load_state()
                changed = [
                    fp for fp in all_files
                    if state.get(fp) != bot.vector_agent._file_sig(fp)
                ]
            else:
                changed = all_files

            if not changed:
                _reindex_state.emit("✅ All documents already up-to-date — nothing to reindex.", 100)
                _reindex_state.finish(True, _time.perf_counter() - t0)
                return

            _reindex_state.emit(f"📝 {len(changed)} file(s) need indexing:", 12)
            for fp in changed:
                _reindex_state.emit(f"   • {Path(fp).name}")

            # ── Extract + chunk ────────────────────────────────────────
            _reindex_state.emit("⚙️ Extracting text and chunking…", 15)
            texts, metas = [], []

            for fi, fp in enumerate(changed):
                pct = 15 + int((fi / len(changed)) * 30)
                _reindex_state.emit(f"   [{fi+1}/{len(changed)}] {Path(fp).name}", pct)
                try:
                    extracted = bot.vector_agent._extract_file(fp)
                    for raw_text, meta in extracted:
                        for chunk in bot.vector_agent._chunk(raw_text):
                            clean = bot.vector_agent._clean_text(chunk)
                            if bot.vector_agent._is_low_quality(clean):
                                continue
                            prepared = bot.vector_agent._format_passage(clean)
                            h        = bot.vector_agent._hash(prepared)
                            meta2    = dict(meta)
                            meta2.update({
                                "file_path": fp,
                                "file_name": _os.path.basename(fp),
                                "chunk_hash": h,
                            })
                            texts.append(prepared)
                            metas.append(meta2)
                except Exception as ex:
                    _reindex_state.emit(f"   ⚠️ Error reading {Path(fp).name}: {ex}")
                _reindex_state.done_files = fi + 1

            texts, metas = bot.vector_agent._dedup(texts, metas)
            _reindex_state.total_chunks = len(texts)
            _reindex_state.emit(f"✂️ {len(texts)} unique chunks after dedup", 47)

            if not texts:
                _reindex_state.emit("⚠️ No indexable chunks found after dedup.", 100)
                _reindex_state.finish(False, _time.perf_counter() - t0)
                return

            # ── Embed + add to FAISS ───────────────────────────────────
            _reindex_state.emit(f"🧮 Embedding {len(texts)} chunks (batch size 100)…", 50)
            batch_size = 100
            total_batches = (len(texts) + batch_size - 1) // batch_size

            from langchain_community.vectorstores import FAISS as _FAISS

            if rtype == "full":
                target_vs = None
                for bi in range(0, len(texts), batch_size):
                    batch_n    = bi // batch_size + 1
                    batch_pct  = 50 + int((batch_n / total_batches) * 40)
                    bt = texts[bi:bi + batch_size]
                    bm = metas[bi:bi + batch_size]
                    _reindex_state.emit(
                        f"   Batch {batch_n}/{total_batches} — {len(bt)} chunks", batch_pct
                    )
                    if target_vs is None:
                        target_vs = _FAISS.from_texts(
                            bt, bot.vector_agent.embeddings, metadatas=bm
                        )
                    else:
                        target_vs.add_texts(bt, metadatas=bm)

                # ── Save index + atomic swap ───────────────────────────
                _reindex_state.emit("💾 Saving FAISS index to disk…", 92)
                target_vs.save_local(vector_folder)
                bot.vector_agent.replace_vectorstore(target_vs)
            else:
                for bi in range(0, len(texts), batch_size):
                    batch_n    = bi // batch_size + 1
                    batch_pct  = 50 + int((batch_n / total_batches) * 40)
                    bt = texts[bi:bi + batch_size]
                    bm = metas[bi:bi + batch_size]
                    _reindex_state.emit(
                        f"   Batch {batch_n}/{total_batches} — {len(bt)} chunks", batch_pct
                    )
                    if bot.vector_agent.vectorstore is None:
                        new_vs = _FAISS.from_texts(
                            bt, bot.vector_agent.embeddings, metadatas=bm
                        )
                        bot.vector_agent.replace_vectorstore(new_vs)
                    else:
                        bot.vector_agent.vectorstore.add_texts(bt, metadatas=bm)

                # ── Save index ─────────────────────────────────────────
                _reindex_state.emit("💾 Saving FAISS index to disk…", 92)
                bot.vector_agent.vectorstore.save_local(vector_folder)

            _reindex_state.emit("📌 Updating index state files…", 95)
            new_state = bot.vector_agent._load_state()
            for fp in changed:
                new_state[fp] = bot.vector_agent._file_sig(fp)
            bot.vector_agent._save_state(new_state)

            # Also update pipeline meta so docs_changed() stays quiet
            from pipeline import _docs_signature, _save_meta
            _save_meta(_docs_signature(doc_folder))
            bot.clear_answer_cache()

            elapsed = _time.perf_counter() - t0
            _reindex_state.emit(
                f"✅ Reindex complete — {len(texts)} chunks from {len(changed)} file(s) in {elapsed:.1f}s",
                100,
            )
            logger.info("Admin reindex (%s) complete: %d chunks in %.1fs", rtype, len(texts), elapsed)
            _reindex_state.finish(True, elapsed)

        except Exception as e:
            elapsed = _time.perf_counter() - t0
            _reindex_state.emit(f"❌ Reindex failed: {e}", _reindex_state.progress)
            logger.error("Admin reindex error: %s", e, exc_info=True)
            _reindex_state.finish(False, elapsed)

    threading.Thread(target=_run, daemon=True).start()
    return JSONResponse({"status": "started", "type": rtype})


@app.get("/api/admin/reindex/status")
async def admin_reindex_status(admin_session: str | None = Cookie(default=None), x_admin_key: str | None = Header(default=None)):
    """
    SSE stream of live reindex progress.
    The browser connects here immediately after POSTing /api/admin/reindex
    and receives one event per log line until the sentinel (None) arrives.
    """
    await verify_admin(admin_session, x_admin_key)

    async def _generate():
        import asyncio as _aio
        state = _reindex_state
        # If nothing is running yet, wait up to 3s for the thread to start
        for _ in range(30):
            if state.running or state.finished:
                break
            await _aio.sleep(0.1)

        while True:
            try:
                item = state.log_queue.get(timeout=0.15)
            except _queue.Empty:
                # Keepalive comment — prevents nginx/browser from closing the connection
                yield ": keepalive\n\n"
                if state.finished and state.log_queue.empty():
                    break
                continue

            if item is None:
                # Sentinel — reindex thread finished; send final done event
                yield _sse("reindex_done", {
                    "success":  state.success,
                    "elapsed":  round(state.elapsed_s, 1),
                    "chunks":   state.total_chunks,
                    "files":    state.done_files or state.total_files,
                    "type":     state.reindex_type,
                })
                break

            yield _sse("reindex_log", {
                "msg": item["msg"],
                "pct": item["pct"],
            })

    return StreamingResponse(
        _generate(),
        media_type="text/event-stream",
        headers={
            "Cache-Control":     "no-cache",
            "X-Accel-Buffering": "no",
        },
    )


# ════════════════════════════════════════════════════════════
# Health check
# ════════════════════════════════════════════════════════════

@app.get("/api/health")
async def health():
    """
    Returns bot readiness status.
    Called by chat.html on page load to show/hide the loading overlay.
    """
    try:
        bot = _get_bot()
        return JSONResponse({
            "status": "ready",
            "faq_agent":    bot.faq_agent    is not None,
            "vector_agent": bot.vector_agent is not None,
            "llm_agent":    bot.llm_agent    is not None,
        })
    except Exception as e:
        return JSONResponse({"status": "loading", "error": str(e)}, status_code=503)


# ════════════════════════════════════════════════════════════
# /api/ask — Main SSE streaming endpoint
# ════════════════════════════════════════════════════════════

class AskRequest(BaseModel):
    question:   str
    history:    list  = []   # [{"role": "user"|"assistant", "content": str}]
    session_id: str   = ""


def _sse(event: str, data: dict) -> str:
    """Format a single Server-Sent Event."""
    return f"event: {event}\ndata: {json.dumps(data)}\n\n"


def _determine_confidence(source: str, consistency_passed: str) -> str:
    """Map pipeline output to confidence level string."""
    if "FAQ" in source:
        return "high"
    if consistency_passed == "True":
        return "medium"
    return "low"


async def _stream_answer(request: AskRequest) -> AsyncIterator[str]:
    """
    Core SSE generator.

    SSE event sequence:
      1. pipeline_step  — FAQ check
      2. pipeline_step  — Retrieval (VectorDB or Web)
      3. pipeline_step  — LLM generating  (only on LLM path)
      4. token          — one per LLM token  (only on LLM path)
      5. pipeline_step  — Consistency check  (only on LLM path)
      6. done           — final metadata (source, confidence, links, suggestions)

    For FAQ / Cache hits: steps 1 + done only (instant response).
    """
    bot        = _get_bot()
    question   = (request.question or "").strip()
    session_id = request.session_id or str(uuid.uuid4())
    t_start    = time.perf_counter()

    # ── Rate limiting ─────────────────────────────────────
    if _is_rate_limited(session_id):
        yield _sse("error", {"message": "Too many requests. Please wait a moment before asking again."})
        return

    # ── Input validation ──────────────────────────────────
    recent_qs = [
        m["content"] for m in request.history if m.get("role") == "user"
    ]
    error = validate_input(question, recent_qs)
    if error:
        yield _sse("error", {"message": error})
        return

    # ── Context enrichment ────────────────────────────────
    enriched = enrich_with_context(question, request.history)
    if enriched != question:
        logger.info("Context enriched: '%s' → '%s'", question[:40], enriched[:60])

    app_settings = get_cached_settings()
    agents_enabled = app_settings.get("agents", {})

    # ── Answer Cache (check before any agent) ────────────
    cached = bot.get_cached_answer(enriched)
    if cached:
        logger.info("Cache hit for: '%s'", enriched[:40])
        answer      = cached.get("answer", "")
        source      = cached.get("source", "Cache")
        confidence  = cached.get("confidence", "high")
        suggs       = get_followup_suggestions(question, answer)
        elapsed_ms  = int((time.perf_counter() - t_start) * 1000)
        yield _sse("done", {
            "answer":      answer,
            "source":      source,
            "confidence":  confidence,
            "from_cache":  True,
            "links":       cached.get("links", []),
            "suggestions": suggs,
        })
        query_logger.log(
            question=question, enriched_question=enriched,
            source=source, confidence=confidence,
            from_cache=True, response_time_ms=elapsed_ms,
            session_id=session_id,
        )
        return

    # ── Step 1: FAQ ───────────────────────────────────────
    faq_result = None
    if agents_enabled.get("faq", True):
        yield _sse("pipeline_step", {
            "step": 1, "label": "Checking FAQ database", "status": "active"
        })
        try:
            dbg = await asyncio.to_thread(bot.faq_agent.answer_with_debug, enriched)
            if dbg and int(dbg.get("score", 0) or 0) >= bot.faq_min_score:
                ans = str(dbg.get("answer", "")).strip()
                if ans:
                    faq_result = {
                        "answer": ans,
                        "source": "FAQ Agent",
                        "consistency_passed": "True",
                    }
        except Exception as e:
            logger.warning("FAQ check error: %s", e)

    if faq_result:
        yield _sse("pipeline_step", {
            "step": 1, "label": "FAQ match found ✓", "status": "done", "time": 0.1
        })
        answer   = bot._append_links(enriched, faq_result["answer"], [], "FAQ")
        suggs    = get_followup_suggestions(question, answer)
        elapsed_ms = int((time.perf_counter() - t_start) * 1000)

        yield _sse("done", {
            "answer":      answer,
            "source":      "FAQ Agent",
            "confidence":  "high",
            "from_cache":  False,
            "links":       [],
            "suggestions": suggs,
        })
        query_logger.log(
            question=question, enriched_question=enriched,
            source="FAQ Agent", confidence="high",
            from_cache=False, response_time_ms=elapsed_ms,
            session_id=session_id,
        )
        return

    yield _sse("pipeline_step", {
        "step": 1, "label": "FAQ — no match", "status": "done"
    })

    # ── Conversation history string for LLM context ──────
    # Format last N turns as plain text so LLM understands prior conversation
    _history_lines = []
    for _msg in request.history[-6:]:  # last 3 turns (user+assistant pairs)
        _role = _msg.get("role", "")
        _content = (_msg.get("content") or "").strip()
        if _role and _content:
            _history_lines.append(f"{_role.capitalize()}: {_content}")
    conversation_history_str = "\n".join(_history_lines) if _history_lines else ""

    # ── Step 2: Retrieval ─────────────────────────────────
    order = bot._decide_order(enriched)
    
    # Filter order based on agent toggles
    filtered_order = []
    for name in order:
        if name == "FAQ": continue
        if name == "VECTOR" and agents_enabled.get("vectordb", True):
            filtered_order.append(name)
        elif name == "WEB" and agents_enabled.get("webscraper", True):
            filtered_order.append(name)
            
    if not filtered_order:
        retrieval_label = "Skipping retrieval"
    else:
        retrieval_label = (
            "Searching KIET website"
            if (filtered_order[0] == "WEB")
            else "Searching knowledge base"
        )

    yield _sse("pipeline_step", {
        "step": 2, "label": retrieval_label, "status": "active"
    })

    chunk = None
    chunk_source = None
    for name in filtered_order:
        result = await asyncio.to_thread(bot._run_retriever, name, enriched)
        if result:
            chunk = result
            chunk_source = name
            break

    if not chunk:
        yield _sse("pipeline_step", {
            "step": 2, "label": "No relevant content found", "status": "done"
        })
        fallback = get_smart_fallback(question)
        if fallback:
            fallback_answer = fallback["message"] + "\n\n\U0001f4de Phone: 02136628381\n\U0001f4e7 Email: admissions@kiet.edu.pk | info@kiet.edu.pk"
            links = [{"label": fallback["link_label"], "url": fallback["link_url"]}]
        else:
            fallback_answer = bot._fallback()["answer"]
            links = []
        elapsed_ms = int((time.perf_counter() - t_start) * 1000)
        yield _sse("done", {
            "answer":      fallback_answer,
            "source":      "Fallback",
            "confidence":  "fallback",
            "from_cache":  False,
            "links":       links,
            "suggestions": [],
        })
        query_logger.log(
            question=question, enriched_question=enriched,
            source="Fallback", confidence="fallback",
            from_cache=False, response_time_ms=elapsed_ms,
            session_id=session_id,
        )
        return

    yield _sse("pipeline_step", {
        "step": 2, "label": f"{retrieval_label} ✓", "status": "done"
    })

    # ── Phase 2.1: Chunk relevance gate ──────────────────
    # Before calling the LLM, verify the retrieved chunks are actually
    # relevant to the question. If all chunks score below 35 fuzz ratio,
    # there is no point calling the LLM — it will hallucinate or say
    # NOT_FOUND. Trigger fallback immediately instead.
    from rapidfuzz import fuzz as _fuzz
    _chunk_texts = chunk if isinstance(chunk, list) else [chunk]
    _q_lower = enriched.lower()
    _max_chunk_score = max(
        int(_fuzz.token_set_ratio(_q_lower, (c or "").lower()))
        for c in _chunk_texts
    ) if _chunk_texts else 0

    if _max_chunk_score < 35:
        logger.info(
            "Chunk relevance gate: max_score=%d < 35 for question='%s' — skipping LLM, using fallback",
            _max_chunk_score, enriched[:60],
        )
        yield _sse("pipeline_step", {
            "step": 2, "label": "Content found but not relevant enough", "status": "done"
        })
        fallback = get_smart_fallback(question)
        if fallback:
            _fb_answer = fallback["message"] + "\n\n\U0001f4de Phone: 02136628381\n\U0001f4e7 Email: admissions@kiet.edu.pk | info@kiet.edu.pk"
            _fb_links = [{"label": fallback["link_label"], "url": fallback["link_url"]}]
        else:
            _fb_answer = bot._fallback()["answer"]
            _fb_links = []
        elapsed_ms = int((time.perf_counter() - t_start) * 1000)
        yield _sse("done", {
            "answer":      _fb_answer,
            "source":      "Fallback",
            "confidence":  "fallback",
            "from_cache":  False,
            "links":       _fb_links,
            "suggestions": [],
        })
        query_logger.log(
            question=question, enriched_question=enriched,
            source="Fallback", confidence="fallback",
            from_cache=False, response_time_ms=elapsed_ms,
            session_id=session_id,
        )
        return

    # ── Step 3: LLM Generation ───────────────────────────────────────────────
    # Uses blocking generate() to produce the COMPLETE answer in one shot.
    # generate_stream() was removed — TextIteratorStreamer stops early on CPU.
    # Answer is validated before being sent; bad answers trigger fallback/retry.
    yield _sse("pipeline_step", {
        "step": 3, "label": "Generating answer", "status": "active"
    })

    source_urls = bot._extract_source_urls(chunk)
    clean_chunk = bot._strip_source_lines(chunk)

    # ── Phrases that mean the LLM found nothing useful ───────────────────────
    # Covers: explicit NOT_FOUND sentinels, meta-commentary hallucinations
    # ("no mention in conversation history", "my last update"), and all the
    # common "I don't know" variants the 1B model produces.
    _NOT_AVAILABLE_PHRASES = (
        # Explicit sentinel
        "not_found", "notfound",
        # Context-grounding failures
        "not mentioned in the given context",
        "not mentioned in the context",
        "not mentioned within this conversation",
        "no specific details",
        "not available in the current data",
        "not found in the context",
        "no information available",
        "does not contain information",
        "cannot find this information",
        "not provided in the context",
        "information is not available",
        "i don't have information",
        "i do not have information",
        "no context found",
        "no relevant context",
        "context does not provide",
        "context does not mention",
        "context does not contain",
        "no relevant information",
        "couldn't find relevant",
        "could not find relevant",
        "not present in the context",
        "no data available",
        "no information found",
        "unable to find",
        "not in the provided context",
        "the context doesn't",
        "the context does not",
        "no answer found",
        "cannot answer this",
        "i cannot provide",
        "i'm unable to",
        "not covered in",
        "outside the scope",
        # Meta-commentary hallucinations — model talks about itself/history
        # instead of answering from context (seen in screenshot bug)
        "no specific details about any recent changes were mentioned",
        "this response will be updated",
        "based upon new conversations",
        "as per my last update",
        "previous interaction",
        "conversation history",
        "within this conversation history",
        "my last update",
        "since our previous",
        "please note:",
        "**update:**",
        "i will update",
        "will be updated",
    )

    def _is_bad_answer(text: str, question: str) -> bool:
        """
        Returns True if the answer should be rejected and fallback triggered.

        Three checks:
          1. Empty answer.
          2. Contains a known bad phrase (NOT_FOUND / meta-commentary).
          3. Grounding check — none of the question's meaningful keywords
             appear in the answer. Catches hallucinations that don't match
             any bad phrase but are clearly off-topic (e.g. the model
             talks about 'conversation history' for a grading question).
        """
        if not text:
            return True
        lower = text.lower()

        # Check 1: bad phrases
        if any(p in lower for p in _NOT_AVAILABLE_PHRASES):
            return True

        # Check 2: grounding — at least one meaningful question keyword
        # must appear in the answer
        _stop = {
            "what", "is", "are", "the", "a", "an", "of", "for", "in",
            "at", "by", "with", "this", "that", "how", "does", "do",
            "tell", "me", "about", "give", "show", "explain", "latest",
            "kiet", "university",
        }
        q_keywords = [
            w for w in question.lower().split()
            if w not in _stop and len(w) > 2
        ]
        if q_keywords and not any(kw in lower for kw in q_keywords):
            logger.info(
                "Grounding check failed — no question keyword in answer. "
                "keywords=%s answer_start='%s'",
                q_keywords[:5], text[:80],
            )
            return True

        return False

    # ── Primary LLM call (blocking, complete answer) ─────────────────────────
    try:
        full_answer = await asyncio.get_event_loop().run_in_executor(
            _llm_executor,
            lambda: bot.llm_agent.generate(
                question=enriched,
                context=clean_chunk,
                conversation_history=conversation_history_str,
            ),
        )
        full_answer = (full_answer or "").strip()
    except Exception as e:
        logger.error("LLM generate error: %s", e)
        full_answer = ""

    _llm_found_nothing = _is_bad_answer(full_answer, enriched)

    if _llm_found_nothing:
        logger.info(
            "LLM returned bad/hallucinated answer for source=%s — trying fallback retriever",
            chunk_source,
        )

        # Try the other retriever (VectorDB → WEB or WEB → VectorDB)
        _fallback_source = "WEB" if chunk_source == "VECTOR" else "VECTOR"
        if _fallback_source == "WEB" and not agents_enabled.get("webscraper", True):
            _fallback_source = None
        elif _fallback_source == "VECTOR" and not agents_enabled.get("vectordb", True):
            _fallback_source = None

        yield _sse("pipeline_step", {
            "step": 2,
            "label": f"Trying {'KIET website' if _fallback_source == 'WEB' else 'knowledge base'} instead…",
            "status": "active",
        })

        _fallback_chunk = (
            await asyncio.to_thread(bot._run_retriever, _fallback_source, enriched)
            if _fallback_source else None
        )

        if _fallback_chunk:
            yield _sse("pipeline_step", {
                "step": 2,
                "label": f"{'Website' if _fallback_source == 'WEB' else 'Knowledge base'} — content found ✓",
                "status": "done",
            })

            source_urls  = bot._extract_source_urls(_fallback_chunk)
            clean_chunk  = bot._strip_source_lines(_fallback_chunk)
            chunk_source = _fallback_source

            yield _sse("pipeline_step", {
                "step": 3, "label": "Generating answer (retry)", "status": "active"
            })

            try:
                full_answer = await asyncio.get_event_loop().run_in_executor(
                    _llm_executor,
                    lambda: bot.llm_agent.generate(
                        question=enriched,
                        context=clean_chunk,
                        conversation_history=conversation_history_str,
                    ),
                )
                full_answer = (full_answer or "").strip()
            except Exception as e:
                logger.error("LLM retry generate error: %s", e)
                full_answer = ""

            _retry_failed = _is_bad_answer(full_answer, enriched)

            if _retry_failed:
                logger.info("Retry retriever also yielded no answer — using hard fallback")
                fallback = get_smart_fallback(question)
                if fallback:
                    full_answer = fallback["message"] + "\n\n\U0001f4de Phone: 02136628381\n\U0001f4e7 Email: admissions@kiet.edu.pk | info@kiet.edu.pk"
                    links = [{"label": fallback["link_label"], "url": fallback["link_url"]}]
                else:
                    full_answer = bot._fallback()["answer"]
                    links = []
                elapsed_ms  = int((time.perf_counter() - t_start) * 1000)
                yield _sse("pipeline_step", {
                    "step": 3, "label": "No answer found in any source", "status": "done"
                })
                yield _sse("done", {
                    "answer":      full_answer,
                    "source":      "Fallback",
                    "confidence":  "fallback",
                    "from_cache":  False,
                    "links":       links,
                    "suggestions": [],
                })
                query_logger.log(
                    question=question, enriched_question=enriched,
                    source="Fallback", confidence="fallback",
                    from_cache=False, response_time_ms=elapsed_ms,
                    session_id=session_id,
                )
                return

        else:
            # No chunks from fallback retriever either — hard fallback
            logger.info("Fallback retriever returned no chunks — using hard fallback")
            yield _sse("pipeline_step", {
                "step": 2, "label": "No content found in any source", "status": "done"
            })
            fallback = get_smart_fallback(question)
            if fallback:
                full_answer = fallback["message"] + "\n\n\U0001f4de Phone: 02136628381\n\U0001f4e7 Email: admissions@kiet.edu.pk | info@kiet.edu.pk"
                links = [{"label": fallback["link_label"], "url": fallback["link_url"]}]
            else:
                full_answer = bot._fallback()["answer"]
                links = []
            elapsed_ms  = int((time.perf_counter() - t_start) * 1000)
            yield _sse("done", {
                "answer":      full_answer,
                "source":      "Fallback",
                "confidence":  "fallback",
                "from_cache":  False,
                "links":       links,
                "suggestions": [],
            })
            query_logger.log(
                question=question, enriched_question=enriched,
                source="Fallback", confidence="fallback",
                from_cache=False, response_time_ms=elapsed_ms,
                session_id=session_id,
            )
            return

    yield _sse("pipeline_step", {
        "step": 3, "label": "Answer generated ✓", "status": "done"
    })

    # ── Step 4: Consistency check ─────────────────────────
    if agents_enabled.get("consistency", True):
        yield _sse("pipeline_step", {
            "step": 4, "label": "Consistency check", "status": "active"
        })

        chunk_text = "\n\n".join(clean_chunk) if isinstance(clean_chunk, list) else clean_chunk
        final_answer, passed, _ = await asyncio.to_thread(
            bot.consistency_agent.check_and_fix,
            question=enriched,
            answer=full_answer,
            chunk=chunk_text,
        )

        yield _sse("pipeline_step", {
            "step": 4,
            "label": "Consistency check ✓" if passed else "Consistency — failed, using fallback",
            "status": "done",
        })
    else:
        yield _sse("pipeline_step", {
            "step": 4,
            "label": "Consistency check — skipped (disabled)",
            "status": "done",
        })
        final_answer, passed = full_answer, True

    # ── CRITICAL: if consistency failed, NEVER show the answer ───────────────
    # passed=False means the checker exhausted all retries and could not produce
    # a grounded answer. Showing the failed answer would be showing a hallucination.
    if not passed:
        logger.warning(
            "Consistency check failed after all retries for question='%s' — returning fallback.",
            enriched[:60],
        )
        fallback = get_smart_fallback(question)
        if fallback:
            fallback_answer = fallback["message"] + "\n\n\U0001f4de Phone: 02136628381\n\U0001f4e7 Email: admissions@kiet.edu.pk | info@kiet.edu.pk"
            links = [{"label": fallback["link_label"], "url": fallback["link_url"]}]
        else:
            fallback_answer = bot._fallback()["answer"]
            links = []
        elapsed_ms = int((time.perf_counter() - t_start) * 1000)
        yield _sse("done", {
            "answer":      fallback_answer,
            "source":      "Fallback",
            "confidence":  "fallback",
            "from_cache":  False,
            "links":       links,
            "suggestions": [],
        })
        query_logger.log(
            question=question, enriched_question=enriched,
            source="Fallback", confidence="fallback",
            from_cache=False, response_time_ms=elapsed_ms,
            session_id=session_id,
        )
        return

    # ── Step 5: Summarize + links ─────────────────────────
    summarized = await asyncio.to_thread(bot.summarizing_agent.summarize, final_answer)
    summarized = bot._append_links(enriched, summarized, source_urls, chunk_source)

    # Only auto-store to FAQ when:
    # 1. Consistency check passed (answer is grounded)
    # 2. Answer has enough substance (>20 words)
    # 3. Answer does not contain any "not available" / NOT_FOUND phrases
    _answer_lower_check = summarized.lower()
    _is_substantive = len(summarized.split()) > 20
    _is_grounded = passed
    _is_not_fallback_phrase = not any(p in _answer_lower_check for p in (
        "not_found", "not available", "not mentioned", "no information",
        "cannot find", "unable to find", "outside the scope",
    ))
    if _is_grounded and _is_substantive and _is_not_fallback_phrase:
        # FIX: pass original question (not enriched) so future FAQ lookups succeed
        bot._store_to_faq(question, summarized)

    confidence = _determine_confidence(
        f"{chunk_source} Agent", str(passed)
    )
    suggs      = get_followup_suggestions(question, summarized)
    elapsed_ms = int((time.perf_counter() - t_start) * 1000)

    # ── Build links list for frontend ────────────────────
    links = []
    for url in source_urls[:2]:
        if url.startswith("http"):
            links.append({"label": url, "url": url})
    if not links:
        for label, url in bot._get_fallback_links(enriched):
            links.append({"label": label, "url": url})

    if chunk_source == "WEB":
        final_source = "Web → LLM"
    elif chunk_source == "VECTOR":
        final_source = "VectorDB → LLM"
    else:
        final_source = f"{chunk_source} → LLM"

    # ── Write to answer cache (only on success) ─────────
    _cache_payload = {
        "answer":     summarized,
        "source":     final_source,
        "confidence": confidence,
        "links":      links,
    }
    bot.set_cached_answer(enriched, _cache_payload)

    yield _sse("done", {
        "answer":      summarized,
        "source":      final_source,
        "confidence":  confidence,
        "from_cache":  False,
        "links":       links,
        "suggestions": suggs,
    })

    query_logger.log(
        question=question, enriched_question=enriched,
        source=final_source, confidence=confidence,
        from_cache=False, response_time_ms=elapsed_ms,
        session_id=session_id,
    )


@app.post("/api/ask")
async def ask(request: AskRequest):
    """
    Main chat endpoint. Returns a Server-Sent Events stream.

    The browser connects with EventSource / fetch + ReadableStream,
    receives pipeline_step, token, and done events in real time.
    """
    return StreamingResponse(
        _stream_answer(request),
        media_type="text/event-stream",
        headers={
            "Cache-Control":     "no-cache",
            "X-Accel-Buffering": "no",   # disables nginx buffering
        },
    )