from __future__ import annotations

import logging
import re
from typing import Optional, Tuple

from rapidfuzz import fuzz

logger = logging.getLogger("eduassist.consistency_check")

# =========================
# Prompts
# All use plain-text style (no chat tags).
# Key fix: SELF_VERIFY_PROMPT uses {context} (not {chunk}) to match
#          the format() call in _llm_self_verify().
# =========================

SELF_VERIFY_PROMPT = """You are a Grounding Verification Agent for a university RAG chatbot.

You are given:

1. Retrieved Context (the ONLY source of truth)
2. Student Question
3. Generated Answer

Your task is to verify whether the Generated Answer is fully supported by the Retrieved Context.

Verification Rules:

- Every factual claim in the answer must be directly supported by the Context.
- Paraphrasing is allowed if the meaning is preserved.
- Do NOT allow assumptions, guesses, or knowledge beyond the Context.
- Do NOT allow invented facts, dates, names, policies, fees, procedures, or contacts.
- Do NOT allow contradictions with the Context.
- Ignore writing style and grammar.

Decision Rules:

SUPPORTED — All factual claims are supported by the Context.
PARTIAL   — Some claims are supported, but information is missing or uncertain.
UNSUPPORTED — Any factual claim is NOT supported by the Context, OR a contradiction exists.

Return ONLY one of:

SUPPORTED
PARTIAL
UNSUPPORTED

Retrieved Context:
{context}

Student Question:
{question}

Generated Answer:
{answer}

Verdict:
"""


REGENERATE_PROMPT = """You are EDU Assist, an AI assistant for KIET University.

Your task is to answer student queries using ONLY the information available in the retrieved context.

Instructions:

1. Carefully analyze the retrieved context before answering.
2. Use only facts explicitly mentioned in the context.
3. If multiple pieces of context are relevant, combine them into one clear answer.
4. Use conversation history when needed to understand follow-up questions.
5. Do NOT make assumptions or generate information not present in the context.
6. Keep answers concise, professional, and student-friendly.
7. If the context partially answers the question, provide the available information and clearly mention any missing details.
8. If no relevant information exists in the context, return EXACTLY:

I'm sorry, I couldn't find information on that.

📞 Phone: 02136628381
📧 Email: admissions@kiet.edu.pk | info@kiet.edu.pk

Retrieved Context:
{context}

Conversation History:
{history}

Student Question:
{question}

Answer:"""


class ConsistencyCheckAgent:
    """
    Checks generated answers for hallucinations using:
    1. Keyword overlap check (fast, no LLM call)
    2. LLM self-verify prompt (optional deep check)

    Retries up to max_retries times if hallucination detected.

    Fixes applied vs previous version:
    - SELF_VERIFY_PROMPT now uses {context} — matches _llm_self_verify format() call
    - REGENERATE_PROMPT includes {history} placeholder — no more KeyError on format()
    - _llm_self_verify passes context= not chunk= to format()
    - Overlap threshold lowered to 0.35 — reduces false-positive rejections of short but correct answers (reranker now handles precision upstream)
    - Verdict extraction handles SUPPORTED/PARTIAL/UNSUPPORTED (not PASS/FAIL)
    """

    NOT_AVAILABLE_PHRASE = "the information is not available in the current data"
    NOT_FOUND_SENTINEL   = "not_found"

    def __init__(
        self,
        llm_agent,
        *,
        max_retries: int = 1,
        keyword_overlap_threshold: float = 0.35,   # lowered from 0.50 — reranker handles precision
        enable_llm_verify: bool = False,            # disabled by default on 1B CPU model
        debug: bool = False,
    ):
        self.llm = llm_agent
        self.max_retries = max_retries
        self.keyword_overlap_threshold = keyword_overlap_threshold
        self.enable_llm_verify = enable_llm_verify
        self.debug = debug

    # =========================
    # Public Entry Point
    # =========================

    def check_and_fix(
        self,
        question: str,
        answer: str,
        chunk: str,
    ) -> Tuple[str, bool, int]:
        """
        Returns:
            (final_answer, passed, attempts_used)

        passed=False → caller MUST use fallback, MUST NOT display this answer.
        """
        answer = (answer or "").strip()
        chunk = (chunk or "").strip()

        # NOT_FOUND sentinel — trigger fallback immediately
        if answer.strip().upper() == "NOT_FOUND" or self.NOT_FOUND_SENTINEL in answer.lower():
            if self.debug:
                logger.debug("Answer is NOT_FOUND sentinel — returning False.")
            return answer, False, 0

        # Legacy "not available" phrase — fallback
        if self.NOT_AVAILABLE_PHRASE in answer.lower():
            if self.debug:
                logger.debug("Answer is not-available phrase — returning False.")
            return answer, False, 0

        # Self-referential hallucination patterns
        _SELF_REF_PHRASES = (
            "conversation history",
            "previous interaction",
            "my last update",
            "as per my last",
            "as per my previous",
            "our previous interaction",
            "no specific details about any recent changes were mentioned",
            "this response will be updated",
            "based upon new conversations",
            "since our previous",
            "within this conversation",
            "mentioned within this",
            "no mention of updates since",
            "**update:**",
            "please note:",
        )
        answer_lower = answer.lower()
        for phrase in _SELF_REF_PHRASES:
            if phrase in answer_lower:
                if self.debug:
                    logger.debug("Self-referential hallucination ('%s') — fallback.", phrase)
                return answer, False, 0

        attempt = 0
        while attempt <= self.max_retries:
            passed, reason = self._check(answer, chunk)

            if self.debug:
                logger.debug("attempt=%d passed=%s reason=%s", attempt, passed, reason)

            if passed:
                return answer, True, attempt

            attempt += 1
            if attempt > self.max_retries:
                break

            if self.debug:
                logger.debug("Regenerating attempt %d (reason=%s)...", attempt, reason)

            new_answer = self._regenerate(question, chunk)
            if not new_answer:
                break
            answer = new_answer

        if self.debug:
            logger.debug("All retries exhausted.")

        return answer, False, attempt

    # =========================
    # Check Logic
    # =========================

    def _check(self, answer: str, chunk: str) -> Tuple[bool, str]:
        # Step 1: Fast keyword overlap
        overlap_ok, overlap_reason = self._keyword_overlap_check(answer, chunk)
        if not overlap_ok:
            return False, overlap_reason

        # Step 2: LLM self-verify (optional — disabled by default on 1B CPU)
        if self.enable_llm_verify:
            llm_ok, llm_reason = self._llm_self_verify(answer, chunk)
            if not llm_ok:
                return False, llm_reason

        return True, "ok"

    _STOP_WORDS = {
        "what", "is", "are", "was", "were", "the", "a", "an", "tell", "me",
        "about", "how", "many", "does", "do", "kiet", "university", "please",
        "can", "you", "i", "want", "know", "give", "show", "explain",
        "describe", "list", "find", "get", "any", "all", "some", "its",
        "their", "there", "which", "who", "when", "where", "will", "would",
        "could", "should", "have", "has", "had", "and", "or", "of", "for",
        "in", "at", "by", "with", "this", "that", "my", "your", "our",
        "also", "more", "from", "not", "but", "to", "on", "out", "of",
    }

    def _keyword_overlap_check(self, answer: str, chunk: str) -> Tuple[bool, str]:
        ans_clean = " ".join([t for t in self._normalize(answer).split() if t not in self._STOP_WORDS])
        chk_clean = " ".join([t for t in self._normalize(chunk).split() if t not in self._STOP_WORDS])

        score = fuzz.token_set_ratio(ans_clean, chk_clean)
        threshold = int(self.keyword_overlap_threshold * 100)

        if self.debug:
            logger.debug("keyword_overlap score=%d threshold=%d", score, threshold)

        if score < threshold:
            return False, f"keyword_overlap_low (score={score}, threshold={threshold})"

        return True, f"keyword_overlap_ok (score={score})"

    def _llm_self_verify(self, answer: str, chunk: str) -> Tuple[bool, str]:
        """
        FIX: uses {context} key in format() — matches SELF_VERIFY_PROMPT template.
        Previous version passed chunk= which caused a KeyError silently caught,
        making this function always return True (never actually verified anything).
        """
        try:
            prompt = SELF_VERIFY_PROMPT.format(
                context=chunk[:1500],       # ← was: chunk=chunk[:1500] — WRONG KEY
                question="(see answer)",    # question not available here; context is primary
                answer=answer[:800],
            )
            raw = self.llm._generate(prompt)
            verdict = self._extract_verdict(raw)

            if self.debug:
                logger.debug("LLM verdict raw='%s' parsed='%s'", raw[:80], verdict)

            if verdict == "SUPPORTED":
                return True, "llm_verified"
            elif verdict == "PARTIAL":
                # Partial support — accept but note
                return True, "llm_partial"
            else:
                return False, f"llm_verdict={verdict}"

        except Exception as e:
            if self.debug:
                logger.debug("LLM self-verify error: %s", e)
            # On error, fail open (don't block valid answers)
            return True, "llm_verify_skipped"

    def _extract_verdict(self, raw: str) -> str:
        upper = (raw or "").upper().strip()
        # Check most specific first
        if "UNSUPPORTED" in upper:
            return "UNSUPPORTED"
        if "PARTIAL" in upper:
            return "PARTIAL"
        if "SUPPORTED" in upper:
            return "SUPPORTED"
        return "UNKNOWN"

    # =========================
    # Regeneration
    # =========================

    def _regenerate(self, question: str, chunk: str) -> Optional[str]:
        """
        FIX: REGENERATE_PROMPT now includes {history} — prevents KeyError.
        """
        try:
            prompt = REGENERATE_PROMPT.format(
                question=question,
                context=chunk[:2000],
                history="(no prior conversation)",   # ← was missing, caused KeyError
            )
            return self.llm._generate(prompt)
        except Exception as e:
            if self.debug:
                logger.debug("Regeneration error: %s", e)
            return None

    # =========================
    # Utils
    # =========================

    _space_re = re.compile(r"\s+")

    def _normalize(self, text: str) -> str:
        text = (text or "").lower().strip()
        text = re.sub(r"[^\w\s]", " ", text)
        return self._space_re.sub(" ", text).strip()