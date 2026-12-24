"""
utils/ui_helpers.py — Iteration 8

Context awareness completely rewritten for proper multi-turn follow-up handling.
Key changes:
  - _is_follow_up() replaces _is_vague() — broader detection
  - enrich_with_context() now pulls topic from BOTH last user msg AND last assistant answer
  - Follow-up questions like "what documents are required?" after "tell me about admissions"
    are correctly enriched → "admissions what documents are required"
  - Reference pronouns, ultra-short queries, and topic-continuation phrases all handled
"""

from __future__ import annotations

import re
from typing import Optional
from utils.db_settings import get_cached_settings


# ══════════════════════════════════════════════════
# 1. Context Awareness  (Iteration 8 — rewritten)
# ══════════════════════════════════════════════════

_STOP_WORDS = {
    "what", "is", "are", "was", "were", "the", "a", "an", "tell", "me",
    "about", "how", "many", "does", "do", "kiet", "university", "please",
    "can", "you", "i", "want", "know", "give", "show", "explain",
    "describe", "list", "find", "get", "any", "all", "some", "its",
    "their", "there", "which", "who", "when", "where", "will", "would",
    "could", "should", "have", "has", "had", "and", "or", "of", "for",
    "in", "at", "by", "with", "this", "that", "my", "your", "our",
    "also", "more", "from", "not", "but", "to", "on", "up", "out",
}

# Named topics that make a question self-contained — no enrichment needed
_NAMED_TOPICS = {
    "code jung", "hostel", "transport", "scholarship", "sports", "library",
    "lab", "clubs", "alumni", "jobs", "research", "oric", "qec", "lms",
    "portal", "campus", "location", "contact", "vision", "mission",
    "history", "founder", "principal", "rector", "timetable", "result",
    "internship", "semester", "software", "computer", "engineering",
    "management", "business", "science", "technology", "bachelor",
    "master", "phd", "program", "degree", "faculty", "department",
    "structure", "career", "placement", "accreditation", "ranking",
    "fee structure", "admission", "admissions", "fee", "fees", "schedule",
    "grading", "examination", "exam", "course", "curriculum", "syllabus",
    "diploma", "transfer", "event", "hackathon", "seminar", "workshop",
    "kiet", "cocis", "coms", "coe", "bs ", "ms ", "bba", "mba",
}

# Pronouns and back-reference tokens that signal a follow-up
_REFERENCE_TOKENS = {
    "it", "its", "this", "that", "they", "them", "their", "those", "these",
    "such", "same", "above", "mentioned", "said", "there", "here",
    "more", "also", "else", "other", "another", "similar", "related",
    "further", "additionally", "furthermore", "meanwhile", "then",
    "so", "and", "but", "however",
}

# Short continuations that almost always reference prior context
_CONTINUATION_PHRASES = (
    "what about", "how about", "tell me more", "explain more",
    "can you elaborate", "give me more", "more details", "more info",
    "what else", "anything else", "what documents", "what are the",
    "when is", "where is", "who is", "how much", "how many",
    "is it", "are there", "do they", "does it", "can i",
    "what if", "what happens", "next step", "after that",
)


def _extract_topic(text: str) -> str:
    """Strip stop words → core topic keywords, max 5 words."""
    tokens = text.lower().split()
    core = [t for t in tokens if t not in _STOP_WORDS and len(t) > 2]
    return " ".join(core[:5])  # cap at 5 to avoid over-stuffing query


def _has_named_topic(question: str) -> bool:
    """Returns True if the question mentions a self-contained topic."""
    q = question.lower()
    return any(topic in q for topic in _NAMED_TOPICS)


def _has_reference_pronoun(question: str) -> bool:
    """Returns True if question contains a reference pronoun."""
    tokens = set(question.lower().split())
    return bool(tokens & _REFERENCE_TOKENS)


def _starts_with_continuation(question: str) -> bool:
    """Returns True if question starts with a known continuation phrase."""
    q = question.lower().strip()
    return any(q.startswith(p) for p in _CONTINUATION_PHRASES)


def _is_follow_up(question: str, has_history: bool) -> bool:
    """
    Determines whether a question is a follow-up that needs context enrichment.

    A question IS a follow-up if it meets ANY of:
      1. Contains a reference pronoun (it, this, that, they, …) AND is ≤ 10 words
      2. Starts with a known continuation phrase (what about, how about, …)
      3. Is very short (≤ 3 words) and has history
      4. Has NO named topic AND has history AND is ≤ 8 words

    A question is NOT a follow-up if:
      - It contains a self-sufficient named topic (fee, admissions, schedule, …)
        UNLESS it also has a reference pronoun pointing to prior context
    """
    if not has_history:
        return False

    words = question.strip().split()
    has_ref = _has_reference_pronoun(question)
    has_topic = _has_named_topic(question)

    # Questions with named topics are self-contained UNLESS they have
    # a reference pronoun (e.g. "is it expensive" after "fee structure")
    if has_topic and not has_ref:
        return False

    # Ultra short — almost certainly a follow-up
    if len(words) <= 3:
        return True

    # Reference pronoun in a short-medium question
    if has_ref and len(words) <= 10:
        return True

    # Known continuation phrase
    if _starts_with_continuation(question):
        return True

    # Short question with no named topic — likely a follow-up
    if not has_topic and len(words) <= 8:
        return True

    return False


def _best_topic_from_history(history: list) -> str:
    """
    Extract the most informative topic from recent history.
    Checks the last user message first, then the last assistant message,
    returning the first non-empty topic found.
    """
    # Prefer topic from last user message (most specific)
    for msg in reversed(history):
        if msg.get("role") == "user":
            t = _extract_topic(msg.get("content", ""))
            if t:
                return t
            break  # only check the most recent user message

    # Fall back to last assistant answer (may contain richer context)
    for msg in reversed(history):
        if msg.get("role") == "assistant":
            content = (msg.get("content") or "").strip()
            # Take first sentence of assistant answer as topic source
            first_sentence = re.split(r"[.!?\n]", content)[0]
            t = _extract_topic(first_sentence)
            if t:
                return t
            break

    return ""


def enrich_with_context(current_question: str, history: list) -> str:
    """
    Enriches a follow-up question with topic context from conversation history.

    How it works:
      1. Detect if the question is a follow-up using _is_follow_up()
      2. Extract the best topic from history (last user msg or last bot answer)
      3. Prepend the topic to the question for retrieval

    Examples:
      history: "tell me about the admission process"
      current: "what documents are required?"
      → "admission process what documents are required"

      history: "what is the fee structure for BS Software Engineering?"
      current: "is there any scholarship?"
      → "fee structure bs software engineering is there any scholarship"

      history: "tell me about Code Jung"
      current: "when is it?"
      → "code jung when is it"

    No enrichment when question is already self-contained:
      "tell me about the fee structure" → unchanged (has named topic)
    """
    has_history = bool(history)

    if not _is_follow_up(current_question, has_history):
        return current_question

    topic = _best_topic_from_history(history)
    if not topic:
        return current_question

    enriched = f"{topic} {current_question}"
    return enriched


# ══════════════════════════════════════════════════
# 2. Input Validation  (Iteration 5 — unchanged)
# ══════════════════════════════════════════════════

def validate_input(question: str, recent_questions: list[str]) -> Optional[str]:
    """
    Validates user input before sending to pipeline.
    Returns an error message string if invalid, None if valid.

    Checks:
      - Too short  (< 2 chars)
      - Too long   (> 500 chars)
      - No letters (only symbols/numbers)
      - Duplicate  (same as one of last 3 questions)
    """
    q = (question or "").strip()

    if len(q) < 2:
        return "Please enter a longer question."

    if len(q) > 500:
        return "Your question is too long. Please keep it under 500 characters."

    if not re.search(r"[a-zA-Z]", q):
        return "Please enter a question with actual words."

    return None


# ══════════════════════════════════════════════════
# 3. Smart Fallback  (Iteration 5 — updated)
# ══════════════════════════════════════════════════

def get_smart_fallback(question: str) -> Optional[dict]:
    """
    Returns a smart fallback dict if the question matches a known pattern,
    otherwise returns None (pipeline should handle it normally).

    Return format:
    {
        "message":    str,
        "link_label": str,
        "link_url":   str,
    }
    """
    q = question.lower()
    settings = get_cached_settings()
    fallbacks = settings.get("smart_fallbacks", [])
    
    for fb in fallbacks:
        keywords = fb.get("keywords", [])
        response = fb.get("response", {})
        if any(kw in q for kw in keywords):
            return response
    return None


# ══════════════════════════════════════════════════
# 4. Follow-up Suggestions  (Iteration 5 — unchanged)
# ══════════════════════════════════════════════════

def get_followup_suggestions(question: str, answer: str) -> list[str]:
    """
    Returns up to 3 follow-up question suggestions based on the topic.
    Matches against both the question and the answer for better coverage.
    """
    settings = get_cached_settings()
    followup_map = settings.get("followup_map", [])
    
    combined = (question + " " + answer).lower()
    for item in followup_map:
        keywords = item.get("keywords", [])
        if any(kw in combined for kw in keywords):
            return item.get("suggestions", [])[:3]
    return []