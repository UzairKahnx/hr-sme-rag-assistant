"""Banned-word screening for both the question and the generated answer."""

from __future__ import annotations

import re

from .config import BANNED_WORDS_FILE

_cached_words: list[str] | None = None


def banned_words() -> list[str]:
    global _cached_words
    if _cached_words is None:
        words = []
        if BANNED_WORDS_FILE.exists():
            for line in BANNED_WORDS_FILE.read_text(encoding="utf-8").splitlines():
                term = line.strip()
                if term and not term.startswith("#"):
                    words.append(term)
        _cached_words = words
    return _cached_words


def find_banned(text: str) -> list[str]:
    """Case-insensitive whole-word / whole-phrase matches.

    Matching on word boundaries prevents harmless words such as "hacker" from
    being caught twice by the shorter term "hack".
    """
    found = []
    lowered = text.lower()
    for term in banned_words():
        pattern = r"(?<!\w)" + re.escape(term.lower()) + r"(?!\w)"
        if re.search(pattern, lowered):
            found.append(term)
    return found


REFUSAL = (
    "I'm sorry, but I can't help with that. Your question or the generated answer "
    "contains a restricted term, so no answer was produced. Please rephrase without "
    "that term and try again."
)


def screen(question: str, answer: str = "") -> tuple[str, str]:
    """Return (effective_answer, status_message).

    The question is always checked first. The answer is checked only after it
    has been generated, so a prohibited answer is never shown to the user.
    """
    in_question = find_banned(question)
    if in_question:
        return REFUSAL, "Blocked: restricted term(s) in the question. No retrieval or LLM call was made."

    in_answer = find_banned(answer)
    if in_answer:
        return REFUSAL, "Blocked: restricted term(s) in the generated answer. The answer was withheld."

    return answer, ""  # status is filled by the pipeline with the LLM mode
