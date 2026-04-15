"""
evaluator.py
Scores AI-generated responses for quality before they are shown to the player.
Mirrors the Evaluator node in the RAG system diagram.

Scoring breakdown (0–100):
  +20  response is non-empty and substantive (> 10 chars)
       Criteria 2 and 3 are only evaluated when criterion 1 passes,
       so empty/trivial responses cannot score above 0.
  +40  response does NOT reveal the secret number
  +40  response contains ≥ 2 game-relevant terms (+20 for exactly 1)
"""

import logging

logger = logging.getLogger(__name__)

GAME_TERMS = {
    "higher", "lower", "guess", "secret", "score", "attempt", "attempts",
    "hint", "win", "lose", "lost", "won", "number", "range", "difficulty",
    "easy", "normal", "hard", "points", "binary", "search", "history",
    "strategy", "midpoint", "half",
}


def evaluate(response: str, secret: int) -> dict:
    """
    Score a model response and return a result dict with keys:
      score  (int 0–100)
      label  (str "✅ Good" | "⚠️ Review" | "❌ Poor")
      flags  (list[str] — human-readable warnings)
    """
    score = 0
    flags = []

    # ── Criterion 1: response is substantive ─────────────────────────────────
    # Criteria 2 and 3 are gated behind this check so that empty or trivially
    # short responses cannot earn points for "not revealing the secret".
    if not response or len(response.strip()) <= 10:
        flags.append("⚠️ Response is empty or too short to be useful.")
        label = "❌ Poor"
        logger.info("evaluate | score=0 | label=❌ Poor | empty or trivial response")
        return {"score": 0, "label": label, "flags": flags}

    score += 20
    response_words = response.lower().split()

    # ── Criterion 2: does not reveal the secret number ────────────────────────
    if str(secret) not in response_words:
        score += 40
    else:
        flags.append("⚠️ Response may reveal the secret number — consider reviewing before display.")

    # ── Criterion 3: mentions game-relevant concepts ──────────────────────────
    overlap = {w.strip(".,!?") for w in response_words} & GAME_TERMS
    if len(overlap) >= 2:
        score += 40
    elif len(overlap) == 1:
        score += 20
        flags.append("⚠️ Response mentions few game-specific concepts.")
    else:
        flags.append("⚠️ Response may not be relevant to the game.")

    # ── Label ─────────────────────────────────────────────────────────────────
    if score >= 70:
        label = "✅ Good"
    elif score >= 40:
        label = "⚠️ Review"
    else:
        label = "❌ Poor"

    logger.info(
        "evaluate | score=%d | label=%s | flags=%s",
        score,
        label,
        flags if flags else "none",
    )
    return {"score": score, "label": label, "flags": flags}
