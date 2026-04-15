"""
agent.py
LLM agent that generates hints and debug answers using retrieved context.
Requires ANTHROPIC_API_KEY to be set in the environment.
"""

import logging
import os
import anthropic

logger = logging.getLogger(__name__)


def get_hint(query: str, retrieved_docs: list[str], game_state: dict) -> str:
    """
    Call Claude with the retrieved context + current game state to produce
    a concise, helpful response. The secret number is intentionally excluded
    from game_state so the model cannot reveal it.

    Args:
        query:          The player's or developer's question.
        retrieved_docs: Top-k documents from the retriever.
        game_state:     Safe subset of session state (no secret).

    Returns:
        A short string response from the model.
    """
    api_key = os.environ.get("ANTHROPIC_API_KEY")
    if not api_key:
        logger.error("get_hint called but ANTHROPIC_API_KEY is not set.")
        return "ANTHROPIC_API_KEY is not set. Add it to your environment to enable AI hints."

    context = (
        "\n\n".join(f"• {doc}" for doc in retrieved_docs)
        if retrieved_docs
        else "No relevant documents found."
    )

    state_summary = (
        f"Difficulty: {game_state.get('difficulty')} | "
        f"Attempts used: {game_state.get('attempts')} | "
        f"Attempts remaining: {game_state.get('attempts_left')} | "
        f"Score: {game_state.get('score')} | "
        f"Guess history: {game_state.get('history')}"
    )

    prompt = f"""You are a helpful assistant for a number-guessing game called Glitchy Guesser.
Answer the player's question using ONLY the context provided below.
Do NOT reveal or guess the secret number. Keep your answer to 2–3 sentences.

--- Retrieved context ---
{context}

--- Current game state ---
{state_summary}

--- Player question ---
{query}"""

    logger.info(
        "get_hint | query=%r | retrieved_docs=%d | difficulty=%s",
        query,
        len(retrieved_docs),
        game_state.get("difficulty"),
    )

    try:
        client = anthropic.Anthropic(api_key=api_key)
        response = client.messages.create(
            model="claude-haiku-4-5-20251001",
            max_tokens=200,
            messages=[{"role": "user", "content": prompt}],
        )
        result = response.content[0].text
        logger.info("get_hint | response_length=%d chars", len(result))
        return result
    except anthropic.AuthenticationError:
        logger.error("get_hint | AuthenticationError — check your ANTHROPIC_API_KEY.")
        return "Authentication failed. Check that your ANTHROPIC_API_KEY is valid."
    except anthropic.RateLimitError:
        logger.warning("get_hint | RateLimitError — API quota exceeded.")
        return "The AI is temporarily unavailable (rate limit). Please try again shortly."
    except Exception as exc:
        logger.exception("get_hint | Unexpected error: %s", exc)
        return f"The AI assistant encountered an error: {exc}"
