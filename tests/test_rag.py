"""
tests/test_rag.py

Automated reliability tests for the RAG pipeline.
Each component — retriever, evaluator, agent — is tested independently
so a failure pinpoints exactly which part broke.
"""

import os
import pytest
from unittest.mock import patch, MagicMock

# ── Shared fixtures ───────────────────────────────────────────────────────────

SAMPLE_DOCS = [
    {
        "content": "Use binary search to guess efficiently. Start at the midpoint of the range.",
        "category": "hints",
    },
    {
        "content": (
            "Bug: secret number changes on every button click. "
            "Root cause: Streamlit reruns and random.randint is called outside session_state."
        ),
        "category": "bug_patterns",
    },
    {
        "content": "Scoring: winning gives max(10, 100 - 10 * attempt_number) points.",
        "category": "game_rules",
    },
]

GAME_STATE = {
    "difficulty": "Normal",
    "attempts": 2,
    "attempts_left": 6,
    "score": 0,
    "history": [50, 75],
}


# ── Retriever ─────────────────────────────────────────────────────────────────

class TestRetriever:
    """Retriever returns the most relevant documents for a query."""

    @patch("rag.retriever.load_db", return_value=SAMPLE_DOCS)
    def test_relevant_query_returns_matching_doc(self, _mock):
        from rag.retriever import retrieve

        results = retrieve("binary search hint strategy")

        assert len(results) > 0
        assert any("binary search" in r for r in results)

    @patch("rag.retriever.load_db", return_value=SAMPLE_DOCS)
    def test_n_results_limit_is_respected(self, _mock):
        from rag.retriever import retrieve

        results = retrieve("score attempt game", n_results=2)

        assert len(results) <= 2

    @patch("rag.retriever.load_db", return_value=[])
    def test_empty_knowledge_base_returns_empty_list(self, _mock):
        from rag.retriever import retrieve

        results = retrieve("anything at all")

        assert results == []

    @patch("rag.retriever.load_db", return_value=SAMPLE_DOCS)
    def test_bug_query_retrieves_bug_doc(self, _mock):
        from rag.retriever import retrieve

        results = retrieve("why does the secret number keep changing")

        assert len(results) > 0
        assert any("secret" in r.lower() or "rerun" in r.lower() for r in results)


# ── Evaluator ─────────────────────────────────────────────────────────────────

class TestEvaluator:
    """Evaluator reliably scores response quality."""

    def test_good_response_scores_70_or_higher(self):
        from rag.evaluator import evaluate

        response = (
            "Try using binary search: guess the midpoint of your remaining range. "
            "If told Too High, shift lower; if Too Low, shift higher."
        )
        result = evaluate(response, secret=42)

        assert result["score"] >= 70
        assert result["label"] == "✅ Good"

    def test_response_revealing_secret_is_penalised(self):
        from rag.evaluator import evaluate

        response = "The secret number is 42, so just guess 42 to win."
        result = evaluate(response, secret=42)

        assert result["score"] <= 60
        assert any("secret" in flag.lower() for flag in result["flags"])

    def test_empty_response_scores_zero(self):
        from rag.evaluator import evaluate

        result = evaluate("", secret=42)

        assert result["score"] == 0
        assert result["label"] == "❌ Poor"

    def test_short_irrelevant_response_scores_poorly(self):
        from rag.evaluator import evaluate

        result = evaluate("I don't know.", secret=42)

        assert result["score"] < 70

    def test_label_boundaries_are_correct(self):
        from rag.evaluator import evaluate

        # score ≥ 70 → Good
        good = evaluate("Try guessing higher to narrow down the range.", secret=99)
        assert good["label"] == "✅ Good"

        # empty → Poor (score 0)
        poor = evaluate("", secret=99)
        assert poor["label"] == "❌ Poor"

    def test_result_always_has_required_keys(self):
        from rag.evaluator import evaluate

        result = evaluate("some response text about the game score.", secret=7)

        assert "score" in result
        assert "label" in result
        assert "flags" in result
        assert isinstance(result["score"], int)
        assert isinstance(result["flags"], list)


# ── Agent ─────────────────────────────────────────────────────────────────────

class TestAgent:
    """Agent returns a usable response; network calls are mocked."""

    def test_missing_api_key_returns_error_message(self, monkeypatch):
        monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
        from rag.agent import get_hint

        response = get_hint("how do I win?", [], GAME_STATE)

        assert "ANTHROPIC_API_KEY" in response

    def test_api_response_is_returned_verbatim(self, monkeypatch):
        monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")

        mock_content = MagicMock()
        mock_content.text = "Try guessing the midpoint of your current range."
        mock_response = MagicMock()
        mock_response.content = [mock_content]

        with patch("rag.agent.anthropic.Anthropic") as MockClient:
            MockClient.return_value.messages.create.return_value = mock_response
            from rag import agent
            response = agent.get_hint(
                query="how do I win?",
                retrieved_docs=["Use binary search."],
                game_state=GAME_STATE,
            )

        assert response == "Try guessing the midpoint of your current range."

    def test_retrieved_docs_are_included_in_prompt(self, monkeypatch):
        monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")

        mock_content = MagicMock()
        mock_content.text = "A response."
        mock_response = MagicMock()
        mock_response.content = [mock_content]

        with patch("rag.agent.anthropic.Anthropic") as MockClient:
            MockClient.return_value.messages.create.return_value = mock_response
            from rag import agent
            agent.get_hint(
                query="any question",
                retrieved_docs=["UNIQUE_RETRIEVAL_MARKER"],
                game_state=GAME_STATE,
            )

        call_args = MockClient.return_value.messages.create.call_args
        prompt_text = call_args.kwargs["messages"][0]["content"]
        assert "UNIQUE_RETRIEVAL_MARKER" in prompt_text

    def test_api_error_is_caught_and_returns_string(self, monkeypatch):
        monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")

        with patch("rag.agent.anthropic.Anthropic") as MockClient:
            MockClient.return_value.messages.create.side_effect = Exception("connection error")
            from rag import agent
            response = agent.get_hint("any question", [], GAME_STATE)

        assert isinstance(response, str)
        assert len(response) > 0
