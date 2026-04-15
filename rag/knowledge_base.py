"""
knowledge_base.py
Persistent JSON document store for the RAG pipeline.
Documents are seeded once on first load; human-approved Q&A pairs
are appended at runtime via add_document().
"""

import json
import os

DB_PATH = os.path.join(os.path.dirname(__file__), "db.json")

SEED_DOCS = [
    # ── Game rules ────────────────────────────────────────────────────────────
    {
        "content": (
            "Game rules: The player guesses a secret number within a range. "
            "Easy mode uses range 1–20 with 6 attempts. "
            "Normal mode uses range 1–100 with 8 attempts. "
            "Hard mode uses range 1–50 with 5 attempts."
        ),
        "category": "game_rules",
    },
    {
        "content": (
            "Scoring system: Winning gives max(10, 100 - 10 * (attempt_number + 1)) points. "
            "A 'Too High' result on an even attempt number adds 5 points. "
            "A 'Too Low' result always subtracts 5 points. "
            "Score accumulates across multiple games."
        ),
        "category": "game_rules",
    },
    # ── Hint strategies ───────────────────────────────────────────────────────
    {
        "content": (
            "Hint strategy: Use binary search to guess efficiently. "
            "Start at the midpoint of the range. "
            "If told 'Too High', guess the midpoint of the lower half. "
            "If told 'Too Low', guess the midpoint of the upper half. "
            "This finds any number in at most log2(range_size) guesses."
        ),
        "category": "hints",
    },
    {
        "content": (
            "Winning strategy for Easy mode (1–20): Start at 10. "
            "Binary search needs at most 5 guesses, well within the 6-attempt limit."
        ),
        "category": "hints",
    },
    {
        "content": (
            "Winning strategy for Normal mode (1–100): Start at 50. "
            "Binary search needs at most 7 guesses, within the 8-attempt limit."
        ),
        "category": "hints",
    },
    {
        "content": (
            "Winning strategy for Hard mode (1–50): Start at 25. "
            "Binary search needs at most 6 guesses but you only have 5 attempts — "
            "a lucky first guess helps. Try 17 or 33 as an opening move."
        ),
        "category": "hints",
    },
    # ── Bug patterns ──────────────────────────────────────────────────────────
    {
        "content": (
            "Bug pattern: Secret number changes on every button click. "
            "Root cause: Streamlit reruns top-to-bottom on every interaction. "
            "If random.randint is called outside an st.session_state guard it regenerates "
            "a new number each rerun. "
            "Fix: wrap with 'if \"secret\" not in st.session_state: "
            "st.session_state.secret = random.randint(low, high)'."
        ),
        "category": "bug_patterns",
    },
    {
        "content": (
            "Bug pattern: Hints show the wrong direction (Higher when it should say Lower). "
            "Root cause: The comparison in check_guess was inverted — "
            "guess < secret returned 'Too High'. "
            "Fix: if guess > secret return 'Too High', else return 'Too Low'."
        ),
        "category": "bug_patterns",
    },
    {
        "content": (
            "Bug pattern: Game is stuck after winning or losing. "
            "Root cause: The status was not reset to 'playing' when starting a new game. "
            "Fix: set st.session_state.status = 'playing' in the new-game handler."
        ),
        "category": "bug_patterns",
    },
    {
        "content": (
            "Bug pattern: String vs integer comparison. "
            "Root cause: Raw text input was compared to an integer secret without parsing. "
            "Fix: use parse_guess() to convert the input string to int before calling check_guess."
        ),
        "category": "bug_patterns",
    },
    # ── Code documentation ────────────────────────────────────────────────────
    {
        "content": (
            "Code doc — check_guess(guess, secret): Compares integer guess to integer secret. "
            "Returns ('Win', '🎉 Correct!') if equal, "
            "('Too High', '📉 Go LOWER!') if guess > secret, "
            "('Too Low', '📈 Go HIGHER!') if guess < secret."
        ),
        "category": "code_docs",
    },
    {
        "content": (
            "Code doc — parse_guess(raw): Converts a string to an integer guess. "
            "Returns (True, int_value, None) on success. "
            "Returns (False, None, error_message) if input is empty, None, or not a number. "
            "Handles decimal strings by truncating to integer."
        ),
        "category": "code_docs",
    },
    {
        "content": (
            "Code doc — update_score(current_score, outcome, attempt_number): "
            "Updates the cumulative score. "
            "Win: adds max(10, 100 - 10*(attempt_number+1)). "
            "Too High on even attempt: +5. Too Low: −5. "
            "Returns the new total score."
        ),
        "category": "code_docs",
    },
    {
        "content": (
            "Code doc — get_range_for_difficulty(difficulty): "
            "Returns (low, high) tuple for the given difficulty string. "
            "'Easy' → (1, 20), 'Normal' → (1, 100), 'Hard' → (1, 50). "
            "Unknown difficulty defaults to (1, 100)."
        ),
        "category": "code_docs",
    },
    {
        "content": (
            "Streamlit session state: Variables stored in st.session_state persist across reruns. "
            "The game stores: secret (target number), attempts (count used), "
            "score (cumulative), status ('playing', 'won', or 'lost'), "
            "history (list of past guesses)."
        ),
        "category": "code_docs",
    },
]


def load_db() -> list[dict]:
    """Load all documents from the JSON store, seeding it on first run."""
    if os.path.exists(DB_PATH):
        with open(DB_PATH) as f:
            return json.load(f)
    _save(SEED_DOCS)
    return list(SEED_DOCS)


def add_document(content: str, category: str = "human_approved") -> None:
    """Append a new document to the store (used by the human-review feedback loop)."""
    db = load_db()
    db.append({"content": content, "category": category})
    _save(db)


def _save(docs: list[dict]) -> None:
    with open(DB_PATH, "w") as f:
        json.dump(docs, f, indent=2)
