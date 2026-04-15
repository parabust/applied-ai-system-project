import logging
import random
import streamlit as st
import streamlit.components.v1 as components
from logic_utils import get_range_for_difficulty, parse_guess, check_guess, update_score
from rag.retriever import retrieve
from rag.agent import get_hint
from rag.evaluator import evaluate
from rag.knowledge_base import add_document

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
    handlers=[
        logging.FileHandler("rag/rag.log"),
        logging.StreamHandler(),
    ],
)

st.set_page_config(page_title="Glitchy Guesser", page_icon="🎮")

st.title("🎮 Game Glitch Investigator")
st.caption("An AI-generated guessing game. Something is off.")

st.sidebar.header("Settings")

difficulty = st.sidebar.selectbox(
    "Difficulty",
    ["Easy", "Normal", "Hard"],
    index=1,
)

attempt_limit_map = {
    "Easy": 6,
    "Normal": 8,
    "Hard": 5,
}
attempt_limit = attempt_limit_map[difficulty]

low, high = get_range_for_difficulty(difficulty)

st.sidebar.caption(f"Range: {low} to {high}")
st.sidebar.caption(f"Attempts allowed: {attempt_limit}")

if "secret" not in st.session_state:
    st.session_state.secret = random.randint(low, high)

if "attempts" not in st.session_state:
    st.session_state.attempts = 1

if "score" not in st.session_state:
    st.session_state.score = 0

if "status" not in st.session_state:
    st.session_state.status = "playing"

if "history" not in st.session_state:
    st.session_state.history = []

st.subheader("Make a guess")

st.info(
    f"Guess a number between 1 and 100. "
    f"Attempts left: {attempt_limit - st.session_state.attempts}"
)

with st.expander("Developer Debug Info"):
    st.write("Secret:", st.session_state.secret)
    st.write("Attempts:", st.session_state.attempts)
    st.write("Score:", st.session_state.score)
    st.write("Difficulty:", difficulty)
    st.write("History:", st.session_state.history)

raw_guess = st.text_input(
    "Enter your guess:",
    key=f"guess_input_{difficulty}"
)

col1, col2, col3 = st.columns(3)
with col1:
    submit = st.button("Submit Guess 🚀")
with col2:
    new_game = st.button("New Game 🔁")
with col3:
    show_hint = st.checkbox("Show hint", value=True)

if new_game:
    st.session_state.attempts = 0
    st.session_state.secret = random.randint(1, 100)
    st.session_state.status = "playing"
    st.session_state.history = []
    st.success("New game started.")
    st.rerun()

if st.session_state.status != "playing":
    if st.session_state.status == "won":
        st.success("You already won. Start a new game to play again.")
    else:
        st.error("Game over. Start a new game to try again.")
    st.stop()

if submit:
    st.session_state.attempts += 1

    ok, guess_int, err = parse_guess(raw_guess)

    if not ok:
        st.session_state.history.append(raw_guess)
        st.error(err)
    else:
        st.session_state.history.append(guess_int)

        secret = st.session_state.secret

        outcome, message = check_guess(guess_int, secret)

        if show_hint:
            st.warning(message)

        st.session_state.score = update_score(
            current_score=st.session_state.score,
            outcome=outcome,
            attempt_number=st.session_state.attempts,
        )

        if outcome == "Win":
            st.balloons()
            st.session_state.status = "won"
            st.success(
                f"You won! The secret was {st.session_state.secret}. "
                f"Final score: {st.session_state.score}"
            )
        else:
            if st.session_state.attempts >= attempt_limit:
                st.session_state.status = "lost"
                st.error(
                    f"Out of attempts! "
                    f"The secret was {st.session_state.secret}. "
                    f"Score: {st.session_state.score}"
                )

st.divider()
st.caption("Built by an AI that claims this code is production-ready.")

# ── RAG: AI Game Assistant ────────────────────────────────────────────────────
st.subheader("🤖 AI Game Assistant")

with st.form("rag_form"):
    user_query = st.text_input(
        "Ask for a hint, a strategy tip, or a debug question:",
        placeholder="e.g. how do I guess efficiently? / why does the secret keep changing?",
    )
    ask_submitted = st.form_submit_button("Ask AI")

if ask_submitted and user_query.strip():
    # 1. Retrieve relevant docs
    retrieved_docs = retrieve(user_query, n_results=3)

    # 2. Build a safe game state (secret excluded so the agent cannot reveal it)
    safe_state = {
        "difficulty": difficulty,
        "attempts": st.session_state.attempts,
        "attempts_left": attempt_limit - st.session_state.attempts,
        "score": st.session_state.score,
        "history": st.session_state.history,
    }

    # 3. Generate response via LLM agent
    ai_response = get_hint(user_query, retrieved_docs, safe_state)

    # 4. Evaluate response quality
    eval_result = evaluate(ai_response, st.session_state.secret)

    # Store in session state so results persist across reruns
    st.session_state.rag_query = user_query
    st.session_state.rag_response = ai_response
    st.session_state.rag_eval = eval_result
    st.session_state.rag_docs = retrieved_docs
    st.session_state.rag_reviewed = False

if "rag_response" in st.session_state:
    st.markdown(f"**AI:** {st.session_state.rag_response}")

    eval_result = st.session_state.rag_eval
    st.caption(
        f"Evaluator: {eval_result['label']} — score {eval_result['score']}/100"
    )
    for flag in eval_result["flags"]:
        st.warning(flag)

    if not st.session_state.get("rag_reviewed"):
        st.caption("Was this helpful?")
        col_up, col_down = st.columns(2)
        with col_up:
            if st.button("👍 Yes — add to knowledge base"):
                add_document(
                    f"Q: {st.session_state.rag_query}\nA: {st.session_state.rag_response}",
                    category="human_approved",
                )
                st.session_state.rag_reviewed = True
                st.success("Added to knowledge base. Future answers will improve!")
                st.rerun()
        with col_down:
            if st.button("👎 No — discard"):
                st.session_state.rag_reviewed = True
                st.info("Discarded. The response won't be added to the knowledge base.")
                st.rerun()

with st.expander("Developer Debug Info — RAG"):
    if "rag_docs" in st.session_state:
        st.write("**Retrieved documents:**")
        for i, doc in enumerate(st.session_state.rag_docs, 1):
            st.caption(f"{i}. {doc}")
    else:
        st.caption("No query run yet.")

with st.expander("RAG System Architecture"):
    with open("assets/mermaiddiagram.txt") as f:
        diagram = f.read()

    components.html(
        f"""
        <script src="https://cdn.jsdelivr.net/npm/mermaid/dist/mermaid.min.js"></script>
        <script>mermaid.initialize({{startOnLoad: true, theme: 'dark'}});</script>
        <div class="mermaid">
        {diagram}
        </div>
        """,
        height=700,
        scrolling=True,
    )
