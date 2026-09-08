"""Streamlit interface for the income prediction model.

Run:
    streamlit run src/app.py

Requires LLM_API_KEY and LLM_MODEL in the environment (see .env.example).
All the logic lives in engine.py and schema.py - this file is presentation
only, which is why the test suite never has to import Streamlit.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from data import load_config  # noqa: E402
from engine import Engine, Predictor  # noqa: E402
from llm import LLMError, client_from_config  # noqa: E402
from schema import Status  # noqa: E402

EXAMPLES = [
    "I'm 42, married, work about 50 hours a week in software sales. "
    "Got my bachelor's degree. Private company.",
    "I'm middle-aged, never married, and I do skilled trade work full time.",
    "Based on my background, how likely am I to get promoted next year?",
]

BADGE = {
    Status.READY: ("Prediction", "#1a7f5a"),
    Status.INCOMPLETE: ("Need more info", "#b06a00"),
    Status.INVALID: ("Check your values", "#b06a00"),
    Status.OUT_OF_SCOPE: ("Out of scope", "#8a8a8a"),
}


@st.cache_resource(show_spinner="Loading model...")
def get_engine() -> Engine:
    cfg = load_config(ROOT / "configs" / "config.yaml")
    return Engine(client_from_config(cfg), Predictor(cfg), cfg)


def sidebar(engine: Engine | None) -> None:
    with st.sidebar:
        st.subheader("About")
        st.write(
            "Estimates the probability that a person's annual income exceeds "
            "$50,000, using a gradient boosting model trained on the 1994 US "
            "Census Adult dataset."
        )

        if engine is not None:
            st.subheader("Served model")
            st.code(engine.predictor.model_uri, language=None)
            st.caption(
                f"{len(engine.predictor.expected_columns)} features. "
                + ("Race and sex excluded." if engine.predictor.drop_sensitive
                   else "Includes race and sex.")
            )

        st.subheader("What it needs")
        st.write(
            "Age, employer type, education, marital status, occupation, and "
            "weekly hours. Investment gains and losses default to zero."
        )

        st.subheader("Limitations")
        st.caption(
            "1994 data, so the $50,000 threshold is not inflation-adjusted and "
            "represents a much higher real income than it does today. The model "
            "reflects patterns in that population, not a judgment about any "
            "individual."
        )


def render_reply(reply) -> None:
    label, colour = BADGE[reply.status]
    st.markdown(
        f"<span style='background:{colour};color:white;padding:2px 8px;"
        f"border-radius:10px;font-size:0.75rem'>{label}</span>",
        unsafe_allow_html=True,
    )
    st.write(reply.text)

    if reply.status is not Status.READY:
        return

    col1, col2 = st.columns([1, 2])
    with col1:
        st.metric("Probability above $50K", f"{reply.probability:.1%}")
    with col2:
        if reply.contributions:
            st.caption("What moved the estimate")
            for name, value in reply.contributions:
                direction = "raises" if value > 0 else "lowers"
                st.write(f"- **{name}** {direction} it")

    with st.expander("Features used"):
        st.json(reply.features)
        if reply.outcome and reply.outcome.defaults_applied:
            st.caption("Defaults applied (not supplied by you)")
            st.json(reply.outcome.defaults_applied)


def main() -> None:
    st.set_page_config(page_title="Income Predictor", page_icon=None)
    st.title("Income predictor")
    st.caption("Ask in plain English. The model does the rest.")

    try:
        engine = get_engine()
    except LLMError as exc:
        sidebar(None)
        st.error(str(exc))
        st.stop()
    except Exception as exc:  # noqa: BLE001
        sidebar(None)
        st.error(
            f"Could not load the model: {exc}\n\n"
            "Run `python src/train.py --register` then "
            "`python src/compare_runs.py --promote --run 05` first."
        )
        st.stop()

    sidebar(engine)

    if "history" not in st.session_state:
        st.session_state.history = []

    st.caption("Try one of these")
    cols = st.columns(len(EXAMPLES))
    for col, example in zip(cols, EXAMPLES):
        label = example[:28].rsplit(" ", 1)[0] + "..."
        if col.button(label, use_container_width=True):
            st.session_state.pending = example

    for role, content in st.session_state.history:
        with st.chat_message(role):
            if role == "user":
                st.write(content)
            else:
                render_reply(content)

    query = st.chat_input("Describe your situation...")
    query = query or st.session_state.pop("pending", None)

    if not query:
        return

    st.session_state.history.append(("user", query))
    with st.chat_message("user"):
        st.write(query)

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            try:
                reply = engine.handle(query)
            except LLMError as exc:
                st.error(f"The language model is unavailable: {exc}")
                return
        render_reply(reply)

    st.session_state.history.append(("assistant", reply))


if __name__ == "__main__":
    main()
