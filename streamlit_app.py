"""Streamlit UI for the strict Scrum Guide naive RAG chatbot."""

from __future__ import annotations

import os

import streamlit as st
from streamlit.errors import StreamlitSecretNotFoundError

from app import answer_question


st.set_page_config(
    page_title="Scrum Guide RAG",
    page_icon="",
    layout="centered",
)


def load_streamlit_secrets() -> None:
    """Expose Streamlit secrets as environment variables for shared app code."""
    try:
        secrets = st.secrets
        for name in ("GROQ_API_KEY", "MONGODB_URI"):
            if name in secrets and not os.getenv(name):
                os.environ[name] = str(secrets[name])
    except StreamlitSecretNotFoundError:
        # Local development can use .env through app.py's python-dotenv loading.
        return


load_streamlit_secrets()

st.title("Scrum Guide RAG")
st.caption("Strict answers from your ingested Official 2020 Scrum Guide chunks.")

if "messages" not in st.session_state:
    st.session_state.messages = [
        {
            "role": "assistant",
            "content": "Ask a Scrum Guide question to begin.",
        }
    ]

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.write(message["content"])

question = st.chat_input("Ask about Scrum roles, events, artifacts...")

if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.write(question)

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            try:
                answer = answer_question(question)
            except Exception as exc:
                answer = f"Server error: {exc}"
            st.write(answer)

    st.session_state.messages.append({"role": "assistant", "content": answer})
