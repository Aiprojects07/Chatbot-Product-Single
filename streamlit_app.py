import os
import sys
from pathlib import Path
import streamlit as st

# Make sure we can import from `Qna chatbot/core/single_product.py`
PROJECT_ROOT = Path(__file__).resolve().parent
CORE_DIR = PROJECT_ROOT / "Qna chatbot"
sys.path.append(str(CORE_DIR))
 

# --- Helpers ---
REQUIRED_SECRETS = [
    "PINECONE_API_KEY",
    "OPENAI_API_KEY",  # required for embeddings even if primary is anthropic
]

OPTIONAL_SECRETS = [
    "PINECONE_INDEX",
    "PRIMARY_MODEL",
    "OPENAI_EMBED_MODEL",
    "OPENAI_CHAT_MODEL",
    "ANTHROPIC_API_KEY",
    "ANTHROPIC_MODEL",
]


def ensure_env_from_secrets():
    """Load Streamlit secrets into os.environ so core code can read them."""
    if hasattr(st, "secrets"):
        for key in REQUIRED_SECRETS + OPTIONAL_SECRETS:
            if key in st.secrets and st.secrets.get(key):
                os.environ[key] = str(st.secrets.get(key))


def check_required_keys():
    missing = [k for k in REQUIRED_SECRETS if not os.getenv(k)]
    return missing


# --- UI ---
st.set_page_config(page_title="Single Product Chatbot", page_icon="💄", layout="centered")

ensure_env_from_secrets()

# Import AFTER secrets are loaded so env vars exist for core initialization
from core.single_product import (
    answer_with_custom_memory,
)

missing = check_required_keys()

st.title("Glossier Generation G – Jam Chatbot")
st.caption("Ask anything about the product. Answers are grounded in your Pinecone knowledge base.")

# Internal settings (no frontend controls)
provider = os.getenv("PRIMARY_MODEL", "anthropic")
top_k = 10
limit = 5

# Simple clear conversation button at top
if st.button("Clear Conversation"):
    st.session_state.pop("history", None)
    st.rerun()

if missing:
    st.error(
        "Missing required secrets: " + ", ".join(missing) +
        ".\nPlease set them in Streamlit Cloud (App settings → Secrets) or your local env."
    )
    st.stop()

# Initialize per-session conversation history (list of {timestamp,user,bot})
if "history" not in st.session_state:
    st.session_state.history = []

# Display existing conversation
for ex in st.session_state.history:
    with st.chat_message("user"):
        st.write(ex.get("user", ""))
    with st.chat_message("assistant"):
        st.write(ex.get("bot", ""))

# Chat input
user_q = st.chat_input("Type your question about the product...")
if user_q:
    # Show the user message immediately
    with st.chat_message("user"):
        st.write(user_q)

    # Get the model answer using session conversation as memory
    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            try:
                answer_text = answer_with_custom_memory(
                    question=user_q,
                    memory_history=st.session_state.history,
                    top_k=top_k,
                    limit=limit,
                    provider=provider,
                )
            except Exception as e:
                answer_text = f"Error generating answer: {e}"
            st.write(answer_text)

    # Update local session history so follow-ups have context
    st.session_state.history.append({
        "timestamp": None,  # the core fills timestamps; we only need sequence here
        "user": user_q,
        "bot": answer_text,
    })
