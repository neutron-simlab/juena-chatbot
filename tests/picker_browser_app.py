"""Browser acceptance for the @ picker: the real chat page and Files component,
side by side as in streamlit_app.py, against a fixture filesystem API."""
import os
import streamlit as st

os.environ["JUENA_SECRET_KEY"] = "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA="
os.environ["SANDBOX_ENABLED"] = "false"
# The conversation filesystem needs one even with execution off; a fixture value.
os.environ.setdefault("SANDBOX_IDENTITY_SECRET", "picker-browser-identity-secret-fixture-only")
os.environ["LANGSMITH_TRACING"] = "false"
os.environ["LANGFUSE_TRACING"] = "false"

from juena.core.config import global_config
from juena_core.clients.base import BaseAgentClient
from juena_core.ui.filesystem import render_filesystem
from app.chat_interface import render_chat_interface
from picker_fixture_api import start_fixture_api

# Labels and the picker are drawn only with analysis on; nothing here executes.
global_config.SANDBOX_ENABLED = True
api = st.cache_resource(start_fixture_api)()
st.session_state.setdefault("client", BaseAgentClient(api, agent="juena", timeout=5))
st.session_state.setdefault("thread_id", "one")
st.session_state.setdefault("messages", [])
st.session_state.setdefault("user", {"chat_ready": True})
st.session_state.setdefault("show_system_messages", False)
st.session_state.setdefault("selected_provider", "blablador")
st.session_state.setdefault("selected_model", global_config.DEFAULT_MODEL)
st.session_state.setdefault("scope", "picker-browser")
with st.sidebar:
    chosen = st.selectbox("Conversation", ["one", "two"])
    if chosen != st.session_state.thread_id:
        st.session_state.thread_id = chosen
        st.session_state.messages = []
chat, files = st.columns([3, 2])
with files:
    render_filesystem(api_url=api, thread_id=st.session_state.thread_id,
                      session_scope=st.session_state.scope, analysis=True)
with chat:
    render_chat_interface()
