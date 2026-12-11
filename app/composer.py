"""The composer's toolbar: the thinking level and the model for the next message.

They sit under the message box, as in juena-zotero's composer, because both
are choices about the message being written. Each widget owns its session key
(``selected_level``, ``selected_model``), which core's ``start_response``
reads when the message is sent, and keeps its value while the composer is not
drawn, such as on the profile page or while a question card waits.
"""

from __future__ import annotations

import streamlit as st

from juena_core.llms_providers import format_model_name, get_available_models, get_default_model

#: Keys of the composer box, its row of analysis files and its toolbar row,
#: used by the composer styles.
COMPOSER_KEY = "juena-composer"
COMPOSER_FILES_KEY = "juena-composer-files"
COMPOSER_TOOLS_KEY = "juena-composer-tools"
#: The thinking levels by id, as the composer labels them. The ids are core's
#: ``ThinkingLevel``; what each level does is defined in ``juena.agents.levels``.
THINKING_LEVELS: dict[str, str] = {"balanced": "Balanced", "deep": "Deep"}
DEFAULT_LEVEL = "balanced"


def render_composer_tools(*, disabled: bool) -> None:
    """Draw the level control and the model picker under the message box.

    The level control always holds one level, so a message is never sent
    without one. Both are disabled while a response runs: a message sent then
    guides that response, which keeps the level and model it started with.

    Args:
        disabled: Whether a response is running.
    """

    provider = st.session_state.selected_provider
    models = get_available_models(provider)
    # Set before the widgets exist in this run; a widget's own key cannot be
    # written after it is drawn.
    if st.session_state.get("selected_model") not in models:
        default = get_default_model(provider)
        st.session_state.selected_model = default if default in models else (models[0] if models else "")
    if st.session_state.get("selected_level") not in THINKING_LEVELS:
        st.session_state.selected_level = DEFAULT_LEVEL

    with st.container(key=COMPOSER_TOOLS_KEY, horizontal=True, vertical_alignment="center", gap="small"):
        st.segmented_control(
            "Thinking level",
            options=list(THINKING_LEVELS),
            format_func=THINKING_LEVELS.get,
            required=True,
            key="selected_level",
            persist_state="session",
            label_visibility="collapsed",
            disabled=disabled,
        )
        st.selectbox(
            "Model",
            options=models,
            format_func=lambda model: format_model_name(provider, model),
            key="selected_model",
            persist_state="session",
            label_visibility="collapsed",
            disabled=disabled,
            width=240,
        )
