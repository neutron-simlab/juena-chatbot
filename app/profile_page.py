"""SAML identity and the signed-in user's personal service keys."""

import streamlit as st
from juena.clients.client import AgentAuthenticationError, AgentClientError

BLABLADOR_GUIDE = "https://sdlaml.pages.jsc.fz-juelich.de/ai/guides/blablador_api_access/"
BLABLADOR_TOKENS = "https://token.blablador.fz-juelich.de/tokens/new?name=J%C3%BCNA%20Chatbot&days=365"


def render_blablador_connection() -> None:
    """Offer the same personal key approval in chat and My profile."""
    if "blablador_request" in st.session_state:
        _waiting_for_blablador()
        return
    if error := st.session_state.pop("blablador_error", None):
        st.warning(error)
    saved = st.session_state.user["credentials"]["blablador"]["saved"]
    if saved:
        st.caption("Reconnect to replace your saved key. Review which old keys Blablador offers to revoke.")
    else:
        st.write("Blablador provides JüNA’s AI models. Approve a personal key in a new tab "
                 "and JüNA will save it encrypted in your profile.")
    if st.button("Reconnect to Blablador" if saved else "Connect to Blablador", type="primary"):
        try:
            st.session_state.blablador_request = st.session_state.client.connect_blablador()
        except AgentAuthenticationError:
            st.rerun()
        except AgentClientError as error:
            st.error(str(error))
        else:
            st.rerun()


@st.fragment(run_every=2)
def _waiting_for_blablador() -> None:
    """Refresh only this panel until approval, then refresh the signed-in profile."""
    approval = st.session_state.blablador_request
    code = approval["user_code"]
    st.write("Choose **Login with JSC** if asked. For an institutional account, select **Helmholtz ID**.")
    st.info(f"Only approve **JüNA Chatbot** if the code matches **{code}**.")
    st.link_button("Open Blablador approval page", approval["approve_url"], type="primary")
    st.caption("After approval, return to this tab. The request expires in 10 minutes.")
    cancel = st.button("Cancel connection")
    try:
        status = st.session_state.client.poll_blablador(code, cancel=cancel)
    except AgentAuthenticationError:
        del st.session_state.blablador_request
        st.rerun(scope="app")
    except AgentClientError as error:
        st.session_state.blablador_error = str(error)
    else:
        if status == "pending":
            st.caption("Waiting for your approval…")
            return
        if status == "checking":
            st.caption("Approved. Retrying the connection to Blablador…")
            return
        if status == "approved":
            st.session_state.blablador_notice = "Blablador connected. You can start chatting."
        elif status == "denied":
            st.session_state.blablador_error = "Approval declined. You can try again."
        elif status == "expired":
            st.session_state.blablador_error = "This request expired. Start a new connection."
    del st.session_state.blablador_request
    st.rerun(scope="app")


def open_profile() -> None:
    """Switch the page to My profile; used as a button callback."""
    st.session_state.current_page = "profile"


def render_profile_page() -> None:
    """Render My profile: the user's identity and one key form per service."""
    user = st.session_state.user
    st.title("My profile")
    st.text(f"Name: {user.get('display_name') or 'Not provided by IFFLogin'}")
    st.text(f"Email: {user.get('email') or 'Not provided by IFFLogin'}")
    st.caption("These details come from your sign-in provider.")
    if notice := st.session_state.pop("profile_notice", None):
        st.success(notice)
    if error := st.session_state.pop("profile_error", None):
        st.error(error)
    st.caption("Keys are stored encrypted. Removing a saved key deletes JüNA's copy; revoke the token at its provider to invalidate it there.")
    labels = {"blablador": "Blablador · required for chat", "tavily": "Tavily · optional web search", "context7": "Context7 · optional documentation"}
    for service, label in labels.items():
        status = user["credentials"][service]
        endpoint = status["endpoint"]
        st.subheader(label)
        st.caption(f"Service: {endpoint}")
        if status["available"]:
            st.success(f"Key saved. Last checked: {status['validated_at']}")
        elif status["saved"]:
            st.warning("The saved key cannot be used. Check and save a replacement.")
        else:
            st.caption("No key saved.")
        if service == "blablador":
            render_blablador_connection()
            if "blablador_request" in st.session_state:
                continue
            st.caption(f"Or enter a key manually. [Create a key]({BLABLADOR_TOKENS}) · [Setup guide]({BLABLADOR_GUIDE})")
        generation_key = f"key_form_generation_{service}"
        generation = st.session_state.get(generation_key, 0)
        form_id = f"api_key_{user['id']}_{service}_{endpoint}_{generation}"
        with st.form(form_id, clear_on_submit=True):
            key = st.text_input("API key", type="password", autocomplete="off", max_chars=4096)
            submitted = st.form_submit_button("Check and save")
        if submitted:
            # A fresh widget also clears the value on failed submissions and
            # immediate reruns, where clear_on_submit alone is insufficient.
            st.session_state[generation_key] = generation + 1
            try:
                st.session_state.client.save_api_key(service, key, endpoint)
            except AgentAuthenticationError:
                st.rerun()
            except AgentClientError as error:
                st.session_state.profile_error = str(error)
            else:
                st.session_state.profile_notice = f"Your {service.capitalize()} key was checked and saved."
            st.rerun()
        if status["saved"] and st.button("Remove saved key", key=f"remove_{form_id}"):
            try:
                st.session_state.client.remove_api_key(service, endpoint)
            except AgentAuthenticationError:
                st.rerun()
            except AgentClientError as error:
                st.error(str(error))
            else:
                st.session_state.profile_notice = f"Your saved {service.capitalize()} key was removed."
                st.rerun()
