"""Blablador approval and manual profile forms."""

from unittest.mock import Mock
import pytest
from streamlit.testing.v1 import AppTest


def _page():
    from app.profile_page import render_profile_page
    render_profile_page()


def _profile():
    page = AppTest.from_function(_page)
    page.session_state.user = {
        "id": "alice", "display_name": None, "email": None, "chat_ready": False,
        "credentials": {service: {"saved": False, "available": False, "validated_at": None,
                         "endpoint": f"https://{service}.invalid"} for service in ("blablador", "tavily", "context7")},
    }
    page.session_state.client = Mock()
    return page.run()


def test_profile_offers_approval_and_manual_setup_with_missing_saml_attributes():
    page = _profile()
    assert not page.exception
    assert page.button[0].label == "Connect to Blablador"
    assert any("token.blablador" in element.value and "blablador_api_access" in element.value for element in page.caption)
    page.session_state.client.connect_blablador.assert_not_called()
    assert all("Not provided by IFFLogin" in element.value for element in page.text)
    assert len(page.text_input) == 3
    assert all(element.value == "" for element in page.text_input)


def test_submit_clears_secret_field_and_uses_displayed_endpoint():
    page = _profile()
    client = page.session_state.client
    page.text_input[0].set_value("fake-personal-secret")
    next(button for button in page.button if button.label == "Check and save").click().run()
    assert not page.exception
    client.save_api_key.assert_called_once_with("blablador", "fake-personal-secret", "https://blablador.invalid")
    assert page.text_input[0].value == ""
    assert "fake-personal-secret" not in str([element.value for element in page.markdown])


def test_failed_save_also_clears_secret_field():
    from juena.clients.client import AgentClientError
    page = _profile()
    page.session_state.client.save_api_key.side_effect = AgentClientError("Key rejected")
    page.text_input[0].set_value("fake-rejected-secret")
    next(button for button in page.button if button.label == "Check and save").click().run()
    assert not page.exception
    assert page.text_input[0].value == ""
    assert page.error[0].value == "Key rejected"


def _waiting():
    page = _profile()
    client = page.session_state.client
    client.connect_blablador.return_value = {
        "user_code": "WDJB-MJHT", "approve_url": "https://token.blablador.fz-juelich.de/key-requests/WDJB-MJHT",
    }
    client.poll_blablador.return_value = "pending"
    page.button[0].click().run()
    assert not page.exception
    assert "WDJB-MJHT" in page.info[0].value
    assert page.get("link_button")[0].url == client.connect_blablador.return_value["approve_url"]
    assert len(page.text_input) == 2  # only optional providers while connecting
    return page


def test_cancel_connection_stops_polling():
    page = _waiting()
    client = page.session_state.client
    client.poll_blablador.return_value = "cancelled"
    page.button[0].click().run()
    client.poll_blablador.assert_called_with("WDJB-MJHT", cancel=True)
    assert "blablador_request" not in page.session_state
    assert len(page.text_input) == 3


@pytest.mark.parametrize("status", ["denied", "expired", "approved"])
def test_approval_finishes_and_resets_the_panel(status):
    page = _waiting()
    client = page.session_state.client
    client.poll_blablador.return_value = status
    page.run()
    assert not page.exception
    assert "blablador_request" not in page.session_state
    if status == "approved":
        assert "connected" in page.session_state.blablador_notice
    else:
        assert page.warning
    client.save_api_key.assert_not_called()
