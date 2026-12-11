"""What the JüNA chat page does around core's stream loop.

The stream loop itself, the chunk classifiers, the status container and the two
interrupt cards are juena-core's, because they must match the event stream
core's server sends; juena-core tests them.

What is tested here is the page: which starter chips it offers, what it refuses
to upload, and the fact that it draws this product's header before any of it.
"""

import importlib
import sys
import types
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from juena_core.schema.server import ChatMessage
from juena_core.schema.upload_limits import CHAT_INPUT_MAX_CHARS
from app.starters import StarterPrompt as chat_interface_starter


class _SessionState(dict):
    def __getattr__(self, item):
        try:
            return self[item]
        except KeyError as exc:
            raise AttributeError(item) from exc

    def __setattr__(self, key, value):
        self[key] = value


class _DummyContext:
    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return False


def _import_chat_interface(monkeypatch):
    fake_chat_storage = types.ModuleType("juena_core.ui.chat_storage")
    fake_chat_storage.get_chat_storage = Mock()

    monkeypatch.setitem(sys.modules, "juena_core.ui.chat_storage", fake_chat_storage)
    sys.modules.pop("app.chat_interface", None)
    module = importlib.import_module("app.chat_interface")
    monkeypatch.setattr(
        module,
        "get_stream_controller",
        lambda: SimpleNamespace(active=False, thread_id=None),
    )
    monkeypatch.setattr(module, "render_running_response", Mock())
    # The level and model toolbar has its own test (test_levels.py).
    monkeypatch.setattr(module, "render_composer_tools", Mock())
    return module


def test_render_starter_topics_returns_selected_prompt(monkeypatch) -> None:
    chat_interface = _import_chat_interface(monkeypatch)
    starters = [
        chat_interface_starter("Datreat", "What is the DaTreat repository for?"),
        chat_interface_starter("Jscatter", "What is the jscatter repository for?"),
    ]
    monkeypatch.setattr(chat_interface, "build_starter_prompts", lambda: starters)
    monkeypatch.setattr(
        chat_interface,
        "st",
        SimpleNamespace(
            caption=Mock(),
            pills=Mock(return_value="Jscatter"),
            session_state=_SessionState(thread_id="thread-1"),
        ),
    )

    assert chat_interface.render_starter_topics() == (
        "What is the jscatter repository for?"
    )


def test_render_starter_topics_returns_none_without_selection(monkeypatch) -> None:
    chat_interface = _import_chat_interface(monkeypatch)
    monkeypatch.setattr(
        chat_interface,
        "build_starter_prompts",
        lambda: [chat_interface_starter("Datreat", "prompt")],
    )
    monkeypatch.setattr(
        chat_interface,
        "st",
        SimpleNamespace(
            caption=Mock(),
            pills=Mock(return_value=None),
            session_state=_SessionState(thread_id="thread-1"),
        ),
    )

    assert chat_interface.render_starter_topics() is None


def test_plot_starter_preview_does_not_send_when_sandbox_is_disabled(monkeypatch) -> None:
    chat_interface = _import_chat_interface(monkeypatch)
    preview = chat_interface_starter(
        "Plot with Python",
        "plot prompt",
        requires_sandbox=True,
    )
    info_mock = Mock()
    monkeypatch.setattr(chat_interface.global_config, "SANDBOX_ENABLED", False)
    monkeypatch.setattr(chat_interface, "build_starter_prompts", lambda: [preview])
    monkeypatch.setattr(
        chat_interface,
        "st",
        SimpleNamespace(
            caption=Mock(),
            pills=Mock(return_value="Plot with Python"),
            info=info_mock,
            session_state=_SessionState(thread_id="thread-1"),
        ),
    )

    assert chat_interface.render_starter_topics() is None
    info_mock.assert_called_once()


def test_render_chat_interface_offers_starter_topics_on_empty_chat(monkeypatch) -> None:
    chat_interface = _import_chat_interface(monkeypatch)
    monkeypatch.setattr(
        chat_interface, "render_sandbox_interrupt", Mock(return_value=False)
    )
    render_header_mock = Mock()
    render_chat_input_styles_mock = Mock()
    render_message_mock = Mock()
    stream_mock = Mock()
    starter_mock = Mock(return_value=None)

    session_state = _SessionState(
        client=Mock(),
        messages=[],
        thread_id="thread-1",
        user_id="user-1",
        user={"chat_ready": True},
        selected_provider="openai",
        selected_model="gpt-4o-mini",
        show_system_messages=False,
    )
    fake_st = SimpleNamespace(
        session_state=session_state,
        chat_input=Mock(return_value=None),
        container=lambda **_kwargs: _DummyContext(),
        error=Mock(),
    )

    monkeypatch.setattr(chat_interface, "st", fake_st)
    monkeypatch.setattr(chat_interface, "render_header_with_logo", render_header_mock)
    monkeypatch.setattr(chat_interface, "render_chat_input_styles", render_chat_input_styles_mock)
    monkeypatch.setattr(chat_interface, "render_message", render_message_mock)
    monkeypatch.setattr(chat_interface, "render_starter_topics", starter_mock)
    monkeypatch.setattr(chat_interface, "start_response", stream_mock)

    chat_interface.render_chat_interface()

    starter_mock.assert_called_once_with()
    # Nothing picked and nothing typed: no message, no stream, no "Start" kickoff.
    assert session_state.messages == []
    stream_mock.assert_not_called()
    render_header_mock.assert_called_once_with()
    render_chat_input_styles_mock.assert_called_once_with()


def test_render_chat_interface_sends_selected_starter_topic(monkeypatch) -> None:
    chat_interface = _import_chat_interface(monkeypatch)
    monkeypatch.setattr(
        chat_interface, "render_sandbox_interrupt", Mock(return_value=False)
    )
    render_message_mock = Mock()
    stream_mock = Mock()
    session_state = _SessionState(
        client=Mock(),
        messages=[],
        thread_id="thread-1",
        user_id="user-1",
        user={"chat_ready": True},
        selected_provider="openai",
        selected_model="gpt-4o-mini",
        show_system_messages=False,
    )
    fake_st = SimpleNamespace(
        session_state=session_state,
        chat_input=Mock(return_value=None),
        container=lambda **_kwargs: _DummyContext(),
        error=Mock(),
    )

    monkeypatch.setattr(chat_interface, "st", fake_st)
    monkeypatch.setattr(chat_interface, "render_header_with_logo", Mock())
    monkeypatch.setattr(chat_interface, "render_chat_input_styles", Mock())
    monkeypatch.setattr(chat_interface, "render_message", render_message_mock)
    monkeypatch.setattr(
        chat_interface,
        "render_starter_topics",
        Mock(return_value="What is the jscatter repository for?"),
    )
    monkeypatch.setattr(chat_interface, "start_response", stream_mock)

    chat_interface.render_chat_interface()

    # The chip's question is shown verbatim as the user's own message.
    assert len(session_state.messages) == 1
    assert session_state.messages[0].type == "human"
    assert session_state.messages[0].content == "What is the jscatter repository for?"
    assert stream_mock.call_args.args[0] == "What is the jscatter repository for?"


def test_render_chat_interface_does_not_duplicate_intro_for_existing_history(monkeypatch) -> None:
    chat_interface = _import_chat_interface(monkeypatch)
    monkeypatch.setattr(
        chat_interface, "render_sandbox_interrupt", Mock(return_value=False)
    )
    render_header_mock = Mock()
    render_chat_input_styles_mock = Mock()
    render_message_mock = Mock()
    stream_mock = Mock()
    existing_message = ChatMessage(type="ai", content="Existing response")
    session_state = _SessionState(
        client=Mock(),
        messages=[existing_message],
        welcome_initialized=False,
        thread_id="thread-1",
        user_id="user-1",
        user={"chat_ready": True},
        selected_provider="openai",
        selected_model="gpt-4o-mini",
        show_system_messages=False,
    )
    fake_st = SimpleNamespace(
        session_state=session_state,
        chat_input=Mock(return_value=None),
        container=lambda **_kwargs: _DummyContext(),
    )

    monkeypatch.setattr(chat_interface, "st", fake_st)
    monkeypatch.setattr(chat_interface, "render_header_with_logo", render_header_mock)
    monkeypatch.setattr(chat_interface, "render_chat_input_styles", render_chat_input_styles_mock)
    monkeypatch.setattr(chat_interface, "render_message", render_message_mock)
    monkeypatch.setattr(chat_interface, "start_response", stream_mock)

    chat_interface.render_chat_interface()

    render_header_mock.assert_called_once_with()
    render_chat_input_styles_mock.assert_called_once_with()
    render_message_mock.assert_called_once_with(existing_message, show_system=False)
    stream_mock.assert_not_called()
    assert session_state.messages == [existing_message]


@pytest.mark.parametrize("mention_thread", [None, "thread-1", "other-thread"])
def test_render_chat_interface_uses_attachment_enabled_chat_input(monkeypatch, mention_thread) -> None:
    chat_interface = _import_chat_interface(monkeypatch)
    monkeypatch.setattr(
        chat_interface, "render_sandbox_interrupt", Mock(return_value=False)
    )
    chat_input_mock = Mock(return_value=None)
    render_chat_input_styles_mock = Mock()
    session_state = _SessionState(
        client=Mock(),
        messages=[ChatMessage(type="ai", content="Existing response")],
        welcome_initialized=True,
        thread_id="thread-1",
        user_id="user-1",
        user={"chat_ready": True},
        selected_provider="openai",
        selected_model="gpt-4o-mini",
        show_system_messages=False,
    )
    fake_st = SimpleNamespace(
        session_state=session_state,
        chat_input=chat_input_mock,
        container=lambda **_kwargs: _DummyContext(),
    )
    if mention_thread:
        session_state.filesystem_mention = {"thread_id": mention_thread, "path": "/workspace/analysis.py"}

    monkeypatch.setattr(chat_interface, "st", fake_st)
    monkeypatch.setattr(chat_interface, "render_header_with_logo", Mock())
    monkeypatch.setattr(chat_interface, "render_chat_input_styles", render_chat_input_styles_mock)
    monkeypatch.setattr(chat_interface, "render_message", Mock())
    monkeypatch.setattr(chat_interface, "start_response", Mock())

    chat_interface.render_chat_interface()

    if mention_thread == "thread-1":
        assert session_state.chat_prompt == "Please look at `/workspace/analysis.py`: "
    else:
        assert "chat_prompt" not in session_state
    assert "filesystem_mention" not in session_state
    chat_input_mock.assert_called_once_with(
        placeholder="Type your message here...",
        key="chat_prompt",
        max_chars=CHAT_INPUT_MAX_CHARS,
        accept_file="multiple",
        max_upload_size=64,
        file_type=[
            "c", "cfg", "cpp", "css", "csv", "dat", "go", "html", "ini", "ipynb",
            "java", "js", "json", "log", "md", "pdf", "py", "rs", "sh", "sql", "tif",
            "tiff", "toml", "ts", "txt", "xml", "yaml", "yml",
        ],
    )
    render_chat_input_styles_mock.assert_called_once_with()


def test_render_chat_interface_streams_attachments(monkeypatch) -> None:
    chat_interface = _import_chat_interface(monkeypatch)
    monkeypatch.setattr(
        chat_interface, "render_sandbox_interrupt", Mock(return_value=False)
    )
    render_message_mock = Mock()
    render_chat_input_styles_mock = Mock()
    stream_mock = Mock()
    attachment = SimpleNamespace(name="snippet.py", size=128)
    submission = SimpleNamespace(text="please inspect", files=[attachment])
    session_state = _SessionState(
        client=Mock(),
        messages=[],
        welcome_initialized=True,
        thread_id="thread-1",
        user_id="user-1",
        user={"chat_ready": True},
        selected_provider="openai",
        selected_model="gpt-4o-mini",
        show_system_messages=False,
    )
    fake_st = SimpleNamespace(
        session_state=session_state,
        chat_input=Mock(return_value=submission),
        container=lambda **_kwargs: _DummyContext(),
        error=Mock(),
    )

    monkeypatch.setattr(chat_interface, "st", fake_st)
    monkeypatch.setattr(chat_interface, "render_header_with_logo", Mock())
    monkeypatch.setattr(chat_interface, "render_chat_input_styles", render_chat_input_styles_mock)
    monkeypatch.setattr(chat_interface, "render_message", render_message_mock)
    monkeypatch.setattr(chat_interface, "render_starter_topics", Mock(return_value=None))
    monkeypatch.setattr(chat_interface, "start_response", stream_mock)

    chat_interface.render_chat_interface()

    # The typed text stays the message; attachments ride in custom_data so the
    # same rendering path works for a reloaded thread.
    assert session_state.messages[0].content == "please inspect"
    assert session_state.messages[0].custom_data["attachments"] == [{"name": "snippet.py"}]
    render_message_mock.assert_called_once_with(session_state.messages[0])
    stream_mock.assert_called_once()
    render_chat_input_styles_mock.assert_called_once_with()
    assert stream_mock.call_args.args == ("please inspect",)
    assert stream_mock.call_args.kwargs["attachments"] == [attachment]


def test_a_new_turn_is_drawn_above_the_composer(monkeypatch) -> None:
    """In the chat column the composer is drawn where it is called, not pinned
    to the bottom of the window. The turn it submits arrives after that call,
    so it has to go into a block made before the composer, or the box sits
    above the message and the live reply until the stream ends."""
    chat_interface = _import_chat_interface(monkeypatch)
    monkeypatch.setattr(
        chat_interface, "render_sandbox_interrupt", Mock(return_value=False)
    )
    events: list[tuple] = []
    open_blocks: list[int] = []
    created: list[int] = []

    class _Block:
        def __init__(self, index: int) -> None:
            self.index = index

        def __enter__(self):
            open_blocks.append(self.index)
            return self

        def __exit__(self, exc_type, exc, tb):
            open_blocks.pop()
            return False

    def container(**_kwargs):
        created.append(len(created))
        events.append(("block", created[-1]))
        return _Block(created[-1])

    def chat_input(**_kwargs):
        events.append(("composer",))
        return "fit the SANS data"

    def render_message(message, **_kwargs):
        events.append(("message", message.content, tuple(open_blocks)))

    existing_message = ChatMessage(type="ai", content="Existing response")
    session_state = _SessionState(
        client=Mock(),
        messages=[existing_message],
        thread_id="thread-1",
        user_id="user-1",
        user={"chat_ready": True},
        selected_provider="openai",
        selected_model="gpt-4o-mini",
        show_system_messages=False,
    )
    monkeypatch.setattr(
        chat_interface,
        "st",
        SimpleNamespace(
            session_state=session_state,
            chat_input=chat_input,
            container=container,
            error=Mock(),
        ),
    )
    monkeypatch.setattr(chat_interface, "render_header_with_logo", Mock())
    monkeypatch.setattr(chat_interface, "render_chat_input_styles", Mock())
    monkeypatch.setattr(chat_interface, "render_message", render_message)
    monkeypatch.setattr(
        chat_interface,
        "render_running_response",
        lambda **_kwargs: events.append(("live_response",)),
    )
    monkeypatch.setattr(chat_interface, "start_response", Mock())

    chat_interface.render_chat_interface()

    assert events.index(("block", 0)) < events.index(("composer",))
    assert ("message", "Existing response", (0,)) in events
    assert ("message", "fit the SANS data", (0,)) in events
    assert events.index(("live_response",)) < events.index(("composer",))


def test_render_chat_interface_preserves_raw_math_in_user_message(monkeypatch) -> None:
    chat_interface = _import_chat_interface(monkeypatch)
    monkeypatch.setattr(
        chat_interface, "render_sandbox_interrupt", Mock(return_value=False)
    )
    render_message_mock = Mock()
    stream_mock = Mock()
    submission = r"Show \(a^2+b^2=c^2\)"
    session_state = _SessionState(
        client=Mock(),
        messages=[],
        welcome_initialized=True,
        thread_id="thread-1",
        user_id="user-1",
        user={"chat_ready": True},
        selected_provider="openai",
        selected_model="gpt-4o-mini",
        show_system_messages=False,
    )
    fake_st = SimpleNamespace(
        session_state=session_state,
        chat_input=Mock(return_value=submission),
        container=lambda **_kwargs: _DummyContext(),
        error=Mock(),
    )

    monkeypatch.setattr(chat_interface, "st", fake_st)
    monkeypatch.setattr(chat_interface, "render_header_with_logo", Mock())
    monkeypatch.setattr(chat_interface, "render_chat_input_styles", Mock())
    monkeypatch.setattr(chat_interface, "render_message", render_message_mock)
    monkeypatch.setattr(chat_interface, "render_starter_topics", Mock(return_value=None))
    monkeypatch.setattr(chat_interface, "start_response", stream_mock)

    chat_interface.render_chat_interface()

    assert len(session_state.messages) == 1
    assert session_state.messages[0].content == submission
    render_message_mock.assert_called_once_with(session_state.messages[0])
    assert stream_mock.call_args.args == (submission,)


@pytest.mark.parametrize(
    ("files", "expected_error"),
    [
        (
            [SimpleNamespace(name=f"f{index}.py", size=10) for index in range(6)],
            "At most 5 files",
        ),
        ([SimpleNamespace(name="huge.py", size=2 * 1024 * 1024)], "over the 1 MB"),
        ([SimpleNamespace(name="archive.zip", size=10)], "unsupported extension"),
    ],
)
def test_render_chat_interface_refuses_bad_uploads_without_touching_history(
    monkeypatch, files, expected_error
) -> None:
    """The server enforces the same limits, but its error arrives over SSE only
    after the user's message is already rendered and stuck in the transcript."""
    chat_interface = _import_chat_interface(monkeypatch)
    monkeypatch.setattr(
        chat_interface, "render_sandbox_interrupt", Mock(return_value=False)
    )
    stream_mock = Mock()
    error_mock = Mock()
    session_state = _SessionState(
        client=Mock(),
        messages=[],
        welcome_initialized=True,
        thread_id="thread-1",
        user_id="user-1",
        user={"chat_ready": True},
        selected_provider="openai",
        selected_model="gpt-4o-mini",
        show_system_messages=False,
    )
    fake_st = SimpleNamespace(
        session_state=session_state,
        chat_input=Mock(return_value=SimpleNamespace(text="have a look", files=files)),
        container=lambda **_kwargs: _DummyContext(),
        error=error_mock,
    )

    monkeypatch.setattr(chat_interface, "st", fake_st)
    monkeypatch.setattr(chat_interface, "render_header_with_logo", Mock())
    monkeypatch.setattr(chat_interface, "render_chat_input_styles", Mock())
    monkeypatch.setattr(chat_interface, "render_message", Mock())
    monkeypatch.setattr(chat_interface, "render_starter_topics", Mock(return_value=None))
    monkeypatch.setattr(chat_interface, "start_response", stream_mock)

    chat_interface.render_chat_interface()

    assert session_state.messages == []
    stream_mock.assert_not_called()
    assert expected_error in " ".join(str(call.args[0]) for call in error_mock.call_args_list)


def test_a_pending_interrupt_replaces_the_composer(monkeypatch) -> None:
    """A thread waiting on an answer offers the card instead of the input box.

    The card itself is core's, and every test above says there is no pending
    interrupt so that it stays out of the way. This is the one that says the
    page asks at all -- and that a "yes" ends the run, rather than drawing a
    composer underneath a question the user has not answered yet.
    """
    chat_interface = _import_chat_interface(monkeypatch)
    interrupt_mock = Mock(return_value=True)
    chat_input_mock = Mock(return_value=None)
    session_state = _SessionState(
        client=Mock(),
        messages=[ChatMessage(type="human", content="plot this")],
        thread_id="thread-1",
        user_id="user-1",
        user={"chat_ready": True},
        selected_provider="openai",
        selected_model="gpt-4o-mini",
        show_system_messages=False,
    )

    monkeypatch.setattr(
        chat_interface,
        "st",
        SimpleNamespace(
            session_state=session_state,
            chat_input=chat_input_mock,
            container=lambda **_kwargs: _DummyContext(),
            error=Mock(),
        ),
    )
    monkeypatch.setattr(chat_interface, "render_header_with_logo", Mock())
    monkeypatch.setattr(chat_interface, "render_chat_input_styles", Mock())
    monkeypatch.setattr(chat_interface, "render_message", Mock())
    monkeypatch.setattr(chat_interface, "render_starter_topics", Mock())
    monkeypatch.setattr(chat_interface, "render_sandbox_interrupt", interrupt_mock)
    monkeypatch.setattr(chat_interface, "start_response", Mock())

    chat_interface.render_chat_interface()

    interrupt_mock.assert_called_once_with()
    chat_input_mock.assert_not_called()


@pytest.mark.parametrize(
    ("state", "written"),
    [("running", False), ("completed", False), ("timed_out", True), ("failed", True)],
)
def test_only_a_failed_sandbox_run_adds_a_line(monkeypatch, state, written) -> None:
    """A run's own step says it worked; a failure needs the reason beside it."""
    from juena_core.sandbox import backend

    emitted: list[dict] = []
    monkeypatch.setattr(backend, "get_stream_writer", lambda: emitted.append)
    backend.PodmanSandboxBackend._status(state, backend.STATUS_LABELS[state])
    chat_interface = _import_chat_interface(monkeypatch)
    activity = Mock()

    chat_interface._render_sandbox_status(activity, emitted[0])

    assert activity.write.called is written
    if written:
        activity.write.assert_called_once_with(backend.STATUS_LABELS[state])


SCAN = "/workspace/uploads/scan.csv"
FIT = "/workspace/fit.py"


def _compose(monkeypatch, *, selection, changed=None, running=False, sandbox=True,
             submission=None, thread_id="thread-1"):
    """Draw the chat page once and record the composer's calls in order."""
    from juena_core.ui import filesystem

    chat_interface = _import_chat_interface(monkeypatch)
    monkeypatch.setattr(chat_interface.global_config, "SANDBOX_ENABLED", sandbox)
    monkeypatch.setattr(chat_interface, "render_sandbox_interrupt", Mock(return_value=False))
    if running:
        monkeypatch.setattr(chat_interface, "get_stream_controller", lambda: SimpleNamespace(
            active=True, thread_id=thread_id, run={"state": "running", "run_id": "r"}))
    calls = []
    session_state = _SessionState(
        client=Mock(), messages=[ChatMessage(type="ai", content="The mean is 4.")],
        welcome_initialized=True, thread_id=thread_id, user={"chat_ready": True},
        selected_provider="openai", selected_model="gpt-4o-mini", show_system_messages=False,
        analysis_selection=selection, analysis_changed=changed or {},
    )

    def container(**kwargs):
        if kwargs.get("key"):  # The transcript's container has none.
            calls.append(("container", kwargs["key"]))
        return _DummyContext()

    def button(label, **kwargs):
        calls.append(("button", label, kwargs))
        return False

    def chat_input(**kwargs):
        calls.append(("chat_input",))
        return submission

    error = Mock()
    fake_st = SimpleNamespace(session_state=session_state, container=container, button=button,
                              chat_input=chat_input, caption=Mock(), error=error)
    monkeypatch.setattr(chat_interface, "st", fake_st)
    monkeypatch.setattr(filesystem, "st", SimpleNamespace(session_state=session_state))
    for name in ("render_header_with_logo", "render_chat_input_styles", "render_message"):
        monkeypatch.setattr(chat_interface, name, Mock())
    monkeypatch.setattr(chat_interface, "render_starter_topics", Mock(return_value=None))
    start = Mock()
    monkeypatch.setattr(chat_interface, "start_response", start)
    chat_interface.render_chat_interface()
    return SimpleNamespace(calls=calls, state=session_state, start=start, error=error,
                           buttons=[call for call in calls if call[0] == "button"])


def test_selected_files_are_labels_above_the_message_box(monkeypatch) -> None:
    page = _compose(monkeypatch, selection={"thread-1": {SCAN: "a" * 64, "/workspace/__init__.py": "b" * 64}})
    composer = [call[0] if call[0] != "container" else call[1] for call in page.calls]
    assert composer == ["juena-composer", "juena-composer-files", "button", "button", "chat_input"]
    (_, scan_label, scan), (_, init_label, _) = page.buttons
    assert (scan_label, init_label) == ("scan.csv", r"\_\_init\_\_.py")
    assert scan["icon"] == ":material/close:" and scan["icon_position"] == "right"
    assert scan["disabled"] is False
    assert "It stays in Files" in scan["help"]


def test_the_label_row_is_drawn_even_without_files_so_the_draft_keeps_its_place(monkeypatch) -> None:
    page = _compose(monkeypatch, selection={"thread-2": {SCAN: "a" * 64}})
    assert [call[:2] for call in page.calls] == [
        ("container", "juena-composer"), ("container", "juena-composer-files"), ("chat_input",)]


def test_no_label_row_without_the_sandbox(monkeypatch) -> None:
    page = _compose(monkeypatch, sandbox=False, selection={"thread-1": {SCAN: "a" * 64}})
    assert ("container", "juena-composer-files") not in page.calls
    assert page.buttons == []


def test_x_removes_only_that_file_and_only_in_this_chat(monkeypatch) -> None:
    selection = {"thread-1": {SCAN: "a" * 64, FIT: "b" * 64}, "thread-2": {SCAN: "a" * 64}}
    page = _compose(monkeypatch, selection=selection)
    scan = next(kwargs for _, label, kwargs in page.buttons if label == "scan.csv")
    scan["on_click"](*scan["args"])
    assert page.state.analysis_selection == {"thread-1": {FIT: "b" * 64}, "thread-2": {SCAN: "a" * 64}}


def test_labels_are_fixed_while_a_response_runs(monkeypatch) -> None:
    page = _compose(monkeypatch, running=True, selection={"thread-1": {SCAN: "a" * 64}})
    assert [kwargs["disabled"] for _, _, kwargs in page.buttons] == [True]


def test_a_changed_file_offers_its_updated_version_and_a_gone_one_only_removal(monkeypatch) -> None:
    page = _compose(monkeypatch, selection={"thread-1": {SCAN: "1" * 64, FIT: "f" * 64}},
                    changed={"thread-1": {SCAN: "2" * 64, FIT: None}})
    labels = [label for _, label, _ in page.buttons]
    assert labels == ["scan.csv changed", "Use updated version", "fit.py is no longer available"]
    update = page.buttons[1][2]
    update["on_click"](*update["args"])
    assert page.state.analysis_selection["thread-1"] == {SCAN: "2" * 64, FIT: "f" * 64}
    assert page.state.analysis_changed["thread-1"] == {FIT: None}


def test_two_files_with_one_name_show_their_folders(monkeypatch) -> None:
    page = _compose(monkeypatch, selection={"thread-1": {SCAN: "a" * 64, "/workspace/raw/scan.csv": "b" * 64}})
    assert [label for _, label, _ in page.buttons] == ["uploads/scan.csv", "raw/scan.csv"]


def test_switching_chats_and_back_keeps_each_chats_selection(monkeypatch) -> None:
    import app.sidebar as sidebar

    selection = {"thread-1": {SCAN: "a" * 64}, "thread-2": {FIT: "b" * 64}}
    page = _compose(monkeypatch, selection=selection)
    storage = SimpleNamespace(load_messages=lambda thread_id: [])
    monkeypatch.setattr(sidebar, "st", SimpleNamespace(session_state=page.state, query_params={}))
    sidebar._activate_chat(storage, "thread-2")
    assert page.state.thread_id == "thread-2"
    sidebar._activate_chat(storage, "thread-1")
    assert page.state.analysis_selection == {"thread-1": {SCAN: "a" * 64}, "thread-2": {FIT: "b" * 64}}
    again = _compose(monkeypatch, selection=page.state.analysis_selection)
    assert [label for _, label, _ in again.buttons] == ["scan.csv"]


def test_a_message_over_the_analysis_file_limit_is_refused_before_it_is_sent(monkeypatch) -> None:
    selection = {"thread-1": {f"/workspace/data/{index}.csv": f"{index:064x}" for index in range(15)}}
    pdf = SimpleNamespace(name="paper.pdf", size=100)
    page = _compose(monkeypatch, selection=selection,
                    submission=SimpleNamespace(text="compare these", files=[pdf]))
    page.start.assert_not_called()
    assert [message.content for message in page.state.messages] == ["The mean is 4."]
    assert "at most 16 files" in page.error.call_args.args[0]

    one_more = _compose(monkeypatch, selection=selection,
                        submission=SimpleNamespace(text="compare these", files=[SimpleNamespace(name="b.csv", size=10)]))
    one_more.start.assert_called_once()
