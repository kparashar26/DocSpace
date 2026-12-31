
from datetime import datetime, timezone
from types import SimpleNamespace
from uuid import uuid4

import importlib

import pytest

chat_module = importlib.import_module("app.services.chat_service")

from app.models.chat_message import ChatMessage


class FakeDatabase:
    """In-memory database substitute for isolated service tests."""

    def __init__(self):
        self.added = []
        self.committed = False
        self.rolled_back = False

    def add(self, obj):
        self.added.append(obj)

    def flush(self):
        self._assign_ids()

    def commit(self):
        self._assign_ids()
        self.committed = True

    def refresh(self, obj):
        self._assign_ids()

        if isinstance(obj, ChatMessage) and obj.created_at is None:
            obj.created_at = datetime.now(timezone.utc)

    def rollback(self):
        self.rolled_back = True

    def _assign_ids(self):
        for obj in self.added:
            if hasattr(obj, "id") and obj.id is None:
                obj.id = uuid4()


class FakeQuery:
    def __init__(self, conversation):
        self.conversation = conversation

    def filter(self, *args):
        return self

    def first(self):
        return self.conversation


class FakeSession(FakeDatabase):
    """Context-manager session used by streaming chat tests."""

    def __init__(self, conversation):
        super().__init__()
        self.conversation = conversation

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        return False

    def query(self, model):
        return FakeQuery(self.conversation)


def make_conversation(user_id):
    return SimpleNamespace(
        id=uuid4(),
        user_id=user_id,
        document_id=uuid4(),
        updated_at=None,
    )


def make_retrieval_result():
    return chat_module.RetrievalResult(
        chunk_id=str(uuid4()),
        document_id=str(uuid4()),
        filename="technical_document.txt",
        chunk_index=0,
        page_start=1,
        page_end=1,
        text="Document contact: user@example.com",
        score=0.95,
    )


def test_normal_chat_redacts_question_and_generated_answer(monkeypatch):
    service = chat_module.ChatService()

    user_id = uuid4()
    conversation = make_conversation(user_id)
    db = FakeDatabase()

    chunk = make_retrieval_result()
    retrieved_questions = []

    def fake_retrieve(**kwargs):
        retrieved_questions.append(kwargs["question"])
        return [chunk]

    monkeypatch.setattr(
        chat_module.retrieval_service,
        "retrieve",
        fake_retrieve,
    )

    # Simulate an LLM response containing an email address.
    monkeypatch.setattr(
        service,
        "_generate_normal_answer",
        lambda question, chunks: (
            "Please contact user@example.com for assistance."
        ),
    )

    original_question = (
        "Please find information for user@example.com"
    )

    user_message, assistant_message, retrieved = service.send_message(
        db=db,
        conversation=conversation,
        user_id=user_id,
        question=original_question,
    )

    assert retrieved_questions
    assert "user@example.com" not in retrieved_questions[0]
    assert "[EMAIL]" in retrieved_questions[0]

    assert "user@example.com" not in user_message.content
    assert "[EMAIL]" in user_message.content

    assert "user@example.com" not in assistant_message.content
    assert "[EMAIL]" in assistant_message.content

    assert db.committed
    assert not db.rolled_back


def test_retrieved_source_content_is_redacted_before_llm_context():
    chunk = make_retrieval_result()

    context = chat_module.ChatService._build_source_context([chunk])

    assert "user@example.com" not in context
    assert "[EMAIL]" in context


def test_streaming_chat_redacts_question_and_complete_answer(
    monkeypatch,
):
    service = chat_module.ChatService()

    user_id = uuid4()
    conversation = make_conversation(user_id)

    created_sessions = []

    def fake_session_local():
        session = FakeSession(conversation)
        created_sessions.append(session)
        return session

    monkeypatch.setattr(
        "app.db.session.SessionLocal",
        fake_session_local,
    )

    chunk = make_retrieval_result()

    retrieved_questions = []

    def fake_retrieve(**kwargs):
        retrieved_questions.append(kwargs["question"])
        return [chunk]

    monkeypatch.setattr(
        chat_module.retrieval_service,
        "retrieve",
        fake_retrieve,
    )

    # Split the email across provider tokens to test full-response
    # sanitization rather than individual-token sanitization.
    def fake_stream_response(**kwargs):
        yield "Please contact user@"
        yield "example.com for assistance."

    monkeypatch.setattr(
        chat_module.ollama_service,
        "stream_response",
        fake_stream_response,
    )

    events = list(
        service.stream_message(
            conversation_id=conversation.id,
            user_id=user_id,
            question="Find information for user@example.com",
        )
    )

    event_text = repr(events)

    # No raw email may appear in any event sent to the frontend.
    assert "user@example.com" not in event_text
    assert "[EMAIL]" in event_text

    # The question passed to retrieval must already be sanitized.
    assert retrieved_questions
    assert "user@example.com" not in retrieved_questions[0]
    assert "[EMAIL]" in retrieved_questions[0]

    token_events = [
        payload
        for event, payload in events
        if event == "token"
    ]

    # Verify word-level streaming while preserving PII protection.
    assert len(token_events) > 1

    streamed_text = "".join(
        payload["text"] for payload in token_events
    )

    assert "user@example.com" not in streamed_text
    assert "[EMAIL]" in streamed_text
    # The user message and assistant message must both be persisted
    # with sanitized content.
    persisted_messages = [
        obj
        for session in created_sessions
        for obj in session.added
        if isinstance(obj, ChatMessage)
    ]

    assert len(persisted_messages) == 2

    for message in persisted_messages:
        assert "user@example.com" not in message.content
        assert "[EMAIL]" in message.content

    complete_events = [
        payload
        for event, payload in events
        if event == "complete"
    ]

    assert len(complete_events) == 1
    assert (
        "user@example.com"
        not in complete_events[0]["assistant_message"]["content"]
    )

import pytest

from app.services.pii_service import get_pii_service


@pytest.mark.parametrize(
    ("original", "sensitive_value", "expected_token"),
    [
        (
            "Contact user@example.com",
            "user@example.com",
            "[EMAIL]",
        ),
        (
            "PAN number: ABCDE1234F",
            "ABCDE1234F",
            "[PAN]",
        ),
        (
            "Aadhaar number: 2345 6789 0123",
            "2345 6789 0123",
            "[AADHAAR]",
        ),
        (
            "Mobile number: 9876543210",
            "9876543210",
            "[PHONE]",
        ),
        (
            "Card number: 4111 1111 1111 1111",
            "4111 1111 1111 1111",
            "[CARD]",
        ),
    ],
)
def test_all_supported_pii_types_are_redacted(
    original,
    sensitive_value,
    expected_token,
):
    service = get_pii_service()

    sanitized = service.sanitize_text(original)

    assert sensitive_value not in sanitized
    assert expected_token in sanitized


def test_multiple_pii_values_in_one_message_are_redacted():
    service = get_pii_service()

    original = (
        "Name: Rahul Sharma. "
        "Email: user@example.com. "
        "PAN number: ABCDE1234F. "
        "Aadhaar number: 2345 6789 0123. "
        "Mobile number: 9876543210."
    )

    sanitized = service.sanitize_text(original)

    sensitive_values = [
        "user@example.com",
        "ABCDE1234F",
        "2345 6789 0123",
        "9876543210",
    ]

    for value in sensitive_values:
        assert value not in sanitized

    assert "[EMAIL]" in sanitized
    assert "[PAN]" in sanitized
    assert "[AADHAAR]" in sanitized
    assert "[PHONE]" in sanitized



def test_retrieved_filename_and_content_are_redacted():
    chunk = make_retrieval_result()

    chunk.filename = "user@example.com_document.txt"
    chunk.text = (
        "Contact user@example.com. "
        "PAN number: ABCDE1234F."
    )

    context = chat_module.ChatService._build_source_context(
        [chunk]
    )

    assert "user@example.com" not in context
    assert "ABCDE1234F" not in context

    assert "[EMAIL]" in context
    assert "[PAN]" in context


def test_document_batch_context_is_sanitized():
    service = chat_module.ChatService()

    chunk = make_retrieval_result()

    chunk.filename = "user@example.com.txt"
    chunk.text = (
        "Aadhaar number: 2345 6789 0123. "
        "Mobile number: 9876543210."
    )

    batches = service._build_document_batches([chunk])

    assert batches

    combined_context = "\n".join(batches)

    assert "user@example.com" not in combined_context
    assert "2345 6789 0123" not in combined_context
    assert "9876543210" not in combined_context

    assert "[EMAIL]" in combined_context
    assert "[AADHAAR]" in combined_context
    assert "[PHONE]" in combined_context



def test_normal_chat_does_not_log_or_persist_raw_pii(
    monkeypatch,
    caplog,
):
    service = chat_module.ChatService()

    user_id = uuid4()
    conversation = make_conversation(user_id)
    db = FakeDatabase()

    chunk = make_retrieval_result()

    monkeypatch.setattr(
        chat_module.retrieval_service,
        "retrieve",
        lambda **kwargs: [chunk],
    )

    monkeypatch.setattr(
        service,
        "_generate_normal_answer",
        lambda question, chunks: (
            "Contact user@example.com. "
            "PAN number: ABCDE1234F."
        ),
    )

    raw_question = (
        "Find details for user@example.com "
        "with PAN number ABCDE1234F"
    )

    with caplog.at_level("INFO"):
        user_message, assistant_message, _ = service.send_message(
            db=db,
            conversation=conversation,
            user_id=user_id,
            question=raw_question,
        )

    captured_logs = caplog.text

    assert "user@example.com" not in captured_logs
    assert "ABCDE1234F" not in captured_logs

    assert "user@example.com" not in user_message.content
    assert "ABCDE1234F" not in user_message.content

    assert "user@example.com" not in assistant_message.content
    assert "ABCDE1234F" not in assistant_message.content

    assert db.committed



def test_streaming_citations_do_not_expose_filename_pii(
    monkeypatch,
):
    service = chat_module.ChatService()

    user_id = uuid4()
    conversation = make_conversation(user_id)

    created_sessions = []

    def fake_session_local():
        session = FakeSession(conversation)
        created_sessions.append(session)
        return session

    monkeypatch.setattr(
        "app.db.session.SessionLocal",
        fake_session_local,
    )

    chunk = make_retrieval_result()
    chunk.filename = "user@example.com_document.txt"
    chunk.text = "Document contact: user@example.com"

    monkeypatch.setattr(
        chat_module.retrieval_service,
        "retrieve",
        lambda **kwargs: [chunk],
    )

    monkeypatch.setattr(
        chat_module.ollama_service,
        "stream_response",
        lambda **kwargs: iter(
            ["The contact is user@", "example.com."]
        ),
    )

    events = list(
        service.stream_message(
            conversation_id=conversation.id,
            user_id=user_id,
            question="Find the document contact.",
        )
    )

    complete_events = [
        payload
        for event, payload in events
        if event == "complete"
    ]

    assert len(complete_events) == 1

    assistant_payload = complete_events[0]["assistant_message"]

    assert "user@example.com" not in assistant_payload["content"]

    for citation in assistant_payload["citations"]:
        assert "user@example.com" not in citation["filename"]
        assert "[EMAIL]" in citation["filename"]

    all_events = repr(events)

    assert "user@example.com" not in all_events
