
"""
Integration test for the currently configured DocSpace LLM provider.

Run explicitly with:
PowerShell:
    $env:RUN_LLM_INTEGRATION_TEST="1"
    python -m pytest tests/test_ollama.py -v

The test is skipped during ordinary pytest runs to avoid making
unexpected external API requests.
"""

import os

import pytest

from app.services.llm_service import ollama_service


@pytest.mark.skipif(
    os.getenv("RUN_LLM_INTEGRATION_TEST") != "1",
    reason="Set RUN_LLM_INTEGRATION_TEST=1 to call the configured LLM.",
)
def test_configured_llm_connection():
    """Verify that the configured LLM provider returns a response."""

    response = ollama_service.generate_response(
        system_prompt="You are a helpful assistant.",
        user_prompt=(
            "Reply with exactly this sentence: "
            "DocSpace LLM connection successful."
        ),
        num_predict=100,
    )

    assert isinstance(response, str)
    assert response.strip()

    print(f"\nConfigured provider: {ollama_service.provider}")
    print(f"LLM response: {response}")
