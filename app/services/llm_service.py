
"""
LLM service for DocSpace.

Supported providers:
- local: Local Ollama server
- ollama_cloud: Ollama Cloud API
- cloudflare: Cloudflare Workers AI OpenAI-compatible API

Provider errors are intentionally sanitized. Raw HTTP response bodies
and provider error messages must never be written to application logs
or exposed through application exceptions.
"""

import json
import logging

import httpx

from app.core.config import settings


logger = logging.getLogger(__name__)


class LLMError(RuntimeError):
    """Exception raised when the configured LLM provider fails."""


class OllamaService:
    """Shared LLM client used by DocSpace chat services."""

    def __init__(self) -> None:
        self.provider = settings.LLM_PROVIDER.strip().lower()

        supported_providers = {
            "local",
            "ollama_cloud",
            "cloudflare",
        }

        if self.provider not in supported_providers:
            raise ValueError(
                f"Unsupported LLM_PROVIDER '{self.provider}'. "
                f"Choose one of: {', '.join(sorted(supported_providers))}."
            )

        self.model = settings.OLLAMA_MODEL
        self.base_url = settings.OLLAMA_BASE_URL.rstrip("/")
        self.api_key = settings.OLLAMA_API_KEY

        if self.provider == "cloudflare":
            self.timeout = settings.CLOUDFLARE_TIMEOUT_SECONDS
            self.model = settings.CLOUDFLARE_MODEL

            if not settings.CLOUDFLARE_ACCOUNT_ID:
                raise ValueError(
                    "CLOUDFLARE_ACCOUNT_ID is required when "
                    "LLM_PROVIDER=cloudflare."
                )

            if not settings.CLOUDFLARE_API_TOKEN:
                raise ValueError(
                    "CLOUDFLARE_API_TOKEN is required when "
                    "LLM_PROVIDER=cloudflare."
                )

            self.base_url = (
                "https://api.cloudflare.com/client/v4/accounts/"
                f"{settings.CLOUDFLARE_ACCOUNT_ID}/ai/v1"
            )

        else:
            self.timeout = settings.OLLAMA_TIMEOUT_SECONDS

            if self.provider == "ollama_cloud":
                self.base_url = settings.OLLAMA_CLOUD_BASE_URL.rstrip("/")

        self.client = httpx.Client(
            timeout=httpx.Timeout(self.timeout),
            limits=httpx.Limits(
                max_connections=20,
                max_keepalive_connections=10,
            ),
        )

        logger.info(
            "LLM service initialized. Provider=%s, Model=%s",
            self.provider,
            self.model,
        )

    def _effective_token_limit(
        self,
        num_predict: int | None,
    ) -> int:
        """Return a safe generation-token limit."""

        requested_limit = (
            num_predict if num_predict is not None else 700
        )

        return max(64, min(int(requested_limit), 4096))

    def _generate_ollama(
        self,
        system_prompt: str,
        user_prompt: str,
        token_limit: int,
    ) -> str:
        """Generate a response using local Ollama or Ollama Cloud."""

        headers = {
            "Content-Type": "application/json",
        }

        if self.provider == "ollama_cloud":
            if not self.api_key:
                raise LLMError(
                    "OLLAMA_API_KEY is required for Ollama Cloud."
                )

            headers["Authorization"] = f"Bearer {self.api_key}"

        payload = {
            "model": self.model,
            "messages": [
                {
                    "role": "system",
                    "content": system_prompt,
                },
                {
                    "role": "user",
                    "content": user_prompt,
                },
            ],
            "think": False,
            "stream": False,
            "options": {
                "temperature": settings.OLLAMA_TEMPERATURE,
                "num_predict": token_limit,
            },
        }

        if self.provider == "local":
            payload["options"]["num_ctx"] = settings.OLLAMA_NUM_CTX

        response = self.client.post(
            f"{self.base_url}/api/chat",
            headers=headers,
            json=payload,
        )

        self._raise_for_status(response)

        result = response.json()
        content = result.get("message", {}).get("content")

        if not isinstance(content, str) or not content.strip():
            raise LLMError(
                "Ollama returned an empty or invalid response."
            )

        return content.strip()

    def _generate_cloudflare(
        self,
        system_prompt: str,
        user_prompt: str,
        token_limit: int,
    ) -> str:
        """Generate a response using Cloudflare Workers AI."""

        headers = {
            "Authorization": f"Bearer {settings.CLOUDFLARE_API_TOKEN}",
            "Content-Type": "application/json",
        }

        payload = {
            "model": self.model,
            "messages": [
                {
                    "role": "system",
                    "content": system_prompt,
                },
                {
                    "role": "user",
                    "content": user_prompt,
                },
            ],
            "temperature": settings.OLLAMA_TEMPERATURE,
            "max_completion_tokens": token_limit,
            "reasoning_effort": settings.CLOUDFLARE_REASONING_EFFORT,
            "stream": False,
        }

        response = self.client.post(
            f"{self.base_url}/chat/completions",
            headers=headers,
            json=payload,
        )

        self._raise_for_status(response)

        result = response.json()
        choices = result.get("choices", [])

        if not choices:
            raise LLMError(
                "Cloudflare returned no completion choices."
            )

        message = choices[0].get("message", {})
        content = message.get("content")

        if not isinstance(content, str) or not content.strip():
            raise LLMError(
                "Cloudflare returned an empty or invalid response."
            )

        return content.strip()

    @staticmethod
    def _raise_for_status(
        response: httpx.Response,
    ) -> None:
        """
        Raise a provider-neutral error.

        IMPORTANT:
        Never read, log, or expose the raw provider response body.
        """

        try:
            response.raise_for_status()

        except httpx.HTTPStatusError as exc:
            status_code = response.status_code

            # Log only the HTTP status. Do not log response.text,
            # response.json(), request bodies, or provider error details.
            logger.error(
                "LLM provider HTTP error. HTTP status=%s",
                status_code,
            )

            if status_code in (401, 403):
                message = (
                    "LLM authentication failed. Check the configured "
                    "provider credentials and permissions."
                )

            elif status_code == 402:
                message = (
                    "The LLM provider rejected the request because of "
                    "an account, usage, or billing restriction."
                )

            elif status_code == 404:
                message = (
                    "The configured LLM endpoint or model was not found. "
                    "Check the provider URL and model name."
                )

            elif status_code == 429:
                message = (
                    "The LLM provider rate limit or capacity limit was "
                    "reached. Wait briefly and try again."
                )

            elif status_code >= 500:
                message = (
                    "The LLM provider is temporarily unavailable."
                )

            else:
                message = (
                    f"The LLM provider returned HTTP {status_code}."
                )

            raise LLMError(message) from exc

    def generate_response(
        self,
        system_prompt: str,
        user_prompt: str,
        num_predict: int | None = None,
    ) -> str:
        """Generate a response from the configured LLM provider."""

        token_limit = self._effective_token_limit(num_predict)

        try:
            if self.provider == "cloudflare":
                return self._generate_cloudflare(
                    system_prompt,
                    user_prompt,
                    token_limit,
                )

            return self._generate_ollama(
                system_prompt,
                user_prompt,
                token_limit,
            )

        except LLMError as exc:
            # LLMError messages in this service are controlled and generic.
            logger.error(
                "LLM generation failed. Provider=%s, Model=%s, Error=%s",
                self.provider,
                self.model,
                str(exc),
            )
            raise

        except httpx.TimeoutException as exc:
            logger.error(
                "LLM request timed out. Provider=%s, Timeout=%s seconds",
                self.provider,
                self.timeout,
            )

            raise LLMError(
                "The LLM request timed out. Please try again."
            ) from exc

        except httpx.RequestError as exc:
            # Do not log exception text because it may contain request URLs.
            logger.error(
                "Could not connect to LLM provider. Provider=%s",
                self.provider,
            )

            raise LLMError(
                "Could not connect to the configured LLM provider. "
                "Check the network and provider configuration."
            ) from exc

        except (ValueError, KeyError, TypeError) as exc:
            # Avoid logging exception details or response content.
            logger.error(
                "Invalid response received from LLM provider. Provider=%s",
                self.provider,
            )

            raise LLMError(
                "The LLM provider returned an invalid response."
            ) from exc

    def _stream_ollama(
        self,
        system_prompt: str,
        user_prompt: str,
        token_limit: int,
    ):
        """Yield content deltas from local Ollama or Ollama Cloud NDJSON."""

        headers = {
            "Content-Type": "application/json",
        }

        if self.provider == "ollama_cloud":
            if not self.api_key:
                raise LLMError(
                    "OLLAMA_API_KEY is required for Ollama Cloud."
                )

            headers["Authorization"] = f"Bearer {self.api_key}"

        payload = {
            "model": self.model,
            "messages": [
                {
                    "role": "system",
                    "content": system_prompt,
                },
                {
                    "role": "user",
                    "content": user_prompt,
                },
            ],
            "think": False,
            "stream": True,
            "options": {
                "temperature": settings.OLLAMA_TEMPERATURE,
                "num_predict": token_limit,
            },
        }

        if self.provider == "local":
            payload["options"]["num_ctx"] = settings.OLLAMA_NUM_CTX

        with self.client.stream(
            "POST",
            f"{self.base_url}/api/chat",
            headers=headers,
            json=payload,
        ) as response:

            if response.status_code >= 400:
                # Consume the body for connection handling only.
                # Never decode, log, or expose its contents.
                response.read()
                self._raise_for_status(response)

            for line in response.iter_lines():
                if not line:
                    continue

                try:
                    item = json.loads(line)

                except ValueError as exc:
                    raise LLMError(
                        "Ollama returned an invalid streaming response."
                    ) from exc

                if item.get("error"):
                    # Provider error details may contain sensitive data.
                    raise LLMError(
                        "The Ollama provider returned a streaming error."
                    )

                content = item.get("message", {}).get("content")

                if isinstance(content, str) and content:
                    yield content

                if item.get("done") is True:
                    break

    def _stream_cloudflare(
        self,
        system_prompt: str,
        user_prompt: str,
        token_limit: int,
    ):
        """Yield content deltas from Cloudflare's OpenAI-compatible SSE API."""

        headers = {
            "Authorization": f"Bearer {settings.CLOUDFLARE_API_TOKEN}",
            "Content-Type": "application/json",
            "Accept": "text/event-stream",
        }

        payload = {
            "model": self.model,
            "messages": [
                {
                    "role": "system",
                    "content": system_prompt,
                },
                {
                    "role": "user",
                    "content": user_prompt,
                },
            ],
            "temperature": settings.OLLAMA_TEMPERATURE,
            "max_completion_tokens": token_limit,
            "reasoning_effort": settings.CLOUDFLARE_REASONING_EFFORT,
            "stream": True,
        }

        with self.client.stream(
            "POST",
            f"{self.base_url}/chat/completions",
            headers=headers,
            json=payload,
        ) as response:

            if response.status_code >= 400:
                response.read()
                self._raise_for_status(response)

            for line in response.iter_lines():
                if not line or not line.startswith("data:"):
                    continue

                data = line[5:].strip()

                if data == "[DONE]":
                    break

                try:
                    item = json.loads(data)

                except ValueError as exc:
                    raise LLMError(
                        "Cloudflare returned an invalid streaming response."
                    ) from exc

                if item.get("error"):
                    # Do not propagate raw provider error messages.
                    raise LLMError(
                        "Cloudflare returned a streaming error."
                    )

                choices = item.get("choices") or []

                if not choices:
                    continue

                delta = choices[0].get("delta") or {}
                content = delta.get("content")

                if isinstance(content, str) and content:
                    yield content

    def stream_response(
        self,
        system_prompt: str,
        user_prompt: str,
        num_predict: int | None = None,
    ):
        """
        Stream final answer text from the configured provider.

        The caller owns cancellation by closing this generator. The HTTPX
        context manager then closes the provider response immediately.
        """

        token_limit = self._effective_token_limit(num_predict)

        try:
            if self.provider == "cloudflare":
                yield from self._stream_cloudflare(
                    system_prompt,
                    user_prompt,
                    token_limit,
                )

            else:
                yield from self._stream_ollama(
                    system_prompt,
                    user_prompt,
                    token_limit,
                )

        except LLMError:
            raise

        except httpx.TimeoutException as exc:
            logger.error(
                "LLM stream timed out. Provider=%s, Timeout=%s seconds",
                self.provider,
                self.timeout,
            )

            raise LLMError(
                "The LLM response timed out. Please try again."
            ) from exc

        except httpx.RequestError as exc:
            logger.error(
                "LLM streaming connection failed. Provider=%s",
                self.provider,
            )

            raise LLMError(
                "Could not connect to the configured LLM provider."
            ) from exc

        except (ValueError, KeyError, TypeError) as exc:
            logger.error(
                "Invalid LLM streaming response. Provider=%s",
                self.provider,
            )

            raise LLMError(
                "The LLM provider returned an invalid streaming response."
            ) from exc

    def close(self) -> None:
        """Close the reusable HTTP connection pool during app shutdown."""

        self.client.close()


# Preserve the existing singleton used by app.main and chat_service.
ollama_service = OllamaService()
