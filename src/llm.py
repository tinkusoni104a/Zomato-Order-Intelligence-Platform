import os
import time
from dataclasses import dataclass

import httpx
from dotenv import load_dotenv

from src.logger import get_logger

logger = get_logger(__name__)

# Temporary failures worth retrying (None = connection error)
RETRYABLE_STATUS = {None, 429, 500, 502, 503, 504}


class LLMError(Exception):
    """Raised when an LLM call fails."""

    def __init__(self, message: str, status_code: int | None = None):
        super().__init__(message)
        self.status_code = status_code


@dataclass(frozen=True)
class LLMConfig:
    """All settings for the LLM client, read once from the environment."""
    mode: str                    # mock | ollama | openrouter
    model: str
    url: str | None = None
    api_key: str | None = None
    timeout: int = 120
    retries: int = 2
    retry_delay: float = 2.0

    @classmethod
    def from_env(cls) -> "LLMConfig":
        load_dotenv()
        mode = os.getenv("LLM_MODE", "mock").lower()

        if mode == "ollama":
            base = os.getenv("OLLAMA_URL", "http://localhost:11434/v1")
            return cls(mode=mode,
                       model=os.getenv("OLLAMA_MODEL", "gemma4:e4b"),
                       url=f"{base}/chat/completions")

        if mode == "openrouter":
            return cls(mode=mode,
                       model=os.getenv("OPENROUTER_MODEL", "google/gemma-4-31b-it:free"),
                       url=os.getenv("OPENROUTER_URL", "https://openrouter.ai/api/v1/chat/completions"),
                       api_key=os.getenv("OPENROUTER_API_KEY"))

        return cls(mode="mock", model="mock")

    @property
    def headers(self) -> dict:
        return {"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}


class LLMClient:
    """Sends a question to the configured LLM backend and returns the answer."""

    def __init__(self, config: LLMConfig):
        self.config = config
        logger.info("LLM client ready: mode=%s model=%s", config.mode, config.model)

    @classmethod
    def from_env(cls) -> "LLMClient":
        return cls(LLMConfig.from_env())

    # ---------- public API ----------
    def ask(self, question: str, system: str = "You are a helpful assistant.",
            max_tokens: int = 500, temperature: float = 0.2) -> str:
        logger.info("question: %s", question)
        start = time.perf_counter()

        if self.config.mode == "mock":
            answer = self._ask_mock(question)
        else:
            payload = self._build_payload(question, system, max_tokens, temperature)
            answer = self._ask_with_retry(payload)

        logger.info("response: %s", answer, extra={
            "mode": self.config.mode,
            "model": self.config.model,
            "latency_ms": round((time.perf_counter() - start) * 1000, 1),
        })
        return answer

    # ---------- internals ----------
    @staticmethod
    def _ask_mock(question: str) -> str:
        return f"[MOCK ANSWER] You asked: {question[:80]}"

    def _build_payload(self, question: str, system: str,
                       max_tokens: int, temperature: float) -> dict:
        return {
            "model": self.config.model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": question},
            ],
            "max_tokens": max_tokens,
            "temperature": temperature,
        }

    def _ask_with_retry(self, payload: dict) -> str:
        if self.config.mode == "openrouter" and not self.config.api_key:
            raise LLMError("OPENROUTER_API_KEY is not set", 401)

        delay = self.config.retry_delay
        for attempt in range(self.config.retries + 1):
            try:
                return self._post(payload)
            except LLMError as e:
                logger.warning("llm call failed (attempt %s): status=%s",
                               attempt + 1, e.status_code)
                if e.status_code not in RETRYABLE_STATUS or attempt == self.config.retries:
                    raise
                time.sleep(delay)
                delay *= 2

    def _post(self, payload: dict) -> str:
        try:
            r = httpx.post(self.config.url, headers=self.config.headers,
                           json=payload, timeout=self.config.timeout)
        except httpx.RequestError as e:
            raise LLMError(f"Connection error: {type(e).__name__}") from e

        if r.status_code != 200:
            raise LLMError(r.text, r.status_code)
        return self._extract_answer(r.json())

    @staticmethod
    def _extract_answer(data: dict) -> str:
        try:
            content = data["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as e:
            raise LLMError("Unexpected response format", 502) from e
        if not content:
            raise LLMError("Empty response from model", 502)
        return content


if __name__ == "__main__":
    print(LLMClient.from_env().ask("Say hello in one sentence."))