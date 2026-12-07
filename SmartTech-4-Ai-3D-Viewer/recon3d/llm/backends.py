"""Two interchangeable LLM backends behind one tiny interface."""
from __future__ import annotations

import base64
import os
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass

from ..config import SETTINGS


@dataclass
class LLMReply:
    text: str
    seconds: float
    model: str
    backend: str
    input_tokens: int | None = None
    output_tokens: int | None = None


class LLMBackend(ABC):
    name: str
    is_local: bool
    model: str

    @abstractmethod
    def available(self) -> tuple[bool, str]:
        """(usable?, human-readable reason). Must be cheap and never raise."""

    @abstractmethod
    def complete_json(self, system: str, text: str, images: list[bytes], schema: dict) -> LLMReply:
        """Send text + PNG images, constrained to ``schema``; return the raw JSON text."""


class OllamaBackend(LLMBackend):
    name = "ollama"
    is_local = True

    def __init__(self, model: str | None = None, host: str | None = None):
        self.model = model or SETTINGS.ollama_model
        self.host = host or SETTINGS.ollama_host

    def _client(self):
        import ollama

        return ollama.Client(host=self.host, timeout=600)

    def available(self) -> tuple[bool, str]:
        try:
            models = self._client().list()
        except Exception:
            return False, f"Ollama server not reachable at {self.host} (start it with scripts/start_ollama.sh)."
        names = [m.model for m in models.models]
        if not any(n == self.model or n.startswith(self.model + ":") for n in names):
            return False, f"Model {self.model} not pulled (run: ollama pull {self.model})."
        return True, f"local model {self.model}"

    def complete_json(self, system: str, text: str, images: list[bytes], schema: dict) -> LLMReply:
        t0 = time.perf_counter()
        resp = self._client().chat(
            model=self.model,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": text, "images": images},
            ],
            format=schema,  # grammar-constrained decoding: output must match the schema
            options={"temperature": 0, "num_ctx": 8192},
            keep_alive=0,  # unload immediately -> RAM is returned to the OS
        )
        return LLMReply(
            text=resp.message.content,
            seconds=time.perf_counter() - t0,
            model=self.model,
            backend=self.name,
            input_tokens=getattr(resp, "prompt_eval_count", None),
            output_tokens=getattr(resp, "eval_count", None),
        )


class AnthropicBackend(LLMBackend):
    name = "anthropic"
    is_local = False

    def __init__(self, model: str | None = None):
        self.model = model or SETTINGS.anthropic_model

    def available(self) -> tuple[bool, str]:
        try:
            import anthropic  # noqa: F401
        except ImportError:
            return False, "Python package 'anthropic' not installed."
        if not os.environ.get("ANTHROPIC_API_KEY", "").strip():
            return False, "ANTHROPIC_API_KEY is empty in the project .env."
        return True, f"cloud model {self.model}"

    def complete_json(self, system: str, text: str, images: list[bytes], schema: dict) -> LLMReply:
        import anthropic

        client = anthropic.Anthropic()  # reads ANTHROPIC_API_KEY loaded from .env
        content: list[dict] = [
            {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": base64.standard_b64encode(png).decode()}}
            for png in images
        ]
        content.append({"type": "text", "text": text})
        t0 = time.perf_counter()
        resp = client.beta.messages.create(
            model=self.model,
            max_tokens=4000,
            system=system,
            messages=[{"role": "user", "content": content}],
            # Structured outputs: decoding is constrained to the JSON schema.
            output_config={"effort": "medium", "format": {"type": "json_schema", "schema": schema}},
            # If a safety classifier declines, the API retries on a fallback model server-side.
            betas=["server-side-fallback-2026-07-01"],
            fallbacks="default",
        )
        if resp.stop_reason == "refusal":
            raise RuntimeError("The model declined this request (refusal).")
        out = next((b.text for b in resp.content if b.type == "text"), "")
        return LLMReply(
            text=out,
            seconds=time.perf_counter() - t0,
            model=resp.model,
            backend=self.name,
            input_tokens=resp.usage.input_tokens,
            output_tokens=resp.usage.output_tokens,
        )


def make_backend(name: str | None = None) -> LLMBackend:
    name = (name or SETTINGS.llm_backend).lower()
    return AnthropicBackend() if name == "anthropic" else OllamaBackend()


def all_backends() -> list[LLMBackend]:
    return [OllamaBackend(), AnthropicBackend()]
