"""Cliente LLM unificado (compatível com Ollama, vLLM, OpenRouter, Gemini e OpenAI)."""

from __future__ import annotations

import json
import os
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml
from openai import OpenAI

_THINK_RE = re.compile(r"<think>([\s\S]*?)</think>", re.IGNORECASE)


@dataclass
class ModelConfig:
    name: str
    model: str
    base_url: str = "http://localhost:11434/v1"
    api_key_env: str = "OLLAMA_API_KEY"
    default_api_key: str = "ollama"
    system_prompt: str | None = None
    temperature: float = 0.0
    max_tokens: int = 1024
    timeout: float = 180.0
    extra_body: dict[str, Any] = field(default_factory=dict)
    supports_tools: bool = True
    notes: str = ""

    @classmethod
    def from_yaml(cls, path: str | Path) -> ModelConfig:
        data = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
        return cls(**data)

    def resolve_api_key(self) -> str:
        return os.environ.get(self.api_key_env) or self.default_api_key

    def resolve_base_url(self) -> str:
        if self.base_url.startswith("$"):
            env_name = self.base_url[1:]
            return os.environ.get(env_name, "http://localhost:11434/v1")
        return self.base_url


@dataclass
class ToolCallRecord:
    name: str
    arguments: dict[str, Any]
    raw_arguments: str
    parse_error: str | None = None


@dataclass
class LLMResponse:
    content: str
    raw_content: str
    reasoning_content: str | None = None
    tool_calls: list[ToolCallRecord] = field(default_factory=list)
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    latency_s: float = 0.0
    model: str = ""


def split_thinking(raw_text: str) -> tuple[str, str | None]:
    """Separa blocos `<think>...</think>` da resposta visível final."""
    matches = _THINK_RE.findall(raw_text)
    if not matches:
        return raw_text.strip(), None
    reasoning = "\n\n".join(m.strip() for m in matches if m.strip())
    visible = _THINK_RE.sub("", raw_text).strip()
    return visible, reasoning or None


class LLMClient:
    """Cliente fino e determinístico sobre a SDK OpenAI para avaliação reprodutível."""

    def __init__(self, config: ModelConfig, max_retries: int = 3) -> None:
        self.config = config
        self.max_retries = max_retries
        self._client = OpenAI(
            base_url=config.resolve_base_url(),
            api_key=config.resolve_api_key(),
            timeout=config.timeout,
        )

    def chat(
        self,
        messages: list[dict[str, Any]],
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
        tools: list[dict[str, Any]] | None = None,
        tool_choice: str | dict[str, Any] | None = None,
    ) -> LLMResponse:
        payload: dict[str, Any] = {
            "model": self.config.model,
            "messages": messages,
            "temperature": self.config.temperature if temperature is None else temperature,
            "max_tokens": self.config.max_tokens if max_tokens is None else max_tokens,
        }
        if self.config.extra_body:
            payload["extra_body"] = self.config.extra_body
        if tools and self.config.supports_tools:
            payload["tools"] = tools
            if tool_choice is not None:
                payload["tool_choice"] = tool_choice

        last_err: Exception | None = None
        for attempt in range(self.max_retries):
            t0 = time.perf_counter()
            try:
                resp = self._client.chat.completions.create(**payload)
                latency = time.perf_counter() - t0
                choice = resp.choices[0]
                msg = choice.message
                raw_content = msg.content or ""
                visible, inline_reasoning = split_thinking(raw_content)

                api_reasoning = getattr(msg, "reasoning_content", None) or getattr(
                    msg, "reasoning", None
                )
                reasoning = api_reasoning or inline_reasoning

                parsed_tools: list[ToolCallRecord] = []
                if getattr(msg, "tool_calls", None):
                    for tc in msg.tool_calls:
                        raw_args = tc.function.arguments or "{}"
                        try:
                            args_dict = json.loads(raw_args) if isinstance(raw_args, str) else raw_args
                            if not isinstance(args_dict, dict):
                                args_dict = {"_value": args_dict}
                            parse_err = None
                        except json.JSONDecodeError as exc:
                            args_dict = {}
                            parse_err = str(exc)
                        parsed_tools.append(
                            ToolCallRecord(
                                name=tc.function.name,
                                arguments=args_dict,
                                raw_arguments=raw_args if isinstance(raw_args, str) else json.dumps(raw_args),
                                parse_error=parse_err,
                            )
                        )

                usage = getattr(resp, "usage", None)
                return LLMResponse(
                    content=visible,
                    raw_content=raw_content,
                    reasoning_content=reasoning,
                    tool_calls=parsed_tools,
                    prompt_tokens=getattr(usage, "prompt_tokens", None) if usage else None,
                    completion_tokens=getattr(usage, "completion_tokens", None) if usage else None,
                    latency_s=latency,
                    model=getattr(resp, "model", self.config.model) or self.config.model,
                )
            except Exception as exc:  # noqa: BLE001
                last_err = exc
                if attempt + 1 < self.max_retries:
                    time.sleep(1.5 * (attempt + 1))

        raise RuntimeError(f"Falha na chamada ao modelo {self.config.model}: {last_err}") from last_err
