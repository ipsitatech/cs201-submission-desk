from __future__ import annotations

import json
import os
import re
import time
from typing import Optional, Type, TypeVar

import httpx
from pydantic import BaseModel, ValidationError

T = TypeVar("T", bound=BaseModel)


class LLMCallMeta(BaseModel):
    duration_ms: int
    attempts: int
    repaired: bool = False
    used_fallback: bool = False
    errors: list[str] = []


class LocalLLMClient:
    """
    Self-hosted Ollama client with strict Pydantic validation, automatic repair retries,
    and graceful fallback when the local model is offline, slow, or produces broken JSON.
    """

    def __init__(
        self,
        model_name: Optional[str] = None,
        base_url: Optional[str] = None,
        timeout_sec: float = 120.0,
        max_repair_attempts: int = 2,
        simulate_failure: Optional[str] = None,
    ) -> None:
        self.model_name = model_name or os.getenv("OLLAMA_MODEL", "qwen2.5:3b")
        self.base_url = (base_url or os.getenv("OLLAMA_URL", "http://localhost:11434")).rstrip("/")
        self.timeout_sec = timeout_sec
        self.max_repair_attempts = max_repair_attempts
        self.simulate_failure = simulate_failure  # None | "broken_json" | "offline" | "low_confidence"

    def health_check(self) -> tuple[bool, list[str], str]:
        """Check if local Ollama is reachable and list pulled models."""
        if self.simulate_failure == "offline":
            return False, [], "Simulated offline mode active"
        try:
            with httpx.Client(timeout=3.0, trust_env=False) as client:
                resp = client.get(f"{self.base_url}/api/tags")
                resp.raise_for_status()
                data = resp.json()
                models = [m.get("name", "") for m in data.get("models", [])]
                has_target = any(
                    m == self.model_name or m.startswith(self.model_name.split(":")[0])
                    for m in models
                )
                msg = (
                    f"Ollama online ({len(models)} models). Target '{self.model_name}' ready."
                    if has_target
                    else f"Ollama online, but '{self.model_name}' not pulled yet. Run: ollama pull {self.model_name}"
                )
                return True, models, msg
        except Exception as exc:
            return False, [], f"Ollama unreachable at {self.base_url}: {exc}"

    def _raw_chat(self, messages: list[dict[str, str]], schema_cls: Type[T]) -> str:
        if self.simulate_failure == "offline":
            raise ConnectionError("Simulated local model offline error")
        if self.simulate_failure == "broken_json":
            return "{ invalid_json: [ missing closing brace, confidence: 'high' "

        payload = {
            "model": self.model_name,
            "messages": messages,
            "stream": False,
            "keep_alive": "15m",
            "format": schema_cls.model_json_schema(),
            "options": {
                "temperature": 0.1,
                "num_ctx": 2048,
            },
        }
        with httpx.Client(timeout=self.timeout_sec, trust_env=False) as client:
            resp = client.post(f"{self.base_url}/api/chat", json=payload)
            if resp.status_code == 400:
                # Fallback for older Ollama builds that only accept format="json"
                payload["format"] = "json"
                resp = client.post(f"{self.base_url}/api/chat", json=payload)
            resp.raise_for_status()
            data = resp.json()
            return data.get("message", {}).get("content", "")

    @staticmethod
    def _extract_json_blob(raw_text: str) -> str:
        cleaned = raw_text.strip()
        fence = re.search(r"```(?:json)?\s*(\{.*\})\s*```", cleaned, flags=re.DOTALL)
        if fence:
            return fence.group(1)
        brace_start = cleaned.find("{")
        brace_end = cleaned.rfind("}")
        if brace_start != -1 and brace_end > brace_start:
            return cleaned[brace_start : brace_end + 1]
        return cleaned

    def generate_structured(
        self,
        system_prompt: str,
        user_prompt: str,
        schema_cls: Type[T],
    ) -> tuple[Optional[T], LLMCallMeta]:
        """
        Call local model, validate against Pydantic schema, and run targeted repair on errors.
        Returns (parsed_object_or_None, metadata). Never raises on model failure.
        """
        t0 = time.perf_counter()
        errors: list[str] = []
        schema_json = json.dumps(schema_cls.model_json_schema(), indent=2)
        messages = [
            {
                "role": "system",
                "content": (
                    f"{system_prompt}\n\n"
                    "Return ONLY valid JSON matching this exact JSON Schema (no extra prose):\n"
                    f"{schema_json}"
                ),
            },
            {"role": "user", "content": user_prompt},
        ]

        repaired = False
        for attempt in range(1, self.max_repair_attempts + 2):
            try:
                raw_text = self._raw_chat(messages, schema_cls)
                blob = self._extract_json_blob(raw_text)
                parsed = schema_cls.model_validate_json(blob)
                duration_ms = int((time.perf_counter() - t0) * 1000)
                return parsed, LLMCallMeta(
                    duration_ms=duration_ms,
                    attempts=attempt,
                    repaired=repaired,
                    used_fallback=False,
                    errors=errors,
                )
            except (ValidationError, json.JSONDecodeError, ValueError) as exc:
                err_msg = f"Attempt {attempt} validation error: {str(exc)[:300]}"
                errors.append(err_msg)
                repaired = True
                if attempt <= self.max_repair_attempts:
                    messages.append({"role": "assistant", "content": raw_text if "raw_text" in locals() else ""})
                    messages.append(
                        {
                            "role": "user",
                            "content": (
                                f"Your JSON failed validation:\n{err_msg}\n"
                                "Fix the JSON so every required field and type matches the schema. Output JSON only."
                            ),
                        }
                    )
            except Exception as exc:
                errors.append(f"Attempt {attempt} runtime error: {str(exc)[:300]}")
                break

        duration_ms = int((time.perf_counter() - t0) * 1000)
        return None, LLMCallMeta(
            duration_ms=duration_ms,
            attempts=len(errors),
            repaired=repaired,
            used_fallback=True,
            errors=errors,
        )
