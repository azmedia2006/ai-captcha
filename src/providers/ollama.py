"""Ollama local provider (self-hosted models)."""
import os
import base64
import json
import time
from typing import Optional, Dict, Any
import requests
from .base import (
    BaseProvider,
    ProviderError,
    PROMPT_SYSTEM_NORMAL,
    PROMPT_USER_NORMAL,
)


class OllamaProvider(BaseProvider):
    """Provider cho Ollama local server (http://localhost:11434)."""

    def __init__(self, config: Dict[str, Any], env: Dict[str, str]):
        super().__init__(config, env)
        self.timeout = int(env.get("REQUEST_TIMEOUT", "120"))

    def is_configured(self) -> bool:
        try:
            r = requests.get(f"{self.get_base_url()}/api/tags", timeout=5)
            return r.status_code == 200
        except Exception:
            return False

    def read_image_text(
        self,
        image_path: str,
        model: Optional[str] = None,
        prompt: Optional[str] = None,
    ) -> str:
        model_to_use = self.get_model(model)
        # Ollama /api/generate có `system` param riêng → tách rõ system + user
        # cho prompt-engineering chuẩn. Caller override = system.
        system_prompt = prompt or PROMPT_SYSTEM_NORMAL
        user_prompt = PROMPT_USER_NORMAL

        with open(image_path, "rb") as f:
            b64 = base64.b64encode(f.read()).decode("utf-8")

        payload = {
            "model": model_to_use,
            "system": system_prompt,
            "prompt": user_prompt,
            "images": [b64],
            "stream": False,
            "options": {
                "temperature": 0,
                "num_predict": 512,
            },
        }
        url = f"{self.get_base_url()}/api/generate"
        try:
            r = requests.post(url, json=payload, timeout=self.timeout)
            r.raise_for_status()
            data = r.json()
            return (data.get("response") or "").strip()
        except requests.exceptions.RequestException as e:
            raise ProviderError(f"Ollama error: {e}") from e

    def chat(self, messages: list, model: Optional[str] = None) -> str:
        model_to_use = self.get_model(model)
        try:
            r = requests.post(
                f"{self.get_base_url()}/api/chat",
                json={"model": model_to_use, "messages": messages, "stream": False},
                timeout=self.timeout,
            )
            r.raise_for_status()
            return (r.json().get("message", {}).get("content") or "").strip()
        except requests.exceptions.RequestException as e:
            raise ProviderError(f"Ollama chat error: {e}") from e
