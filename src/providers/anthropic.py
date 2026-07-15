"""Anthropic Claude provider."""
import os
import base64
import time
import mimetypes
from typing import Optional, Dict, Any
from .base import (
    BaseProvider,
    ProviderError,
    get_system_prompt,
    get_user_prompt,
)


class AnthropicProvider(BaseProvider):
    """Provider cho Anthropic Claude API."""

    def __init__(self, config: Dict[str, Any], env: Dict[str, str]):
        super().__init__(config, env)
        self._client = None
        self._init_client()

    def _init_client(self):
        try:
            from anthropic import Anthropic
            api_key = self.get_api_key()
            base_url = self.get_base_url() or None
            if api_key:
                kwargs = {"api_key": api_key}
                if base_url:
                    kwargs["base_url"] = base_url
                self._client = Anthropic(**kwargs)
        except ImportError:
            self._client = None
        except Exception as e:
            print(f"[Anthropic] Init warning: {e}")
            self._client = None

    def is_configured(self) -> bool:
        return self._client is not None

    def _guess_mime(self, path: str) -> str:
        mime, _ = mimetypes.guess_type(path)
        return mime or "image/png"

    def read_image_text(
        self,
        image_path: str,
        model: Optional[str] = None,
        prompt: Optional[str] = None,
    ) -> str:
        if not self.is_configured():
            raise ProviderError("Anthropic chưa cấu hình ANTHROPIC_API_KEY.")

        model_to_use = self.get_model(model)
        # Anthropic best-practice: dùng `system` param riêng cho instructions,
        # user message ngắn gọn. Nếu caller truyền prompt tùy chỉnh,
        # ưu tiên dùng làm system.
        complicated = self._is_complicated(prompt)
        mode = self._get_mode(prompt)
        system_prompt = prompt or get_system_prompt(complicated=complicated, mode=mode)
        user_text = get_user_prompt(complicated=complicated, mode=mode)

        with open(image_path, "rb") as f:
            image_bytes = f.read()
        b64 = base64.b64encode(image_bytes).decode("utf-8")
        mime = self._guess_mime(image_path)

        max_retries = int(self.env.get("MAX_RETRIES", "3"))
        retry_delay = int(self.env.get("RETRY_DELAY", "2"))
        timeout = int(self.env.get("REQUEST_TIMEOUT", "60"))

        last_error = None
        for attempt in range(max_retries):
            try:
                response = self._client.messages.create(
                    model=model_to_use,
                    max_tokens=512,
                    system=system_prompt,
                    messages=[
                        {
                            "role": "user",
                            "content": [
                                {
                                    "type": "image",
                                    "source": {
                                        "type": "base64",
                                        "media_type": mime,
                                        "data": b64,
                                    },
                                },
                                {"type": "text", "text": user_text},
                            ],
                        }
                    ],
                    timeout=timeout,
                )
                if response.content and len(response.content) > 0:
                    return (response.content[0].text or "").strip()
                return ""
            except Exception as e:
                last_error = e
                msg = str(e)
                if "overloaded" in msg.lower() or "529" in msg or "rate" in msg.lower():
                    if attempt < max_retries - 1:
                        time.sleep(retry_delay * (attempt + 1))
                        continue
                raise ProviderError(f"Anthropic error: {e}") from e

        raise ProviderError(f"Anthropic failed: {last_error}")

    def chat(self, messages: list, model: Optional[str] = None) -> str:
        if not self.is_configured():
            raise ProviderError("Anthropic not configured")
        model_to_use = self.get_model(model)
        try:
            system_text = ""
            user_msgs = []
            for m in messages:
                if m["role"] == "system":
                    system_text = m["content"] if isinstance(m["content"], str) else ""
                else:
                    user_msgs.append(m)
            kwargs = {"model": model_to_use, "max_tokens": 512, "messages": user_msgs}
            if system_text:
                kwargs["system"] = system_text
            response = self._client.messages.create(**kwargs)
            if response.content:
                return (response.content[0].text or "").strip()
            return ""
        except Exception as e:
            raise ProviderError(f"Anthropic chat error: {e}") from e
