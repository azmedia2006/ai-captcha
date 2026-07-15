"""
OpenAI-compatible provider.
Dùng cho: openai, openrouter, groq, deepseek, together, fireworks,
          mistral, cohere, xai, cerebras, nvidia, hyperbolic,
          siliconflow, ark, dashscope, zhipu, moonshot, iflow,
          qwen, github, vercel, custom, ...
"""
import os
import base64
import time
from typing import Optional, Dict, Any
from openai import OpenAI, APIStatusError, APIError
from .base import (
    BaseProvider,
    ProviderError,
    get_system_prompt,
    get_user_prompt,
)


class OpenAICompatProvider(BaseProvider):
    """Provider theo chuẩn OpenAI Chat Completions API."""

    def __init__(self, config: Dict[str, Any], env: Dict[str, str]):
        super().__init__(config, env)
        self._client: Optional[OpenAI] = None
        self.endpoint = config.get("endpoint", "/chat/completions")

    def _get_client(self) -> OpenAI:
        """Lazy init OpenAI client."""
        if self._client is None:
            api_key = self.get_api_key() or "sk-no-key"
            base_url = self.get_base_url() or "https://api.openai.com/v1"
            # Một số provider custom không cần key → truyền placeholder
            self._client = OpenAI(api_key=api_key, base_url=base_url)
        return self._client

    def _build_messages(self, image_path: str, prompt_system: str, prompt_user: str):
        """Tạo messages list với ảnh base64."""
        with open(image_path, "rb") as f:
            b64 = base64.b64encode(f.read()).decode("utf-8")

        return [
            {"role": "system", "content": prompt_system},
            {
                "role": "user",
                "content": [
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": f"data:image/png;base64,{b64}",
                            "detail": "high",
                        },
                    },
                    {"type": "text", "text": prompt_user},
                ],
            },
        ]

    def read_image_text(
        self,
        image_path: str,
        model: Optional[str] = None,
        prompt: Optional[str] = None,
    ) -> str:
        """Đọc text captcha từ ảnh."""
        if not self.vision:
            raise ProviderError(
                f"Provider '{self.name}' không hỗ trợ vision (ảnh)."
            )

        api_key = self.get_api_key()
        if not api_key and self.format != "ollama":
            raise ProviderError(
                f"Chưa cấu hình API key (env: {self.config.get('api_key_env')}) "
                f"cho provider '{self.name}'."
            )

        model_to_use = self.get_model(model)
        # Xác định loại prompt: complicated + mode
        complicated = self._is_complicated(prompt)
        mode = self._get_mode(prompt)
        prompt_system = prompt or get_system_prompt(complicated=complicated, mode=mode)
        prompt_user = get_user_prompt(complicated=complicated, mode=mode)
        messages = self._build_messages(
            image_path, prompt_system, prompt_user
        )

        max_retries = int(self.env.get("MAX_RETRIES", "3"))
        retry_delay = int(self.env.get("RETRY_DELAY", "2"))
        timeout = int(self.env.get("REQUEST_TIMEOUT", "60"))

        last_error = None
        for attempt in range(max_retries):
            try:
                client = self._get_client()
                response = client.chat.completions.create(
                    model=model_to_use,
                    messages=messages,
                    temperature=0,
                    max_tokens=512,
                    timeout=timeout,
                )
                content = response.choices[0].message.content
                return (content or "").strip()
            except APIStatusError as e:
                last_error = e
                if e.status_code in (429, 500, 502, 503, 504):
                    if attempt < max_retries - 1:
                        wait = retry_delay * (attempt + 1)
                        print(f"[{self.name}] Retry {attempt + 1}/{max_retries} "
                              f"sau {wait}s (status {e.status_code})...")
                        time.sleep(wait)
                        continue
                raise ProviderError(f"{self.name} API error: {e}") from e
            except APIError as e:
                raise ProviderError(f"{self.name} API error: {e}") from e
            except Exception as e:
                last_error = e
                if attempt < max_retries - 1:
                    time.sleep(retry_delay)
                    continue
                raise ProviderError(f"{self.name} unexpected: {e}") from e

        raise ProviderError(f"{self.name} failed: {last_error}")

    def chat(self, messages: list, model: Optional[str] = None) -> str:
        """Chat completion đơn giản (text only)."""
        model_to_use = self.get_model(model)
        timeout = int(self.env.get("REQUEST_TIMEOUT", "60"))
        try:
            response = self._get_client().chat.completions.create(
                model=model_to_use,
                messages=messages,
                temperature=0,
                max_tokens=512,
                timeout=timeout,
            )
            return (response.choices[0].message.content or "").strip()
        except Exception as e:
            raise ProviderError(f"{self.name} chat error: {e}") from e
