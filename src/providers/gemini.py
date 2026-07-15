"""Google Gemini provider."""
import os
import time
from typing import Optional, Dict, Any
from .base import (
    BaseProvider,
    ProviderError,
    get_system_prompt,
    get_user_prompt,
)


class GeminiProvider(BaseProvider):
    """Provider cho Google Gemini API (google-genai SDK)."""

    def __init__(self, config: Dict[str, Any], env: Dict[str, str]):
        super().__init__(config, env)
        self._client = None
        self._init_client()

    def _init_client(self):
        """Khởi tạo genai client."""
        try:
            from google import genai
            api_key = self.get_api_key()
            if api_key:
                self._client = genai.Client(api_key=api_key)
            elif os.environ.get("GOOGLE_API_KEY"):
                self._client = genai.Client()
        except ImportError:
            self._client = None
        except Exception as e:
            print(f"[Gemini] Init warning: {e}")
            self._client = None

    def is_configured(self) -> bool:
        return self._client is not None and bool(self.get_api_key() or os.environ.get("GOOGLE_API_KEY"))

    def read_image_text(
        self,
        image_path: str,
        model: Optional[str] = None,
        prompt: Optional[str] = None,
    ) -> str:
        if not self.is_configured():
            raise ProviderError(
                "Gemini chưa cấu hình GOOGLE_API_KEY hoặc google-genai chưa cài."
            )

        try:
            from google.genai import types
        except ImportError:
            raise ProviderError("Thiếu package google-genai. Cài: pip install google-genai")

        model_to_use = self.get_model(model)
        # Gemini best-practice: dùng `system_instruction` qua GenerateContentConfig
        # cho rules/role, user prompt ngắn gọn cho task.
        complicated = self._is_complicated(prompt)
        mode = self._get_mode(prompt)
        system_instruction = prompt or get_system_prompt(complicated=complicated, mode=mode)
        user_text = get_user_prompt(complicated=complicated, mode=mode)

        with open(image_path, "rb") as f:
            image_bytes = f.read()

        max_retries = int(self.env.get("MAX_RETRIES", "3"))
        retry_delay = int(self.env.get("RETRY_DELAY", "2"))

        last_error = None
        for attempt in range(max_retries):
            try:
                response = self._client.models.generate_content(
                    model=model_to_use,
                    contents=[
                        types.Part.from_bytes(data=image_bytes, mime_type="image/png"),
                        user_text,
                    ],
                    config=types.GenerateContentConfig(
                        system_instruction=system_instruction,
                        temperature=0,
                        max_output_tokens=512,
                    ),
                )
                return (response.text or "").strip()
            except Exception as e:
                last_error = e
                if attempt < max_retries - 1:
                    time.sleep(retry_delay * (attempt + 1))
                    continue
                raise ProviderError(f"Gemini error: {e}") from e

        raise ProviderError(f"Gemini failed: {last_error}")

    def chat(self, messages: list, model: Optional[str] = None) -> str:
        if not self.is_configured():
            raise ProviderError("Gemini not configured")
        model_to_use = self.get_model(model)
        try:
            from google.genai import types
            text = ""
            for m in messages:
                if m["role"] == "user":
                    content = m["content"]
                    if isinstance(content, str):
                        text += content + "\n"
            response = self._client.models.generate_content(
                model=model_to_use,
                contents=text.strip(),
            )
            return (response.text or "").strip()
        except Exception as e:
            raise ProviderError(f"Gemini chat error: {e}") from e
