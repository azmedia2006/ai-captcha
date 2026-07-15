"""
Text Captcha Solver - đọc text từ ảnh captcha.
Hỗ trợ: text captcha thường, complicated text (có noise, méo).
"""
import os
import json
import time
from datetime import datetime
from typing import Optional
from ..providers.base import (
    ProviderError,
    PROMPT_SYSTEM_NORMAL,
    PROMPT_SYSTEM_COMPLICATED,
    get_system_prompt,
)


# Re-export để giữ backward-compat với code cũ
DEFAULT_TEXT_PROMPT = PROMPT_SYSTEM_NORMAL
COMPLICATED_TEXT_PROMPT = PROMPT_SYSTEM_COMPLICATED


class TextCaptchaSolver:
    """Đọc text từ ảnh captcha qua AI provider."""

    def __init__(self, router, complicated: bool = False):
        """
        Args:
            router: instance của Router
            complicated: True nếu captcha phức tạp (noise, méo)
        """
        self.router = router
        self.complicated = complicated
        self.prompt = get_system_prompt(complicated)

    def solve(
        self,
        image_path: str,
        provider: Optional[str] = None,
        model: Optional[str] = None,
    ) -> dict:
        """
        Đọc captcha từ ảnh, trả về dict kết quả.

        Returns:
            dict: {
                "success": bool,
                "captcha_text": str,
                "provider": str,
                "model": str,
                "image_path": str,
                "timestamp": str,
                "duration_ms": int,
                "prompt_type": str,
                "error": str (nếu fail)
            }
        """
        if not os.path.exists(image_path):
            return {
                "success": False,
                "error": f"Không tìm thấy file ảnh: {image_path}",
                "image_path": image_path,
            }

        try:
            if provider:
                prov = self.router.get(provider)
            else:
                prov = self.router.get_default()
        except ProviderError as e:
            return {
                "success": False,
                "error": str(e),
                "image_path": image_path,
            }

        if not prov.is_configured():
            return {
                "success": False,
                "error": (
                    f"Provider '{provider or 'default'}' chưa cấu hình. "
                    f"Kiểm tra API key trong .env"
                ),
                "image_path": image_path,
            }

        if not prov.vision:
            return {
                "success": False,
                "error": f"Provider '{prov.name}' không hỗ trợ vision (ảnh).",
                "image_path": image_path,
            }

        model_to_use = prov.get_model(model)
        start = time.time()
        try:
            text = prov.read_image_text(image_path, model_to_use, self.prompt)
            duration_ms = int((time.time() - start) * 1000)
            return {
                "success": bool(text),
                "captcha_text": text,
                "provider": prov.name,
                "provider_alias": provider or "default",
                "model": model_to_use,
                "image_path": os.path.abspath(image_path),
                "timestamp": datetime.now().isoformat(timespec="seconds"),
                "duration_ms": duration_ms,
                "prompt_type": "complicated" if self.complicated else "normal",
            }
        except ProviderError as e:
            duration_ms = int((time.time() - start) * 1000)
            return {
                "success": False,
                "error": str(e),
                "provider": prov.name,
                "provider_alias": provider or "default",
                "model": model_to_use,
                "image_path": os.path.abspath(image_path),
                "timestamp": datetime.now().isoformat(timespec="seconds"),
                "duration_ms": duration_ms,
                "prompt_type": "complicated" if self.complicated else "normal",
            }

    def solve_batch(
        self,
        image_paths: list,
        provider: Optional[str] = None,
        model: Optional[str] = None,
    ) -> list:
        """Giải nhiều ảnh, trả về list kết quả."""
        return [self.solve(p, provider, model) for p in image_paths]
