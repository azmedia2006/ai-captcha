"""
reCAPTCHA v2 Solver - giải captcha chọn ảnh theo yêu cầu (vd: "click all images with motorcycles").

Cần client cung cấp:
- Ảnh instruction (chứa text yêu cầu, vd: "select all squares with motorcycles")
- List ảnh tiles (3x3 = 9 ảnh nhỏ)
- Tọa độ hoặc index của từng tile

Workflow:
1. AI đọc instruction → trả về tên object (vd: "motorcycles")
2. AI check từng tile có chứa object đó không (parallel)
3. Trả về list index của các tile cần click
"""
import os
import io
import time
import base64
from datetime import datetime
from typing import Optional, List, Dict
from concurrent.futures import ThreadPoolExecutor

from ..providers.base import ProviderError, get_system_prompt


# === Prompt riêng cho từng bước ===
PROMPT_INSTRUCTION = (
    "You are an OCR engine. Look at the image — it contains a TEXT INSTRUCTION "
    "telling the user what to find in a grid of images.\n\n"
    "Your job: extract the SHORT OBJECT NAME that the user needs to find.\n\n"
    "Examples:\n"
    "  Image says 'select all squares with motorcycles'  →  motorcycles\n"
    "  Image says 'click all images containing traffic lights'  →  traffic lights\n"
    "  Image says 'pick the images with cats'  →  cats\n"
    "  Image says 'Choose all images with a bus'  →  bus\n"
    "  Image says 'Find the squares that contain a bicycle'  →  bicycle\n\n"
    "RULES:\n"
    "1. Output ONLY the object name (1-3 words in English).\n"
    "2. Use singular form when possible ('bus' not 'buses', 'cat' not 'cats').\n"
    "3. Do NOT include 'select', 'click', 'find', 'with', 'containing', etc.\n"
    "4. If unclear or no text, return 'unknown'.\n\n"
    "OUTPUT: just the object name, nothing else. No quotes, no markdown."
)

PROMPT_TILE_CHECK = (
    "You are an IMAGE CLASSIFIER for a CAPTCHA grid. "
    "Look at the small image and decide if it contains the target object.\n\n"
    "Target object: \"{OBJECT_NAME}\"\n\n"
    "OUTPUT FORMAT (strict): respond with EXACTLY one word, either:\n"
    "  'true'  — if the image contains the target object\n"
    "  'false' — if the image clearly does NOT contain the target object\n\n"
    "RULES:\n"
    "1. Output ONLY 'true' or 'false'. No quotes, no explanation, no markdown.\n"
    "2. The image is small and may be low-quality. Be FORGIVING:\n"
    "   - Partial views, blurry, or small objects still count as 'true'.\n"
    "   - If you can see the object even partially, answer 'true'.\n"
    "3. Only answer 'false' if the target object is genuinely absent\n"
    "   (e.g. you see something completely different, or the tile is just\n"
    "   sky/road/empty scene with no object at all).\n"
    "4. IMPORTANT: missing one correct tile causes CAPTCHA to reset and fail.\n"
    "   When in doubt, prefer 'true' over 'false'.\n\n"
    "OUTPUT: 'true' or 'false'"
)


class RecaptchaSolver:
    """Giải reCAPTCHA v2 bằng cách hỏi AI."""

    def __init__(self, router):
        self.router = router

    def get_object_name(
        self,
        instruction_image: str,
        provider: Optional[str] = None,
        model: Optional[str] = None,
    ) -> dict:
        """
        Bước 1: Đọc ảnh instruction → trả về tên object cần tìm.

        Returns: {
            "success": bool,
            "object_name": str,    # "motorcycles", "traffic lights", ...
            "provider": str,
            "model": str,
            "duration_ms": int,
        }
        """
        if not os.path.exists(instruction_image):
            return {"success": False, "error": f"File not found: {instruction_image}"}

        try:
            prov = self.router.get(provider) if provider else self.router.get_default()
        except ProviderError as e:
            return {"success": False, "error": str(e)}

        if not prov.is_configured():
            return {"success": False, "error": f"Provider '{prov.name}' chưa cấu hình API key"}

        if not prov.vision:
            return {"success": False, "error": f"Provider '{prov.name}' không hỗ trợ vision (cần model vision để đọc ảnh captcha)"}

        # Cảnh báo nếu model user chọn không phải vision (heuristic đơn giản)
        model_to_use = prov.get_model(model)
        _vision_keywords = ("vl", "vision", "gpt-4o", "gpt-4-vision", "gemini", "claude-3", "claude-3.5", "claude-3.7", "claude-sonnet-4", "opus-4", "sonnet-4", "haiku-4", "qwen-vl", "qvq", "pixtral", "llava", "grok-2-vision", "grok-vision", "moonshot-v1-8k-vision", "doubao-vision", "ep-2024", "glm-4v")
        if model and not any(k in model_to_use.lower() for k in _vision_keywords):
            print(
                f"[RecaptchaSolver] ⚠ Model '{model_to_use}' có vẻ KHÔNG phải vision model. "
                f"Nếu AI trả về rỗng/sai, hãy thử model có chứa 'vl' / 'vision' / 'gpt-4o' / 'gemini'."
            )

        start = time.time()
        try:
            text = prov.read_image_text(
                instruction_image, model_to_use, PROMPT_INSTRUCTION
            )
            # Clean output
            object_name = self._clean_object_name(text)
            duration_ms = int((time.time() - start) * 1000)
            if not object_name or object_name == "unknown":
                return {
                    "success": False,
                    "error": (
                        f"AI trả về rỗng/unknown. Có thể model '{model_to_use}' "
                        f"không phải vision model, hoặc ảnh instruction không rõ. "
                        f"Raw response: {text[:200]!r}"
                    ),
                    "object_name": object_name,
                    "provider": prov.name,
                    "model": model_to_use,
                    "raw_response": text,
                    "duration_ms": duration_ms,
                }
            return {
                "success": bool(object_name and object_name != "unknown"),
                "object_name": object_name,
                "provider": prov.name,
                "provider_alias": provider or "default",
                "model": model_to_use,
                "duration_ms": duration_ms,
            }
        except ProviderError as e:
            duration_ms = int((time.time() - start) * 1000)
            return {
                "success": False,
                "error": str(e),
                "provider": prov.name,
                "model": model_to_use,
                "duration_ms": duration_ms,
            }

    def check_tile(
        self,
        tile_index: int,
        tile_image: str,
        object_name: str,
        provider: Optional[str] = None,
        model: Optional[str] = None,
    ) -> dict:
        """
        Bước 2: Check 1 tile có chứa object không.

        Returns: {
            "tile_index": int,
            "contains_object": bool,
            "raw_response": str,
            "provider": str,
            "duration_ms": int,
        }
        """
        if not os.path.exists(tile_image):
            return {
                "tile_index": tile_index,
                "contains_object": False,
                "error": f"File not found: {tile_image}",
            }

        try:
            prov = self.router.get(provider) if provider else self.router.get_default()
        except ProviderError as e:
            return {"tile_index": tile_index, "contains_object": False, "error": str(e)}

        if not prov.is_configured() or not prov.vision:
            return {
                "tile_index": tile_index,
                "contains_object": False,
                "error": f"Provider '{prov.name}' không sẵn sàng",
            }

        prompt = PROMPT_TILE_CHECK.format(OBJECT_NAME=object_name)
        model_to_use = prov.get_model(model)

        start = time.time()
        try:
            text = prov.read_image_text(tile_image, model_to_use, prompt)
            contains = self._parse_bool_response(text)
            duration_ms = int((time.time() - start) * 1000)
            return {
                "tile_index": tile_index,
                "contains_object": contains,
                "raw_response": text,
                "provider": prov.name,
                "duration_ms": duration_ms,
            }
        except ProviderError as e:
            duration_ms = int((time.time() - start) * 1000)
            return {
                "tile_index": tile_index,
                "contains_object": False,
                "error": str(e),
                "duration_ms": duration_ms,
            }

    def check_tiles_parallel(
        self,
        tile_images: List[str],
        object_name: str,
        provider: Optional[str] = None,
        model: Optional[str] = None,
        max_workers: int = 9,
    ) -> list:
        """
        Bước 2 (parallel): Check nhiều tile cùng lúc để nhanh hơn.

        Args:
            tile_images: list đường dẫn ảnh tile (thường 9 ảnh 3x3)
            object_name: tên object cần tìm (từ bước 1)
            max_workers: số thread song song (mặc định 9 = check 9 tile cùng lúc)

        Returns: list các dict, sorted theo tile_index
        """
        tasks = [
            (i, path, object_name, provider, model)
            for i, path in enumerate(tile_images)
        ]
        results = []
        with ThreadPoolExecutor(max_workers=min(max_workers, len(tasks))) as executor:
            futures = [
                executor.submit(self._check_tile_task, task) for task in tasks
            ]
            for future in futures:
                try:
                    results.append(future.result())
                except Exception as e:
                    results.append({
                        "tile_index": -1,
                        "contains_object": False,
                        "error": str(e),
                    })
        # Sort theo tile_index
        results.sort(key=lambda x: x.get("tile_index", -1))
        return results

    def _check_tile_task(self, task):
        """Task helper cho ThreadPoolExecutor."""
        idx, path, obj, prov, model = task
        return self.check_tile(idx, path, obj, prov, model)

    def solve_full(
        self,
        instruction_image: str,
        tile_images: List[str],
        provider: Optional[str] = None,
        model: Optional[str] = None,
    ) -> dict:
        """
        Giải full reCAPTCHA: đọc instruction + check tiles → trả về indexes cần click.

        Returns: {
            "success": bool,
            "object_name": str,
            "tiles_to_click": list[int],     # indexes cần click
            "tiles_detail": list[dict],      # chi tiết từng tile
            "duration_ms": int,
            "provider": str,
            "model": str,
        }
        """
        start = time.time()

        # Bước 1: Đọc instruction
        obj_result = self.get_object_name(instruction_image, provider, model)
        if not obj_result.get("success"):
            return {
                "success": False,
                "error": obj_result.get("error", "Không đọc được instruction"),
                "duration_ms": int((time.time() - start) * 1000),
            }
        object_name = obj_result["object_name"]

        # Bước 2: Check tất cả tiles song song
        tiles_detail = self.check_tiles_parallel(
            tile_images, object_name, provider, model, max_workers=len(tile_images)
        )

        # Lấy indexes cần click
        tiles_to_click = [
            t["tile_index"] for t in tiles_detail
            if t.get("contains_object") is True
        ]

        duration_ms = int((time.time() - start) * 1000)
        return {
            "success": True,
            "object_name": object_name,
            "tiles_to_click": sorted(tiles_to_click),
            "tiles_count": len(tile_images),
            "matched_count": len(tiles_to_click),
            "tiles_detail": tiles_detail,
            "duration_ms": duration_ms,
            "provider": obj_result.get("provider"),
            "model": obj_result.get("model"),
        }

    @staticmethod
    def _clean_object_name(text: str) -> str:
        """Clean response từ AI: lấy object name sạch."""
        text = (text or "").strip()
        # Remove quotes
        text = text.strip('"\'`')
        # Remove trailing punctuation
        text = text.rstrip(".,;:!?")
        # Take first line / first word group
        text = text.split("\n")[0].strip()
        # Lowercase
        text = text.lower()
        # Remove "the " prefix
        for prefix in ["the ", "a ", "an "]:
            if text.startswith(prefix):
                text = text[len(prefix):]
        # Remove common words
        stop = {"select", "click", "find", "choose", "pick", "with", "containing", "shows", "show", "images", "image", "squares", "square", "pictures", "picture"}
        words = [w for w in text.split() if w not in stop]
        result = " ".join(words[:3]).strip()
        return result or "unknown"

    @staticmethod
    def _parse_bool_response(text: str) -> bool:
        """Parse 'true'/'false' từ response."""
        text = (text or "").strip().lower()
        # Strip quotes
        text = text.strip('"\'`').rstrip(".,;:!?")
        # First word
        first = text.split()[0] if text.split() else ""
        return first in ("true", "yes", "1", "y")
