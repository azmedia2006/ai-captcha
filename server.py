"""
FastAPI Server cho AI CAPTCHA Solver.

Cung cấp:
  - REST API giải captcha text bằng AI (25+ providers)
  - Tự động generate Swagger UI (/docs) và ReDoc (/redoc)
  - Web UI test tại /
  - Batch processing, health check, provider list

Chạy:
    python server.py                 # http://localhost:8000
    uvicorn server:app --reload      # dev mode
"""
import os
import sys
import io
import base64
import logging
from pathlib import Path
from datetime import datetime
from typing import Optional, List, Dict, Any

# Thêm thư mục gốc vào sys.path
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from dotenv import load_dotenv
load_dotenv(ROOT / ".env")

from fastapi import FastAPI, HTTPException, status, Path
from fastapi.responses import JSONResponse, HTMLResponse
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from PIL import Image

from src.router import Router
from src.captcha.text_solver import TextCaptchaSolver
from src.captcha.recaptcha_solver import RecaptchaSolver
from src.browser.solver import BrowserCaptchaSolver, BrowserTaskResult, PLAYWRIGHT_AVAILABLE
from src.providers.base import ProviderError


# ============================================================================
# Logging
# ============================================================================
logging.basicConfig(
    level=os.environ.get("LOG_LEVEL", "INFO"),
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("ai-captcha")


# ============================================================================
# Khởi tạo router (1 lần khi server start)
# ============================================================================
try:
    router = Router()
    logger.info(f"Router loaded {len(router.providers)} providers")
except Exception as e:
    logger.error(f"Router init failed: {e}")
    router = None


# ============================================================================
# FastAPI app — đầy đủ metadata cho auto-docs
# ============================================================================
DESCRIPTION = """
# 🤖 AI CAPTCHA Solver API

REST API giải captcha text bằng AI, hỗ trợ **25+ providers** (OpenAI, Gemini, Claude, Groq, OpenRouter, ...).

## Endpoints chính

- `POST /api/v1/text/solver` — đọc text captcha thường
- `POST /api/v1/complicated/solver` — đọc captcha có noise/méo
- `POST /api/v1/text/solver/batch` — giải nhiều ảnh (max 20)
- `GET  /api/v1/providers` — liệt kê providers
- `GET  /api/v1/health` — health check
- `POST /api/v1/test/{provider}` — test 1 provider nhanh
- `GET  /` — Web UI test thử

## Quy trình

1. Client gửi ảnh captcha dạng **base64** + chọn provider
2. Server validate ảnh → decode → lưu file tạm
3. Gọi AI provider (OpenAI / Gemini / Claude / ...)
4. Trả về JSON với `captcha_text` + metadata

## Authentication

Không cần API key phía client. **Điền key vào `.env`** server-side.

## Image format

Chấp nhận cả 2 dạng base64:
- Có prefix: `data:image/png;base64,iVBOR...`
- Không prefix: `iVBOR...` thuần

Hỗ trợ: PNG, JPEG, GIF, WebP (tự nhận từ magic bytes).
"""

tags_metadata = [
    {
        "name": "Solver",
        "description": (
            "**Endpoints chính** — giải mọi loại captcha bằng AI. Hỗ trợ:\n\n"
            "- 📷 **Text captcha** (thường + phức tạp có noise/méo): `/text/solver`, `/complicated/solver`, `/text/solver/batch`\n"
            "- 🧩 **reCAPTCHA v2** (Google): `/recaptcha/instruction`, `/recaptcha/tile/check`, `/recaptcha/solve`\n"
            "- 🌐 **Browser automation** (Playwright, mở trình duyệt thật): `/browser/solve`\n\n"
            "Tất cả đều nhận ảnh base64 + chọn provider/model, trả về JSON."
        ),
    },
    {
        "name": "Provider",
        "description": (
            "**Quản lý AI providers** — 25+ providers (OpenAI, Gemini, Claude, OpenRouter, Groq, ...):\n\n"
            "- `GET /api/v1/providers` — liệt kê + trạng thái cấu hình\n"
            "- `POST /api/v1/test/{provider}` — test kết nối nhanh"
        ),
    },
    {
        "name": "System",
        "description": (
            "**System endpoints** — health check, version, thông tin hệ thống:\n\n"
            "- `GET /api/v1/health` — health check tổng\n"
            "- `GET /api/v1/browser/health` — check Playwright\n"
            "- `GET /` — Web UI test thử"
        ),
    },
]

app = FastAPI(
    title="🤖 AI CAPTCHA Solver API",
    description=DESCRIPTION,
    version="1.0.0",
    contact={
        "name": "AI CAPTCHA Solver",
        "url": "https://github.com/your-repo/ai-captcha",
    },
    license_info={
        "name": "MIT",
    },
    openapi_tags=tags_metadata,
    docs_url="/docs",
    redoc_url="/redoc",
    openapi_url="/openapi.json",
    swagger_ui_parameters={
        "deepLinking": True,
        "displayRequestDuration": True,
        "docExpansion": "none",  # collapse all by default
        "defaultModelsExpandDepth": -1,  # hide schemas section
        "syntaxHighlight.theme": "monokai",
        "filter": True,
    },
    redoc_parameters={
        "hideDownloadButton": False,
        "expandResponses": "200,201",
    },
)

# CORS - cho phép gọi từ bất kỳ đâu
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ============================================================================
# Exception handler: trả JSON chi tiết cho lỗi 422 (validation)
# ============================================================================
from fastapi.exceptions import RequestValidationError
from fastapi.encoders import jsonable_encoder

@app.exception_handler(RequestValidationError)
async def validation_exception_handler(request, exc: RequestValidationError):
    """
    Mặc định FastAPI trả 422 với format khó đọc.
    Handler này đơn giản hoá + log ra terminal để debug dễ.
    """
    errors = exc.errors()
    # Log đầy đủ để dev xem trong terminal
    logger.warning(
        f"422 ValidationError on {request.method} {request.url.path}\n"
        f"  Body fields bị sai: {[e.get('loc') for e in errors]}\n"
        f"  Messages: {[e.get('msg') for e in errors]}"
    )
    return JSONResponse(
        status_code=422,
        content={
            "detail": "Request body không hợp lệ. Xem 'errors' bên dưới.",
            "errors": jsonable_encoder(errors),
            "hint": (
                "Đảm bảo body JSON có đúng field 'target_url' (string, bắt buộc). "
                "Các field khác (captcha_type, provider, model, headless, ...) đều OPTIONAL, "
                "có thể bỏ trống."
            ),
        },
    )

# ============================================================================
# Pydantic Models — đầy đủ mô tả cho auto-docs
# ============================================================================

class CaptchaRequest(BaseModel):
    """
    **Request body cho text captcha solver.**

    Gửi ảnh dạng base64 + chọn provider/model.
    """
    img_base64: str = Field(
        ...,
        description=(
            "**Ảnh captcha dạng base64.** Có thể kèm hoặc không kèm prefix.\n\n"
            "- Có prefix: `data:image/png;base64,iVBOR...`\n"
            "- Không prefix: `iVBOR...`\n\n"
            "Hỗ trợ: PNG, JPEG, GIF, WebP."
        ),
        examples=[
            "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNkYPhfDwAChwGA60e6kgAAAABJRU5ErkJggg==",
        ],
    )
    provider: Optional[str] = Field(
        None,
        description=(
            "**Provider alias** (vd: `openai`, `gemini`, `openrouter`, `groq`, ...). "
            "Để trống = dùng `DEFAULT_PROVIDER` trong `.env`."
        ),
        examples=["openai", "gemini", "openrouter"],
    )
    model: Optional[str] = Field(
        None,
        description=(
            "**Tên model cụ thể** (vd: `gpt-4o`, `gemini-2.5-pro`). "
            "Để trống = dùng `DEFAULT_MODEL` của provider trong `.env`."
        ),
        examples=["gpt-4o", "gemini-2.5-pro", "openai/gpt-4o"],
    )
    prompt: Optional[str] = Field(
        None,
        description=(
            "**Custom system prompt** (tùy chọn, nâng cao). "
            "Mặc định server tự chọn prompt tối ưu cho OCR captcha."
        ),
        examples=[
            "Read the captcha. Output only the characters, exact case, no explanation.",
        ],
    )

    model_config = {
        "json_schema_extra": {
            "example": {
                "img_base64": "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNkYPhfDwAChwGA60e6kgAAAABJRU5ErkJggg==",
                "provider": "openai",
                "model": "gpt-4o",
            }
        }
    }


class CaptchaBatchRequest(BaseModel):
    """
    **Request cho batch solver** — gửi nhiều ảnh cùng lúc (max 20).
    """
    images_base64: List[str] = Field(
        ...,
        description="**List các ảnh base64**. Tối đa 20 ảnh mỗi request.",
        min_length=1,
        max_length=20,
    )
    provider: Optional[str] = Field(
        None,
        description="Provider alias. Để trống = dùng default.",
    )
    model: Optional[str] = Field(
        None,
        description="Tên model. Để trống = dùng default.",
    )
    prompt: Optional[str] = Field(
        None,
        description="Custom prompt (áp dụng cho tất cả ảnh).",
    )

    model_config = {
        "json_schema_extra": {
            "example": {
                "images_base64": [
                    "data:image/png;base64,iVBORw0KGgo...",
                    "data:image/jpeg;base64,/9j/4AAQSkZJRg...",
                ],
                "provider": "openai",
            }
        }
    }


class CaptchaResponse(BaseModel):
    """
    **Response chuẩn** cho 1 captcha.
    """
    success: bool = Field(..., description="`true` nếu đọc thành công (có text).")
    captcha_text: Optional[str] = Field(
        None,
        description="**Text captcha đã đọc được**. `null` nếu thất bại.",
    )
    provider: Optional[str] = Field(None, description="Tên provider (vd: 'OpenAI', 'Google Gemini').")
    provider_alias: Optional[str] = Field(None, description="Alias provider (vd: 'openai', 'gemini').")
    model: Optional[str] = Field(None, description="Model đã dùng.")
    timestamp: str = Field(..., description="ISO timestamp.")
    duration_ms: int = Field(..., description="Thời gian xử lý (ms).")
    prompt_type: Optional[str] = Field(
        None,
        description="Loại prompt: `normal`, `complicated`, `minimal`, `custom`.",
    )
    error: Optional[str] = Field(None, description="Mô tả lỗi nếu `success=false`.")
    request_id: Optional[str] = Field(None, description="ID duy nhất của request.")
    image_path: Optional[str] = Field(None, description="Đường dẫn file tạm (debug).")


class BatchResponse(BaseModel):
    """**Response cho batch solver**."""
    total: int = Field(..., description="Tổng số ảnh.")
    success_count: int = Field(..., description="Số ảnh đọc thành công.")
    results: List[CaptchaResponse] = Field(..., description="Chi tiết từng ảnh.")


class ProviderInfo(BaseModel):
    """**Thông tin 1 provider**."""
    alias: str = Field(..., description="Alias để gọi trong API (vd: 'openai').")
    name: str = Field(..., description="Tên đầy đủ (vd: 'OpenAI').")
    format: str = Field(..., description="Format API: openai, gemini, claude, ollama.")
    vision: bool = Field(..., description="Hỗ trợ ảnh (vision).")
    default_model: str = Field(..., description="Model mặc định.")
    configured: bool = Field(..., description="Đã có API key chưa.")
    api_key_env: Optional[str] = Field(None, description="Tên env var chứa API key.")
    base_url_env: Optional[str] = Field(None, description="Tên env var chứa base URL.")


class ProviderListResponse(BaseModel):
    """**Response cho GET /providers**."""
    providers: List[ProviderInfo] = Field(..., description="Danh sách providers.")
    total: int = Field(..., description="Tổng số providers.")
    vision_ready: int = Field(..., description="Số providers vision đã cấu hình.")


class HealthResponse(BaseModel):
    """**Response cho health check**."""
    status: str = Field(..., description="'ok' nếu server sẵn sàng.")
    timestamp: str = Field(..., description="ISO timestamp.")
    router_loaded: bool = Field(..., description="Router đã load chưa.")
    providers_count: int = Field(..., description="Số providers đã load.")
    version: str = Field(..., description="Phiên bản API.")


class TestResponse(BaseModel):
    """**Response cho test provider**."""
    success: bool
    provider: str
    alias: str
    model: str
    response: Optional[str] = None
    error: Optional[str] = None


class RecaptchaInstructionRequest(BaseModel):
    """**Request đọc instruction reCAPTCHA** — ảnh chứa text yêu cầu."""
    img_base64: str = Field(..., description="Ảnh instruction dạng base64")
    provider: Optional[str] = Field(None, description="Provider alias")
    model: Optional[str] = Field(None, description="Model cụ thể")


class RecaptchaInstructionResponse(BaseModel):
    """**Response đọc instruction** — trả về tên object cần tìm."""
    success: bool
    object_name: Optional[str] = Field(None, description="Tên object AI đọc được, vd: 'motorcycles'")
    provider: Optional[str] = None
    provider_alias: Optional[str] = None
    model: Optional[str] = None
    duration_ms: int
    timestamp: str
    error: Optional[str] = None


class RecaptchaTileCheckRequest(BaseModel):
    """**Request check 1 tile**."""
    img_base64: str = Field(..., description="Ảnh tile dạng base64")
    object_name: str = Field(..., description="Object cần tìm (từ instruction)")
    tile_index: int = Field(0, description="Index của tile (để debug)")
    provider: Optional[str] = None
    model: Optional[str] = None


class RecaptchaTileCheckResponse(BaseModel):
    """**Response check 1 tile**."""
    success: bool
    tile_index: int
    contains_object: bool
    raw_response: Optional[str] = None
    provider: Optional[str] = None
    model: Optional[str] = None
    duration_ms: int
    timestamp: str
    error: Optional[str] = None


class RecaptchaSolveRequest(BaseModel):
    """**Request giải full reCAPTCHA** — gửi instruction + list tiles cùng lúc."""
    instruction_base64: str = Field(..., description="Ảnh instruction dạng base64")
    tiles_base64: List[str] = Field(..., description="List ảnh tile (3x3=9 ảnh), tối đa 16")
    provider: Optional[str] = None
    model: Optional[str] = None


class RecaptchaTileDetail(BaseModel):
    tile_index: int
    contains_object: bool
    raw_response: Optional[str] = None
    duration_ms: int
    error: Optional[str] = None


class RecaptchaSolveResponse(BaseModel):
    """**Response giải full reCAPTCHA** — trả về list indexes cần click."""
    success: bool
    object_name: Optional[str] = None
    tiles_to_click: List[int] = Field(default_factory=list, description="List index các tile cần click (0-based)")
    tiles_count: int
    matched_count: int
    tiles_detail: List[RecaptchaTileDetail] = Field(default_factory=list)
    provider: Optional[str] = None
    model: Optional[str] = None
    duration_ms: int
    timestamp: str
    error: Optional[str] = None


class BrowserSolveRequest(BaseModel):
    """**Request mở browser và giải captcha trên 1 URL**."""
    target_url: str = Field(
        ...,
        description=(
            "**URL mục tiêu** cần mở trong browser. "
            "Phải bắt đầu bằng `http://` hoặc `https://`.\n\n"
            "Ví dụ: `https://2captcha.com/demo/recaptcha-v2`"
        ),
        examples=["https://2captcha.com/demo/recaptcha-v2", "https://example.com/login"],
    )
    captcha_type: Optional[str] = Field(
        default=None,
        description=(
            "**Loại captcha** cần giải. Có thể bỏ trống để **tự động phát hiện** (recommended).\n\n"
            "- `null` hoặc bỏ trống: **auto-detect** — server sẽ tự tìm reCAPTCHA / hCaptcha / text captcha trên trang\n"
            "- `recaptcha_v2`: ép kiểu reCAPTCHA v2\n"
            "- `hcaptcha`: ép kiểu hCaptcha\n"
            "- `text`: ép kiểu text captcha đơn giản"
        ),
        examples=[None, "recaptcha_v2", "hcaptcha", "text"],
    )
    provider: Optional[str] = Field(
        default=None,
        description=(
            "**AI provider** alias. Bỏ trống = dùng `DEFAULT_PROVIDER` trong `.env`.\n\n"
            "Ví dụ: `openai`, `gemini`, `openrouter`, `groq`, ..."
        ),
        examples=["openai", "gemini"],
    )
    model: Optional[str] = Field(
        default=None,
        description="**Tên model** cụ thể. Bỏ trống = dùng default của provider.",
        examples=["gpt-4o", "gemini-2.5-pro"],
    )
    headless: bool = Field(
        default_factory=lambda: os.environ.get("BROWSER_HEADLESS", "true").lower() != "false",
        description=(
            "**Chế độ hiển thị browser**:\n"
            "- `true`: chạy ngầm, không hiện browser\n"
            "- `false`: **hiện browser lên** (hữu ích khi debug để xem nó click gì)\n\n"
            "Mặc định đọc từ biến `BROWSER_HEADLESS` trong `.env`."
        ),
        examples=[True, False],
    )
    browser_type: str = Field(
        default_factory=lambda: os.environ.get("BROWSER_TYPE", "chromium"),
        description="**Loại browser**: `chromium` (mặc định, khuyên dùng) | `firefox` | `webkit`",
        examples=["chromium", "firefox", "webkit"],
    )
    slow_mo: int = Field(
        default_factory=lambda: int(os.environ.get("BROWSER_SLOW_MO", "0")),
        description=(
            "**Delay giữa các action** (ms). Mặc định `0` = nhanh nhất. "
            "Tăng lên 100-500 để mô phỏng người thật, tránh bị anti-bot phát hiện.\n\n"
            "Mặc định đọc từ biến `BROWSER_SLOW_MO` trong `.env`."
        ),
        examples=[0, 100, 300, 500],
    )
    max_retries: int = Field(
        default=3,
        description="**Số lần thử lại** nếu giải fail. Mặc định 3.",
        examples=[1, 3, 5],
    )
    wait_timeout: int = Field(
        default=30,
        description="**Timeout** chờ captcha xuất hiện trên trang (giây). Mặc định 30.",
        examples=[15, 30, 60],
    )

    model_config = {
        "json_schema_extra": {
            "examples": [
                {
                    "summary": "Đơn giản nhất (auto-detect, headless)",
                    "value": {
                        "target_url": "https://2captcha.com/demo/recaptcha-v2",
                    },
                },
                {
                    "summary": "Có chỉ định provider + hiện browser (debug)",
                    "value": {
                        "target_url": "https://2captcha.com/demo/recaptcha-v2",
                        "captcha_type": "recaptcha_v2",
                        "provider": "openai",
                        "model": "gpt-4o",
                        "headless": False,
                        "slow_mo": 500,
                    },
                },
                {
                    "summary": "hCaptcha với Gemini",
                    "value": {
                        "target_url": "https://example.com/page-with-hcaptcha",
                        "captcha_type": "hcaptcha",
                        "provider": "gemini",
                    },
                },
            ]
        }
    }


class BrowserStepInfo(BaseModel):
    """Thông tin 1 step trong quá trình giải."""
    step: str
    ts: Optional[str] = None
    attempt: Optional[int] = None
    error: Optional[str] = None
    type: Optional[str] = None
    title: Optional[str] = None
    url: Optional[str] = None
    info: Optional[str] = None
    object_name: Optional[str] = None
    tiles: Optional[int] = None
    clicked: Optional[List[int]] = None
    text: Optional[str] = None
    tile: Optional[int] = None


class BrowserSolveResponse(BaseModel):
    """**Response giải captcha trên browser**."""
    success: bool
    target_url: str
    captcha_type: str
    object_name: Optional[str] = None
    tiles_clicked: List[int] = Field(default_factory=list)
    text_solved: Optional[str] = None
    duration_ms: int
    timestamp: str
    page_title: Optional[str] = None
    page_url_final: Optional[str] = None
    screenshot_path: Optional[str] = None
    steps: List[Dict[str, Any]] = Field(default_factory=list)
    error: Optional[str] = None


# ============================================================================
# Helper functions
# ============================================================================
def _decode_base64_to_tempfile(b64_string: str) -> str:
    """
    Decode base64 string thành file tạm, trả về đường dẫn.
    Tự động xử lý cả 2 dạng: có prefix và không prefix.
    """
    # Bỏ prefix nếu có
    if "," in b64_string and b64_string.startswith("data:"):
        b64_string = b64_string.split(",", 1)[1]

    # Validate base64
    try:
        img_bytes = base64.b64decode(b64_string, validate=True)
    except Exception as e:
        raise ValueError(f"Base64 không hợp lệ: {e}")

    if len(img_bytes) < 100:
        raise ValueError("Ảnh quá nhỏ (< 100 bytes), có thể không phải ảnh hợp lệ")

    # Xác định extension từ magic bytes
    ext = "png"
    if img_bytes.startswith(b"\xff\xd8"):
        ext = "jpg"
    elif img_bytes.startswith(b"\x89PNG"):
        ext = "png"
    elif img_bytes.startswith(b"GIF"):
        ext = "gif"
    elif img_bytes[:4] == b"RIFF" and img_bytes[8:12] == b"WEBP":
        ext = "webp"

    # Validate bằng PIL
    try:
        img = Image.open(io.BytesIO(img_bytes))
        img.verify()
    except Exception as e:
        raise ValueError(f"File không phải ảnh hợp lệ: {e}")

    # Lưu file tạm
    tmp_dir = ROOT / "data" / "screenshots"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    tmp_path = tmp_dir / f"api_{timestamp}.{ext}"

    with open(tmp_path, "wb") as f:
        f.write(img_bytes)

    return str(tmp_path)


def _cleanup_tempfile(path: str):
    """Xóa file tạm (best-effort)."""
    try:
        if path and os.path.exists(path):
            os.remove(path)
    except Exception as e:
        logger.warning(f"Không xóa được file tạm {path}: {e}")


def _build_response(result: dict, request_id: str = None) -> dict:
    """Chuẩn hóa response từ solver."""
    if request_id:
        result["request_id"] = request_id
    return result


# ============================================================================
# Routes
# ============================================================================

# ----- Web UI -----
@app.get(
    "/",
    response_class=HTMLResponse,
    summary="🏠 Web UI",
    description="Trang web test nhanh — upload ảnh, chọn provider, xem kết quả JSON.",
    tags=["System"],
)
async def root():
    """Web UI test nhanh — upload ảnh captcha và xem kết quả ngay trên browser."""
    return """
<!DOCTYPE html>
<html>
<head>
    <meta charset="UTF-8">
    <title>AI CAPTCHA Solver</title>
    <style>
        body { font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
               max-width: 800px; margin: 40px auto; padding: 20px; background: #f5f5f5; }
        .container { background: white; padding: 30px; border-radius: 10px; box-shadow: 0 2px 10px rgba(0,0,0,0.1); }
        h1 { color: #333; }
        .links { margin: 10px 0; }
        .links a { color: #007bff; text-decoration: none; margin-right: 15px; }
        .links a:hover { text-decoration: underline; }
        .upload-area { border: 2px dashed #ccc; padding: 30px; text-align: center; border-radius: 8px; cursor: pointer; transition: all 0.2s; }
        .upload-area:hover { border-color: #007bff; background: #f0f8ff; }
        input, select { padding: 8px; margin: 5px 0; width: 100%; box-sizing: border-box; border: 1px solid #ddd; border-radius: 4px; }
        button { background: #007bff; color: white; padding: 10px 20px; border: none; border-radius: 4px; cursor: pointer; margin-top: 10px; }
        button:hover:not(:disabled) { background: #0056b3; }
        button:disabled { background: #ccc; cursor: not-allowed; }
        .result { margin-top: 20px; padding: 15px; background: #f8f9fa; border-radius: 4px; white-space: pre-wrap; font-family: monospace; max-height: 400px; overflow: auto; }
        img { max-width: 100%; margin-top: 10px; border: 1px solid #ddd; border-radius: 4px; }
        label { display: block; margin-top: 10px; font-weight: 500; color: #555; }
    </style>
</head>
<body>
    <div class="container">
        <h1>🤖 AI CAPTCHA Solver</h1>
        <div class="links">
            <a href="/docs" target="_blank">📚 Swagger UI</a>
            <a href="/redoc" target="_blank">📖 ReDoc</a>
            <a href="/api/v1/providers" target="_blank">🔌 Providers</a>
            <a href="/api/v1/health" target="_blank">❤️ Health</a>
        </div>
        <p>Upload ảnh captcha → AI sẽ đọc text trong ảnh</p>

        <label>Provider:</label>
        <select id="provider">
            <option value="">default (theo .env)</option>
        </select>

        <label>Model (optional):</label>
        <input id="model" placeholder="Để trống = dùng model mặc định">

        <div class="upload-area" onclick="document.getElementById('file').click()">
            <p>📁 Click để chọn ảnh captcha</p>
            <input type="file" id="file" accept="image/*" style="display:none">
            <img id="preview" style="display:none">
        </div>

        <button id="solveBtn" onclick="solve()" disabled>🔍 Giải captcha</button>

        <div class="result" id="result" style="display:none"></div>
    </div>

    <script>
        // Load providers
        fetch('/api/v1/providers').then(r => r.json()).then(data => {
            const sel = document.getElementById('provider');
            data.providers.forEach(p => {
                if (p.configured && p.vision) {
                    const opt = document.createElement('option');
                    opt.value = p.alias;
                    opt.textContent = `${p.alias} (${p.name})`;
                    sel.appendChild(opt);
                }
            });
        });

        document.getElementById('file').onchange = (e) => {
            const f = e.target.files[0];
            if (f) {
                const reader = new FileReader();
                reader.onload = (ev) => {
                    document.getElementById('preview').src = ev.target.result;
                    document.getElementById('preview').style.display = 'block';
                    document.getElementById('solveBtn').disabled = false;
                };
                reader.readAsDataURL(f);
            }
        };

        async function solve() {
            const file = document.getElementById('file').files[0];
            if (!file) return;

            const provider = document.getElementById('provider').value;
            const model = document.getElementById('model').value;

            const reader = new FileReader();
            reader.onload = async (ev) => {
                const b64 = ev.target.result;
                document.getElementById('solveBtn').disabled = true;
                document.getElementById('solveBtn').textContent = '⏳ Đang xử lý...';
                document.getElementById('result').style.display = 'block';
                document.getElementById('result').textContent = 'Đang gọi AI...';

                try {
                    const r = await fetch('/api/v1/text/solver', {
                        method: 'POST',
                        headers: {'Content-Type': 'application/json'},
                        body: JSON.stringify({
                            img_base64: b64,
                            provider: provider || null,
                            model: model || null
                        })
                    });
                    const data = await r.json();
                    document.getElementById('result').textContent = JSON.stringify(data, null, 2);
                } catch (err) {
                    document.getElementById('result').textContent = 'Lỗi: ' + err.message;
                }
                document.getElementById('solveBtn').disabled = false;
                document.getElementById('solveBtn').textContent = '🔍 Giải captcha';
            };
            reader.readAsDataURL(file);
        }
    </script>
</body>
</html>
    """


# ----- System -----
@app.get(
    "/api/v1/health",
    response_model=HealthResponse,
    summary="❤️ Health check",
    description="Kiểm tra server có hoạt động không, router đã load chưa, có bao nhiêu providers.",
    tags=["System"],
)
async def health():
    """Health check endpoint — dùng cho monitoring/load balancer."""
    return {
        "status": "ok" if router else "degraded",
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "router_loaded": router is not None,
        "providers_count": len(router.providers) if router else 0,
        "version": "1.0.0",
    }


# ----- Provider -----
@app.get(
    "/api/v1/providers",
    response_model=ProviderListResponse,
    summary="🔌 Liệt kê providers",
    description="Trả về danh sách tất cả 25+ providers đang được hỗ trợ, kèm trạng thái cấu hình (đã có API key chưa).",
    tags=["Provider"],
)
async def list_providers():
    """
    Liệt kê providers.

    Trả về:
    - `providers`: list đầy đủ thông tin từng provider
    - `total`: tổng số
    - `vision_ready`: số providers vision đã cấu hình sẵn sàng dùng
    """
    if not router:
        raise HTTPException(status_code=503, detail="Router chưa khởi tạo")
    return {
        "providers": router.list_providers(),
        "total": len(router.providers),
        "vision_ready": len(router.list_vision_providers()),
    }


@app.post(
    "/api/v1/test/{provider_alias}",
    response_model=TestResponse,
    summary="🧪 Test provider nhanh",
    description="Gửi 1 prompt đơn giản ('Reply with exactly: OK') để kiểm tra kết nối tới provider.",
    tags=["Provider"],
)
async def test_provider(
    provider_alias: str = Path(  # noqa
        ..., description="Alias của provider cần test, vd: 'openai', 'gemini', 'openrouter'."
    )
):
    """
    Test nhanh 1 provider.

    Hữu ích khi:
    - Vừa điền API key mới, muốn kiểm tra key có hợp lệ không
    - So sánh tốc độ giữa các providers
    - Debug khi 1 provider lỗi

    Trả về response text + status code 200 nếu OK.
    """
    if not router:
        raise HTTPException(status_code=503, detail="Router chưa khởi tạo")
    try:
        prov = router.get(provider_alias)
    except ProviderError as e:
        raise HTTPException(status_code=404, detail=str(e))

    if not prov.is_configured():
        raise HTTPException(
            status_code=400,
            detail=f"Provider '{prov.name}' chưa cấu hình API key trong .env"
        )

    try:
        response = prov.chat(
            messages=[{"role": "user", "content": "Reply with exactly: OK"}],
        )
        return {
            "success": True,
            "provider": prov.name,
            "alias": provider_alias,
            "model": prov.default_model,
            "response": response,
        }
    except Exception as e:
        return JSONResponse(
            status_code=500,
            content={
                "success": False,
                "provider": prov.name,
                "alias": provider_alias,
                "model": prov.default_model,
                "error": str(e),
            },
        )


# ----- Solver -----
@app.post(
    "/api/v1/text/solver",
    response_model=CaptchaResponse,
    summary="📷 Đọc text captcha thường",
    description="Đọc text từ ảnh captcha thường (font rõ, không noise). Gửi ảnh dạng base64.",
    tags=["Solver"],
    responses={
        200: {"description": "Thành công — trả về text captcha"},
        400: {"description": "Ảnh base64 không hợp lệ"},
        404: {"description": "Provider không tồn tại"},
        500: {"description": "Lỗi server / API provider"},
    },
)
async def solve_text_captcha(req: CaptchaRequest):
    """
    Đọc text captcha thường.

    - **Method**: `POST`
    - **Content-Type**: `application/json`
    - **Body**: xem schema `CaptchaRequest`
    - **Response**: JSON với `captcha_text` + metadata

    ### Ví dụ với curl:
    ```bash
    B64=$(base64 -w 0 captcha.png)
    curl -X POST http://localhost:8000/api/v1/text/solver \\
      -H "Content-Type: application/json" \\
      -d "{\\"img_base64\\": \\"data:image/png;base64,$B64\\", \\"provider\\": \\"openai\\"}"
    ```

    ### Ví dụ với Python:
    ```python
    import base64, requests
    with open("captcha.png", "rb") as f:
        b64 = base64.b64encode(f.read()).decode()
    r = requests.post(
        "http://localhost:8000/api/v1/text/solver",
        json={"img_base64": f"data:image/png;base64,{b64}", "provider": "openai"}
    )
    print(r.json())
    ```
    """
    if not router:
        raise HTTPException(status_code=503, detail="Router chưa khởi tạo")

    request_id = datetime.now().strftime("%Y%m%d%H%M%S%f")

    # Decode base64 → file tạm
    try:
        tmp_path = _decode_base64_to_tempfile(req.img_base64)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))

    try:
        # Nếu có custom prompt → gọi trực tiếp provider
        if req.prompt:
            try:
                prov = router.get(req.provider) if req.provider else router.get_default()
                if not prov.is_configured():
                    raise ProviderError(f"Provider '{prov.name}' chưa cấu hình")
                import time as _time
                start = _time.time()
                text = prov.read_image_text(
                    tmp_path, model=req.model, prompt=req.prompt
                )
                result = {
                    "success": bool(text),
                    "captcha_text": text,
                    "provider": prov.name,
                    "provider_alias": req.provider or "default",
                    "model": prov.get_model(req.model),
                    "image_path": os.path.abspath(tmp_path),
                    "timestamp": datetime.now().isoformat(timespec="seconds"),
                    "duration_ms": int((_time.time() - start) * 1000),
                    "prompt_type": "custom",
                }
            except ProviderError as e:
                result = {"success": False, "error": str(e), "timestamp": datetime.now().isoformat(timespec="seconds"), "duration_ms": 0}
        else:
            solver = TextCaptchaSolver(router, complicated=False)
            result = solver.solve(tmp_path, req.provider, req.model)

        result = _build_response(result, request_id)
        return JSONResponse(
            content=result,
            status_code=200 if result.get("success") else 500,
        )
    except Exception as e:
        logger.exception(f"Solver error: {e}")
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        _cleanup_tempfile(tmp_path)


@app.post(
    "/api/v1/complicated/solver",
    response_model=CaptchaResponse,
    summary="📷🔥 Đọc text captcha phức tạp (noise/méo)",
    description="Đọc text từ ảnh captcha có **noise, distortion, warped font, strikethrough** — dùng prompt nâng cao hơn.",
    tags=["Solver"],
    responses={
        200: {"description": "Thành công"},
        400: {"description": "Ảnh không hợp lệ"},
        500: {"description": "Lỗi server"},
    },
)
async def solve_complicated_text_captcha(req: CaptchaRequest):
    """
    Đọc text captcha phức tạp.

    Tự động dùng **prompt methodology 5 bước** (SCAN → REMOVE NOISE → SEGMENT → MATCH → PRESERVE CASE) để xử lý:
    - Noise lines (đường gạch ngang/dọc)
    - Overlapping characters
    - Warped fonts
    - Gradient backgrounds
    - Strikethroughs
    - Color shifts
    """
    if not router:
        raise HTTPException(status_code=503, detail="Router chưa khởi tạo")

    request_id = datetime.now().strftime("%Y%m%d%H%M%S%f")

    try:
        tmp_path = _decode_base64_to_tempfile(req.img_base64)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))

    try:
        if req.prompt:
            try:
                prov = router.get(req.provider) if req.provider else router.get_default()
                if not prov.is_configured():
                    raise ProviderError(f"Provider '{prov.name}' chưa cấu hình")
                import time as _time
                start = _time.time()
                text = prov.read_image_text(
                    tmp_path, model=req.model, prompt=req.prompt
                )
                result = {
                    "success": bool(text),
                    "captcha_text": text,
                    "provider": prov.name,
                    "provider_alias": req.provider or "default",
                    "model": prov.get_model(req.model),
                    "image_path": os.path.abspath(tmp_path),
                    "timestamp": datetime.now().isoformat(timespec="seconds"),
                    "duration_ms": int((_time.time() - start) * 1000),
                    "prompt_type": "complicated_custom",
                }
            except ProviderError as e:
                result = {"success": False, "error": str(e), "timestamp": datetime.now().isoformat(timespec="seconds"), "duration_ms": 0}
        else:
            solver = TextCaptchaSolver(router, complicated=True)
            result = solver.solve(tmp_path, req.provider, req.model)

        result = _build_response(result, request_id)
        return JSONResponse(
            content=result,
            status_code=200 if result.get("success") else 500,
        )
    except Exception as e:
        logger.exception(f"Solver error: {e}")
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        _cleanup_tempfile(tmp_path)


@app.post(
    "/api/v1/text/solver/batch",
    response_model=BatchResponse,
    summary="📷📚 Batch solver (nhiều ảnh)",
    description="Gửi tối đa **20 ảnh** cùng lúc, server sẽ giải tuần tự và trả về kết quả cho từng ảnh.",
    tags=["Solver"],
    responses={
        200: {"description": "Thành công — kèm số lượng đã giải được"},
        400: {"description": "Quá nhiều ảnh (>20) hoặc ảnh lỗi"},
        500: {"description": "Lỗi server"},
    },
)
async def solve_batch(req: CaptchaBatchRequest):
    """
    Batch solver — giải nhiều captcha cùng lúc.

    - **Giới hạn**: 20 ảnh / request
    - **Xử lý**: tuần tự (sequential)
    - **Response**: list kết quả cho từng ảnh + tổng kết

    Use case: scrape nhiều captcha một lúc, automation workflow.
    """
    if not router:
        raise HTTPException(status_code=503, detail="Router chưa khởi tạo")

    results = []
    tmp_paths = []
    try:
        solver = TextCaptchaSolver(router, complicated=False)
        for idx, b64 in enumerate(req.images_base64):
            try:
                tmp_path = _decode_base64_to_tempfile(b64)
                tmp_paths.append(tmp_path)
                if req.prompt:
                    prov = router.get(req.provider) if req.provider else router.get_default()
                    if prov.is_configured():
                        import time as _time
                        start = _time.time()
                        text = prov.read_image_text(tmp_path, model=req.model, prompt=req.prompt)
                        result = {
                            "success": bool(text),
                            "captcha_text": text,
                            "provider": prov.name,
                            "provider_alias": req.provider or "default",
                            "model": prov.get_model(req.model),
                            "image_path": os.path.abspath(tmp_path),
                            "timestamp": datetime.now().isoformat(timespec="seconds"),
                            "duration_ms": int((_time.time() - start) * 1000),
                            "prompt_type": "custom",
                        }
                    else:
                        result = {"success": False, "error": "Provider not configured", "timestamp": datetime.now().isoformat(timespec="seconds"), "duration_ms": 0}
                else:
                    result = solver.solve(tmp_path, req.provider, req.model)
                result["batch_index"] = idx
                results.append(result)
            except ValueError as e:
                results.append({
                    "success": False,
                    "error": f"Image {idx}: {str(e)}",
                    "batch_index": idx,
                    "timestamp": datetime.now().isoformat(timespec="seconds"),
                    "duration_ms": 0,
                })
            except Exception as e:
                results.append({
                    "success": False,
                    "error": f"Image {idx}: {str(e)}",
                    "batch_index": idx,
                    "timestamp": datetime.now().isoformat(timespec="seconds"),
                    "duration_ms": 0,
                })

        return {
            "total": len(results),
            "success_count": sum(1 for r in results if r.get("success")),
            "results": results,
        }
    finally:
        for p in tmp_paths:
            _cleanup_tempfile(p)


# ----- Browser Automation (Playwright) -----
@app.post(
    "/api/v1/browser/solve",
    response_model=BrowserSolveResponse,
    summary="🌐 Mở browser + giải captcha trên 1 URL",
    description="Dùng **Playwright** (thay Selenium) để mở browser, vào URL mục tiêu, tìm captcha, screenshot, gọi AI, click tự động. Hỗ trợ reCAPTCHA v2, hCaptcha, text captcha.",
    tags=["Solver"],
    responses={
        200: {"description": "Thành công"},
        400: {"description": "Request không hợp lệ"},
        500: {"description": "Lỗi server"},
        503: {"description": "Playwright chưa cài"},
    },
)
async def browser_solve(req: BrowserSolveRequest):
    """
    Mở browser, navigate tới target_url, tự động phát hiện và giải captcha.

    **Use case:** Muốn test captcha trên 1 trang web thật, không cần tự chụp ảnh gửi API.

    **Quy trình:**
    1. Khởi động browser (Chromium/Firefox/WebKit)
    2. Mở target_url
    3. Tự detect loại captcha (nếu không chỉ định)
    4. Screenshot vùng captcha
    5. Gọi AI solver
    6. Click vào tile / nhập text
    7. Trả về kết quả + screenshot toàn trang

    **Lưu ý:** Captcha thật trên các trang lớn (Google, Facebook) có anti-bot rất mạnh,
    có thể không bypass được. Nên test trên demo page (2captcha.com) trước.
    """
    if not router:
        raise HTTPException(status_code=503, detail="Router chưa khởi tạo")
    if not PLAYWRIGHT_AVAILABLE:
        raise HTTPException(
            status_code=503,
            detail="Playwright chưa cài. Chạy: pip install playwright && playwright install chromium",
        )

    if not req.target_url.startswith(("http://", "https://")):
        raise HTTPException(status_code=400, detail="target_url phải bắt đầu bằng http:// hoặc https://")

    if req.captcha_type and req.captcha_type not in ("recaptcha_v2", "hcaptcha", "text"):
        raise HTTPException(
            status_code=400,
            detail="captcha_type phải là: recaptcha_v2 | hcaptcha | text",
        )

    if req.browser_type not in ("chromium", "firefox", "webkit"):
        raise HTTPException(
            status_code=400,
            detail="browser_type phải là: chromium | firefox | webkit",
        )

    solver = BrowserCaptchaSolver(
        router=router,
        headless=req.headless,
        browser_type=req.browser_type,
        slow_mo=req.slow_mo,
    )

    try:
        result: BrowserTaskResult = await solver.solve_on_url(
            target_url=req.target_url,
            captcha_type=req.captcha_type,
            provider=req.provider,
            model=req.model,
            max_retries=req.max_retries,
            wait_for_captcha_timeout=req.wait_timeout,
        )
        response_data = result.to_dict()
        response_data["timestamp"] = datetime.now().isoformat(timespec="seconds")
        return JSONResponse(
            content=response_data,
            status_code=200 if response_data.get("success") else 500,
        )
    except Exception as e:
        logger.exception(f"Browser solve error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get(
    "/api/v1/browser/health",
    summary="🌐 Kiểm tra Playwright",
    description="Kiểm tra Playwright đã cài + browser đã sẵn sàng chưa.",
    tags=["System"],
)
async def browser_health():
    """Health check cho Playwright."""
    if not PLAYWRIGHT_AVAILABLE:
        return JSONResponse(
            status_code=503,
            content={
                "status": "unavailable",
                "playwright_installed": False,
                "message": "Chưa cài playwright. Chạy: pip install playwright && playwright install chromium",
            },
        )

    # Test launch browser
    try:
        from playwright.async_api import async_playwright
        async with async_playwright() as p:
            browser = await p.chromium.launch(headless=True)
            version = browser.version
            await browser.close()
            return {
                "status": "ok",
                "playwright_installed": True,
                "chromium_version": version,
                "message": "Playwright + Chromium sẵn sàng",
            }
    except Exception as e:
        return JSONResponse(
            status_code=503,
            content={
                "status": "error",
                "playwright_installed": True,
                "message": f"Browser chưa cài. Chạy: playwright install chromium. Error: {e}",
            },
        )


# ----- reCAPTCHA v2 Solver -----
@app.post(
    "/api/v1/recaptcha/instruction",
    response_model=RecaptchaInstructionResponse,
    summary="🎯 Đọc instruction reCAPTCHA",
    description="Đọc ảnh instruction (chứa text 'select all squares with motorcycles') → trả về tên object cần tìm.",
    tags=["Solver"],
    responses={
        200: {"description": "Thành công — trả về object_name"},
        400: {"description": "Ảnh không hợp lệ"},
        500: {"description": "Lỗi server"},
    },
)
async def solve_recaptcha_instruction(req: RecaptchaInstructionRequest):
    """
    Đọc ảnh instruction reCAPTCHA → trả về tên object.

    **Bước 1** trong quy trình giải reCAPTCHA v2.
    Sau khi có `object_name`, dùng endpoint `/api/v1/recaptcha/tile/check` để check từng tile.
    """
    if not router:
        raise HTTPException(status_code=503, detail="Router chưa khởi tạo")

    try:
        tmp_path = _decode_base64_to_tempfile(req.img_base64)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))

    try:
        solver = RecaptchaSolver(router)
        result = solver.get_object_name(tmp_path, req.provider, req.model)
        result["timestamp"] = datetime.now().isoformat(timespec="seconds")
        return JSONResponse(
            content=result,
            status_code=200 if result.get("success") else 500,
        )
    except Exception as e:
        logger.exception(f"Recaptcha instruction error: {e}")
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        _cleanup_tempfile(tmp_path)


@app.post(
    "/api/v1/recaptcha/tile/check",
    response_model=RecaptchaTileCheckResponse,
    summary="🖼️ Check 1 tile có chứa object không",
    description="Hỏi AI xem 1 ảnh tile có chứa object_name không. Trả về `true`/`false`.",
    tags=["Solver"],
    responses={
        200: {"description": "Thành công"},
        400: {"description": "Request không hợp lệ"},
        500: {"description": "Lỗi server"},
    },
)
async def check_recaptcha_tile(req: RecaptchaTileCheckRequest):
    """
    Check 1 tile reCAPTCHA có chứa object không.

    **Bước 2** (lặp lại cho mỗi tile). Thường có 9 tile (3x3), gọi 9 lần hoặc dùng `/api/v1/recaptcha/solve` để gọi 1 lần cho tất cả.
    """
    if not router:
        raise HTTPException(status_code=503, detail="Router chưa khởi tạo")

    try:
        tmp_path = _decode_base64_to_tempfile(req.img_base64)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))

    try:
        solver = RecaptchaSolver(router)
        result = solver.check_tile(
            req.tile_index, tmp_path, req.object_name, req.provider, req.model
        )
        result["timestamp"] = datetime.now().isoformat(timespec="seconds")
        result["success"] = "error" not in result
        return JSONResponse(
            content=result,
            status_code=200 if result.get("success") else 500,
        )
    except Exception as e:
        logger.exception(f"Recaptcha tile check error: {e}")
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        _cleanup_tempfile(tmp_path)


@app.post(
    "/api/v1/recaptcha/solve",
    response_model=RecaptchaSolveResponse,
    summary="🧩 Giải full reCAPTCHA v2",
    description="Gửi instruction + list 9 tiles → server tự đọc instruction, check từng tile song song, trả về list indexes cần click.",
    tags=["Solver"],
    responses={
        200: {"description": "Thành công — trả về tiles_to_click"},
        400: {"description": "Request không hợp lệ"},
        500: {"description": "Lỗi server"},
    },
)
async def solve_recaptcha_full(req: RecaptchaSolveRequest):
    """
    Giải full reCAPTCHA v2 trong 1 request.

    **Workflow server-side:**
    1. Đọc instruction_base64 → lấy object_name
    2. Check tất cả tiles song song (parallel)
    3. Trả về list index cần click

    **Use case:** Client chỉ cần screenshot 2 vùng (instruction + 9 tiles) rồi gọi 1 endpoint.

    **Tiles tối đa:** 16 (4x4). Thường là 9 (3x3).
    """
    if not router:
        raise HTTPException(status_code=503, detail="Router chưa khởi tạo")

    if len(req.tiles_base64) > 16:
        raise HTTPException(status_code=400, detail="Tối đa 16 tiles/request")
    if len(req.tiles_base64) == 0:
        raise HTTPException(status_code=400, detail="Cần ít nhất 1 tile")

    tmp_paths = []
    try:
        # Decode instruction
        try:
            instruction_path = _decode_base64_to_tempfile(req.instruction_base64)
            tmp_paths.append(instruction_path)
        except ValueError as e:
            raise HTTPException(status_code=400, detail=f"Instruction: {e}")

        # Decode tất cả tiles
        tile_paths = []
        for idx, b64 in enumerate(req.tiles_base64):
            try:
                p = _decode_base64_to_tempfile(b64)
                tile_paths.append(p)
                tmp_paths.append(p)
            except ValueError as e:
                raise HTTPException(status_code=400, detail=f"Tile {idx}: {e}")

        # Solve
        solver = RecaptchaSolver(router)
        result = solver.solve_full(
            instruction_path, tile_paths, req.provider, req.model
        )
        result["timestamp"] = datetime.now().isoformat(timespec="seconds")
        return JSONResponse(
            content=result,
            status_code=200 if result.get("success") else 500,
        )
    except HTTPException:
        raise
    except Exception as e:
        logger.exception(f"Recaptcha solve error: {e}")
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        for p in tmp_paths:
            _cleanup_tempfile(p)


# ============================================================================
# Main
# ============================================================================
if __name__ == "__main__":
    import uvicorn

    # Fix UnicodeEncodeError trên Windows console (cp1252)
    try:
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    except Exception:
        pass

    host = os.environ.get("HOST", "0.0.0.0")
    port = int(os.environ.get("PORT", "8000"))
    reload = os.environ.get("RELOAD", "false").lower() == "true"

    n_providers = len(router.providers) if router else 0
    n_ready = len(router.list_vision_providers()) if router else 0

    print(f"""
╔════════════════════════════════════════════════════════════════╗
║              🤖 AI CAPTCHA Solver API Server                  ║
╠════════════════════════════════════════════════════════════════╣
║  Web UI:           http://{host}:{port}/
║  Swagger UI:       http://{host}:{port}/docs
║  ReDoc:            http://{host}:{port}/redoc
║  OpenAPI Schema:   http://{host}:{port}/openapi.json
║  Health:           http://{host}:{port}/api/v1/health
║  Providers:        http://{host}:{port}/api/v1/providers
╠════════════════════════════════════════════════════════════════╣
║  Providers loaded:  {n_providers}
║  Vision ready:      {n_ready}
║  Reload mode:       {reload}
╚════════════════════════════════════════════════════════════════╝
    """)

    uvicorn.run(
        "server:app",
        host=host,
        port=port,
        reload=reload,
        log_level=os.environ.get("LOG_LEVEL", "info").lower(),
    )
