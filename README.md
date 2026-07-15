# AI CAPTCHA Solver

Tool giải captcha bằng AI, hỗ trợ **text captcha**, **reCAPTCHA v2** (chọn ảnh theo yêu cầu) và **hCaptcha**. Hỗ trợ **25+ AI providers** map từ 9router-master.

## Tính năng

- **Text captcha**: đọc captcha chữ thường + phức tạp (noise, méo)
- **reCAPTCHA v2**: đọc instruction "select all images with cars" → tự click đúng tile
- **hCaptcha**: tương tự reCAPTCHA
- **Auto-retry Skip**: nếu AI chọn sai (bị "Please try again"), tự bấm Skip/Reload để lấy challenge mới
- **Parallel tile check**: check 9 tile cùng lúc tốc độ nhanh
- **Web UI test** + **REST API** (FastAPI)

## Cài đặt

```bash
# Bước 1: Cài thư viện
pip install -r requirements.txt

# Bước 2: Cài Playwright (cho browser solver)
playwright install chromium

# Bước 3: Copy file env và điền key
cp .env.example .env
# Mở .env và điền API key (ít nhất 1 provider)
```

## Sử dụng CLI

```bash
# Xem tất cả providers + trạng thái cấu hình
python main.py list

# Test provider (không cần ảnh)
python main.py test --provider openai
python main.py test --provider gemini

# Đọc text captcha thường
python main.py text path/to/captcha.png
python main.py text captcha.png --provider openai --model gpt-4o
python main.py text captcha.png --provider gemini --model gemini-2.5-pro

# Đọc text captcha phức tạp (có noise, méo)
python main.py complicated noisy_captcha.png --provider openai

# Giải reCAPTCHA v2 / hCaptcha trên trang web
python main.py browser --url "https://example.com/captcha-page" --provider gemini
python main.py browser --url "https://example.com" --captcha-type recaptcha_v2
```

## API Server (FastAPI)

Chạy server nhận request HTTP:

```bash
# Mặc định port 8000
python server.py

# Hoặc custom
HOST=0.0.0.0 PORT=8000 RELOAD=true python server.py
```

Sau khi chạy:
- **Web UI test:** http://localhost:8000/
- **Swagger docs:** http://localhost:8000/docs
- **Health check:** http://localhost:8000/api/v1/health

### Endpoints

| Method | Path | Mô tả |
|--------|------|-------|
| GET | `/api/v1/health` | Health check |
| GET | `/api/v1/providers` | List providers |
| POST | `/api/v1/text/solver` | Đọc text captcha thường |
| POST | `/api/v1/complicated/solver` | Đọc text captcha phức tạp (noise/méo) |
| POST | `/api/v1/text/solver/batch` | Giải nhiều ảnh cùng lúc (max 20) |
| POST | `/api/v1/recaptcha/solve` | Giải reCAPTCHA v2 (upload ảnh instruction + tiles) |
| POST | `/api/v1/recaptcha/instruction` | Bước 1: đọc instruction → lấy object name |
| POST | `/api/v1/recaptcha/tile` | Bước 2: check 1 tile có chứa object không |
| POST | `/api/v1/test/{provider}` | Test 1 provider nhanh |
| GET | `/` | Web UI test thử |

### Ví dụ gọi API bằng curl

**Text captcha thường:**

```bash
B64=$(base64 -w 0 captcha.png)
curl -X POST http://localhost:8000/api/v1/text/solver \
  -H "Content-Type: application/json" \
  -d "{\"img_base64\": \"data:image/png;base64,$B64\", \"provider\": \"openai\"}"
```

**reCAPTCHA v2 (upload instruction + 9 tiles):**

```bash
curl -X POST http://localhost:8000/api/v1/recaptcha/solve \
  -H "Content-Type: application/json" \
  -d '{
    "instruction_base64": "data:image/png;base64,...",
    "tiles_base64": ["data:image/png;base64,..."],
    "provider": "gemini"
  }'
```

**Dùng Python requests:**

```python
import base64, requests

with open("captcha.png", "rb") as f:
    b64 = base64.b64encode(f.read()).decode()

r = requests.post(
    "http://localhost:8000/api/v1/text/solver",
    json={
        "img_base64": f"data:image/png;base64,{b64}",
        "provider": "openai",
        "model": "gpt-4o",
    },
)
print(r.json())
# {"success": true, "captcha_text": "xK7m9P", ...}
```

**Batch nhiều ảnh:**

```bash
curl -X POST http://localhost:8000/api/v1/text/solver/batch \
  -H "Content-Type: application/json" \
  -d '{"images_base64": ["data:image/png;base64,iVBOR...", "iVBOR..."], "provider": "openai"}'
```

## Output

Mọi lệnh đều in ra **JSON**:

**Text captcha:**
```json
{
  "success": true,
  "captcha_text": "xK7m9P",
  "provider": "OpenAI",
  "provider_alias": "openai",
  "model": "gpt-4o",
  "image_path": "C:\\captcha.png",
  "timestamp": "2026-06-14T15:30:00",
  "duration_ms": 1240,
  "prompt_type": "normal"
}
```

**reCAPTCHA v2:**
```json
{
  "success": true,
  "object_name": "cars",
  "tiles_to_click": [0, 3, 5, 6],
  "tiles_count": 9,
  "matched_count": 4,
  "duration_ms": 3200,
  "provider": "Gemini",
  "model": "gemini-2.5-pro"
}
```

## Providers hỗ trợ

Map đầy đủ từ 9router config:

| Alias | Name | Format | Vision |
|-------|------|--------|--------|
| `openai` | OpenAI | openai | có |
| `gemini` | Google Gemini | gemini | có |
| `anthropic` | Anthropic Claude | claude | có |
| `openrouter` | OpenRouter | openai | có |
| `groq` | Groq | openai | có |
| `deepseek` | DeepSeek | openai | không |
| `together` | Together AI | openai | có |
| `fireworks` | Fireworks AI | openai | có |
| `mistral` | Mistral AI | openai | có |
| `cohere` | Cohere | openai | không |
| `xai` | xAI (Grok) | openai | có |
| `cerebras` | Cerebras | openai | không |
| `nvidia` | NVIDIA NIM | openai | không |
| `hyperbolic` | Hyperbolic | openai | có |
| `siliconflow` | SiliconFlow | openai | có |
| `ark` | Volcengine Ark | openai | có |
| `dashscope` | Alibaba DashScope (Qwen) | openai | có |
| `zhipu` | Zhipu GLM | openai | có |
| `moonshot` | Moonshot Kimi | openai | có |
| `iflow` | iFlow (Qwen proxy) | openai | có |
| `qwen` | Qwen Portal | openai | có |
| `github` | GitHub Models | openai | có |
| `vercel` | Vercel AI Gateway | openai | có |
| `ollama` | Ollama (local) | ollama | có |
| `custom` | Custom OpenAI-compat | openai | có |

## Thêm provider mới

1. Mở `configs/providers.json`
2. Thêm 1 entry mới (format giống các cái có sẵn)
3. Thêm env var tương ứng vào `.env.example` và `.env`
4. Chạy `python main.py list` để kiểm tra

Không cần sửa code Python nào — router tự động load provider mới.

## Cấu trúc thư mục

```
AI_CAPTCHA/
├── main.py                    # Entry point CLI
├── server.py                  # FastAPI server
├── .env / .env.example        # API keys
├── requirements.txt           # Thư viện
├── configs/
│   └── providers.json         # Map providers từ 9router
├── src/
│   ├── router.py              # Router chính
│   ├── providers/             # Handlers cho từng provider
│   │   ├── base.py
│   │   ├── openai_compat.py
│   │   ├── gemini.py
│   │   ├── anthropic.py
│   │   └── ollama.py
│   ├── captcha/
│   │   ├── text_solver.py     # Logic đọc text captcha
│   │   └── recaptcha_solver.py # Logic giải reCAPTCHA v2
│   └── browser/
│       └── solver.py          # Playwright browser automation
├── data/
│   ├── screenshots/           # Screenshot khi giải browser
│   └── successful_solves/     # Log các lần giải thành công
└── README.md
```

## Tips

- **Chạy nhanh với OpenRouter**: 1 key truy cập được hàng trăm model
- **Free để test**: GitHub Models, Groq
- **Tiết kiệm**: DeepSeek, SiliconFlow giá rẻ hơn nhiều so với OpenAI
- **Local không cần key**: Ollama với model vision (llava, llama3.2-vision, qwen2-vl)
- **reCAPTCHA nên dùng**: gemini-2.5-pro hoặc gpt-4o (vision mạnh nhất cho captcha)
- **Nếu AI chọn sai nhiều**: code đã tự động Skip + retry tối đa 5 lần, nhưng nếu vẫn fail thì đổi model vision mạnh hơn

## License

MIT
