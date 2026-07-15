"""
AI CAPTCHA - Main entry point.

Usage:
    python main.py text <image_path> [--provider openai] [--model gpt-4o]
    python main.py complicated <image_path> [--provider gemini]
    python main.py list
    python main.py test --provider openai
"""
import os
import sys
import json
import argparse
from pathlib import Path

# Thêm thư mục gốc vào sys.path
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from dotenv import load_dotenv
load_dotenv(ROOT / ".env")

from src.router import Router
from src.captcha.text_solver import TextCaptchaSolver
from src.providers.base import ProviderError


def cmd_text(args, router):
    """Giải text captcha thường."""
    solver = TextCaptchaSolver(router, complicated=False)
    result = solver.solve(args.image, args.provider, args.model)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0 if result.get("success") else 1


def cmd_complicated(args, router):
    """Giải text captcha phức tạp (có noise, méo)."""
    solver = TextCaptchaSolver(router, complicated=True)
    result = solver.solve(args.image, args.provider, args.model)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0 if result.get("success") else 1


def cmd_list(args, router):
    """Liệt kê tất cả providers và trạng thái."""
    providers = router.list_providers()
    print("\n=== Danh sách providers ===\n")
    print(f"{'Alias':<15} {'Name':<25} {'Format':<8} {'Vision':<7} {'Configured':<11} {'Default Model'}")
    print("-" * 110)
    for p in providers:
        vis = "✓" if p["vision"] else "✗"
        cfg = "✓" if p["configured"] else "✗"
        print(f"{p['alias']:<15} {p['name']:<25} {p['format']:<8} {vis:<7} {cfg:<11} {p['default_model']}")
    print()
    n_ready = sum(1 for p in providers if p["configured"])
    n_vision = sum(1 for p in providers if p["vision"] and p["configured"])
    print(f"Tổng: {len(providers)} providers | Đã cấu hình: {n_ready} | Vision ready: {n_vision}")
    print("\nĐể thêm key, sửa file .env theo .env.example\n")
    return 0


def cmd_test(args, router):
    """Test nhanh 1 provider với prompt đơn giản."""
    try:
        prov = router.get(args.provider) if args.provider else router.get_default()
    except ProviderError as e:
        print(json.dumps({"success": False, "error": str(e)}, ensure_ascii=False, indent=2))
        return 1

    if not prov.is_configured():
        print(json.dumps({
            "success": False,
            "error": f"Provider '{prov.name}' chưa cấu hình. Kiểm tra API key trong .env"
        }, ensure_ascii=False, indent=2))
        return 1

    model = args.model or prov.default_model
    print(f"Testing provider: {prov.name} (model: {model})...")
    try:
        response = prov.chat(
            messages=[
                {"role": "user", "content": "Reply with exactly: OK"}
            ],
            model=model,
        )
        print(json.dumps({
            "success": True,
            "provider": prov.name,
            "model": model,
            "response": response,
        }, ensure_ascii=False, indent=2))
        return 0
    except ProviderError as e:
        print(json.dumps({
            "success": False,
            "error": str(e),
            "provider": prov.name,
            "model": model,
        }, ensure_ascii=False, indent=2))
        return 1


def main():
    parser = argparse.ArgumentParser(
        description="AI CAPTCHA Solver - Multi-provider",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Ví dụ:
  python main.py text captcha.png
  python main.py text captcha.png --provider openai --model gpt-4o
  python main.py complicated noisy.png --provider gemini
  python main.py list
  python main.py test --provider openrouter
        """,
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # text <image>
    p_text = sub.add_parser("text", help="Đọc text captcha thường")
    p_text.add_argument("image", help="Đường dẫn ảnh captcha")
    p_text.add_argument("--provider", help="Provider alias (vd: openai, gemini, openrouter)")
    p_text.add_argument("--model", help="Tên model cụ thể")

    # complicated <image>
    p_comp = sub.add_parser("complicated", help="Đọc text captcha phức tạp (noise, méo)")
    p_comp.add_argument("image", help="Đường dẫn ảnh captcha")
    p_comp.add_argument("--provider", help="Provider alias")
    p_comp.add_argument("--model", help="Tên model cụ thể")

    # list
    sub.add_parser("list", help="Liệt kê tất cả providers")

    # test
    p_test = sub.add_parser("test", help="Test provider với prompt đơn giản")
    p_test.add_argument("--provider", help="Provider alias cần test")
    p_test.add_argument("--model", help="Tên model cụ thể")

    args = parser.parse_args()

    # Init router
    try:
        router = Router()
    except FileNotFoundError as e:
        print(f"❌ {e}", file=sys.stderr)
        return 2
    except Exception as e:
        print(f"❌ Lỗi khởi tạo router: {e}", file=sys.stderr)
        return 2

    if args.command == "text":
        return cmd_text(args, router)
    elif args.command == "complicated":
        return cmd_complicated(args, router)
    elif args.command == "list":
        return cmd_list(args, router)
    elif args.command == "test":
        return cmd_test(args, router)
    return 0


if __name__ == "__main__":
    sys.exit(main() or 0)
