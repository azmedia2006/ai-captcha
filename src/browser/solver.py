"""
Browser Captcha Solver - dùng Playwright (thay Selenium).

Workflow:
1. Khởi động trình duyệt (Chromium mặc định)
2. Mở URL mục tiêu
3. Tìm captcha trên trang (tự động detect)
4. Screenshot các vùng: instruction + tiles
5. Gọi AI solver
6. Click các tile theo kết quả
7. Trả về kết quả + screenshot

Hỗ trợ 2 loại captcha chính:
- reCAPTCHA v2 (Google) - 3x3 hoặc 4x4 tiles
- hCaptcha - tương tự reCAPTCHA
- Text captcha đơn giản (1 ô input + 1 ảnh)
"""
import os
import time
import asyncio
import base64
import re
import io
from pathlib import Path
from datetime import datetime
from typing import Optional, List, Dict, Any
from dataclasses import dataclass, field, asdict

from PIL import Image

# Playwright - chạy async
try:
    from playwright.async_api import async_playwright, Browser, BrowserContext, Page
    PLAYWRIGHT_AVAILABLE = True
except ImportError:
    PLAYWRIGHT_AVAILABLE = False
    async_playwright = None

from ..captcha.text_solver import TextCaptchaSolver
from ..captcha.recaptcha_solver import RecaptchaSolver
from ..providers.base import ProviderError


# === Config ===
SCREENSHOTS_DIR = Path(__file__).resolve().parent.parent.parent / "data" / "screenshots"
SCREENSHOTS_DIR.mkdir(parents=True, exist_ok=True)


@dataclass
class BrowserTaskResult:
    """Kết quả 1 lần chạy browser automation."""
    success: bool
    target_url: str
    captcha_type: str  # "recaptcha_v2", "hcaptcha", "text", "unknown"
    object_name: Optional[str] = None
    tiles_clicked: List[int] = field(default_factory=list)
    text_solved: Optional[str] = None
    duration_ms: int = 0
    error: Optional[str] = None
    screenshot_path: Optional[str] = None
    page_title: Optional[str] = None
    page_url_final: Optional[str] = None
    steps: List[Dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)


class BrowserCaptchaSolver:
    """Browser automation solver dùng Playwright."""

    def __init__(
        self,
        router,
        headless: bool = True,
        browser_type: str = "chromium",
        slow_mo: int = 0,
    ):
        """
        Args:
            router: Router instance (để gọi AI)
            headless: True = chạy ngầm, False = hiện browser (debug)
            browser_type: chromium | firefox | webkit
            slow_mo: delay giữa các action (ms) - dùng để tránh bị detect
        """
        if not PLAYWRIGHT_AVAILABLE:
            raise ImportError(
                "Chưa cài playwright. Chạy: pip install playwright && playwright install"
            )
        self.router = router
        self.headless = headless
        self.browser_type = browser_type
        self.slow_mo = slow_mo
        self.text_solver = TextCaptchaSolver(router, complicated=False)
        self.recaptcha_solver = RecaptchaSolver(router)

    async def solve_on_url(
        self,
        target_url: str,
        captcha_type: Optional[str] = None,
        provider: Optional[str] = None,
        model: Optional[str] = None,
        max_retries: int = 5,
        wait_for_captcha_timeout: int = 30,
    ) -> BrowserTaskResult:
        """
        Mở URL → tìm captcha → giải.

        Args:
            target_url: URL cần mở
            captcha_type: gợi ý loại captcha (None = auto-detect)
                - "recaptcha_v2": Google reCAPTCHA v2
                - "hcaptcha": hCaptcha
                - "text": text captcha đơn giản
            provider: AI provider
            model: AI model
            max_retries: số lần thử lại nếu fail
            wait_for_captcha_timeout: timeout chờ captcha xuất hiện (giây)

        Returns:
            BrowserTaskResult
        """
        start = time.time()
        steps = []
        screenshot_path = None
        page_title = None
        page_url_final = None

        async with async_playwright() as p:
            browser = await self._launch_browser(p)
            try:
                context = await browser.new_context(
                    viewport={"width": 1280, "height": 800},
                    user_agent=(
                        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                        "AppleWebKit/537.36 (KHTML, like Gecko) "
                        "Chrome/120.0.0.0 Safari/537.36"
                    ),
                )
                page = await context.new_page()

                # Step 1: Mở URL
                steps.append({"step": "navigate", "url": target_url, "ts": datetime.now().isoformat()})
                try:
                    await page.goto(target_url, wait_until="domcontentloaded", timeout=60000)
                except Exception as e:
                    return BrowserTaskResult(
                        success=False,
                        target_url=target_url,
                        captcha_type=captcha_type or "unknown",
                        error=f"Không mở được URL: {e}",
                        duration_ms=int((time.time() - start) * 1000),
                        steps=steps,
                    )

                page_title = await page.title()
                page_url_final = page.url
                steps.append({"step": "page_loaded", "title": page_title, "url": page_url_final})

                # Step 2: Auto-detect captcha type nếu chưa biết
                if not captcha_type:
                    captcha_type = await self._detect_captcha_type(page)
                    steps.append({"step": "detect_captcha", "type": captcha_type})

                # Step 3: Giải theo từng loại
                result_data = None
                if captcha_type == "recaptcha_v2":
                    result_data = await self._solve_recaptcha_v2(
                        page, provider, model, max_retries, wait_for_captcha_timeout
                    )
                elif captcha_type == "hcaptcha":
                    result_data = await self._solve_hcaptcha(
                        page, provider, model, max_retries, wait_for_captcha_timeout
                    )
                elif captcha_type == "text":
                    result_data = await self._solve_text_captcha(
                        page, provider, model
                    )
                else:
                    result_data = {
                        "success": False,
                        "error": f"Không nhận diện được captcha trên trang (type={captcha_type})",
                    }
                steps.extend(result_data.get("steps", []))

                # Step 4: Screenshot kết quả
                ts = datetime.now().strftime("%Y%m%d_%H%M%S")
                screenshot_path = str(SCREENSHOTS_DIR / f"browser_solve_{ts}.png")
                try:
                    await page.screenshot(path=screenshot_path, full_page=True)
                except Exception as e:
                    screenshot_path = None
                    steps.append({"step": "screenshot_failed", "error": str(e)})

                duration_ms = int((time.time() - start) * 1000)
                return BrowserTaskResult(
                    success=result_data.get("success", False),
                    target_url=target_url,
                    captcha_type=captcha_type,
                    object_name=result_data.get("object_name"),
                    tiles_clicked=result_data.get("tiles_clicked", []),
                    text_solved=result_data.get("text_solved"),
                    duration_ms=duration_ms,
                    error=result_data.get("error"),
                    screenshot_path=screenshot_path,
                    page_title=page_title,
                    page_url_final=page.url,
                    steps=steps,
                )
            finally:
                await browser.close()

    async def _launch_browser(self, p):
        """Khởi động browser theo type."""
        if self.browser_type == "firefox":
            return await p.firefox.launch(headless=self.headless, slow_mo=self.slow_mo)
        elif self.browser_type == "webkit":
            return await p.webkit.launch(headless=self.headless, slow_mo=self.slow_mo)
        else:
            return await p.chromium.launch(headless=self.headless, slow_mo=self.slow_mo)

    async def _detect_captcha_type(self, page: "Page") -> str:
        """Tự động detect loại captcha trên trang (ưu tiên reCAPTCHA/hCaptcha trước)."""
        try:
            # Ưu tiên 1: reCAPTCHA v2/v3 - check nhiều selector
            recaptcha_selectors = [
                "iframe[title*='reCAPTCHA']",
                "iframe[src*='recaptcha']",
                "iframe[src*='google.com/recaptcha']",
                ".g-recaptcha",
                "#g-recaptcha",
                "[data-sitekey]",
            ]
            for sel in recaptcha_selectors:
                el = await page.query_selector(sel)
                if el:
                    return "recaptcha_v2"

            # Ưu tiên 2: hCaptcha
            hcaptcha_selectors = [
                "iframe[src*='hcaptcha']",
                "iframe[src*='hcaptcha.com']",
                ".h-captcha",
                "#hcap-script",
            ]
            for sel in hcaptcha_selectors:
                el = await page.query_selector(sel)
                if el:
                    return "hcaptcha"

            # Cuối cùng: Text captcha đơn giản
            text_captcha = await page.query_selector("img[alt*='captcha' i], img[src*='captcha' i]")
            if text_captcha:
                return "text"
        except Exception:
            pass
        return "unknown"

    async def _solve_recaptcha_v2(
        self,
        page: "Page",
        provider: Optional[str],
        model: Optional[str],
        max_retries: int,
        timeout: int,
    ) -> dict:
        """Giải reCAPTCHA v2 trên trang.

        Có xử lý: nếu AI chọn sai (captcha hiện 'Please try again'), tự động
        bấm nút Skip/Reload để lấy challenge mới và thử lại, cho đến khi
        hết max_retries hoặc pass.
        """
        steps = []
        for attempt in range(max_retries):
            try:
                # Bấm vào checkbox "I'm not a robot"
                checkbox = await page.wait_for_selector(
                    "iframe[title*='reCAPTCHA']",
                    timeout=timeout * 1000,
                )
                frame = await checkbox.content_frame()
                if not frame:
                    return {"success": False, "error": "Không vào được reCAPTCHA iframe", "steps": steps}

                checkbox_btn = await frame.wait_for_selector(
                    ".recaptcha-checkbox-border",
                    timeout=10000,
                )
                await checkbox_btn.click()
                steps.append({"step": "clicked_checkbox", "attempt": attempt + 1})
                await asyncio.sleep(2)

                # Đợi challenge iframe xuất hiện
                try:
                    challenge = await page.wait_for_selector(
                        "iframe[title*='recaptcha challenge']",
                        timeout=15000,
                    )
                except Exception:
                    steps.append({"step": "no_challenge", "info": "Đã pass không cần challenge"})
                    return {"success": True, "object_name": None, "tiles_clicked": [], "steps": steps}

                challenge_frame = await challenge.content_frame()
                if not challenge_frame:
                    return {"success": False, "error": "Không vào được challenge iframe", "steps": steps}

                # Screenshot instruction + 9 tiles
                instruction = await challenge_frame.query_selector(".rc-imageselect-instructions")
                if not instruction:
                    return {"success": False, "error": "Không tìm thấy instruction", "steps": steps}

                ts = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
                instruction_path = SCREENSHOTS_DIR / f"recap_instr_{ts}.png"
                await instruction.screenshot(path=str(instruction_path))

                # Lấy 9 tiles
                tiles = await challenge_frame.query_selector_all("td")
                if not tiles:
                    return {"success": False, "error": "Không tìm thấy tile nào", "steps": steps}

                tile_paths = []
                for i, tile in enumerate(tiles):
                    tp = SCREENSHOTS_DIR / f"recap_tile_{ts}_{i}.png"
                    await tile.screenshot(path=str(tp))
                    tile_paths.append(str(tp))

                steps.append({"step": "screenshots_taken", "tiles": len(tile_paths)})

                # Gọi AI
                solve_result = self.recaptcha_solver.solve_full(
                    str(instruction_path), tile_paths, provider, model
                )
                steps.append({"step": "ai_solved", "object_name": solve_result.get("object_name")})

                if not solve_result.get("success"):
                    return {"success": False, "error": "AI không giải được", "steps": steps}

                # Click các tile
                for idx in solve_result.get("tiles_to_click", []):
                    if 0 <= idx < len(tiles):
                        try:
                            await tiles[idx].click()
                            await asyncio.sleep(0.3)
                        except Exception as e:
                            steps.append({"step": "click_failed", "tile": idx, "error": str(e)})

                steps.append({"step": "tiles_clicked", "clicked": solve_result.get("tiles_to_click", [])})

                # Bấm Verify
                try:
                    verify = await challenge_frame.wait_for_selector(
                        "#recaptcha-verify-button",
                        timeout=5000,
                    )
                    await verify.click()
                    await asyncio.sleep(2.5)
                except Exception:
                    pass

                # === CHECK: Captcha báo sai? ===
                # reCAPTCHA sẽ hiển thị "Please try again" hoặc "Please select all matching images"
                # thay vì chuyển sang challenge mới. Nếu vậy → bấm Skip/Reload và retry.
                try_again_visible = await self._check_try_again(challenge_frame)
                if try_again_visible:
                    steps.append({
                        "step": "captcha_rejected",
                        "attempt": attempt + 1,
                        "reason": "AI chọn sai (Please try again)",
                    })
                    # Cleanup file tạm trước khi retry
                    for p in tile_paths:
                        try:
                            os.remove(p)
                        except Exception:
                            pass
                    try:
                        os.remove(str(instruction_path))
                    except Exception:
                        pass

                    # Bấm nút Skip/Reload để lấy challenge mới
                    clicked_skip = await self._click_skip_button(challenge_frame)
                    if not clicked_skip:
                        steps.append({"step": "skip_failed", "info": "Không tìm thấy nút Skip/Reload"})
                        return {"success": False, "error": "AI chọn sai và không Skip được", "steps": steps}

                    steps.append({"step": "skipped_challenge", "attempt": attempt + 1})
                    await asyncio.sleep(2)
                    # Tiếp tục vòng lặp để thử lại với challenge mới
                    if attempt < max_retries - 1:
                        continue
                    else:
                        return {"success": False, "error": "Hết retry sau khi bị Please try again", "steps": steps}

                # === Check pass: challenge iframe biến mất hoặc nội dung đổi ===
                # Đợi thêm 1-2s rồi check xem còn challenge không
                await asyncio.sleep(1.5)
                still_challenge = await page.query_selector("iframe[title*='recaptcha challenge']")
                if not still_challenge:
                    steps.append({"step": "captcha_passed", "attempt": attempt + 1})
                    # Cleanup
                    for p in tile_paths:
                        try:
                            os.remove(p)
                        except Exception:
                            pass
                    try:
                        os.remove(str(instruction_path))
                    except Exception:
                        pass
                    return {
                        "success": True,
                        "object_name": solve_result.get("object_name"),
                        "tiles_clicked": solve_result.get("tiles_to_click", []),
                        "steps": steps,
                    }
                # Vẫn còn challenge → có thể pass nhưng chưa kịp load
                # Coi như thành công nếu không còn "Please try again"
                steps.append({"step": "challenge_still_present_but_no_error"})

                # Cleanup file tạm
                for p in tile_paths:
                    try:
                        os.remove(p)
                    except Exception:
                        pass
                try:
                    os.remove(str(instruction_path))
                except Exception:
                    pass

                return {
                    "success": True,
                    "object_name": solve_result.get("object_name"),
                    "tiles_clicked": solve_result.get("tiles_to_click", []),
                    "steps": steps,
                }
            except Exception as e:
                steps.append({"step": "attempt_failed", "attempt": attempt + 1, "error": str(e)})
                if attempt < max_retries - 1:
                    await asyncio.sleep(2)
                    continue
                return {"success": False, "error": str(e), "steps": steps}
        return {"success": False, "error": "Hết retry", "steps": steps}

    async def _check_try_again(self, challenge_frame) -> bool:
        """Kiểm tra captcha có đang hiển thị 'Please try again' không.

        reCAPTCHA đặt class 'rc-imageselect-error' trên một div khi user chọn sai.
        """
        try:
            # Selector chính: div thông báo lỗi
            error_selectors = [
                ".rc-imageselect-error",
                ".rc-imageselect-incorrect-response",
                "[class*='error']",
            ]
            for sel in error_selectors:
                el = await challenge_frame.query_selector(sel)
                if el:
                    text = (await el.inner_text() or "").lower()
                    if "try again" in text or "incorrect" in text or "wrong" in text or "select all" in text:
                        return True
            # Fallback: tìm text trong toàn bộ body
            body_text = (await challenge_frame.inner_text("body") or "").lower()
            if "please try again" in body_text or "incorrect" in body_text:
                return True
        except Exception:
            pass
        return False

    async def _click_skip_button(self, challenge_frame) -> bool:
        """Bấm nút Skip/Reload challenge khi AI chọn sai.

        reCAPTCHA có 2 nút liên quan:
        - #recaptcha-reload-button: reload challenge mới
        - .rc-button-reload: alias cũ
        - Cũng có thể bấm vào nút Verify lần nữa để trigger reload.
        """
        skip_selectors = [
            "#recaptcha-reload-button",
            ".rc-button-reload",
            "button[title*='Reload']",
            "button[aria-label*='Reload']",
        ]
        for sel in skip_selectors:
            try:
                btn = await challenge_frame.query_selector(sel)
                if btn:
                    await btn.click()
                    return True
            except Exception:
                continue
        return False

    async def _solve_hcaptcha(
        self,
        page: "Page",
        provider: Optional[str],
        model: Optional[str],
        max_retries: int,
        timeout: int,
    ) -> dict:
        """Giải hCaptcha - tương tự reCAPTCHA nhưng UI khác một chút."""
        steps = []
        for attempt in range(max_retries):
            try:
                iframe = await page.wait_for_selector(
                    "iframe[src*='hcaptcha']",
                    timeout=timeout * 1000,
                )
                frame = await iframe.content_frame()
                if not frame:
                    return {"success": False, "error": "Không vào được hCaptcha iframe", "steps": steps}

                # Click checkbox
                checkbox = await frame.query_selector("#checkbox")
                if checkbox:
                    await checkbox.click()
                    await asyncio.sleep(2)

                # Đợi challenge
                try:
                    prompt_div = await frame.wait_for_selector(
                        ".prompt-text, .challenge-text, h2",
                        timeout=15000,
                    )
                except Exception:
                    steps.append({"step": "no_hcaptcha_challenge"})
                    return {"success": True, "object_name": None, "tiles_clicked": [], "steps": steps}

                # Screenshot prompt + tiles (hCaptcha dùng 9 ảnh tương tự)
                ts = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
                prompt_path = SCREENSHOTS_DIR / f"hcap_prompt_{ts}.png"
                try:
                    await prompt_div.screenshot(path=str(prompt_path))
                except Exception:
                    return {"success": False, "error": "Không screenshot được prompt", "steps": steps}

                # Lấy 9 tiles (hCaptcha dùng .task-image hoặc div tương tự)
                tiles = await frame.query_selector_all(".task-image, .image-example, [class*='tile']")
                if not tiles:
                    return {"success": False, "error": "Không tìm thấy tile", "steps": steps}

                tile_paths = []
                for i, tile in enumerate(tiles[:9]):
                    tp = SCREENSHOTS_DIR / f"hcap_tile_{ts}_{i}.png"
                    await tile.screenshot(path=str(tp))
                    tile_paths.append(str(tp))

                # Gọi AI (tái sử dụng RecaptchaSolver)
                solve_result = self.recaptcha_solver.solve_full(
                    str(prompt_path), tile_paths, provider, model
                )
                if not solve_result.get("success"):
                    return {"success": False, "error": "AI không giải được", "steps": steps}

                for idx in solve_result.get("tiles_to_click", []):
                    if 0 <= idx < len(tiles):
                        try:
                            await tiles[idx].click()
                            await asyncio.sleep(0.3)
                        except Exception:
                            pass

                # Submit
                try:
                    submit = await frame.query_selector("button[type='submit'], .button-submit")
                    if submit:
                        await submit.click()
                        await asyncio.sleep(2)
                except Exception:
                    pass

                # Cleanup
                for p in tile_paths:
                    try:
                        os.remove(p)
                    except Exception:
                        pass
                try:
                    os.remove(str(prompt_path))
                except Exception:
                    pass

                steps.append({"step": "hcaptcha_solved"})
                return {
                    "success": True,
                    "object_name": solve_result.get("object_name"),
                    "tiles_clicked": solve_result.get("tiles_to_click", []),
                    "steps": steps,
                }
            except Exception as e:
                steps.append({"step": "hcaptcha_attempt_failed", "attempt": attempt + 1, "error": str(e)})
                if attempt < max_retries - 1:
                    await asyncio.sleep(2)
                    continue
                return {"success": False, "error": str(e), "steps": steps}
        return {"success": False, "error": "Hết retry", "steps": steps}

    async def _solve_text_captcha(
        self,
        page: "Page",
        provider: Optional[str],
        model: Optional[str],
    ) -> dict:
        """Giải text captcha đơn giản: ảnh + input + nút Check."""
        steps = []
        try:
            # Tìm ảnh captcha
            captcha_img = await page.query_selector("img[alt*='captcha' i], img[src*='captcha' i], .captcha img")
            if not captcha_img:
                return {"success": False, "error": "Không tìm thấy ảnh captcha", "steps": steps}

            ts = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
            img_path = SCREENSHOTS_DIR / f"text_captcha_{ts}.png"
            await captcha_img.screenshot(path=str(img_path))

            # Tìm input
            input_field = await page.query_selector("input[type='text']:near(img), .captcha-input, input[name*='captcha' i]")
            if not input_field:
                # Fallback: tìm input gần nhất với ảnh
                input_field = await page.query_selector("input[type='text']")

            if not input_field:
                return {"success": False, "error": "Không tìm thấy ô input", "steps": steps}

            # Gọi AI
            solve_result = self.text_solver.solve(str(img_path), provider, model)
            if not solve_result.get("success"):
                return {"success": False, "error": solve_result.get("error", "AI không giải được"), "steps": steps}

            text = solve_result.get("captcha_text")
            steps.append({"step": "ai_read_text", "text": text})

            # Nhập text
            await input_field.fill(text)
            await asyncio.sleep(0.5)

            # Tìm nút submit (Check, Submit, Verify, ...)
            submit_btn = await page.query_selector("button[type='submit'], button:has-text('Check'), button:has-text('Submit'), button:has-text('Verify')")
            if submit_btn:
                await submit_btn.click()
                await asyncio.sleep(2)

            # Cleanup
            try:
                os.remove(str(img_path))
            except Exception:
                pass

            return {
                "success": True,
                "text_solved": text,
                "steps": steps,
            }
        except Exception as e:
            return {"success": False, "error": str(e), "steps": steps}
