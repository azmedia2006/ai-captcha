"""
Router chính - load providers từ config và tạo provider instance tương ứng.
Đây là file duy nhất anh cần thay đổi khi muốn thêm provider mới.
"""
import os
import json
from pathlib import Path
from typing import Optional, Dict, List
from .providers import (
    BaseProvider,
    OpenAICompatProvider,
    GeminiProvider,
    AnthropicProvider,
    OllamaProvider,
)
from .providers.base import ProviderError


CONFIG_DIR = Path(__file__).resolve().parent.parent / "configs"
PROVIDERS_CONFIG_FILE = CONFIG_DIR / "providers.json"


# Map format → class
_FORMAT_HANDLERS = {
    "openai": OpenAICompatProvider,
    "gemini": GeminiProvider,
    "claude": AnthropicProvider,
    "anthropic": AnthropicProvider,
    "ollama": OllamaProvider,
}


class Router:
    """Router load tất cả providers từ config."""

    def __init__(self, env: Optional[dict] = None, config_path: Optional[Path] = None):
        self.env = env or dict(os.environ)
        self.config_path = config_path or PROVIDERS_CONFIG_FILE
        self.providers: Dict[str, BaseProvider] = {}
        self._configs: Dict[str, dict] = {}
        self._load_configs()
        self._init_providers()

    def _load_configs(self):
        """Load file providers.json."""
        if not self.config_path.exists():
            raise FileNotFoundError(
                f"Không tìm thấy config: {self.config_path}\n"
                f"File này map providers từ 9router-master."
            )
        with open(self.config_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        self._configs = data.get("providers", {})

    def _init_providers(self):
        """Khởi tạo tất cả provider instances."""
        for alias, cfg in self._configs.items():
            fmt = cfg.get("format", "openai")
            handler_cls = _FORMAT_HANDLERS.get(fmt, OpenAICompatProvider)
            try:
                instance = handler_cls(cfg, self.env)
                self.providers[alias] = instance
            except Exception as e:
                # Không crash, chỉ log
                print(f"[Router] Không thể khởi tạo '{alias}': {e}")

    def get(self, alias: str) -> BaseProvider:
        """Lấy provider theo alias. Throw ProviderError nếu không có."""
        if alias not in self.providers:
            available = ", ".join(self.providers.keys())
            raise ProviderError(
                f"Provider '{alias}' không tồn tại. "
                f"Có sẵn: {available}"
            )
        return self.providers[alias]

    def get_default(self, require_vision: bool = False) -> BaseProvider:
        """
        Lấy provider mặc định (theo DEFAULT_PROVIDER env).

        Args:
            require_vision: Nếu True, chỉ trả về provider có `vision=True` trong config.
        """
        default_alias = self.env.get("DEFAULT_PROVIDER", "openai").strip().lower()
        if default_alias in self.providers:
            prov = self.providers[default_alias]
            if prov.is_configured():
                if require_vision and not self._is_vision_provider(prov):
                    print(
                        f"[Router] ⚠ Provider '{default_alias}' không hỗ trợ vision "
                        f"→ fallback sang provider vision khác"
                    )
                else:
                    return prov
        # Fallback: tìm provider đầu tiên đã configured (ưu tiên vision nếu cần)
        candidates = list(self.providers.items())
        if require_vision:
            candidates = [(a, p) for a, p in candidates if self._is_vision_provider(p)]
        for alias, prov in candidates:
            if prov.is_configured():
                print(
                    f"[Router] '{default_alias}' không khả dụng"
                    + (" cho vision" if require_vision else "")
                    + f" → dùng '{alias}'"
                )
                return prov
        raise ProviderError(
            "Không có provider nào được cấu hình. "
            "Vui lòng điền API key vào file .env"
        )

    def _is_vision_provider(self, prov: BaseProvider) -> bool:
        """Check provider có flag vision=True trong config không."""
        return bool(prov.config.get("vision", False))

    def list_providers(self) -> List[Dict]:
        """Liệt kê tất cả providers + trạng thái configured."""
        result = []
        for alias, prov in self.providers.items():
            cfg = self._configs.get(alias, {})
            result.append({
                "alias": alias,
                "name": prov.name,
                "format": prov.format,
                "vision": prov.vision,
                "default_model": prov.default_model,
                "configured": prov.is_configured(),
                "api_key_env": cfg.get("api_key_env"),
                "base_url_env": cfg.get("base_url_env"),
            })
        return result

    def list_vision_providers(self) -> List[Dict]:
        """Chỉ liệt kê providers hỗ trợ vision và đã configured."""
        return [
            p for p in self.list_providers()
            if p["vision"] and p["configured"]
        ]
