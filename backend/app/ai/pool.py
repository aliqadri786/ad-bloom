import hashlib
import json
import logging
import time
from typing import Any, Dict, Optional

from .config import TASK_REGISTRY
from .providers import AIProvider, RateLimitError
from .tracker import UsageTracker

logger = logging.getLogger(__name__)

MODEL_PRICING_PER_MTOK: Dict[str, float] = {
    "gemini-3.5-flash-lite": 0.00000125,
    "gemini-3.6-flash": 0.0000025,
    "gemini-2.5-flash": 0.00000125,
    "gemini-2.5-flash-lite": 0.00000125,
    "openai/gpt-oss-20b": 0.0006,
    "openai/gpt-oss-120b": 0.0009,
    "llama-3.1-8b-instant": 0.0006,
    "google/gemini-3.5-flash-lite": 0.00000125,
    "google/gemini-2.5-flash": 0.00000125,
    "@cf/aiproxy/gemini-2.5-flash": 0.00000125,
    "@cf/aiproxy/gemini-3.5-flash-lite": 0.00000125,
}


def estimate_cost(model: Optional[str], tokens: int) -> float:
    if not model or tokens <= 0:
        return 0.0
    per_mtok = MODEL_PRICING_PER_MTOK.get(model)
    if per_mtok is None:
        return 0.0
    return max(0.0, (tokens / 1000.0) * per_mtok)


def estimate_tokens(prompt: str) -> int:
    return max(0, len(prompt) // 4)


def _cache_safe_request(request: dict) -> dict:
    safe = dict(request)
    images = request.get("images")
    if isinstance(images, list):
        hashed_images = []
        for image in images:
            if not isinstance(image, dict):
                continue
            data = str(image.get("data") or "")
            hashed_images.append(
                {
                    "mime_type": image.get("mime_type") or image.get("mimeType"),
                    "data_sha256": hashlib.sha256(data.encode("utf-8")).hexdigest(),
                }
            )
        safe["images"] = hashed_images
    return safe


def _cooldown_key(provider_name: str, task_name: str) -> str:
    task = TASK_REGISTRY.get(task_name)
    if task is not None and "image" in task.required_capabilities:
        return f"{provider_name}:image"
    return provider_name


class ProviderPool:
    def __init__(self, providers: Optional[list] = None, tracker: Optional[UsageTracker] = None):
        self.providers: list = sorted(providers or [], key=lambda p: p.priority)
        self.tracker: UsageTracker = tracker or UsageTracker()

    def execute(self, task_name: str, request: Optional[dict] = None) -> Any:
        if task_name not in TASK_REGISTRY:
            raise KeyError(f"unknown task: {task_name}")
        task = TASK_REGISTRY[task_name]
        request = request or {}
        key = self._cache_key(task_name, request)
        cached = self.tracker.get_cache(key)
        if cached is not None:
            return cached

        candidates = [
            provider
            for provider in self.providers
            if provider.supports_task(task_name)
            and provider.is_available()
            and not self.tracker.is_on_cooldown(_cooldown_key(provider.name, task_name))
        ]

        for provider in candidates:
            start = time.perf_counter()
            try:
                if task.required_capabilities & {"image"}:
                    result, usage = provider.generate_image(
                        request.get("prompt", ""), request.get("size")
                    )
                elif request.get("images"):
                    result, usage = provider.generate_text(
                        request.get("prompt", ""), images=request.get("images")
                    )
                else:
                    result, usage = provider.generate_text(request.get("prompt", ""))
            except Exception as exc:
                duration_ms = (time.perf_counter() - start) * 1000
                rate_limited = isinstance(exc, RateLimitError)
                logger.warning(
                    "AI provider %s failed for %s: %s",
                    provider.name,
                    task_name,
                    exc,
                )
                self.tracker.record(
                    provider.name,
                    task_name,
                    duration_ms,
                    success=False,
                    error=str(exc),
                    rate_limited=rate_limited,
                )
                if rate_limited:
                    self.tracker.set_cooldown(
                        _cooldown_key(provider.name, task_name),
                        exc.retry_after,
                    )
                continue

            duration_ms = (time.perf_counter() - start) * 1000
            usage = usage or {}
            tokens = int(usage.get("tokens") or 0)
            if not tokens:
                tokens = estimate_tokens(request.get("prompt", ""))
            cost = estimate_cost(getattr(provider, "model", None), tokens)
            self.tracker.record(
                provider.name,
                task_name,
                duration_ms,
                success=True,
                tokens=tokens,
                cost=cost,
            )
            self.tracker.put_cache(key, result)
            return result

        return None

    def recent_failures(self, limit: int = 20) -> list:
        records = getattr(self.tracker, "records", [])
        return [
            record.to_dict()
            for record in records[-max(1, limit):]
            if not record.success
        ]

    def _cache_key(self, task_name: str, request: dict) -> str:
        payload = {"task": task_name, "request": _cache_safe_request(request)}
        raw = json.dumps(payload, sort_keys=True, default=str)
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()

    def provider_status(self) -> list:
        status = []
        for config in self.providers:
            status.append(
                {
                    "name": config.name,
                    "model": getattr(config, "model", None),
                    "priority": config.priority,
                    "capabilities": sorted(config.capabilities),
                    "available": config.is_available() and not self.tracker.is_on_cooldown(config.name),
                    "cooldown": self.tracker.is_on_cooldown(config.name),
                    "image_cooldown": self.tracker.is_on_cooldown(f"{config.name}:image"),
                }
            )
        return status


_pool: Optional[ProviderPool] = None


def get_pool() -> ProviderPool:
    global _pool
    if _pool is None:
        from .config import resolve_providers
        from .providers import create_providers

        tracker = UsageTracker()
        _pool = ProviderPool(providers=create_providers(resolve_providers()), tracker=tracker)
    return _pool
