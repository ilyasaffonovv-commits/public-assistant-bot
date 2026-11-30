"""Guest brain: local Ollama only (free, no external accounts involved)."""

from __future__ import annotations

import asyncio
import logging
import re

import httpx

from assistant.config import Config

log = logging.getLogger("assistant.brain")

_THINK_RX = re.compile(r"<think>.*?</think>", re.DOTALL)


def _keep_alive(value: str) -> int | str:
    """Ollama rejects "-1" as a string (no time unit); the user-wide OLLAMA_KEEP_ALIVE=-1 overrides .env, so send numbers as numbers."""
    v = (value or "").strip()
    return int(v) if re.fullmatch(r"-?\d+", v) else (v or "10m")


class BrainError(Exception):
    pass


class Brain:
    def __init__(self, cfg: Config) -> None:
        self.cfg = cfg
        self.last_error = ""

    async def chat(
        self,
        messages: list[dict],
        *,
        json_mode: bool = False,
        max_tokens: int = 700,
        temperature: float = 0.6,
        timeout: float = 180.0,
    ) -> str:
        payload: dict = {
            "model": self.cfg.model,
            "messages": messages,
            "stream": False,
            "think": False,
            "keep_alive": _keep_alive(self.cfg.keep_alive),
            "options": {"num_ctx": self.cfg.num_ctx, "temperature": temperature, "num_predict": max_tokens},
        }
        if json_mode:
            payload["format"] = "json"
        last: Exception | None = None
        for attempt in (1, 2):
            try:
                async with httpx.AsyncClient(timeout=timeout) as c:
                    r = await c.post(f"{self.cfg.ollama_url}/api/chat", json=payload)
                if r.status_code == 400 and "think" in r.text.lower() and "think" in payload:
                    payload.pop("think")  # model without thinking support
                    continue
                r.raise_for_status()
                text = (r.json().get("message") or {}).get("content", "")
                text = _THINK_RX.sub("", text).strip()
                if not text:
                    raise BrainError("empty reply")
                self.last_error = ""
                return text
            except (httpx.ConnectError, httpx.ReadTimeout, httpx.RemoteProtocolError) as exc:
                last = exc
                await asyncio.sleep(2 * attempt)
            except (httpx.HTTPError, BrainError, ValueError) as exc:
                last = exc
                break
        self.last_error = f"{type(last).__name__}: {last}"
        log.error("ollama failed: %s", self.last_error)
        raise BrainError(self.last_error)

    async def unload(self) -> None:
        """Free VRAM before image generation (8 GB cards cannot hold the LLM and SDXL together)."""
        # Выгружаем только свою модель: общая Ollama с автоответчиком Ильи, его модель выгружать нельзя.
        try:
            async with httpx.AsyncClient(timeout=20) as c:
                await c.post(
                    f"{self.cfg.ollama_url}/api/generate", json={"model": self.cfg.model, "keep_alive": 0}
                )
        except httpx.HTTPError as exc:
            log.warning("ollama unload failed: %s", exc)

    async def alive(self) -> bool:
        try:
            async with httpx.AsyncClient(timeout=4) as c:
                r = await c.get(f"{self.cfg.ollama_url}/api/tags")
            return r.status_code == 200 and any(
                m.get("name") == self.cfg.model for m in r.json().get("models", [])
            )
        except (httpx.HTTPError, ValueError):
            return False
