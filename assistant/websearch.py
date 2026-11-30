"""Internet access for guests: text/news/image search through DuckDuckGo (ddgs, no API key) + safe image download."""

from __future__ import annotations

import asyncio
import ipaddress
import logging
import socket
from io import BytesIO
from urllib.parse import urljoin, urlparse

import httpx

log = logging.getLogger("assistant.web")

MAX_IMAGE_BYTES = 8_000_000
UA = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0 Safari/537.36"


NO_RESULTS = "No results found."  # what ddgs raises when every engine answered but found nothing


class SearchError(Exception):
    pass


def _clip(s: object, n: int) -> str:
    return " ".join(str(s or "").split())[:n]


def _text_sync(q: str, region: str, n: int) -> list[dict]:
    from ddgs import DDGS  # noqa: PLC0415

    res = DDGS().text(q, region=region, safesearch="moderate", max_results=n)
    return [{"title": _clip(r.get("title"), 120), "url": r.get("href", ""), "body": _clip(r.get("body"), 300)} for r in res or []]


def _news_sync(q: str, region: str, n: int, timelimit: str | None = None) -> list[dict]:
    from ddgs import DDGS  # noqa: PLC0415

    res = DDGS().news(q, region=region, safesearch="moderate", timelimit=timelimit, max_results=n)
    return [
        {
            "title": _clip(r.get("title"), 140), "url": r.get("url", ""), "body": _clip(r.get("body"), 300),
            "source": _clip(r.get("source"), 40), "date": _clip(r.get("date"), 30),
        }
        for r in res or []
    ]


def _images_sync(q: str, region: str, n: int) -> list[dict]:
    from ddgs import DDGS  # noqa: PLC0415

    res = DDGS().images(q, region=region, safesearch="on", max_results=n)
    return [
        {"title": _clip(r.get("title"), 120), "image": r.get("image", ""), "thumbnail": r.get("thumbnail", ""), "url": r.get("url", "")}
        for r in res or []
    ]


async def _run(fn, *args):
    try:
        return await asyncio.wait_for(asyncio.to_thread(fn, *args), timeout=30)
    except asyncio.TimeoutError as exc:
        raise SearchError("поиск не ответил вовремя") from exc
    except Exception as exc:  # noqa: BLE001  (ddgs raises its own exception family)
        if type(exc).__name__ == "DDGSException" and str(exc).strip() == NO_RESULTS:
            return []  # nothing matched is an answer, not a failure (callers already say "ничего не нашла")
        raise SearchError(f"{type(exc).__name__}: {exc}") from exc


async def search_text(q: str, region: str = "ru-ru", n: int = 6) -> list[dict]:
    return await _run(_text_sync, q, region, n)


async def search_news(q: str, region: str = "ru-ru", n: int = 6, timelimit: str | None = None) -> list[dict]:
    """timelimit: 'd' = last day, 'w' = last week, 'm' = last month, None = no limit."""
    return await _run(_news_sync, q, region, n, timelimit)


async def search_images(q: str, region: str = "wt-wt", n: int = 10) -> list[dict]:
    return await _run(_images_sync, q, region, n)


def format_results(results: list[dict]) -> str:
    lines = []
    for i, r in enumerate(results, 1):
        extra = " · ".join(x for x in (r.get("source"), r.get("date")) if x)
        lines.append(f"{i}. {r['title']}" + (f" ({extra})" if extra else "") + f"\n   {r.get('body', '')}\n   {r['url']}")
    return "\n".join(lines)


# ----------------------------------------------------------------------------------------------- safe image download
def host_is_public(host: str) -> bool:
    """Block loopback / LAN / link-local targets so a search result can never make the PC call into its own network."""
    if not host:
        return False
    try:
        infos = socket.getaddrinfo(host, None)
    except socket.gaierror:
        return False
    for info in infos:
        try:
            ip = ipaddress.ip_address(info[4][0])
        except ValueError:
            return False
        if (
            ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_reserved
            or ip.is_multicast or ip.is_unspecified
        ):
            return False
    return True


async def fetch_image(url: str) -> bytes:
    """Download an image from the public web and return it as JPEG bytes (max 2560 px). Raises SearchError."""
    from PIL import Image  # noqa: PLC0415

    cur = url
    data = b""
    async with httpx.AsyncClient(follow_redirects=False, timeout=15, headers={"User-Agent": UA}) as c:
        for _hop in range(4):
            p = urlparse(cur)
            if p.scheme not in ("http", "https") or not p.hostname:
                raise SearchError("bad url")
            if not await asyncio.to_thread(host_is_public, p.hostname):
                raise SearchError("non-public host")
            async with c.stream("GET", cur) as r:
                if 300 <= r.status_code < 400 and r.headers.get("location"):
                    cur = urljoin(cur, r.headers["location"])
                    continue
                if r.status_code != 200:
                    raise SearchError(f"http {r.status_code}")
                if not r.headers.get("content-type", "").lower().startswith("image/"):
                    raise SearchError("not an image")
                buf = bytearray()
                async for chunk in r.aiter_bytes():
                    buf.extend(chunk)
                    if len(buf) > MAX_IMAGE_BYTES:
                        raise SearchError("too large")
                data = bytes(buf)
                break
        else:
            raise SearchError("too many redirects")
    try:
        img = Image.open(BytesIO(data))
        img.load()
        if img.width < 200 or img.height < 200:
            raise SearchError("too small")
        img = img.convert("RGB")
        img.thumbnail((2560, 2560))
        out = BytesIO()
        img.save(out, "JPEG", quality=90)
        return out.getvalue()
    except SearchError:
        raise
    except Exception as exc:  # noqa: BLE001
        raise SearchError(f"bad image: {exc}") from exc
