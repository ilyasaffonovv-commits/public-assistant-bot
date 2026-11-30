"""«Перескажи эту ссылку»: fetch one web page and turn it into plain text.

The address comes from a stranger, so this is where the server could be made to open its own internal network (SSRF).
Rules: http/https only, no passwords in the address, a few ports, every IP the name resolves to must be public, the
connection goes to that checked IP (a second DNS answer cannot swap it), every redirect is checked the same way,
the body is capped and only text-like content is read."""

from __future__ import annotations

import asyncio
import ipaddress
import logging
import re
import socket
from dataclasses import dataclass
from urllib.parse import urljoin, urlsplit, urlunsplit

import httpx
from lxml import html as lxml_html

log = logging.getLogger("assistant.webpage")

URL_RX = re.compile(r"https?://[^\s<>\"'«»]+", re.IGNORECASE)
ALLOWED_PORTS = {80, 443, 8080, 8443}
MAX_BYTES = 3_000_000
MAX_REDIRECTS = 4
TIMEOUT = 15.0
TEXT_LIMIT = 60_000
UA = "Mozilla/5.0 (compatible; PublicAssistantBot/1.0; +summary-of-a-link-the-user-sent)"
TEXT_TYPES = ("text/html", "application/xhtml+xml", "text/plain")
NAT64 = ipaddress.ip_network("64:ff9b::/96")


class FetchError(Exception):
    """The message is safe to show to the user."""


@dataclass
class Page:
    url: str
    title: str
    text: str
    truncated: bool = False


def find_urls(text: str, limit: int = 3) -> list[str]:
    out: list[str] = []
    for m in URL_RX.finditer(text or ""):
        url = m.group(0).rstrip(".,;:!?)]}»…")
        if url not in out:
            out.append(url)
        if len(out) >= limit:
            break
    return out


def is_public_ip(addr: str) -> bool:
    """True only for an address on the open internet (not loopback, private, link-local, CGNAT, multicast, reserved)."""
    try:
        ip = ipaddress.ip_address(addr.split("%")[0])
    except ValueError:
        return False
    if isinstance(ip, ipaddress.IPv6Address):
        if ip in NAT64:
            return False
        for inner in (ip.ipv4_mapped, ip.sixtofour, ip.teredo[1] if ip.teredo else None):
            if inner is not None and not is_public_ip(str(inner)):
                return False
    return ip.is_global and not ip.is_multicast


def check_url(url: str) -> tuple[str, str, int, str]:
    """-> (scheme, host, port, safe url). Raises FetchError for anything that is not a plain public web address."""
    try:
        parts = urlsplit(url.strip())
        port = parts.port
    except ValueError:
        raise FetchError("Не похоже на нормальную ссылку.") from None
    scheme, host = parts.scheme.lower(), (parts.hostname or "").rstrip(".").lower()
    if scheme not in ("http", "https") or not host:
        raise FetchError("Открываю только обычные ссылки http и https.")
    if parts.username or parts.password:
        raise FetchError("Ссылки с логином и паролем внутри я не открываю.")
    port = port or (443 if scheme == "https" else 80)
    if port not in ALLOWED_PORTS:
        raise FetchError("Такой порт в ссылке я не открываю.")
    if host == "localhost" or host.endswith((".local", ".localhost", ".internal", ".lan", ".home", ".corp")):
        raise FetchError("Это адрес внутри сети, такое не открываю.")
    try:
        literal = ipaddress.ip_address(host)
    except ValueError:
        literal = None  # a name: its addresses are checked after DNS (resolve_public)
    if literal is not None and not is_public_ip(str(literal)):
        raise FetchError("Это адрес внутри сети, такое не открываю.")
    netloc = (f"[{host}]" if ":" in host else host) + (f":{parts.port}" if parts.port else "")
    return scheme, host, port, urlunsplit((scheme, netloc, parts.path or "/", parts.query, ""))


async def resolve_public(host: str, port: int) -> list[str]:
    """Every address of the name must be public; one private answer and the whole name is refused."""
    try:
        infos = await asyncio.get_running_loop().getaddrinfo(host, port, type=socket.SOCK_STREAM)
    except (socket.gaierror, UnicodeError, OSError):
        raise FetchError("Не нашла такой сайт: адрес не открывается.") from None
    ips = list(dict.fromkeys(i[4][0] for i in infos))
    if not ips:
        raise FetchError("Не нашла такой сайт: адрес не открывается.")
    if not all(is_public_ip(ip) for ip in ips):
        raise FetchError("Это адрес внутри сети, такое не открываю.")
    return ips


def _pinned(url: str, ip: str, scheme: str, port: int) -> str:
    parts = urlsplit(url)
    host = f"[{ip}]" if ":" in ip else ip
    default = 443 if scheme == "https" else 80
    return urlunsplit((scheme, host if port == default else f"{host}:{port}", parts.path or "/", parts.query, ""))


async def fetch(url: str, *, transport: httpx.AsyncBaseTransport | None = None) -> tuple[str, str, bytes]:
    """-> (final url, content type, body). Redirects are followed by hand so each hop is checked."""
    cur = url
    for _hop in range(MAX_REDIRECTS + 1):
        scheme, host, port, safe = check_url(cur)
        ips = await resolve_public(host, port)
        last: Exception | None = None
        for ip in ips[:3]:
            req_url = _pinned(safe, ip, scheme, port)
            host_header = host if port in (80, 443) else f"{host}:{port}"
            try:
                async with httpx.AsyncClient(timeout=httpx.Timeout(TIMEOUT), follow_redirects=False, transport=transport,
                                             headers={"User-Agent": UA, "Accept": "text/html,text/plain,application/pdf;q=0.8,*/*;q=0.1",
                                                      "Accept-Language": "ru,en;q=0.7"}) as client:
                    req = client.build_request("GET", req_url, headers={"Host": host_header}, extensions={"sni_hostname": host})
                    resp = await client.send(req, stream=True)
                    try:
                        if resp.status_code in (301, 302, 303, 307, 308) and resp.headers.get("location"):
                            cur = urljoin(safe, resp.headers["location"])
                            break
                        if resp.status_code >= 400:
                            raise FetchError(f"Сайт ответил ошибкой {resp.status_code}, страницу не получить.")
                        ctype = resp.headers.get("content-type", "").split(";")[0].strip().lower()
                        if ctype not in TEXT_TYPES and ctype != "application/pdf":
                            raise FetchError("По этой ссылке не страница с текстом (картинка, видео или файл), пересказать нечего.")
                        body = bytearray()
                        async for chunk in resp.aiter_bytes():
                            body += chunk
                            if len(body) > MAX_BYTES:
                                break
                        return safe, ctype, bytes(body[:MAX_BYTES])
                    finally:
                        await resp.aclose()
            except FetchError:
                raise
            except (httpx.HTTPError, OSError) as exc:
                last = exc
                continue
        else:
            log.info("fetch failed %s: %s", host, last)
            raise FetchError("Сайт не отвечает или слишком долго думает, страницу не получить.")
        continue  # a redirect: check the new address from the top
    raise FetchError("Слишком много перенаправлений, ссылка ходит по кругу.")


DROP_TAGS = ("script", "style", "noscript", "svg", "iframe", "form", "nav", "header", "footer", "aside", "template", "button", "select")
BLOCK_TAGS = ("p", "div", "br", "li", "tr", "h1", "h2", "h3", "h4", "h5", "h6", "blockquote", "pre", "section", "article", "table", "dt", "dd")


def _decode(body: bytes, ctype_header: str = "") -> str:
    m = re.search(r"charset=([\w-]+)", ctype_header, re.IGNORECASE) or re.search(rb"<meta[^>]+charset=[\"']?([\w-]+)", body[:4096], re.IGNORECASE)
    charset = (m.group(1).decode() if m and isinstance(m.group(1), bytes) else m.group(1)) if m else "utf-8"
    for enc in (charset, "utf-8"):
        try:
            return body.decode(enc, errors="strict")
        except (LookupError, UnicodeDecodeError):
            continue
    return body.decode("utf-8", errors="replace")


def html_to_text(raw: str, limit: int = TEXT_LIMIT) -> tuple[str, str]:
    """-> (title, readable text). Menus, scripts, forms and footers are dropped; the main/article block wins when there is one."""
    raw = re.sub(r"^\s*<\?xml[^>]*\?>", "", raw)
    try:
        root = lxml_html.document_fromstring(raw)
    except (ValueError, lxml_html.etree.ParserError):
        return "", ""
    title = ""
    for xp in ("//meta[@property='og:title']/@content", "//title/text()"):
        if found := root.xpath(xp):
            title = re.sub(r"\s+", " ", str(found[0])).strip()
            if title:
                break
    for el in root.xpath("//comment()"):
        if el.getparent() is not None:
            el.getparent().remove(el)
    for tag in DROP_TAGS:
        for el in list(root.iter(tag)):
            if el.getparent() is not None:
                el.drop_tree()
    main = None
    for xp in ("//article", "//main", "//*[@role='main']"):
        for el in root.xpath(xp):
            if len(el.text_content().strip()) > 400:
                main = el
                break
        if main is not None:
            break
    node = main if main is not None else (root.find("body") if root.find("body") is not None else root)
    for el in node.iter(*BLOCK_TAGS):
        el.tail = "\n" + (el.tail or "")
    lines = [re.sub(r"[ \t\r\f\v ]+", " ", ln).strip() for ln in node.text_content().split("\n")]
    out, prev = [], ""
    for ln in lines:
        if ln and ln != prev:
            out.append(ln)
        prev = ln or prev
    text = "\n".join(out)
    return title, text[:limit]


async def read(url: str, *, transport: httpx.AsyncBaseTransport | None = None) -> Page:
    final, ctype, body = await fetch(url, transport=transport)
    if ctype == "application/pdf":
        from assistant import docs  # a link straight to a PDF: same reader as an attached file
        try:
            d = await asyncio.to_thread(docs.extract, body, "page.pdf", ctype)
        except docs.DocError as exc:
            raise FetchError(str(exc)) from None
        return Page(final, d.name, d.text, d.truncated)
    title, text = html_to_text(_decode(body))
    if len(text) < 80:
        raise FetchError("На странице почти нет текста (возможно, она рисуется скриптами или закрыта входом), пересказать нечего.")
    return Page(final, title, text, truncated=len(body) >= MAX_BYTES or len(text) >= TEXT_LIMIT)
