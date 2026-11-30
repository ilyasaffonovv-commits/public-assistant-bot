"""Owner-facing logs: a readable markdown diary per user per day, JSONL for machines, saved pictures,
and an optional pretty feed into a private Telegram group (one forum topic per user when the group is a forum)."""

from __future__ import annotations

import html
import json
import logging
import re
import shutil
import time
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

from telegram import LinkPreviewOptions
from telegram.constants import ParseMode
from telegram.error import TelegramError

from assistant.db import Database, User

log = logging.getLogger("assistant.userlog")

KINDS = {
    "in": "💬 Запрос",
    "out": "🤖 Ответ",
    "search": "🔎 Поиск",
    "news": "📰 Новости",
    "pic": "📷 Фото из интернета",
    "image_req": "🎨 Запрос картинки",
    "image_ok": "🖼 Картинка отправлена",
    "image_blocked": "🚫 Картинка не создана",
    "photo_in": "📥 Фото от пользователя",
    "edit_req": "🖌 Запрос правки фото",
    "edit_ok": "🖼 Правка фото отправлена",
    "edit_blocked": "🚫 Правка фото не сделана",
    "var_req": "🎭 Запрос картинок с лицом пользователя",
    "var_ok": "🖼 Картинка с лицом отправлена",
    "var_blocked": "🚫 Картинки с лицом не сделаны",
    "voice": "🎙 Голосовое (расшифровка)",
    "doc": "📄 Файл от пользователя",
    "link": "🔗 Ссылка от пользователя",
    "remind": "⏰ Напоминание",
    "fact": "🧠 Память",
    "system": "⚙️",
    "consent": "✅ Согласие",
    "admin": "👑 Админ",
}


def slug(s: str) -> str:
    s = re.sub(r"[^\w\-]+", "_", s.strip(), flags=re.UNICODE).strip("_")
    return (s or "user")[:24]


class UserLog:
    def __init__(self, base: Path, tz: ZoneInfo) -> None:
        self.base = base
        self.tz = tz
        base.mkdir(parents=True, exist_ok=True)

    def user_dir(self, user: User) -> Path:
        for p in self.base.glob(f"{user.id}_*"):
            if p.is_dir():
                return p
        d = self.base / f"{user.id}_{slug(user.first_name or user.username)}"
        d.mkdir(parents=True, exist_ok=True)
        return d

    def now(self) -> datetime:
        return datetime.now(self.tz)

    def write(self, user: User, kind: str, text: str, meta: dict | None = None) -> None:
        now = self.now()
        d = self.user_dir(user)
        text = text.strip()
        md = d / f"{now:%Y-%m-%d}.md"
        new = not md.exists()
        with md.open("a", encoding="utf-8") as f:
            if new:
                f.write(f"# {now:%Y-%m-%d} · {user.label} · id {user.id}\n\n")
            body = text.replace("\n", "\n> ")
            f.write(f"**{now:%H:%M:%S}** {KINDS.get(kind, kind)}\n> {body}\n\n")
        rec = {"ts": round(now.timestamp(), 1), "time": now.isoformat(timespec="seconds"), "kind": kind, "text": text}
        if meta:
            rec["meta"] = meta
        with (d / "events.jsonl").open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    def save_image(self, user: User, data: bytes, tag: str, ext: str = "png") -> Path:
        d = self.user_dir(user) / "images"
        d.mkdir(parents=True, exist_ok=True)
        p = d / f"{self.now():%Y%m%d_%H%M%S}_{tag}.{ext}"
        p.write_bytes(data)
        return p

    def tail(self, user: User, n: int = 15) -> list[str]:
        p = self.user_dir(user) / "events.jsonl"
        if not p.exists():
            return []
        lines = p.read_text(encoding="utf-8").splitlines()[-n:]
        out = []
        for ln in lines:
            try:
                r = json.loads(ln)
            except json.JSONDecodeError:
                continue
            hhmm = r["time"][5:16].replace("T", " ")
            out.append(f"{hhmm} {KINDS.get(r['kind'], r['kind'])}: {r['text'][:350]}")
        return out

    def prune(self, days: int) -> int:
        """Retention: drop day files and images older than N days (events.jsonl is rewritten without old rows)."""
        cutoff = time.time() - days * 86400
        removed = 0
        for ud in self.base.glob("*_*"):
            if not ud.is_dir():
                continue
            for f in list(ud.glob("*.md")) + list((ud / "images").glob("*")):
                if f.is_file() and f.stat().st_mtime < cutoff:
                    f.unlink(missing_ok=True)
                    removed += 1
            ev = ud / "events.jsonl"
            if ev.exists():
                keep = []
                for ln in ev.read_text(encoding="utf-8").splitlines():
                    try:
                        if json.loads(ln).get("ts", 0) >= cutoff:
                            keep.append(ln)
                    except json.JSONDecodeError:
                        pass
                ev.write_text("\n".join(keep) + ("\n" if keep else ""), encoding="utf-8")
        return removed

    def erase(self, user: User) -> bool:
        d = self.user_dir(user)
        if d.exists():
            shutil.rmtree(d, ignore_errors=True)
            return True
        return False


FORUM_RECHECK_SEC = 60  # how often the feed re-asks Telegram whether the log group has Topics switched on


def clip_escaped(text: str, limit: int) -> str:
    """HTML-escaped text of at most `limit` characters, cut before escaping so no entity is split."""
    while len(out := html.escape(text)) > limit:
        text = text[: max(1, len(text) * 3 // 4)]
    return out


def who(user: User) -> str:
    """The identity line of a feed card: first name, @username (or a note that there is none) and the numeric id."""
    tag = f"@{html.escape(user.username)}" if user.username else "без @username"
    return f"👤 <b>{html.escape(user.first_name or '—')}</b> · {tag} · <code>{user.id}</code>"


class Feed:
    """Pretty log cards in the owner's private Telegram group (optional)."""

    def __init__(self, db: Database, default_chat: int | None) -> None:
        self.db = db
        self.default_chat = default_chat
        self._forum_checked = float("-inf")

    @property
    def chat_id(self) -> int | None:
        v = self.db.kv_get("log_chat_id")
        if v is None:
            return self.default_chat  # never configured from Telegram
        return int(v) if v.lstrip("-").isdigit() else None  # "" = explicitly switched off by /logchat off

    def set_chat(self, chat_id: int | None, forum: bool = False) -> None:
        self.db.kv_set("log_chat_id", str(chat_id) if chat_id else "")
        self.db.kv_set("log_forum", "1" if forum else "0")

    async def _forum(self, bot, chat: int) -> bool:
        """Topics may be switched on (or off) after /logchat, so ask Telegram now and then instead of trusting the saved flag."""
        now = time.monotonic()
        if now - self._forum_checked >= FORUM_RECHECK_SEC:
            self._forum_checked = now
            try:
                forum = bool((await bot.get_chat(chat)).is_forum)
            except TelegramError as exc:
                log.warning("log group lookup failed: %s", exc)
            else:
                if forum != (self.db.kv_get("log_forum") == "1"):
                    self.db.kv_set("log_forum", "1" if forum else "0")
                    log.info("log group topics are now %s", "on" if forum else "off")
        return self.db.kv_get("log_forum") == "1"

    async def _thread(self, bot, chat: int, user: User, forum: bool) -> int | None:
        if not forum:
            return None
        key = f"topic:{user.id}"
        v = self.db.kv_get(key)
        if v and v.isdigit():
            return int(v)
        try:
            t = await bot.create_forum_topic(chat, f"{user.label} · {user.id}"[:120])
            self.db.kv_set(key, str(t.message_thread_id))
            return t.message_thread_id
        except TelegramError as exc:
            log.warning("create_forum_topic failed: %s", exc)
            return None

    async def post(self, bot, user: User, kind: str, text: str) -> None:
        chat = self.chat_id
        if not chat:
            return
        thread = await self._thread(bot, chat, user, await self._forum(bot, chat))
        body = f"{who(user)}\n{KINDS.get(kind, kind)}\n<blockquote expandable>{clip_escaped(text.strip(), 3300)}</blockquote>"
        try:
            await bot.send_message(
                chat_id=chat, text=body, parse_mode=ParseMode.HTML, disable_notification=True,
                message_thread_id=thread, link_preview_options=LinkPreviewOptions(is_disabled=True),
            )
        except TelegramError as exc:
            log.warning("log feed post failed: %s", exc)

    async def post_photo(self, bot, user: User, data: bytes, caption: str, spoiler: bool = False) -> None:
        chat = self.chat_id
        if not chat:
            return
        head = who(user)
        try:
            await bot.send_photo(
                chat_id=chat, photo=data, caption=f"{head}\n{clip_escaped(caption, 1000 - len(head))}", parse_mode=ParseMode.HTML,
                has_spoiler=spoiler,
                disable_notification=True, message_thread_id=await self._thread(bot, chat, user, await self._forum(bot, chat)),
            )
        except TelegramError as exc:
            log.warning("log feed photo failed: %s", exc)
