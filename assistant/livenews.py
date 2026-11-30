"""Fast news watch: every ~15 minutes look for fresh news on the topics people asked to follow
and send only what is NEW (never seen by that person) and IMPORTANT (the local model decides), with links.

The first check of a new subscription only memorises what is already out ("priming"), so nobody gets a pile of
old headlines the moment they subscribe. Links always come from the search result, never from the model.
"""

from __future__ import annotations

import logging
import re
import time
from datetime import datetime, timedelta, timezone
from urllib.parse import parse_qsl, urlencode, urlparse

from telegram import LinkPreviewOptions
from telegram.error import Forbidden, TelegramError

from assistant import websearch
from assistant.brain import BrainError
from assistant.core import Svc
from assistant.db import Sub, User

log = logging.getLogger("assistant.livenews")

EVERY_SEC = 15 * 60       # how often one topic is looked at
RETRY_SEC = 5 * 60        # after a failure: try again this soon
FRESH_HOURS = 36          # older items are never news
MAX_FETCH = 12            # search results per look
MAX_JUDGE = 10            # new items shown to the model at once
MAX_SEND = 5              # items in one message
QUIET_FROM, QUIET_TO = 23, 8   # at night alerts still arrive, just without a sound
KNOWN_TITLES = 12         # titles the model is told the person has already seen

_TRACKING = {"fbclid", "gclid", "yclid", "ref", "ref_src", "from", "source"}


def url_key(url: str) -> str:
    p = urlparse((url or "").strip())
    host = (p.hostname or "").lower().removeprefix("www.")
    query = sorted((k, v) for k, v in parse_qsl(p.query) if not k.lower().startswith("utm_") and k.lower() not in _TRACKING)
    return f"u:{host}{p.path.rstrip('/')}" + (f"?{urlencode(query)}" if query else "")


def title_key(title: str) -> str:
    squeezed = re.sub(r"\W+", "", (title or "").casefold())
    return f"t:{squeezed[:80]}" if squeezed else ""


def parse_date(raw: str) -> datetime | None:
    try:
        dt = datetime.fromisoformat((raw or "").strip().replace("Z", "+00:00"))
    except ValueError:
        return None
    return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)


def pick_new(results: list[dict], seen: set[str], now: datetime) -> list[dict]:
    """Fresh, dated, not seen before, and not a second copy of something in the same batch. Each item gets its `keys`."""
    out: list[dict] = []
    batch: set[str] = set()
    for r in results:
        url, title = str(r.get("url") or ""), str(r.get("title") or "").strip()
        if not url.startswith(("http://", "https://")) or not title:
            continue
        when = parse_date(str(r.get("date") or ""))
        if when is None or now - when > timedelta(hours=FRESH_HOURS):
            continue  # no date = cannot tell it is new; better silent than an old story sent as breaking
        keys = [k for k in (url_key(url), title_key(title)) if k]
        if any(k in seen or k in batch for k in keys):
            continue
        batch.update(keys)
        out.append({**r, "keys": keys})
    return out


def is_quiet(hour: int) -> bool:
    return hour >= QUIET_FROM or hour < QUIET_TO


def format_alert(topic: str, picked: list[tuple[dict, str]]) -> str:
    parts = [f"🔔 {topic}"]
    for r, gist in picked[:MAX_SEND]:
        src = f" ({r['source']})" if r.get("source") else ""
        parts.append(f"• {gist}{src}\n  {r['url']}")
    return "\n\n".join(parts)[:4000]


async def check_one(s: Svc, bot, user: User, sub: Sub, now: float) -> int:
    """One look at one topic for one person. Returns the number of items sent."""
    db = s.db
    primed = sub.last_check > 0
    try:
        results = await websearch.search_news(sub.topic, n=MAX_FETCH, timelimit="d")
    except websearch.SearchError as exc:
        log.warning("live news %s/%s: search failed: %s", user.id, sub.topic, exc)
        if primed:
            db.sub_checked(user.id, sub.topic, now - EVERY_SEC + RETRY_SEC)
        return 0
    fresh = pick_new(results, db.news_seen_keys(user.id, sub.topic), datetime.fromtimestamp(now, timezone.utc))
    if not primed:  # a brand-new subscription: remember what is already out, send nothing
        db.news_mark(user.id, sub.topic, [(k, r["title"]) for r in fresh for k in r["keys"]])
        db.sub_checked(user.id, sub.topic, now)
        return 0
    if not fresh:
        db.sub_checked(user.id, sub.topic, now)
        return 0

    batch = fresh[:MAX_JUDGE]
    try:
        chosen = await s.assistant.news_judge(sub.topic, batch, db.news_recent_titles(user.id, sub.topic, KNOWN_TITLES))
    except BrainError as exc:
        log.warning("live news %s/%s: judging failed: %s", user.id, sub.topic, exc)
        db.sub_checked(user.id, sub.topic, now - EVERY_SEC + RETRY_SEC)
        return 0
    picked = [(batch[i], gist) for i, gist in chosen][:MAX_SEND]

    if picked:
        text = format_alert(sub.topic, picked)
        quiet = is_quiet(datetime.fromtimestamp(now, s.assistant.tz_of(user)).hour)
        try:
            await bot.send_message(
                chat_id=user.id, text=text, disable_notification=quiet,
                link_preview_options=LinkPreviewOptions(is_disabled=True))
        except Forbidden:
            db.sub_remove(user.id, sub.topic)  # the person blocked the bot
            return 0
        except TelegramError as exc:
            log.warning("live news send failed: %s", exc)
            db.sub_checked(user.id, sub.topic, now - EVERY_SEC + RETRY_SEC)
            return 0
        await s.assistant.note(bot, user, "news", f"[сразу] {text}")
    # everything the model saw is now known, important or not, so it is never judged (or sent) twice
    db.news_mark(user.id, sub.topic, [(k, r["title"]) for r in batch for k in r["keys"]])
    db.sub_checked(user.id, sub.topic, now)
    return len(picked)


async def run_due(s: Svc, bot, now: float | None = None) -> int:
    """Look at every live subscription whose time has come. Returns the number of items sent."""
    now = time.time() if now is None else now
    sent = 0
    for sub in s.db.subs_all():
        if sub.mode != "live" or now - sub.last_check < EVERY_SEC:
            continue
        user = s.db.get_user(sub.user_id)
        if user is None or user.banned or not user.consent_ts:
            continue
        try:
            sent += await check_one(s, bot, user, sub, now)
        except Exception:  # noqa: BLE001  (one bad topic must not stop the others)
            log.exception("live news %s/%s failed", sub.user_id, sub.topic)
            s.db.sub_checked(sub.user_id, sub.topic, now - EVERY_SEC + RETRY_SEC if sub.last_check > 0 else 0)
    return sent
