"""Background jobs: reminder delivery, daily news subscriptions, housekeeping."""

from __future__ import annotations

import logging
import time
from datetime import datetime

from telegram import InlineKeyboardButton, InlineKeyboardMarkup, LinkPreviewOptions
from telegram.error import Forbidden, TelegramError
from telegram.ext import ContextTypes

from assistant import livenews, websearch
from assistant.brain import BrainError
from assistant.core import Svc
from assistant.timeparse import next_due

log = logging.getLogger("assistant.jobs")
GIVE_UP_AFTER = 3600  # a reminder that could not be delivered for an hour is dropped


def svc_of(ctx: ContextTypes.DEFAULT_TYPE) -> Svc:
    return ctx.application.bot_data["svc"]


def reminder_keyboard(rid: int) -> InlineKeyboardMarkup:
    return InlineKeyboardMarkup([[
        InlineKeyboardButton("✅ Готово", callback_data=f"rem:done:{rid}"),
        InlineKeyboardButton("💤 +10 мин", callback_data=f"rem:snz:{rid}:10"),
        InlineKeyboardButton("🕐 +1 час", callback_data=f"rem:snz:{rid}:60"),
    ]])


async def tick_reminders(ctx: ContextTypes.DEFAULT_TYPE) -> None:
    s = svc_of(ctx)
    now_ts = time.time()
    for r in s.db.due_reminders(now_ts):
        user = s.db.get_user(r.user_id)
        if user is None or user.banned or not user.consent_ts:
            s.db.finish_reminder(r.id, "cancelled")
            continue
        late = now_ts - r.due_ts
        try:
            await ctx.bot.send_message(
                chat_id=r.user_id,
                text=f"⏰ {r.text}" + (f"\n(опоздала на {int(late // 60)} мин — бот был выключен)" if late > 300 else ""),
                reply_markup=reminder_keyboard(r.id),
            )
        except Forbidden:
            s.db.finish_reminder(r.id, "cancelled")  # the user blocked the bot
            continue
        except TelegramError as exc:
            log.warning("reminder #%s not delivered: %s", r.id, exc)
            if late > GIVE_UP_AFTER:
                s.db.finish_reminder(r.id, "cancelled")
            continue
        await s.assistant.note(ctx.bot, user, "remind", f"сработало #{r.id}: {r.text}")
        nxt = next_due(r.repeat, datetime.fromtimestamp(r.due_ts, s.assistant.tz_of(user)),
                       datetime.now(s.assistant.tz_of(user)))
        if nxt:
            s.db.reschedule_reminder(r.id, nxt.timestamp())
        else:
            s.db.finish_reminder(r.id, "done")


async def tick_news(ctx: ContextTypes.DEFAULT_TYPE) -> None:
    s = svc_of(ctx)
    for sub in s.db.subs_all():
        if sub.mode != "daily":
            continue  # "send at once" subscriptions are served by tick_live
        user = s.db.get_user(sub.user_id)
        if user is None or user.banned or not user.consent_ts:
            continue
        now = datetime.now(s.assistant.tz_of(user))
        today = f"{now:%Y-%m-%d}"
        if sub.last_day == today or not (0 <= now.hour - sub.hour < 6):
            continue  # already sent today, or not yet time, or too late to be useful (PC was off)
        if s.assistant.check_quota(user, "search"):
            continue
        try:
            text = await s.assistant.news_digest(ctx.bot, user, sub.topic)
            await ctx.bot.send_message(chat_id=user.id, text=text[:4000], link_preview_options=LinkPreviewOptions(is_disabled=True))
            s.db.sub_mark(user.id, sub.topic, today)
        except Forbidden:
            s.db.sub_remove(user.id, sub.topic)
        except (websearch.SearchError, BrainError) as exc:
            log.warning("news digest for %s/%s failed: %s", user.id, sub.topic, exc)  # retried on the next tick
        except TelegramError as exc:
            log.warning("news send failed: %s", exc)


async def tick_live(ctx: ContextTypes.DEFAULT_TYPE) -> None:
    """Every few minutes: the "send me news as soon as it appears" subscriptions that are due (one look per ~15 min each)."""
    await livenews.run_due(svc_of(ctx), ctx.bot)


async def housekeeping(ctx: ContextTypes.DEFAULT_TYPE) -> None:
    s = svc_of(ctx)
    s.db.prune_messages(60)
    s.db.news_prune(14)
    removed = s.ulog.prune(s.cfg.log_retention_days)
    if removed:
        log.info("log retention: removed %d old files", removed)
    if not s.assistant.gpu.locked():
        s.comfy.stop_if_idle()
