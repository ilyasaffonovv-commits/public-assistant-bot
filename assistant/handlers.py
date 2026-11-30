"""Telegram handlers. Thin: gate (ban / consent) -> Assistant pipeline -> send. Admin commands are owner-only."""

from __future__ import annotations

import asyncio
import io
import logging
import math
import re
import time
from contextlib import asynccontextmanager
from datetime import datetime
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from PIL import Image
from telegram import (
    BotCommand, BotCommandScopeChat, InlineKeyboardButton, InlineKeyboardMarkup, LinkPreviewOptions,
    ReplyKeyboardMarkup, Update,
)
from telegram.error import NetworkError, RetryAfter, TelegramError, TimedOut
from telegram.ext import ContextTypes

from assistant import docs, webpage
from assistant.core import FORGET_ALL_RX, Photo, Reply, Svc
from assistant.db import MAX_LIVE, MAX_SUBS, User
from assistant.timeparse import fmt_when, parse_reminder, repeat_label

log = logging.getLogger("assistant.handlers")
NOPREVIEW = LinkPreviewOptions(is_disabled=True)
# A ~1.8 MB PNG on a slow uplink exceeds PTB's 5 s default write timeout -> TimedOut although Telegram got the file.
UPLOAD_TIMEOUTS = {"read_timeout": 90, "write_timeout": 90, "connect_timeout": 20, "pool_timeout": 20}
PIPELINE_TIMEOUT = 15 * 60.0  # a hung model or ComfyUI must not hold a user's lock (and the GPU queue) forever

USER_COMMANDS = [
    ("start", "Начать"), ("help", "Что я умею"), ("draw", "Нарисовать картинку"), ("pic", "Найти фото в интернете"),
    ("find", "Поиск в интернете"), ("news", "Свежие новости по теме"), ("remind", "Поставить напоминание"),
    ("reminders", "Мои напоминания"), ("facts", "Что я о тебе помню"), ("subs", "Подписки на новости"),
    ("tz", "Часовой пояс"), ("me", "Мой профиль и лимиты"), ("forgetme", "Стереть всё обо мне"),
]
ADMIN_COMMANDS = [
    ("admin", "👑 Админ-панель"), ("users", "Пользователи"), ("user", "Карточка пользователя"),
    ("stats", "Состояние бота"), ("ban", "Забанить"), ("unban", "Разбанить"), ("limit", "Личные лимиты"),
    ("logchat", "Лента логов"),
]

CITY_TZ = {
    "алматы": "Asia/Almaty", "астана": "Asia/Almaty", "нур-султан": "Asia/Almaty", "казахстан": "Asia/Almaty",
    "караганда": "Asia/Almaty", "шымкент": "Asia/Almaty", "актау": "Asia/Aqtau", "актобе": "Asia/Aqtobe",
    "москва": "Europe/Moscow", "санкт-петербург": "Europe/Moscow", "питер": "Europe/Moscow",
    "киев": "Europe/Kyiv", "минск": "Europe/Minsk", "ташкент": "Asia/Tashkent", "бишкек": "Asia/Bishkek",
    "баку": "Asia/Baku", "тбилиси": "Asia/Tbilisi", "ереван": "Asia/Yerevan", "екатеринбург": "Asia/Yekaterinburg",
    "омск": "Asia/Omsk", "новосибирск": "Asia/Novosibirsk", "красноярск": "Asia/Krasnoyarsk",
    "иркутск": "Asia/Irkutsk", "владивосток": "Asia/Vladivostok", "самара": "Europe/Samara",
    "калининград": "Europe/Kaliningrad", "лондон": "Europe/London", "берлин": "Europe/Berlin",
    "париж": "Europe/Paris", "варшава": "Europe/Warsaw", "прага": "Europe/Prague", "рим": "Europe/Rome",
    "мадрид": "Europe/Madrid", "стамбул": "Europe/Istanbul", "дубай": "Asia/Dubai", "тель-авив": "Asia/Jerusalem",
    "нью-йорк": "America/New_York", "лос-анджелес": "America/Los_Angeles", "чикаго": "America/Chicago",
    "пекин": "Asia/Shanghai", "токио": "Asia/Tokyo", "сеул": "Asia/Seoul", "бангкок": "Asia/Bangkok",
    "дели": "Asia/Kolkata", "сидней": "Australia/Sydney",
}

ADMIN_HELP = (
    "\n\n👑 Админ:\n"
    "Кнопки внизу экрана или /admin — панель: пользователи, статус, лента логов.\n"
    "Пользователи → нажми на человека: карточка, бан/разбан, лимиты, лог за сегодня файлом.\n"
    "То же командами:\n"
    "/users — все пользователи\n"
    "/user <id|@ник> — карточка и последние события\n"
    "/ban <id> [причина], /unban <id>\n"
    "/limit <id> <сообщений|-> <картинок|-> — личные лимиты в день (- = по умолчанию)\n"
    "/stats — состояние бота\n"
    "/logchat — отправь в своей группе: туда пойдёт лента логов (/logchat off — выключить)\n"
    "Фото с чужим лицом (только у тебя): два фото одним сообщением (сначала твоё, потом его) + «сделай его рядом со мной» "
    "или «сделай его в моём образе»; «наоборот» меняет фото местами, «слева от меня» — его место в кадре."
)

BTN_USERS, BTN_STATUS, BTN_FEED, BTN_PANEL = "👥 Пользователи", "📊 Статус", "📜 Лента логов", "👑 Админ-панель"
# Persistent keyboard under the input field; only the owner ever receives it.
ADMIN_KB = ReplyKeyboardMarkup(
    [[BTN_USERS, BTN_STATUS], [BTN_FEED, BTN_PANEL]],
    resize_keyboard=True, is_persistent=True, input_field_placeholder="Пиши мне что угодно или жми кнопки",
)


def S(ctx: ContextTypes.DEFAULT_TYPE) -> Svc:
    return ctx.application.bot_data["svc"]


def help_text(svc: Svc, owner: bool) -> str:
    t = (
        f"Я {svc.cfg.bot_name} — твой ИИ-помощник. Просто пиши, что нужно, обычными словами.\n\n"
        "Что умею:\n"
        "• отвечать на вопросы, помогать с текстами, переводом, учёбой и бытом\n"
        "• искать в интернете и показывать свежие новости\n"
        "• находить готовые фото в интернете\n"
        "• рисовать картинки с нуля (кроме откровенной наготы/секса и сцен с детьми)\n"
        "• править твои фото: пришли фото с подписью, что изменить (фон, цвет волос, одежда, аксессуары, стиль) — "
        "лицо и всё остальное останется как есть\n"
        "• делать несколько картинок с твоим лицом в разных жанрах и повторять чужое фото с тобой (только твоё лицо)\n"
        "• понимать голосовые сообщения (расшифровываю и отвечаю как на текст)\n"
        "• читать файлы PDF, Word, Excel, PowerPoint и txt: перескажу или отвечу на вопрос по тексту\n"
        "• пересказывать страницу по ссылке\n"
        "• запоминать важное о тебе и ставить напоминания\n\n"
        "Примеры:\n"
        "голосовое «нарисуй рыжего кота в космосе»\n"
        "файл + подпись «какие тут сроки и суммы?» (без подписи — перескажу)\n"
        "ссылка на статью (можно с вопросом: «что тут про цены?»)\n"
        "«напомни завтра в 9 позвонить маме»\n"
        "«что нового по курсу доллара?»\n"
        "«нарисуй кота-самурая под дождём»\n"
        "«найди фото Эйфелевой башни»\n"
        "фото + подпись «перекрась волосы в розовый» или «сделай фон — закат на море»\n"
        "фото + подпись «сделай 4 фото меня в разных жанрах»\n"
        "два фото одним сообщением (сначала твоё, потом образец) + «повтори это фото со мной»\n"
        "если на фото несколько человек, скажи, кто ты: «я слева», «я справа», «я третий слева» (или номер с моего фото)\n"
        "«присылай мне новости про футбол каждый день в 8»\n"
        "«следи за новостями про нейросети и присылай сразу, как будет что-то важное»\n"
        "«обращайся ко мне на вы и отвечай покороче»\n\n"
        "Команды:\n"
        "/draw …  /pic …  /find …  /news …\n"
        "/remind …  /reminders  /unremind №\n"
        "/facts  /forget №|слово  /clear\n"
        "/subs  /subscribe тема [в 8 | сразу]  /unsubscribe тема\n"
        "/tz город  /me  /forgetme  /help"
    )
    return t + (ADMIN_HELP if owner else "")


def consent_text(svc: Svc) -> str:
    return (
        f"Привет! Я {svc.cfg.bot_name} — ИИ-помощник: отвечаю на вопросы, ищу в интернете, ставлю напоминания, "
        "запоминаю важное о тебе и рисую картинки.\n\n"
        "Перед стартом коротко и честно:\n"
        "• Бот для тех, кому есть 18.\n"
        "• Я ИИ и могу ошибаться — важное перепроверяй.\n"
        f"• Владелец бота видит твои запросы, мои ответы, поиски, созданные картинки и фото, которые ты мне присылаешь, "
        f"вместе с результатами правок, расшифровку твоих голосовых, названия присланных файлов и ссылки. Журнал хранится "
        f"{svc.cfg.log_retention_days} дн. — это нужно для безопасности и отладки.\n"
        "• Не отправляй мне пароли, коды из СМС и данные карт.\n"
        "• Команда /forgetme стирает всё, что я о тебе помню (память, историю, напоминания, подписки).\n\n"
        "Нажимая «Согласен», ты принимаешь это."
    )


CONSENT_KB = InlineKeyboardMarkup([[
    InlineKeyboardButton("✅ Согласен(на)", callback_data="consent:yes"),
    InlineKeyboardButton("Не сейчас", callback_data="consent:no"),
]])


# --------------------------------------------------------------------------------------------------------- plumbing
async def gate(update: Update, ctx: ContextTypes.DEFAULT_TYPE, need_consent: bool = True) -> User | None:
    svc = S(ctx)
    eu, msg = update.effective_user, update.effective_message
    if not eu or not msg or eu.is_bot:
        return None
    user = svc.db.touch_user(eu.id, eu.username or "", eu.first_name or "")
    if svc.assistant.is_owner(user):
        if not user.consent_ts:
            svc.db.set_consent(user.id, time.time())
            user = svc.db.get_user(user.id) or user
        if not ctx.application.bot_data.get("owner_menu"):  # Telegram refuses the owner's menu until they have opened the chat
            ctx.application.bot_data["owner_menu"] = await set_owner_menu(ctx.bot, user.id)
    if user.banned:
        await msg.reply_text("Доступ к боту закрыт." + (f" Причина: {user.ban_reason}" if user.ban_reason else ""))
        return None
    if need_consent and not user.consent_ts:
        await msg.reply_text(consent_text(svc), reply_markup=CONSENT_KB)
        return None
    return user


def chunk(text: str, n: int = 4000) -> list[str]:
    out, text = [], text.strip()
    while len(text) > n:
        cut = text.rfind("\n", 0, n)
        cut = cut if cut > n // 2 else n
        out.append(text[:cut].strip())
        text = text[cut:].strip()
    if text:
        out.append(text)
    return out


ANIM_FRAMES = ("🖌", "🎨", "✨", "🖼")
PNG_MAGIC = b"\x89PNG\r\n\x1a\n"


def progress_bar(elapsed: float) -> str:
    """Time-based estimate, not a measurement: fills quickly, then slows down and never gets full by itself."""
    filled = round(min(0.9, 1 - math.exp(-elapsed / 35)) * 10)
    return "▰" * filled + "▱" * (10 - filled)


class Progress:
    """One status message that is edited while the pipeline works and deleted when the answer is ready.
    Picture stages («🎨 …») are animated: a changing brush/palette emoji, dots, a time-based bar and the seconds."""

    def __init__(self, msg, interval: float = 2.5) -> None:
        self.msg, self.sent, self.interval = msg, None, interval
        self.stage, self.started, self.tick = "", 0.0, 0
        self._task: asyncio.Task | None = None
        self._lock = asyncio.Lock()

    @property
    def animating(self) -> bool:
        return self._task is not None

    def render(self) -> str:
        elapsed = time.monotonic() - self.started
        return (f"{ANIM_FRAMES[self.tick % len(ANIM_FRAMES)]} {self.stage}{'.' * (self.tick % 3 + 1)}\n"
                f"{progress_bar(elapsed)}  {int(elapsed)} с")

    async def _edit(self, text: str) -> None:
        async with self._lock:
            try:
                if self.sent is None:
                    self.sent = await self.msg.reply_text(text)
                else:
                    await self.sent.edit_text(text)
            except RetryAfter as exc:
                wait = exc.retry_after.total_seconds() if hasattr(exc.retry_after, "total_seconds") else float(exc.retry_after)
                self.interval = max(self.interval, wait + 1)  # Telegram asks for fewer edits: slow the animation down
            except TelegramError:
                pass  # e.g. "message is not modified"

    async def _animate(self) -> None:
        while True:
            await asyncio.sleep(self.interval)
            self.tick += 1
            await self._edit(self.render())

    async def _stop(self) -> None:
        task, self._task = self._task, None
        if task is not None:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)

    async def __call__(self, text: str) -> None:
        if text.startswith("🎨"):
            self.stage = text.partition(" ")[2].strip() or "Рисую"
            if self._task is None:
                self.started = time.monotonic()
                self._task = asyncio.create_task(self._animate())
            await self._edit(self.render())
        else:
            await self._stop()
            await self._edit(text)

    async def clear(self) -> None:
        await self._stop()
        if self.sent is not None:
            try:
                await self.sent.delete()
            except TelegramError:
                pass


@asynccontextmanager
async def working(ctx: ContextTypes.DEFAULT_TYPE, chat_id: int, prog: Progress | None = None):
    async def loop() -> None:
        while True:
            try:
                await ctx.bot.send_chat_action(chat_id, "upload_photo" if prog is not None and prog.animating else "typing")
            except TelegramError:
                pass
            await asyncio.sleep(4)

    task = asyncio.create_task(loop())
    try:
        yield
    finally:
        task.cancel()


def to_jpeg(data: bytes, quality: int = 93) -> bytes:
    """Telegram recompresses every photo to JPEG anyway, so a lossless 1.8 MB PNG only makes the upload slow.
    The PNG original stays in the owner's folder and is one tap away («📎 Оригинал файлом»)."""
    if not data.startswith(PNG_MAGIC):
        return data
    try:
        with Image.open(io.BytesIO(data)) as im:
            out = io.BytesIO()
            im.convert("RGB").save(out, "JPEG", quality=quality, subsampling=0, optimize=True)
        return out.getvalue()
    except Exception:  # noqa: BLE001
        return data


def original_button(p: Photo) -> InlineKeyboardMarkup | None:
    if not p.file:
        return None
    row = [InlineKeyboardButton("📎 Оригинал файлом", callback_data=f"orig:{p.file}")]
    if p.hd:
        row.append(InlineKeyboardButton("🔍 В HD", callback_data=f"hd:{p.file}"))
    return InlineKeyboardMarkup([row])


async def send_text(msg, part: str) -> None:
    """One text message. Flood control (RetryAfter) and a dropped connection (the request never reached Telegram) are
    retried a few times; a read timeout is not, because Telegram may already have the message and a copy is worse."""
    for attempt in (1, 2, 3):
        try:
            await msg.reply_text(part, link_preview_options=NOPREVIEW)
            return
        except RetryAfter as exc:
            if attempt == 3:
                raise
            await asyncio.sleep(min(float(exc.retry_after) + 1, 30))
        except TimedOut:
            raise
        except NetworkError:
            if attempt == 3:
                raise
            await asyncio.sleep(2 * attempt)


async def send_reply(update: Update, reply: Reply) -> None:
    msg = update.effective_message
    for part in chunk(reply.text):
        await send_text(msg, part)
    for p in reply.photos:
        photo = await asyncio.to_thread(to_jpeg, p.data)
        caption = p.caption[:1000] or None
        try:
            await msg.reply_photo(photo, caption=caption, reply_markup=original_button(p), has_spoiler=p.spoiler, **UPLOAD_TIMEOUTS)
            log.info("photo sent to user %s (%s)", update.effective_user.id if update.effective_user else "?", p.file or "image")
        except TimedOut:
            # Telegram usually has the picture by now; a second copy as a document is exactly the duplicate to avoid.
            log.warning("send_photo timed out for user %s (%s), not resending; delivery unconfirmed",
                        update.effective_user.id if update.effective_user else "?", p.file or "image")
        except TelegramError as exc:
            log.warning("send_photo failed (%s), sending the original as a document", exc)
            try:
                await msg.reply_document(p.data, filename=p.file or "image.png", caption=caption, **UPLOAD_TIMEOUTS)
            except TelegramError:
                await msg.reply_text("Картинка готова, но Telegram её не принял. Попробуй ещё раз.")


ORIG_NAME_RX = re.compile(r"\d{8}_\d{6}_[a-z]{1,10}\.(?:png|jpg|jpeg|webp)")


async def on_orig(update: Update, ctx: ContextTypes.DEFAULT_TYPE) -> None:
    """orig:<file name> — the lossless original of a picture. Looked up only in the presser's own folder."""
    svc, q = S(ctx), update.callback_query
    user = svc.db.get_user(q.from_user.id)
    name = (q.data or "")[len("orig:"):]
    if not user or user.banned or not ORIG_NAME_RX.fullmatch(name):
        await q.answer("Файл недоступен.", show_alert=True)
        return
    path = svc.ulog.user_dir(user) / "images" / name
    if not path.is_file():
        await q.answer("Оригинал уже удалён (срок хранения истёк).", show_alert=True)
        return
    await q.answer("Отправляю оригинал…")
    try:
        await ctx.bot.send_document(q.message.chat_id, path.read_bytes(), filename=name,
                                    caption="📎 Оригинал без сжатия", **UPLOAD_TIMEOUTS)
        await q.edit_message_reply_markup(None)
    except TimedOut:
        log.warning("original upload timed out")
    except TelegramError as exc:
        log.warning("original upload failed: %s", exc)


async def on_hd(update: Update, ctx: ContextTypes.DEFAULT_TYPE) -> None:
    """hd:<file name> — a bigger, re-detailed version of a picture the presser generated (core.Assistant.hd)."""
    svc, q = S(ctx), update.callback_query
    user = svc.db.get_user(q.from_user.id)
    name = (q.data or "")[len("hd:"):]
    if not user or user.banned or not ORIG_NAME_RX.fullmatch(name):
        await q.answer("Недоступно.", show_alert=True)
        return
    await q.answer("Делаю HD…")
    try:
        await q.edit_message_reply_markup(original_button(Photo(b"", file=name)))  # one press = one HD job
    except TelegramError:
        pass
    prog = Progress(q.message)
    async with working(ctx, q.message.chat_id, prog):
        try:
            reply = await svc.assistant.hd(ctx.bot, user, name, prog)
        except Exception as exc:  # noqa: BLE001
            log.exception("hd failed")
            await svc.assistant.note(ctx.bot, user, "system", f"hd error: {type(exc).__name__}: {exc}")
            reply = Reply("HD не получилось. Я уже записала ошибку, попробуй позже.")
    await prog.clear()
    await send_reply(update, reply)


def photo_sender(update: Update):
    """Sends one finished picture at once: a request for several pictures shows each result as soon as it is ready."""
    async def deliver(photo: Photo) -> None:
        await send_reply(update, Reply(photos=[photo]))

    return deliver


async def run(update: Update, ctx: ContextTypes.DEFAULT_TYPE, user: User, text: str, cmd: str | None = None) -> None:
    svc = S(ctx)
    msg = update.effective_message
    prog = Progress(msg)
    async with working(ctx, update.effective_chat.id, prog):
        try:
            reply = await svc.assistant.handle_text(ctx.bot, user, text, prog, cmd, deliver=photo_sender(update))
        except Exception as exc:  # noqa: BLE001
            log.exception("pipeline failed")
            await svc.assistant.note(ctx.bot, user, "system", f"pipeline error: {type(exc).__name__}: {exc}")
            reply = Reply("Что-то пошло не так. Я уже записала ошибку — попробуй ещё раз чуть позже.")
    await prog.clear()
    await send_reply(update, reply)


def args_text(ctx: ContextTypes.DEFAULT_TYPE) -> str:
    return " ".join(ctx.args or []).strip()


def owner_only(svc: Svc, user: User) -> bool:
    return svc.assistant.is_owner(user)


# --------------------------------------------------------------------------------------------------- start / consent
async def cmd_start(update: Update, ctx: ContextTypes.DEFAULT_TYPE) -> None:
    user = await gate(update, ctx)
    if user:
        svc = S(ctx)
        owner = owner_only(svc, user)
        await update.effective_message.reply_text(
            f"Привет, {user.first_name or 'друг'}! Я на связи. Пиши, что нужно, — подробности в /help.\n"
            "Чтобы напоминания приходили по твоему времени, напиши свой город: /tz Москва"
            + ("\n\n👑 Ты админ: кнопки управления — внизу экрана, полная панель — /admin." if owner else ""),
            reply_markup=ADMIN_KB if owner else None,
        )


async def set_owner_menu(bot, owner_id: int) -> bool:
    """The «/» command list of the owner's chat includes the admin commands. Telegram answers «Chat not found»
    until the owner has opened the bot once, so this is retried from the owner's first message."""
    try:
        await bot.set_my_commands([BotCommand(c, d) for c, d in USER_COMMANDS + ADMIN_COMMANDS], scope=BotCommandScopeChat(owner_id))
        return True
    except Exception as exc:  # noqa: BLE001
        log.info("owner command menu not set yet: %s", exc)
        return False


async def notify_owner_started(app, svc: Svc) -> None:
    """Hands the owner the admin keyboard as soon as the bot is up. At most once per 30 minutes: a crash loop must not spam."""
    owner = svc.cfg.owner_id
    if not owner or time.time() - float(svc.db.kv_get("owner_notice_ts", "0") or 0) < 1800:
        return
    try:
        await app.bot.send_message(owner, "🟢 Бот запущен. Админ-кнопки внизу экрана, полная панель — /admin.", reply_markup=ADMIN_KB)
        svc.db.kv_set("owner_notice_ts", str(time.time()))
    except TelegramError as exc:
        log.info("owner start notice not sent: %s", exc)


async def on_consent(update: Update, ctx: ContextTypes.DEFAULT_TYPE) -> None:
    svc, q = S(ctx), update.callback_query
    await q.answer()
    user = svc.db.touch_user(q.from_user.id, q.from_user.username or "", q.from_user.first_name or "")
    if user.banned:
        return
    if q.data == "consent:no":
        await q.edit_message_text("Хорошо, ничего не сохраняю. Передумаешь — нажми /start.")
        return
    first = not user.consent_ts
    svc.db.set_consent(user.id, time.time())
    await q.edit_message_text("Спасибо! Договорились. 🙂")
    await ctx.bot.send_message(
        q.message.chat_id,
        f"Я {svc.cfg.bot_name}. Пиши мне что угодно: вопрос, просьбу, «напомни…», «нарисуй…», «найди…».\n"
        "Все команды — /help. Чтобы напоминания приходили по твоему времени, напиши свой город: /tz Москва",
    )
    if first:
        await svc.assistant.note(ctx.bot, user, "consent", f"принял условия: {user.label}, id {user.id}")
        if svc.cfg.owner_id and user.id != svc.cfg.owner_id:
            try:
                await ctx.bot.send_message(svc.cfg.owner_id, f"👤 Новый пользователь: {user.label}, id {user.id}")
            except TelegramError:
                pass


async def cmd_help(update: Update, ctx: ContextTypes.DEFAULT_TYPE) -> None:
    user = await gate(update, ctx)
    if user:
        svc = S(ctx)
        owner = owner_only(svc, user)
        await update.effective_message.reply_text(help_text(svc, owner), reply_markup=ADMIN_KB if owner else None)


# ------------------------------------------------------------------------------------------------------ main dialogue
async def on_text(update: Update, ctx: ContextTypes.DEFAULT_TYPE) -> None:
    user = await gate(update, ctx)
    if not user:
        return
    svc, text = S(ctx), update.effective_message.text or ""
    if owner_only(svc, user) and (button := {BTN_USERS: cmd_users, BTN_STATUS: cmd_stats, BTN_FEED: show_feed,
                                              BTN_PANEL: cmd_admin}.get(text.strip())):
        await button(update, ctx)
        return
    await dispatch_text(update, ctx, user, text)


URL_ASK_MAX = 300  # a link with a short question around it is «read this page»; a long message is just a chat that has a link in it


async def dispatch_text(update: Update, ctx: ContextTypes.DEFAULT_TYPE, user: User, text: str) -> None:
    """What to do with the words of a user: typed or said aloud (the voice handler comes here after the transcription)."""
    if FORGET_ALL_RX.match(text):  # never leave «забудь всё» to the model: it answered about a kettle once
        await ask_forget(update, ctx, user)
        return
    replied = getattr(update.effective_message, "reply_to_message", None)
    if replied is not None and has_image(replied) and text.strip():  # «ответ на фото» = this photo + what to change
        await process_photo(update, ctx, user, replied, text)
        return
    if (urls := webpage.find_urls(text)) and not text.lstrip().startswith("/"):
        rest = re.sub(r"\s+", " ", webpage.URL_RX.sub(" ", text)).strip()
        if len(rest) <= URL_ASK_MAX:
            svc = S(ctx)
            await pipeline(update, ctx, user, "link", lambda prog: svc.assistant.read_link(ctx.bot, user, urls[0], rest, prog))
            return
    await run(update, ctx, user, text)


async def pipeline(update: Update, ctx: ContextTypes.DEFAULT_TYPE, user: User, what: str, call) -> None:
    """Progress message + the pipeline call (`call(prog)` returns a Reply) + the answer; any failure becomes a short apology."""
    svc, msg = S(ctx), update.effective_message
    prog = Progress(msg)
    async with working(ctx, update.effective_chat.id, prog):
        try:
            reply = await asyncio.wait_for(call(prog), PIPELINE_TIMEOUT)
        except asyncio.TimeoutError:
            await svc.assistant.note(ctx.bot, user, "system", f"{what} pipeline timed out after {PIPELINE_TIMEOUT:.0f}s")
            reply = Reply("Это заняло слишком много времени, я остановилась. Попробуй ещё раз или упрости запрос.")
        except Exception as exc:  # noqa: BLE001
            log.exception("%s pipeline failed", what)
            await svc.assistant.note(ctx.bot, user, "system", f"{what} pipeline error: {type(exc).__name__}: {exc}")
            reply = Reply("Что-то пошло не так. Я уже записала ошибку — попробуй ещё раз чуть позже.")
    await prog.clear()
    await send_reply(update, reply)


def _command(cmd: str):
    async def handler(update: Update, ctx: ContextTypes.DEFAULT_TYPE) -> None:
        user = await gate(update, ctx)
        if not user:
            return
        text = args_text(ctx)
        hints = {
            "draw": "Что нарисовать? Например: /draw кот-самурай на крыше под дождём",
            "pic": "Какое фото найти? Например: /pic Эйфелева башня ночью",
            "find": "Что поискать? Например: /find расписание поездов Алматы — Астана",
            "news": "По какой теме новости? Например: /news футбол",
        }
        if not text:
            await update.effective_message.reply_text(hints[cmd])
            return
        await run(update, ctx, user, text, cmd)

    return handler


PHOTO_MAX_BYTES = 20 * 1024 * 1024
ALBUM_WAIT = 1.2  # seconds the first photo of an album waits for the others (Telegram delivers them as separate updates)
ALBUM_MAX = 4
_albums: dict[str, dict] = {}  # media_group_id -> {"ts", "msgs", "closed"}: the handler of the first photo takes the whole album


def has_image(msg) -> bool:
    doc = getattr(msg, "document", None)
    return bool(getattr(msg, "photo", None) or (doc and (doc.mime_type or "").startswith("image/")))


async def download_image(msg) -> bytes | None:
    """The biggest size of a photo message, or an image that was sent as a file. None = too big / not an image."""
    doc = getattr(msg, "document", None)
    tg = msg.photo[-1] if getattr(msg, "photo", None) else (doc if doc and (doc.mime_type or "").startswith("image/") else None)
    if tg is None or (tg.file_size or 0) > PHOTO_MAX_BYTES:
        return None
    return bytes(await (await tg.get_file()).download_as_bytearray())


async def process_photo(update: Update, ctx: ContextTypes.DEFAULT_TYPE, user: User, source, caption: str) -> None:
    """`source` is the message that holds the picture (the current one, or the one the user replied to)."""
    svc, msg = S(ctx), update.effective_message
    try:
        data = await download_image(source)
    except TelegramError as exc:
        log.warning("photo download failed: %s", exc)
        await msg.reply_text("Не смогла скачать фото из Telegram. Пришли его ещё раз.")
        return
    if data is None:
        await msg.reply_text("Принимаю картинки (JPG, PNG, WEBP) до 20 МБ — это что-то другое.")
        return
    prog = Progress(msg)
    async with working(ctx, update.effective_chat.id, prog):
        try:
            reply = await svc.assistant.receive_photo(ctx.bot, user, data, caption, prog, deliver=photo_sender(update))
        except Exception as exc:  # noqa: BLE001
            log.exception("photo pipeline failed")
            await svc.assistant.note(ctx.bot, user, "system", f"photo pipeline error: {type(exc).__name__}: {exc}")
            reply = Reply("Что-то пошло не так. Я уже записала ошибку — попробуй ещё раз чуть позже.")
    await prog.clear()
    await send_reply(update, reply)


async def process_album(update: Update, ctx: ContextTypes.DEFAULT_TYPE, user: User, sources: list, caption: str) -> None:
    """Several photos sent together: the caption (it sits on one of them) says what to do with them."""
    svc, msg = S(ctx), update.effective_message
    images: list[bytes] = []
    for source in sources:
        try:
            data = await download_image(source)
        except TelegramError as exc:
            log.warning("album photo download failed: %s", exc)
            data = None
        if data is None:
            await msg.reply_text("Не смогла получить одно из фото альбома (нужны JPG, PNG или WEBP до 20 МБ). Пришли их ещё раз.")
            return
        images.append(data)
    prog = Progress(msg)
    async with working(ctx, update.effective_chat.id, prog):
        try:
            reply = await svc.assistant.receive_photos(ctx.bot, user, images, caption, prog, deliver=photo_sender(update))
        except Exception as exc:  # noqa: BLE001
            log.exception("album pipeline failed")
            await svc.assistant.note(ctx.bot, user, "system", f"album pipeline error: {type(exc).__name__}: {exc}")
            reply = Reply("Что-то пошло не так. Я уже записала ошибку — попробуй ещё раз чуть позже.")
    await prog.clear()
    await send_reply(update, reply)


async def on_photo(update: Update, ctx: ContextTypes.DEFAULT_TYPE) -> None:
    """A photo (or an image file). With a caption: edit it. Without: ask what to change and wait for the text.
    An album is collected first (its photos arrive as separate updates) and handled once."""
    user = await gate(update, ctx)
    if not user:
        return
    msg = update.effective_message
    gid = getattr(msg, "media_group_id", None)
    if not gid:
        await process_photo(update, ctx, user, msg, msg.caption or "")
        return
    now = time.time()
    for k in [k for k, a in _albums.items() if now - a["ts"] > 600]:
        _albums.pop(k, None)
    if (album := _albums.get(gid)) is not None:  # the handler of the album's first photo takes the others
        if not album["closed"]:
            album["msgs"].append(msg)
        return
    album = _albums[gid] = {"ts": now, "msgs": [msg], "closed": False}
    await asyncio.sleep(ALBUM_WAIT)
    album["closed"] = True
    msgs = sorted(album["msgs"], key=lambda m: getattr(m, "message_id", 0) or 0)[:ALBUM_MAX]
    caption = next((m.caption for m in msgs if getattr(m, "caption", None)), "")
    if len(msgs) == 1:
        await process_photo(update, ctx, user, msgs[0], caption)
    else:
        await process_album(update, ctx, user, msgs, caption)


async def on_voice(update: Update, ctx: ContextTypes.DEFAULT_TYPE) -> None:
    """A voice message / audio / video note: local Whisper writes down the words, then they go the way typed text goes."""
    user = await gate(update, ctx)
    if not user:
        return
    svc, msg = S(ctx), update.effective_message
    tg = msg.voice or msg.audio or msg.video_note
    if tg is None:
        return
    if not svc.assistant.transcriber.available():
        await msg.reply_text("Голосовые я пока не понимаю — напиши, пожалуйста, текстом.")
        return
    limit = svc.assistant.voice_limit(user)
    if (tg.duration or 0) > limit + 3:
        await msg.reply_text(f"Голосовое длиннее {limit // 60} мин — такие не расшифровываю. Раздели на части или напиши текстом.")
        return
    if (tg.file_size or 0) > PHOTO_MAX_BYTES:
        await msg.reply_text("Файл слишком большой (больше 20 МБ), его не расшифровать.")
        return
    try:
        data = bytes(await (await tg.get_file()).download_as_bytearray())
    except TelegramError as exc:
        log.warning("voice download failed: %s", exc)
        await msg.reply_text("Не смогла скачать голосовое из Telegram. Пришли его ещё раз.")
        return
    heard: dict = {}

    async def listen(prog) -> Reply:
        heard["text"], err = await svc.assistant.hear(ctx.bot, user, data, prog)
        return err or Reply()

    await pipeline(update, ctx, user, "voice", listen)
    if not heard.get("text"):
        return
    await msg.reply_text(f"🎙 Расслышала: «{heard['text'][:900]}»")
    await dispatch_text(update, ctx, user, heard["text"])


async def on_document(update: Update, ctx: ContextTypes.DEFAULT_TYPE) -> None:
    """A file that is not a picture: pdf, docx, xlsx, pptx, txt… The caption is the question; no caption = a retelling."""
    user = await gate(update, ctx)
    if not user:
        return
    svc, msg = S(ctx), update.effective_message
    doc = msg.document
    if doc is None:
        return
    name, mime = doc.file_name or "файл", doc.mime_type or ""
    if (doc.file_size or 0) > docs.MAX_FILE_BYTES:
        await msg.reply_text("Файл больше 15 МБ, такой не беру.")
        return
    try:
        docs.kind_of(name, mime)  # the type is known from the name: refuse before downloading anything
    except docs.DocError as exc:
        await msg.reply_text(str(exc))
        return
    try:
        data = bytes(await (await doc.get_file()).download_as_bytearray())
    except TelegramError as exc:
        log.warning("document download failed: %s", exc)
        await msg.reply_text("Не смогла скачать файл из Telegram. Пришли его ещё раз.")
        return
    await pipeline(update, ctx, user, "document",
                   lambda prog: svc.assistant.read_document(ctx.bot, user, data, name, mime, msg.caption or "", prog))


# ------------------------------------------------------------------------------------------------- memory / settings
async def cmd_facts(update: Update, ctx: ContextTypes.DEFAULT_TYPE) -> None:
    user = await gate(update, ctx)
    if not user:
        return
    facts = S(ctx).db.list_facts(user.id, 100)
    if not facts:
        await update.effective_message.reply_text("Пока ничего не помню о тебе. Расскажи что-нибудь — запомню важное.")
        return
    body = "\n".join(f"{f.id}. {f.text}" for f in facts)
    await send_reply(update, Reply("🧠 Что я о тебе помню:\n" + body + "\n\nУдалить: /forget № или /forget слово"))


async def cmd_forget(update: Update, ctx: ContextTypes.DEFAULT_TYPE) -> None:
    user = await gate(update, ctx)
    if not user:
        return
    arg = args_text(ctx)
    if not arg:
        await update.effective_message.reply_text("Что забыть? /forget № или /forget слово (список — /facts)")
        return
    if arg.casefold() in ("все", "всё", "all"):
        await ask_forget(update, ctx, user)
        return
    db = S(ctx).db
    n = db.delete_fact(user.id, fact_id=int(arg)) if arg.isdigit() else db.delete_fact(user.id, contains=arg)
    await update.effective_message.reply_text(f"🧹 Удалено записей: {n}" if n else "Ничего подходящего не нашла.")


async def cmd_clear(update: Update, ctx: ContextTypes.DEFAULT_TYPE) -> None:
    user = await gate(update, ctx)
    if user:
        S(ctx).db.clear_history(user.id)
        S(ctx).assistant.drop_pending(user.id)
        await update.effective_message.reply_text("История диалога очищена. Память о тебе (/facts) осталась.")


async def cmd_forgetme(update: Update, ctx: ContextTypes.DEFAULT_TYPE) -> None:
    user = await gate(update, ctx, need_consent=False)
    if not user:
        return
    kb = InlineKeyboardMarkup([[
        InlineKeyboardButton("🗑 Да, стереть всё", callback_data="forget:yes"),
        InlineKeyboardButton("Отмена", callback_data="forget:no"),
    ]])
    await update.effective_message.reply_text(
        "Сотру всё, что помню о тебе: память, историю диалога, напоминания и подписки. "
        "После этого придётся заново принять условия. Стереть?", reply_markup=kb)


FORGET_KB = InlineKeyboardMarkup([
    [InlineKeyboardButton("🧠 Память и диалог", callback_data="forget:mem")],
    [InlineKeyboardButton("🗑 Вообще всё", callback_data="forget:yes")],
    [InlineKeyboardButton("Отмена", callback_data="forget:no")],
])


async def ask_forget(update: Update, ctx: ContextTypes.DEFAULT_TYPE, user: User) -> None:
    """«Забудь всё» in plain words: a deterministic route with a confirmation, not a guess by the language model."""
    await S(ctx).assistant.note(ctx.bot, user, "in", update.effective_message.text or "/forget все")
    await update.effective_message.reply_text(
        "Что именно стереть?\n\n"
        "🧠 Память и диалог — забуду всё, что знаю о тебе (/facts), и очищу историю переписки. "
        "Напоминания и подписки останутся.\n"
        "🗑 Вообще всё — ещё и напоминания, подписки; придётся заново принять условия.",
        reply_markup=FORGET_KB)


async def on_forget(update: Update, ctx: ContextTypes.DEFAULT_TYPE) -> None:
    svc, q = S(ctx), update.callback_query
    await q.answer()
    if q.data not in ("forget:yes", "forget:mem"):
        await q.edit_message_text("Ок, ничего не стираю.")
        return
    user = svc.db.get_user(q.from_user.id)
    if not user:
        return
    svc.assistant.drop_pending(user.id)  # the photo the bot is holding in memory for the next edit
    if q.data == "forget:mem":
        n = svc.db.clear_facts(user.id)
        svc.db.clear_history(user.id)
        svc.db.style_clear(user.id)  # how the person likes to talk is something we know about them too
        await svc.assistant.note(ctx.bot, user, "system", f"забыть всё (память и диалог): фактов {n}")
        await q.edit_message_text(
            f"Готово. Забыла всё, что помнила о тебе (записей: {n}), и очистила историю диалога. "
            "Напоминания и подписки не трогала — они в /reminders и /subs.")
        return
    gone = svc.db.erase_user_content(user.id)
    await svc.assistant.note(ctx.bot, user, "system", f"/forgetme: удалено {gone}")
    await q.edit_message_text(
        f"Готово. Стёрто: фактов — {gone['facts']}, сообщений — {gone['messages']}, "
        f"напоминаний — {gone['reminders']}, подписок — {gone['subs']}.")


def resolve_tz(arg: str) -> str | None:
    a = arg.strip()
    if not a:
        return None
    low = a.casefold().replace("ё", "е")
    if low in CITY_TZ:
        return CITY_TZ[low]
    m = re.fullmatch(r"(?:utc|gmt)?\s*([+-])\s*(\d{1,2})(?::00)?", low)
    if m and int(m.group(2)) <= 14:
        n = int(m.group(2))
        if n == 0:
            return "UTC"
        return f"Etc/GMT{'-' if m.group(1) == '+' else '+'}{n}"  # POSIX sign is inverted
    for cand in (a, a.title(), "/".join(p.title() for p in a.split("/"))):
        try:
            ZoneInfo(cand)
            return cand
        except (ZoneInfoNotFoundError, ValueError, OSError):
            continue
    return None


async def cmd_tz(update: Update, ctx: ContextTypes.DEFAULT_TYPE) -> None:
    user = await gate(update, ctx)
    if not user:
        return
    svc, arg = S(ctx), args_text(ctx)
    cur = svc.assistant.tz_of(user)
    if not arg:
        await update.effective_message.reply_text(
            f"Сейчас у тебя {cur.key}, там {datetime.now(cur):%H:%M}. Сменить: /tz Москва, /tz Europe/Berlin или /tz +3")
        return
    name = resolve_tz(arg)
    if not name:
        await update.effective_message.reply_text("Не нашла такой город или пояс. Попробуй /tz Москва, /tz Asia/Almaty или /tz +5")
        return
    svc.db.set_tz(user.id, name)
    await update.effective_message.reply_text(f"Часовой пояс: {name}. Сейчас у тебя {datetime.now(ZoneInfo(name)):%H:%M}.")


async def cmd_me(update: Update, ctx: ContextTypes.DEFAULT_TYPE) -> None:
    user = await gate(update, ctx)
    if not user:
        return
    svc = S(ctx)
    day, db, a = svc.assistant.today(), svc.db, svc.assistant
    lm = user.lim_msgs if user.lim_msgs is not None else svc.cfg.max_msgs_day
    li = user.lim_images if user.lim_images is not None else svc.cfg.max_images_day
    owner = a.is_owner(user)
    lim = lambda used, cap: f"{used}" + ("" if owner else f" из {cap}")  # noqa: E731
    await update.effective_message.reply_text(
        f"{user.label}\n"
        f"Часовой пояс: {a.tz_of(user).key}\n"
        f"Фактов в памяти: {len(db.list_facts(user.id, 300))}\n"
        f"Активных напоминаний: {len(db.pending_reminders(user.id))}\n"
        f"Подписок на новости: {len(db.subs_for(user.id))}\n"
        f"Сегодня: сообщений {lim(db.usage_get(user.id, day, 'msg'), lm)}, "
        f"картинок {lim(db.usage_get(user.id, day, 'img'), li)}, "
        f"поисков {lim(db.usage_get(user.id, day, 'search'), svc.cfg.max_searches_day)}"
        + (" (у админа лимитов нет)" if owner else "")
    )


# ---------------------------------------------------------------------------------------------------------- reminders
async def cmd_remind(update: Update, ctx: ContextTypes.DEFAULT_TYPE) -> None:
    user = await gate(update, ctx)
    if not user:
        return
    svc, raw = S(ctx), args_text(ctx)
    tz = svc.assistant.tz_of(user)
    if not raw:
        await update.effective_message.reply_text("Например: /remind завтра в 9 позвонить маме. Или просто напиши мне это обычным текстом.")
        return
    now = datetime.now(tz)
    p = parse_reminder(raw, tz, now)
    if not p:
        await update.effective_message.reply_text("Не поняла время. Пример: /remind через 2 часа проверить почту, /remind завтра в 9:30 встреча")
        return
    rid = svc.db.add_reminder(user.id, p.text, p.dt.timestamp(), p.repeat)
    if not rid:
        await update.effective_message.reply_text("Слишком много активных напоминаний (максимум 50). Удали лишние: /reminders")
        return
    rl = f", {repeat_label(p.repeat)}" if p.repeat != "none" else ""
    await svc.assistant.note(ctx.bot, user, "remind", f"#{rid} {fmt_when(p.dt.timestamp(), tz, now)}{rl}: {p.text}")
    await update.effective_message.reply_text(f"⏰ #{rid}: {fmt_when(p.dt.timestamp(), tz, now)}{rl} — {p.text}")


async def cmd_reminders(update: Update, ctx: ContextTypes.DEFAULT_TYPE) -> None:
    user = await gate(update, ctx)
    if not user:
        return
    svc = S(ctx)
    tz = svc.assistant.tz_of(user)
    rems = svc.db.pending_reminders(user.id)
    if not rems:
        await update.effective_message.reply_text("Активных напоминаний нет.")
        return
    now = datetime.now(tz)
    lines = [
        f"#{r.id} {fmt_when(r.due_ts, tz, now)} — {r.text}" + (f" ({repeat_label(r.repeat)})" if r.repeat != "none" else "")
        for r in rems
    ]
    await send_reply(update, Reply("⏰ Напоминания:\n" + "\n".join(lines) + "\n\nОтменить: /unremind №"))


async def cmd_unremind(update: Update, ctx: ContextTypes.DEFAULT_TYPE) -> None:
    user = await gate(update, ctx)
    if not user:
        return
    arg = args_text(ctx).lstrip("#")
    if not arg.isdigit():
        await update.effective_message.reply_text("Какое отменить? /unremind № (номера — в /reminders)")
        return
    ok = S(ctx).db.finish_reminder(int(arg), "cancelled", uid=user.id)
    await update.effective_message.reply_text("🗑 Отменила." if ok else "Такого активного напоминания у тебя нет.")


async def on_reminder_button(update: Update, ctx: ContextTypes.DEFAULT_TYPE) -> None:
    """rem:done:<id> | rem:snz:<id>:<minutes>. The reminder must belong to the person who pressed the button."""
    svc, q = S(ctx), update.callback_query
    parts = (q.data or "").split(":")
    try:
        rid = int(parts[2])
    except (IndexError, ValueError):
        await q.answer()
        return
    r = svc.db.get_reminder(rid)
    if not r or r.user_id != q.from_user.id:
        await q.answer("Это не твоё напоминание.", show_alert=True)
        return
    await q.answer()
    base = q.message.text or r.text
    if parts[1] == "snz":
        minutes = max(1, min(int(parts[3]) if len(parts) > 3 and parts[3].isdigit() else 10, 24 * 60))
        user = svc.db.get_user(r.user_id)
        if user and not user.banned:
            svc.db.add_reminder(r.user_id, r.text, time.time() + minutes * 60)
        await q.edit_message_text(f"{base}\n\n💤 Напомню через {minutes} мин." if minutes < 60 else f"{base}\n\n💤 Напомню через {minutes // 60} ч.")
    else:
        await q.edit_message_text(f"{base}\n\n✅ Готово")


# ------------------------------------------------------------------------------------------------------ news subs
SUB_RX = re.compile(
    r"^(?P<topic>.+?)(?:\s+(?:в|at)\s+(?P<h>\d{1,2})(?::00)?)?(?P<live>\s+(?:сразу|срочно|live))?$", re.IGNORECASE)


async def cmd_subscribe(update: Update, ctx: ContextTypes.DEFAULT_TYPE) -> None:
    user = await gate(update, ctx)
    if not user:
        return
    arg = args_text(ctx)
    m = SUB_RX.match(arg) if arg else None
    if not m:
        await update.effective_message.reply_text(
            "Например: /subscribe футбол в 8 — дайджест каждый день в 8:00.\n"
            "Или /subscribe нейросети сразу — буду проверять примерно раз в 15 минут и присылать только новое и важное.")
        return
    topic = m.group("topic")
    live = bool(m.group("live"))
    hour = min(23, int(m.group("h"))) if m.group("h") else 9
    ok = S(ctx).db.sub_add(user.id, topic, hour, "live" if live else "daily")
    if not ok:
        await update.effective_message.reply_text(
            f"Не получилось: максимум {MAX_SUBS} подписок, из них {MAX_LIVE} «сразу». Список — /subs.")
    elif live:
        await update.effective_message.reply_text(
            f"🔔 Слежу за «{topic[:60]}»: проверяю примерно раз в 15 минут и пришлю сразу только новое и важное, "
            "со ссылками. Что уже вышло до этого, пропущу.")
    else:
        await update.effective_message.reply_text(f"📰 Буду присылать новости «{topic[:60]}» каждый день в {hour:02d}:00.")


async def cmd_unsubscribe(update: Update, ctx: ContextTypes.DEFAULT_TYPE) -> None:
    user = await gate(update, ctx)
    if not user:
        return
    arg = args_text(ctx)
    if not arg:
        await update.effective_message.reply_text("От чего отписать? /unsubscribe тема (список — /subs)")
        return
    n = S(ctx).db.sub_remove(user.id, arg)
    await update.effective_message.reply_text(f"📰 Отписала от тем: {n}" if n else "Такой подписки нет.")


async def cmd_subs(update: Update, ctx: ContextTypes.DEFAULT_TYPE) -> None:
    user = await gate(update, ctx)
    if not user:
        return
    subs = S(ctx).db.subs_for(user.id)
    await update.effective_message.reply_text(
        "📰 Подписки:\n" + "\n".join(
            f"• {s.topic} — " + ("сразу, как появится новое и важное (проверка раз в ~15 минут)" if s.mode == "live"
                                 else f"каждый день в {s.hour:02d}:00")
            for s in subs)
        if subs else "Подписок нет. Примеры: /subscribe футбол в 8  или  /subscribe нейросети сразу")


# ------------------------------------------------------------------------------------------------------------ admin
async def _admin(update: Update, ctx: ContextTypes.DEFAULT_TYPE) -> tuple[Svc, User] | None:
    user = await gate(update, ctx)
    if not user:
        return None
    svc = S(ctx)
    if not owner_only(svc, user):
        await update.effective_message.reply_text("Эта команда только для владельца.")
        return None
    return svc, user


def _find(svc: Svc, arg: str) -> User | None:
    return svc.db.find_user(arg.split()[0]) if arg.strip() else None


PAGE = 8


def _btn(label: str, data: str) -> InlineKeyboardButton:
    return InlineKeyboardButton(label, callback_data=data)


def panel_home(svc: Svc) -> tuple[str, InlineKeyboardMarkup]:
    users, day, a = svc.db.list_users(), svc.assistant.today(), svc.assistant
    tot, since = svc.db.usage_total(day), time.time() - 86400
    feed = svc.feed.chat_id
    text = (
        f"👑 Админ-панель · {svc.cfg.bot_name}\n\n"
        f"👥 Пользователей: {len(users)} (за сутки активных: {sum(1 for u in users if u.last_seen > since)}, "
        f"забанено: {sum(1 for u in users if u.banned)})\n"
        f"📈 Сегодня: сообщений {tot.get('msg', 0)}, картинок {tot.get('img', 0)}, поисков {tot.get('search', 0)}\n"
        f"🖥 Видеокарта: {'занята' if a.gpu.locked() else 'свободна'}, в очереди {a.gpu_waiting}\n"
        f"📜 Лента логов: {'включена' if feed else 'выключена, логи пишутся в файлы'}\n\n"
        "Выбери раздел:")
    kb = InlineKeyboardMarkup([
        [_btn("👥 Пользователи", "adm:users:0"), _btn("📊 Статус", "adm:stats")],
        [_btn("📜 Лента логов", "adm:feed"), _btn("ℹ️ Команды", "adm:help")],
        [_btn("🔄 Обновить", "adm:home"), _btn("✖ Закрыть", "adm:close")],
    ])
    return text, kb


def panel_users(svc: Svc, page: int) -> tuple[str, InlineKeyboardMarkup]:
    users, day = svc.db.list_users(), svc.assistant.today()
    pages = max(1, math.ceil(len(users) / PAGE))
    page = max(0, min(page, pages - 1))
    rows = []
    for u in users[page * PAGE:(page + 1) * PAGE]:
        flags = ("🚫 " if u.banned else "") + ("" if u.consent_ts else "⏳ ")
        rows.append([_btn(f"{flags}{u.label} · {svc.db.usage_get(u.id, day, 'msg')} сообщ."[:60], f"adm:u:{u.id}")])
    nav = []
    if page > 0:
        nav.append(_btn("◀", f"adm:users:{page - 1}"))
    nav.append(_btn(f"{page + 1}/{pages}", "adm:noop"))
    if page < pages - 1:
        nav.append(_btn("▶", f"adm:users:{page + 1}"))
    rows += [nav, [_btn("⬅ Меню", "adm:home")]]
    text = (f"👥 Пользователи ({len(users)})\n🚫 забанен · ⏳ не принял условия\n"
            "Нажми на человека: карточка, бан, лимиты, лог." if users else "👥 Пока никто не писал боту.")
    return text, InlineKeyboardMarkup(rows)


def user_card(svc: Svc, u: User, events: int = 6) -> str:
    day, tz = svc.assistant.today(), svc.cfg.tz
    head = (
        f"{u.label} · id {u.id}\n"
        f"Первый визит: {datetime.fromtimestamp(u.created_at, tz):%d.%m.%Y %H:%M}, "
        f"последний: {datetime.fromtimestamp(u.last_seen, tz):%d.%m %H:%M}\n"
        f"Пояс: {svc.assistant.tz_of(u).key}; условия: {'приняты' if u.consent_ts else 'нет'}"
        + (f"; 🚫 бан: {u.ban_reason or 'без причины'}" if u.banned else "") + "\n"
        f"Сегодня: сообщ. {svc.db.usage_get(u.id, day, 'msg')}, картинок {svc.db.usage_get(u.id, day, 'img')}, "
        f"поисков {svc.db.usage_get(u.id, day, 'search')}"
        f" (личные лимиты: {u.lim_msgs if u.lim_msgs is not None else 'по умолч.'}/"
        f"{u.lim_images if u.lim_images is not None else 'по умолч.'})\n"
        f"Фактов: {len(svc.db.list_facts(u.id, 300))}, напоминаний: {len(svc.db.pending_reminders(u.id))}\n"
        f"Папка логов: {svc.ulog.user_dir(u)}\n\nПоследние события:\n"
    )
    return (head + ("\n".join(svc.ulog.tail(u, events)) or "пусто"))[:3900]


def panel_user(svc: Svc, u: User) -> tuple[str, InlineKeyboardMarkup]:
    rows = []
    if u.id != svc.cfg.owner_id:
        rows.append([_btn("✅ Разбанить", f"adm:unban:{u.id}") if u.banned else _btn("🚫 Забанить", f"adm:ban:{u.id}")])
    rows += [
        [_btn("⚙️ Лимиты", f"adm:lim:{u.id}"), _btn("📄 Лог за сегодня", f"adm:log:{u.id}")],
        [_btn("🔄 Обновить", f"adm:u:{u.id}"), _btn("⬅ К списку", "adm:users:0")],
    ]
    return user_card(svc, u), InlineKeyboardMarkup(rows)


def panel_limits(svc: Svc, u: User) -> tuple[str, InlineKeyboardMarkup]:
    m = u.lim_msgs if u.lim_msgs is not None else f"{svc.cfg.max_msgs_day} (по умолч.)"
    i = u.lim_images if u.lim_images is not None else f"{svc.cfg.max_images_day} (по умолч.)"
    text = f"⚙️ Лимиты в день для {u.label}\n💬 сообщений: {m}\n🎨 картинок: {i}\n\nВыбери новое значение:"
    kb = InlineKeyboardMarkup([
        [_btn(f"💬 {n}", f"adm:sm:{u.id}:{n}") for n in (30, 100, 300)] + [_btn("💬 по умолч.", f"adm:sm:{u.id}:d")],
        [_btn(f"🎨 {n}", f"adm:si:{u.id}:{n}") for n in (0, 3, 10, 30)] + [_btn("🎨 по умолч.", f"adm:si:{u.id}:d")],
        [_btn("⬅ К карточке", f"adm:u:{u.id}")],
    ])
    return text, kb


async def stats_text(svc: Svc) -> str:
    day = svc.assistant.today()
    users = svc.db.list_users()
    since = time.time() - 86400
    tot = svc.db.usage_total(day)
    return (
        f"📊 {svc.cfg.bot_name}\n"
        f"Пользователей: {len(users)} (за сутки активных: {sum(1 for u in users if u.last_seen > since)}, забанено: {sum(1 for u in users if u.banned)})\n"
        f"Сегодня: сообщений {tot.get('msg', 0)}, картинок {tot.get('img', 0)}, поисков {tot.get('search', 0)}\n"
        f"Мозг (Ollama, {svc.cfg.model}): {'ок' if await svc.brain.alive() else 'НЕ отвечает'}\n"
        f"ComfyUI: {'запущен' if await svc.comfy.alive() else 'выключен (стартует по требованию)'}"
        + (f", последняя ошибка: {svc.comfy.last_error}" if svc.comfy.last_error else "") + "\n"
        f"Очередь на GPU: {svc.assistant.gpu_waiting}, занят: {'да' if svc.assistant.gpu.locked() else 'нет'}\n"
        f"Проверка картинок (NudeNet): {'ошибка — ' + svc.guard.error if svc.guard.error else 'ок'}\n"
        f"Лента логов: {svc.feed.chat_id or 'выключена — только файлы'}\n"
        f"Файлы логов: {svc.cfg.logs_dir}"
    )


def feed_text(svc: Svc) -> tuple[str, InlineKeyboardMarkup]:
    chat = svc.feed.chat_id
    text = (
        f"📜 Лента логов: {'включена, чат ' + str(chat) if chat else 'выключена'}.\n\n"
        "Каждое сообщение гостей и мои ответы копируются в твою группу (по теме на человека, если в группе включены «Темы»). "
        "Файлы с логами пишутся всегда: " + str(svc.cfg.logs_dir) + "\n\n"
        "Как включить: создай группу, добавь меня туда админом и напиши в ней /logchat.")
    rows = [[_btn("⏹ Выключить ленту", "adm:feedoff")]] if chat else []
    return text, InlineKeyboardMarkup(rows + [[_btn("⬅ Меню", "adm:home")]])


async def show_feed(update: Update, ctx: ContextTypes.DEFAULT_TYPE) -> None:
    text, kb = feed_text(S(ctx))
    await update.effective_message.reply_text(text, reply_markup=kb)


async def cmd_admin(update: Update, ctx: ContextTypes.DEFAULT_TYPE) -> None:
    got = await _admin(update, ctx)
    if not got:
        return
    svc, _ = got
    await update.effective_message.reply_text("👑 Админ-режим. Кнопки внизу экрана — быстрый доступ.", reply_markup=ADMIN_KB)
    text, kb = panel_home(svc)
    await update.effective_message.reply_text(text, reply_markup=kb)


async def cmd_users(update: Update, ctx: ContextTypes.DEFAULT_TYPE) -> None:
    got = await _admin(update, ctx)
    if not got:
        return
    text, kb = panel_users(got[0], 0)
    await update.effective_message.reply_text(text, reply_markup=kb)


async def cmd_user(update: Update, ctx: ContextTypes.DEFAULT_TYPE) -> None:
    got = await _admin(update, ctx)
    if not got:
        return
    svc, _ = got
    u = _find(svc, args_text(ctx))
    if not u:
        await update.effective_message.reply_text("Использование: /user <id|@ник>. Список — /users")
        return
    text, kb = panel_user(svc, u)
    await update.effective_message.reply_text(text, reply_markup=kb)


async def on_admin(update: Update, ctx: ContextTypes.DEFAULT_TYPE) -> None:
    """adm:<action>[:<id>[:<value>]] — every button of the admin panel. Owner-only, checked on every press."""
    svc, q = S(ctx), update.callback_query
    if not svc.cfg.owner_id or q.from_user.id != svc.cfg.owner_id:
        await q.answer("Только для владельца.", show_alert=True)
        return
    parts = (q.data or "").split(":")
    act, args = (parts[1] if len(parts) > 1 else "home"), parts[2:]
    uid = int(args[0]) if args and args[0].lstrip("-").isdigit() else None
    u = svc.db.get_user(uid) if uid is not None else None
    notice = ""
    if act == "noop":
        await q.answer()
        return
    if act == "close":
        await q.answer()
        try:
            await q.message.delete()
        except TelegramError:
            pass
        return
    if act == "log":
        path = svc.ulog.user_dir(u) / f"{svc.ulog.now():%Y-%m-%d}.md" if u else None
        if not path or not path.is_file():
            await q.answer("За сегодня записей нет.", show_alert=True)
            return
        await q.answer("Отправляю файл…")
        try:
            await ctx.bot.send_document(q.message.chat_id, path.read_bytes(), filename=f"{u.id}_{path.name}", **UPLOAD_TIMEOUTS)
        except TelegramError as exc:
            log.warning("admin log upload failed: %s", exc)
        return
    if act in ("ban", "unban") and u and u.id != svc.cfg.owner_id:
        svc.db.set_banned(u.id, act == "ban", "бан из админ-панели" if act == "ban" else "")
        await svc.assistant.note(ctx.bot, u, "admin", "забанен админом (панель)" if act == "ban" else "разбанен админом (панель)")
        notice = "🚫 Забанен" if act == "ban" else "✅ Разбанен"
        u = svc.db.get_user(u.id)
    elif act in ("sm", "si") and u and len(args) > 1 and (args[1] == "d" or args[1].isdigit()):
        val = None if args[1] == "d" else int(args[1])
        m, i = (val, u.lim_images) if act == "sm" else (u.lim_msgs, val)
        svc.db.set_limits(u.id, m, i)
        await svc.assistant.note(ctx.bot, u, "admin", f"лимиты (панель): сообщений {m}, картинок {i}")
        notice = "Сохранено"
        u = svc.db.get_user(u.id)
    elif act == "feedoff":
        svc.feed.set_chat(None)
        notice = "Лента выключена"

    if act == "users":
        text, kb = panel_users(svc, uid or 0)
    elif act in ("u", "ban", "unban") and u:
        text, kb = panel_user(svc, u)
    elif act in ("lim", "sm", "si") and u:
        text, kb = panel_limits(svc, u)
    elif act == "stats":
        text, kb = await stats_text(svc), InlineKeyboardMarkup([[_btn("🔄 Обновить", "adm:stats"), _btn("⬅ Меню", "adm:home")]])
    elif act in ("feed", "feedoff"):
        text, kb = feed_text(svc)
    elif act == "help":
        text, kb = help_text(svc, True), InlineKeyboardMarkup([[_btn("⬅ Меню", "adm:home")]])
    else:
        text, kb = panel_home(svc)
    await q.answer(notice or None)
    try:
        await q.edit_message_text(text[:4000], reply_markup=kb, link_preview_options=NOPREVIEW)
    except TelegramError:
        pass  # "message is not modified" when «Обновить» changes nothing


async def cmd_ban(update: Update, ctx: ContextTypes.DEFAULT_TYPE) -> None:
    got = await _admin(update, ctx)
    if not got:
        return
    svc, me = got
    arg = args_text(ctx)
    u = _find(svc, arg)
    if not u:
        await update.effective_message.reply_text("Использование: /ban <id|@ник> [причина]")
        return
    if u.id == me.id:
        await update.effective_message.reply_text("Себя банить не буду. 🙂")
        return
    reason = arg.split(None, 1)[1] if len(arg.split(None, 1)) > 1 else ""
    svc.db.set_banned(u.id, True, reason)
    await svc.assistant.note(ctx.bot, u, "admin", f"забанен админом. {reason}")
    await update.effective_message.reply_text(f"🚫 {u.label} забанен.")


async def cmd_unban(update: Update, ctx: ContextTypes.DEFAULT_TYPE) -> None:
    got = await _admin(update, ctx)
    if not got:
        return
    svc, _ = got
    u = _find(svc, args_text(ctx))
    if not u:
        await update.effective_message.reply_text("Использование: /unban <id|@ник>")
        return
    svc.db.set_banned(u.id, False)
    await svc.assistant.note(ctx.bot, u, "admin", "разбанен админом")
    await update.effective_message.reply_text(f"✅ {u.label} разбанен.")


async def cmd_limit(update: Update, ctx: ContextTypes.DEFAULT_TYPE) -> None:
    got = await _admin(update, ctx)
    if not got:
        return
    svc, _ = got
    parts = (ctx.args or [])
    u = svc.db.find_user(parts[0]) if parts else None
    if not u or len(parts) != 3 or not all(p == "-" or p.isdigit() for p in parts[1:]):
        await update.effective_message.reply_text("Использование: /limit <id|@ник> <сообщений/день|-> <картинок/день|->")
        return
    m = None if parts[1] == "-" else int(parts[1])
    i = None if parts[2] == "-" else int(parts[2])
    svc.db.set_limits(u.id, m, i)
    await svc.assistant.note(ctx.bot, u, "admin", f"лимиты: сообщений {m}, картинок {i}")
    await update.effective_message.reply_text(f"Лимиты для {u.label}: сообщений {m if m is not None else 'по умолч.'}, картинок {i if i is not None else 'по умолч.'}")


async def cmd_stats(update: Update, ctx: ContextTypes.DEFAULT_TYPE) -> None:
    got = await _admin(update, ctx)
    if not got:
        return
    svc, _ = got
    await update.effective_message.reply_text(await stats_text(svc))


async def cmd_logchat(update: Update, ctx: ContextTypes.DEFAULT_TYPE) -> None:
    """In a group: make it the log feed. In private: /logchat off | /logchat <chat_id> | status."""
    eu, chat, msg = update.effective_user, update.effective_chat, update.effective_message
    svc = S(ctx)
    if not eu or not svc.cfg.owner_id or eu.id != svc.cfg.owner_id:
        return  # silent in groups for everyone else
    arg = args_text(ctx).lower()
    if chat.type in ("group", "supergroup"):
        svc.feed.set_chat(chat.id, forum=bool(getattr(chat, "is_forum", False)))
        await msg.reply_text(
            "✅ Лента логов теперь здесь." + (" Для каждого пользователя будет своя тема." if getattr(chat, "is_forum", False)
            else " (Включи в группе «Темы» и дай мне право управлять темами — тогда у каждого пользователя будет отдельная тема.)"))
        return
    if arg == "off":
        svc.feed.set_chat(None)
        await msg.reply_text("Лента логов выключена. Файловые логи продолжают писаться.")
    elif re.fullmatch(r"-?\d+", arg):
        svc.feed.set_chat(int(arg))
        await msg.reply_text(f"Лента логов: чат {arg}.")
    else:
        await msg.reply_text(
            f"Сейчас лента: {svc.feed.chat_id or 'выключена'}.\n"
            "Добавь меня в свою группу и напиши там /logchat. Выключить: /logchat off")


async def on_error(update: object, ctx: ContextTypes.DEFAULT_TYPE) -> None:
    if isinstance(ctx.error, NetworkError):
        # Wi-Fi/DNS blip while polling: the library retries by itself.
        log.warning("network hiccup, retrying: %s", ctx.error)
        return
    log.error("unhandled error", exc_info=ctx.error)
