"""The pipeline: one user message in, a Reply (text + photos) out. Everything a guest can do goes through here,
so quotas, content policy and owner logging cannot be bypassed by a handler."""

from __future__ import annotations

import asyncio
import io
import json
import logging
import re
import time
from collections import defaultdict, deque
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Awaitable, Callable
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from assistant import hairstyles, photoedit, prompts, recolor, safety, tone, voice, websearch
from assistant.brain import Brain, BrainError
from assistant.config import Config
from assistant import db as db_mod
from assistant.db import Database, User
from assistant.imagegen import ASPECTS, Comfy, ImageError, hd_size
from assistant.media import MediaFlows, Source
from assistant.photoflow import PhotoFlows
from assistant.timeparse import fmt_when, parse_iso_local, repeat_label
from assistant.userlog import Feed, UserLog
from PIL import Image

log = logging.getLogger("assistant.core")


class GpuLock(asyncio.Lock):
    """The GPU lock also leaves a flag file while held: an external Ollama keeper script, if you run one, then does not
    load the shared chat model back into VRAM in the middle of a picture (8 GB do not fit both)."""

    def __init__(self, flag: Path) -> None:
        super().__init__()
        self.flag = flag

    async def acquire(self) -> bool:
        await super().acquire()
        try:
            self.flag.write_text(str(time.time()), encoding="utf-8")
        except OSError:
            pass
        return True

    def release(self) -> None:
        try:
            self.flag.unlink(missing_ok=True)
        except OSError:
            pass
        super().release()


def image_size(data: bytes) -> tuple[int, int]:
    with Image.open(io.BytesIO(data)) as im:
        return im.size

ACTION_RX = re.compile(r"\[\[\s*([a-z_]+)\s*:\s*(\{.*?\})\s*\]\]", re.DOTALL)
ANY_BRACKETS_RX = re.compile(r"\[\[.*?\]\]", re.DOTALL)
REPEATS = ("none", "daily", "weekdays", "weekly", "monthly")
DRAW_RX = re.compile(
    r"^\s*(?:(?:а|ну|так|слушай|пожалуйста|плиз|пж|можешь|можно|давай|хочу|хочется)\s*,?\s+)*"
    r"(?:нарисуй(?:те)?|нарисовать|сгенерируй(?:те)?|сгенерировать|создай(?:те)?\s+(?:мне\s+)?(?:картинк\w*|изображени\w*|арт\b)|"
    r"сделай(?:те)?\s+(?:мне\s+)?(?:картинк\w*|изображени\w*|арт\b)|generate\s+(?:an?\s+)?(?:image|picture)|draw)\b[\s:,-]*",
    re.IGNORECASE,
)
# a follow-up to the last drawing: «то же самое, но ночью», «такую же, только в аниме», «ещё раз», «перерисуй»
REDO_RX = re.compile(
    r"^\s*(?:(?:то\s*же(?:\s+самое)?|такую\s+же|такое\s+же|такой\s+же|так\s+же|перерисуй\w*|повтори\w*)\s*[,:-]?\s*"
    r"(?:(?:но|только|а)\s+(?P<change>.+))?|(?:ещ[её]\s+(?:раз|вариант)|другой\s+вариант)\s*[,:-]?\s*(?P<change2>.*))\s*$",
    re.IGNORECASE | re.DOTALL,
)
DRAW_MEMO_TTL = 60 * 60
DRAW_MEMO_KEEP = 10  # pictures per user that still answer the «в HD» button

Status = Callable[[str], Awaitable[None]]

# a text right after an edited photo counts as the next edit only when it sounds like one
EDIT_HINT_RX = re.compile(
    r"(?<!\w)(?:сдела\w*|измени\w*|поменя\w*|замени\w*|убери\w*|удали\w*|добавь\w*|надень\w*|одень\w*|перекрась\w*|"
    r"покрась\w*|преврати\w*|верни\w*|make|change|replace|remove|add|put|turn|recolor|paint)(?!\w)", re.IGNORECASE)
PENDING_TTL = 20 * 60
EDIT_EXAMPLES = "«перекрась волосы в розовый», «сделай фон — закат на море», «надень чёрную куртку», «добавь очки», «убери машину»"



@dataclass
class Action:
    kind: str
    data: dict


@dataclass
class Photo:
    data: bytes
    caption: str = ""
    file: str = ""  # name of the original in the owner's log folder (lets the user ask for the full-quality file)
    spoiler: bool = False  # sent blurred (Telegram spoiler): owner 18+ pictures
    hd: bool = False  # offers the «в HD» button (a generated picture the bot still remembers the prompt of)


@dataclass
class DrawMemo:
    """What a generated picture was made from: «то же самое, но …» and «в HD» reuse it."""
    idea: str
    pos: str
    neg: str
    style: str
    nude: bool
    ts: float


@dataclass
class Reply:
    text: str = ""
    photos: list[Photo] = field(default_factory=list)


@dataclass
class PendingPhoto:
    """The last photo of a user: waiting for the edit request (awaiting=True), or the result of the previous edit."""
    png: bytes
    width: int
    height: int
    ts: float
    awaiting: bool = False
    prior: bytes | None = None  # the photo the user sent just before this one («повтори это со мной»: own photo, then a reference)
    # several people on the photo and the sender was asked which one is them (see photoflow): the request waits for the answer
    ask: str = ""               # the original request text
    ask_kind: str = ""          # "var" | "ref" | "pair"
    ask_pngs: list[bytes] = field(default_factory=list)  # the sender's photos of that request (png is the one with the crowd)
    ask_ref: bytes | None = None  # the reference photo / the second person's photo


def split_actions(text: str) -> tuple[str, list[Action]]:
    actions: list[Action] = []
    for m in ACTION_RX.finditer(text):
        try:
            data = json.loads(m.group(2))
        except json.JSONDecodeError:
            log.warning("bad action json: %s", m.group(0)[:120])
            continue
        if isinstance(data, dict):
            actions.append(Action(m.group(1), data))
    clean = ANY_BRACKETS_RX.sub("", text).strip()  # raw [[...]] never reaches the user, even when unparsable
    clean = re.sub(r"\n{3,}", "\n\n", clean)
    return plain(clean), actions


REAL_RX = re.compile(r"реалистич\w*|реализм\w*|фотореал\w*|realistic|photoreal\w*", re.IGNORECASE)
ANIME_RX = re.compile(r"аним[еэ]|\banime\b|манг[аиуе]\b|\bmanga\b|мульт\w*|cartoon|чиби|chibi|\b2d\b|vtuber", re.IGNORECASE)
PHOTO_RX = re.compile(r"фот\w*|\bphoto\w*|жив(?:ая|ой|ое|ую|ые)\b|как\s+настоящ\w*", re.IGNORECASE)
# fantasy characters look like cosplay in the realistic model: they go to the anime one unless a photo was asked for
FANTASY_RX = re.compile(
    r"суккуб\w*|инкуб\w*|демон\w*|бесовк\w*|эльф\w*|ангел(?!ин)\w*|вампир\w*|оборот\w*|кицун\w*|неко\b|"
    r"кошкодевоч\w*|лисодевоч\w*|монстродевоч\w*|драконид\w*|русал\w*|ведьм\w*|фей\b|феечк\w*|"
    r"succubus|incubus|demon\s*girl|\belf\b|elven|angel|vampire|kitsune|catgirl|nekomimi|monster\s*girl|mermaid|witch",
    re.IGNORECASE)


def pick_style(idea: str, engineer_style: str) -> str:
    """The user's own words win over the prompt engineer; realistic is the default, fantasy creatures are anime."""
    if REAL_RX.search(idea):
        return "realistic"
    if ANIME_RX.search(idea):
        return "anime"
    if FANTASY_RX.search(idea) and not PHOTO_RX.search(idea):
        return "anime"
    return "anime" if engineer_style.strip().lower() == "anime" else "realistic"


# The small local engineer often drops or reverses the pose ("попой к камере" -> "facing the camera"), so the pose words
# of the request itself are turned into tags here and anything contradicting them is cut out of the prompt.
_TO_CAM = r"(?:к|в)\s+(?:камер\w*|экран\w*|зрител\w*|нам|мне|объектив\w*)"
BUTT_RX = re.compile(rf"(?:поп\w*|жоп\w*|задниц\w*|ягодиц\w*)\s+{_TO_CAM}", re.IGNORECASE)
BEHIND_RX = re.compile(rf"спин\w*\s+{_TO_CAM}|(?<!\w)сзади(?!\w)|вид\w*\s+сзади|from\s+behind|back\s+view", re.IGNORECASE)
LEGS_APART_RX = re.compile(
    r"раздвинут\w*\s+ног\w*|расставлен\w*\s+ног\w*|ног\w*\s+(?:врозь|шире\s+плеч|раздвинут\w*|расставлен\w*|на\s+ширин\w*)",
    re.IGNORECASE)
KNEEL_RX = re.compile(r"на\s+колен\w*|кол?енопреклон\w*", re.IGNORECASE)
ALL_FOURS_RX = re.compile(r"на\s+четвереньк\w*", re.IGNORECASE)
THONG_RX = re.compile(r"стринг\w*", re.IGNORECASE)
BIKINI_ASKED_RX = re.compile(r"бикини|купальник\w*|bikini|swimsuit", re.IGNORECASE)
FACING_RX = re.compile(r"\s*(?:,\s*)?\b(?:facing\s+(?:the\s+)?(?:camera|viewer)|front\s+view|looking\s+at\s+(?:the\s+)?(?:camera|viewer))\b",
                       re.IGNORECASE)
LEGS_TOGETHER_RX = re.compile(r"\s*(?:,\s*)?\b(?:legs\s+together|standing\s+straight)\b", re.IGNORECASE)
STRING_BIKINI_RX = re.compile(r"\b(?:black\s+)?(?:string\s+bikini|bikini)\b", re.IGNORECASE)
NUDE_WORD_RX = re.compile(r"\b(?:nude|naked|topless)\b", re.IGNORECASE)
BACK_VIEW_RX = re.compile(
    r"\s*(?:,\s*)?\b(?:from\s+behind|back\s+view|view\s+from\s+behind|ass\s+facing\s+(?:the\s+)?viewer|ass\s+focus|"
    r"looking\s+back(?:\s+over\s+(?:her|his|the)?\s*shoulder)?)\b", re.IGNORECASE)
MONO_ASKED_RX = re.compile(r"монохром\w*|ч[её]рно[\s-]?бел\w*|monochrome|black\s+and\s+white|greyscale|grayscale", re.IGNORECASE)


def extra_negative(idea: str) -> str:
    """Red hair + red eyes made SDXL paint the whole picture red: one-colour pictures only when asked for."""
    return "" if MONO_ASKED_RX.search(idea) else "monochrome, greyscale"
LEAD_COUNT_RX = re.compile(r"^(?:\d(?:girl|boy)s?|solo|no humans|animal focus)$", re.IGNORECASE)


def _tidy(prompt: str) -> str:
    parts = [p.strip() for p in prompt.split(",")]
    return ", ".join(p for p in parts if p)


def fix_pose(idea: str, prompt: str, nude: bool = False) -> str:
    tags: list[str] = []
    if BUTT_RX.search(idea) or BEHIND_RX.search(idea):
        tags += ["from behind", "back view"]
        if BUTT_RX.search(idea):
            tags.append("ass facing viewer")
        tags.append("looking back over shoulder")
        prompt = FACING_RX.sub("", prompt)
    else:  # the engineer likes to invent a back view; without the words for it the figure faces the viewer
        prompt = BACK_VIEW_RX.sub("", prompt)
    if LEGS_APART_RX.search(idea):
        tags += ["legs apart", "wide stance"]
        prompt = LEGS_TOGETHER_RX.sub("", prompt)
    if KNEEL_RX.search(idea):
        tags.append("kneeling")
    if ALL_FOURS_RX.search(idea):
        tags.append("on all fours")
    if THONG_RX.search(idea):
        if not BIKINI_ASKED_RX.search(idea):
            prompt = STRING_BIKINI_RX.sub("thong", prompt)
        if "thong" not in prompt.lower():
            tags.append("black thong" if re.search(r"черн|чёрн", idea, re.IGNORECASE) else "thong")
    if nude and not NUDE_WORD_RX.search(prompt):
        tags.insert(0, "nude")
    parts = [p.strip() for p in _tidy(prompt).split(",") if p.strip()]
    have = {p.lower() for p in parts}
    tags = [t for t in tags if t.lower() not in have]
    if not tags:
        return _tidy(prompt)
    at = 0
    while at < len(parts) and LEAD_COUNT_RX.match(parts[at]):
        at += 1
    at = max(at, 1) if parts else 0  # right after the count tags / the subject: early tokens weigh most in SDXL
    return ", ".join(parts[:at] + tags + parts[at:])


WIDE_RX = re.compile(r"широк|панорам|горизонтал|landscape|\bwide\b|компани|групп|толп", re.IGNORECASE)
PERSON_RX = re.compile(r"\b(?:1girl|1boy|girl|woman|lady|man|guy|boy|person|portrait|model|female|male)\b", re.IGNORECASE)
CROWD_RX = re.compile(
    r"\b(?:people|crowd|group|couple|friends|family|2girls|2boys|3girls|multiple|several|team|children)\b", re.IGNORECASE)


def pick_aspect(idea: str, prompt: str, engineer_aspect: str) -> str:
    """A single person in a wide frame makes SDXL lay the figure down and distort it: people get a vertical frame
    unless the user asked for a wide picture or the scene has several people."""
    asp = engineer_aspect if engineer_aspect in ASPECTS else "square"
    if WIDE_RX.search(idea) or CROWD_RX.search(prompt) or "no humans" in prompt.lower():
        return asp
    return "portrait" if PERSON_RX.search(prompt) else asp


# Country, ISO code, how to name the currency in answers, suffix for search queries ("курс доллара к тенге").
_KZ = ("Казахстан", "KZT", "тенге", "к тенге")
_RU = ("Россия", "RUB", "рубли", "к рублю")
_EU = ("Европа", "EUR", "евро", "к евро")
CURRENCY_BY_TZ: dict[str, tuple[str, str, str, str]] = {
    **{tz: _KZ for tz in ("Asia/Almaty", "Asia/Aqtau", "Asia/Aqtobe", "Asia/Oral", "Asia/Qostanay", "Asia/Qyzylorda", "Asia/Atyrau")},
    **{tz: _RU for tz in (
        "Europe/Moscow", "Europe/Samara", "Europe/Kaliningrad", "Asia/Yekaterinburg", "Asia/Omsk", "Asia/Novosibirsk",
        "Asia/Krasnoyarsk", "Asia/Irkutsk", "Asia/Vladivostok")},
    **{tz: _EU for tz in ("Europe/Berlin", "Europe/Paris", "Europe/Madrid", "Europe/Rome")},
    "Europe/Kyiv": ("Украина", "UAH", "гривны", "к гривне"),
    "Europe/Minsk": ("Беларусь", "BYN", "белорусские рубли", "к белорусскому рублю"),
    "Asia/Tashkent": ("Узбекистан", "UZS", "сумы", "к суму"),
    "Asia/Bishkek": ("Кыргызстан", "KGS", "сомы", "к сому"),
    "Asia/Baku": ("Азербайджан", "AZN", "манаты", "к манату"),
    "Asia/Tbilisi": ("Грузия", "GEL", "лари", "к лари"),
    "Asia/Yerevan": ("Армения", "AMD", "драмы", "к драму"),
    "Europe/Istanbul": ("Турция", "TRY", "лиры", "к лире"),
    "Asia/Dubai": ("ОАЭ", "AED", "дирхамы", "к дирхаму"),
    "Europe/London": ("Великобритания", "GBP", "фунты", "к фунту"),
    "Europe/Warsaw": ("Польша", "PLN", "злотые", "к злотому"),
    "Europe/Prague": ("Чехия", "CZK", "кроны", "к кроне"),
    "Asia/Shanghai": ("Китай", "CNY", "юани", "к юаню"),
    "Asia/Tokyo": ("Япония", "JPY", "иены", "к иене"),
    "Asia/Seoul": ("Корея", "KRW", "воны", "к воне"),
    "Asia/Bangkok": ("Таиланд", "THB", "баты", "к бату"),
    "Asia/Kolkata": ("Индия", "INR", "рупии", "к рупии"),
}
RATE_RX = re.compile(r"курс|доллар|евро|\busd\b|\beur\b|валют|exchange rate", re.IGNORECASE)


def currency_of(tz_key: str) -> tuple[str, str, str, str] | None:
    return CURRENCY_BY_TZ.get(tz_key)


def localize_query(q: str, cur: tuple[str, str, str, str] | None) -> str:
    """«курс доллара сегодня» -> «курс доллара сегодня к тенге» for a user from Kazakhstan, so the results are local."""
    if not cur or not RATE_RX.search(q) or cur[2].split()[-1][:4].casefold() in q.casefold():
        return q
    return f"{q} {cur[3]}"


FORGET_ALL_RX = re.compile(
    r"^\s*(?:(?:привет|слушай|эй|так)[,!.\s]+)?(?:пожалуйста[,\s]+)?(?:забудь|стирай|сотри|удали|очисти)\s+"
    r"(?:и\s+)?(?:всё|все|всю\s+память|память|обо\s+мне\s+всё|всё\s+обо\s+мне|все\s+обо\s+мне|меня|историю|диалог|переписку)"
    r"(?:\s+пожалуйста)?\W*$",
    re.IGNORECASE,
)

MD_LINK_RX = re.compile(r"\[([^\]\n]{1,100})\]\((https?://[^)\s]+)\)")


def plain(text: str) -> str:
    """The bot sends plain text, so model markdown would show up as raw symbols."""
    text = MD_LINK_RX.sub(lambda m: m.group(2) if m.group(1).strip().lower() in ("источник", "ссылка", "source", "link") else f"{m.group(1)}: {m.group(2)}", text)
    text = re.sub(r"\*\*(.+?)\*\*|__(.+?)__", lambda m: m.group(1) or m.group(2), text)
    text = re.sub(r"(?m)^\s{0,3}#{1,6}\s+", "", text)
    return re.sub(r"[ \t]+\n", "\n", text).strip()


def parse_json_object(raw: str) -> dict | None:
    raw = (raw or "").strip()
    braces = re.search(r"\{.*\}", raw, re.DOTALL)
    for cand in (raw, braces.group(0) if braces else ""):
        try:
            obj = json.loads(cand)
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict):
            return obj
    return None


@dataclass
class Svc:
    """Everything the handlers and jobs need; lives in application.bot_data['svc']."""
    cfg: Config
    db: Database
    brain: Brain
    comfy: Comfy
    guard: safety.NudeGuard
    ulog: UserLog
    feed: Feed
    assistant: "Assistant"


class Assistant(PhotoFlows, MediaFlows):
    def __init__(self, cfg: Config, db: Database, brain: Brain, comfy: Comfy, guard: safety.NudeGuard,
                 ulog: UserLog, feed: Feed, faces: photoedit.FaceAge | None = None) -> None:
        self.cfg, self.db, self.brain, self.comfy = cfg, db, brain, comfy
        self.guard, self.ulog, self.feed = guard, ulog, feed
        self.faces = faces or photoedit.FaceAge(cfg.models_dir / "faces")
        self.transcriber = voice.Transcriber(cfg.models_dir / "whisper" / "small")
        self._sources: dict[int, Source] = {}  # the file / page a user sent last (media.py): follow-up questions use it
        self._voice_recent: dict[int, deque] = defaultdict(deque)
        self._pending: dict[int, PendingPhoto] = {}
        self.gpu = GpuLock(cfg.data_dir / "gpu_busy.flag")
        self.gpu_waiting = 0
        self._user_locks: dict[int, asyncio.Lock] = defaultdict(asyncio.Lock)
        self._recent: dict[int, deque] = defaultdict(deque)
        self._draws: dict[int, dict[str, DrawMemo]] = defaultdict(dict)  # user -> file name -> memo (newest last)

    # ------------------------------------------------------------ helpers
    def is_owner(self, user: User) -> bool:
        return bool(self.cfg.owner_id) and user.id == self.cfg.owner_id

    def tz_of(self, user: User) -> ZoneInfo:
        try:
            return ZoneInfo(user.tz) if user.tz else self.cfg.tz
        except ZoneInfoNotFoundError:
            return self.cfg.tz

    def today(self) -> str:
        return f"{datetime.now(self.cfg.tz):%Y-%m-%d}"

    def rate_limited(self, user: User) -> str | None:
        if self.is_owner(user):
            return None
        q, now = self._recent[user.id], time.time()
        while q and now - q[0] > 60:
            q.popleft()
        if len(q) >= self.cfg.max_per_minute:
            return "Ой, слишком быстро. Подожди минутку и продолжим."
        q.append(now)
        return None

    def check_quota(self, user: User, kind: str) -> str | None:
        if self.is_owner(user):
            return None
        if kind == "msg":
            limit = user.lim_msgs if user.lim_msgs is not None else self.cfg.max_msgs_day
            what = "сообщений"
        elif kind == "img":
            limit = user.lim_images if user.lim_images is not None else self.cfg.max_images_day
            what = "картинок"
        else:
            limit, what = self.cfg.max_searches_day, "поисков"
        if self.db.usage_get(user.id, self.today(), kind) >= limit:
            return f"На сегодня лимит {what} ({limit}) исчерпан, завтра продолжим. 🙂"
        return None

    async def note(self, bot, user: User, kind: str, text: str, meta: dict | None = None, photo: bytes | None = None,
                   spoiler: bool = False) -> None:
        """Owner-facing log: markdown diary + (optional) pretty Telegram feed. Never raises."""
        try:
            self.ulog.write(user, kind, text, meta)
            if photo is not None:
                await self.feed.post_photo(bot, user, photo, text[:400], spoiler=spoiler)
            else:
                await self.feed.post(bot, user, kind, text)
        except Exception:  # noqa: BLE001
            log.exception("note failed")

    @staticmethod
    async def _stage(status: Status, text: str) -> None:
        """Progress text for the user; a failed edit must never break the job."""
        try:
            await status(text)
        except Exception:  # noqa: BLE001
            pass

    async def _llm(self, messages: list[dict], status: Status | None = None, **kw) -> str:
        if self.gpu.locked() and status:
            try:
                await status(f"⏳ Сейчас занята другим запросом, ты в очереди ({self.gpu_waiting + 1})…")
            except Exception:  # noqa: BLE001
                pass
        self.gpu_waiting += 1
        got = False
        try:
            async with self.gpu:
                self.gpu_waiting -= 1
                got = True
                return await self.brain.chat(messages, **kw)
        finally:
            if not got:
                self.gpu_waiting -= 1

    # ----------------------------------------------------------- prompts
    def build_messages(self, user: User, text: str) -> list[dict]:
        tz = self.tz_of(user)
        now = datetime.now(tz)
        ctx = [
            f"Сейчас: {now:%Y-%m-%d %H:%M}, {prompts.WD[now.weekday()]} (часовой пояс {tz.key})",
            f"Имя пользователя в Telegram: {user.first_name or '—'}",
        ]
        if cur := currency_of(tz.key):
            ctx.append(f"Страна пользователя: {cur[0]}. Его валюта — {cur[2]} ({cur[1]}): курсы и цены называй в ней, затем в долларах США.")
        if style := tone.context(self.db, user.id):
            ctx.append(style)
        facts = self.db.list_facts(user.id, 50)
        if facts:
            ctx.append("Что ты помнишь об этом пользователе:\n" + "\n".join(f"#{f.id} {f.text}" for f in facts))
        rems = self.db.pending_reminders(user.id)[:15]
        if rems:
            ctx.append("Активные напоминания:\n" + "\n".join(
                f"#{r.id} {fmt_when(r.due_ts, tz, now)} — {r.text}"
                + (f" ({repeat_label(r.repeat)})" if r.repeat != "none" else "") for r in rems))
        system = prompts.SYSTEM.format(name=self.cfg.bot_name) + "\n\n[КОНТЕКСТ]\n" + "\n\n".join(ctx)
        budget, kept = 6000, []
        for m in reversed(self.db.history(user.id, self.cfg.history_turns * 2)):
            c = m["content"][:1200]
            budget -= len(c)
            if budget < 0:
                break
            kept.append({"role": m["role"], "content": c})
        kept.reverse()
        return [{"role": "system", "content": system}, *kept, {"role": "user", "content": text[:3000]}]

    # ------------------------------------------------------------ actions
    def execute_actions(self, user: User, actions: list[Action]) -> list[str]:
        notes: list[str] = []
        tz = self.tz_of(user)
        now = datetime.now(tz)
        for a in actions:
            try:
                d = a.data
                if a.kind == "remind":
                    dt = parse_iso_local(str(d.get("at", "")), tz)
                    text = str(d.get("text", "")).strip()
                    repeat = str(d.get("repeat", "none") or "none").lower()
                    if repeat not in REPEATS and not re.fullmatch(r"every:\d{1,5}", repeat):
                        repeat = "none"
                    if not dt or not text:
                        notes.append("⚠️ Не поняла время напоминания, скажи точнее.")
                    elif dt <= now:
                        notes.append(f"⚠️ {dt:%d.%m %H:%M} уже в прошлом — напоминание не поставила.")
                    else:
                        rid = self.db.add_reminder(user.id, text, dt.timestamp(), repeat)
                        if not rid:
                            notes.append("⚠️ Слишком много активных напоминаний (максимум 50).")
                        else:
                            rl = f", {repeat_label(repeat)}" if repeat != "none" else ""
                            notes.append(f"⏰ #{rid}: {fmt_when(dt.timestamp(), tz, now)}{rl} — {text}")
                elif a.kind == "remind_cancel":
                    rid = int(d.get("id"))
                    ok = self.db.finish_reminder(rid, "cancelled", uid=user.id)
                    notes.append(f"🗑 напоминание #{rid} отменено" if ok else f"⚠️ напоминание #{rid} не найдено")
                elif a.kind == "remember":
                    text = str(d.get("text", "")).strip()
                    fid = self.db.add_fact(user.id, text)
                    notes.append(f"🧠 запомнила (#{fid}): {text[:120]}" if fid else "🔒 Такое (пароли, коды, карты) не запоминаю.")
                elif a.kind == "forget":
                    n = self.db.delete_fact(
                        user.id,
                        fact_id=int(d["id"]) if "id" in d else None,
                        contains=str(d.get("contains", "")).strip() or None,
                    )
                    notes.append(f"🧹 забыла записей: {n}")
                elif a.kind == "news_sub":
                    topic = str(d.get("topic", "")).strip()
                    hour = max(0, min(23, int(d.get("hour", 9) or 9)))
                    live = d.get("live") in (True, 1, "true", "True", "да")
                    if live:
                        notes.append(
                            f"🔔 Слежу за «{topic[:60]}»: проверяю примерно раз в 15 минут и пришлю сразу только новое и важное, "
                            "со ссылками. Что уже вышло до этого, пропущу."
                            if self.db.sub_add(user.id, topic, hour, "live")
                            else f"⚠️ Не получилось: максимум {db_mod.MAX_SUBS} подписок, из них {db_mod.MAX_LIVE} «сразу». Список — /subs."
                        )
                    else:
                        notes.append(
                            f"📰 Буду присылать новости «{topic[:60]}» каждый день в {hour:02d}:00."
                            if self.db.sub_add(user.id, topic, hour) else f"⚠️ Не получилось (максимум {db_mod.MAX_SUBS} подписок)."
                        )
                elif a.kind == "style":
                    said = tone.set_explicit(
                        self.db, user.id,
                        you=str(d["you"]) if "you" in d else None,
                        length=str(d["len"]) if "len" in d else None,
                    )
                    if said:
                        notes.append("🗣 Хорошо: " + ", ".join(said) + ".")
                elif a.kind == "news_unsub":
                    n = self.db.sub_remove(user.id, str(d.get("topic", "")))
                    notes.append(f"📰 Отписала от тем: {n}")
                elif a.kind in ("search", "pic", "draw"):
                    pass  # heavy actions are handled by the caller
                else:
                    log.warning("unknown action: %s", a.kind)
            except Exception:  # noqa: BLE001
                log.exception("action failed: %s", a.kind)
                notes.append(f"⚠️ Не смогла выполнить действие {a.kind}.")
        return notes

    # --------------------------------------------------------------- chat
    async def handle_text(self, bot, user: User, text: str, status: Status, cmd: str | None = None, deliver=None) -> Reply:
        """Free text (cmd=None) or an explicit command: draw | pic | find | news. One message per user at a time."""
        async with self._user_locks[user.id]:
            text = (text or "").strip()[:4000]
            if not text and cmd is None:
                return Reply()
            if msg := self.rate_limited(user) or self.check_quota(user, "msg"):
                return Reply(msg)
            self.db.usage_incr(user.id, self.today(), "msg")
            await self.note(bot, user, "in", f"/{cmd} {text}".strip() if cmd else text)
            if cmd is None and (m := DRAW_RX.match(text)):
                cmd, text = "draw", text[m.end():]
            elif cmd is None and (idea := self.redo_idea(user.id, text)):
                cmd, text = "draw", idea
            pend = self._take_pending(user.id, text) if cmd is None else None
            try:
                if pend is not None:
                    reply = await self._photo_request(bot, user, pend, text, status, True, deliver)
                    if reply is not None:
                        self.db.add_message(user.id, "user", text)
                        self.db.add_message(user.id, "assistant", reply.text or "(правка фото)")
                        return reply
                if cmd is None and (reply := self.variations_without_photo(text)) is not None:
                    return reply
                if cmd is None and (reply := await self.ask_source(bot, user, text, status)) is not None:
                    return reply  # a question about the file / page the user sent a moment ago
                if cmd is None:
                    return await self.chat(bot, user, text, status)
                if cmd == "draw":
                    reply = await self.draw(bot, user, text, status)
                elif cmd == "pic":
                    reply = await self.pic(bot, user, text, status)
                elif not text:
                    return Reply("Что искать? Напиши запрос после команды.")
                elif cmd == "news":
                    reply = Reply(await self._news_once(bot, user, text))
                else:
                    reply = Reply(await self._search_answer(
                        bot, user, self.build_messages(user, text), "", {"q": text, "kind": "web"}, status))
            except BrainError:
                await self.note(bot, user, "system", f"brain error: {self.brain.last_error}")
                return Reply("Я сейчас не могу ответить: мой «мозг» недоступен. Попробуй через пару минут.")
            self.db.add_message(user.id, "user", f"/{cmd} {text}")
            said = reply.text or "(картинка)"
            if cmd == "draw" and reply.photos and (memo := self.last_draw(user.id)):
                # so «почему не так?» right after a picture has something to talk about
                said = (f"[Отправлена картинка ({memo.style}). Промпт художнику: {memo.pos[:700]}. "
                        f"Если человек недоволен: сравни промпт с его просьбой, честно скажи, что не совпало, "
                        f"и предложи написать «то же самое, но …»] {reply.text or ''}").strip()
            self.db.add_message(user.id, "assistant", said)
            return reply

    async def _news_once(self, bot, user: User, topic: str) -> str:
        if msg := self.check_quota(user, "search"):
            return msg
        try:
            return await self.news_digest(bot, user, topic[:120])
        except websearch.SearchError as exc:
            await self.note(bot, user, "system", f"news failed: {exc}")
            return "Новости сейчас не загружаются, попробуй чуть позже."

    async def chat(self, bot, user: User, text: str, status: Status) -> Reply:
        tone.observe(self.db, user.id, text)
        messages = self.build_messages(user, text)
        ask = messages
        if hint := prompts.vague_hint(text):  # short question: remind the model to infer, not invent (first call only)
            ask = [*messages[:-1], {"role": "user", "content": messages[-1]["content"] + hint}]
        raw = await self._llm(ask, status, temperature=0.4)
        clean, actions = split_actions(raw)
        notes = self.execute_actions(user, actions)
        text_out, photos = clean, []

        search = next((a for a in actions if a.kind == "search"), None)
        pic = next((a for a in actions if a.kind == "pic"), None)
        draw = next((a for a in actions if a.kind == "draw"), None)
        if search:
            text_out = await self._search_answer(bot, user, messages, clean, search.data, status)
        elif pic:
            r = await self.pic(bot, user, str(pic.data.get("q", "")), status)
            photos += r.photos
            if r.text:
                notes.append(r.text)
        elif draw:
            r = await self.draw(bot, user, str(draw.data.get("idea", "")), status)
            photos += r.photos
            if r.text:
                notes.append(r.text)

        final = text_out or ("Готово." if (notes or photos) else "…")
        self.db.add_message(user.id, "user", text)
        self.db.add_message(user.id, "assistant", final)
        await self.note(bot, user, "out", final + ("\n" + "\n".join(notes) if notes else ""))
        suffix = "\n\n" + "\n".join(notes) if notes else ""
        return Reply((final + suffix)[:4000], photos)

    async def _search_answer(self, bot, user: User, messages: list[dict], clean: str, data: dict, status: Status) -> str:
        cur = currency_of(self.tz_of(user).key)
        q = localize_query(str(data.get("q", "")).strip()[:200], cur)
        kind = "news" if str(data.get("kind", "web")).lower() == "news" else "web"
        if not q:
            return clean or "Что именно поискать?"
        if msg := self.check_quota(user, "search"):
            return msg
        try:
            await status("🔎 Ищу в интернете…")
        except Exception:  # noqa: BLE001
            pass
        try:
            results = await (websearch.search_news(q) if kind == "news" else websearch.search_text(q))
        except websearch.SearchError as exc:
            await self.note(bot, user, "system", f"search failed: {exc}")
            return "Поиск в интернете сейчас не отвечает, попробуй чуть позже."
        self.db.usage_incr(user.id, self.today(), "search")
        await self.note(bot, user, "news" if kind == "news" else "search",
                        f"{q}\n" + "\n".join(f"• {r['title']} — {r['url']}" for r in results))
        if not results:
            return f"По запросу «{q}» ничего не нашла."
        follow = messages + [
            {"role": "assistant", "content": clean or "Сейчас поищу."},
            {"role": "user", "content": prompts.SEARCH_FOLLOWUP.format(
                q=q, results=websearch.format_results(results),
                hint=f"Пользователь из страны «{cur[0]}»: для курсов и цен называй суммы в {cur[2]} ({cur[1]}) и в долларах США. " if cur else "")},
        ]
        raw2 = await self._llm(follow, status, max_tokens=800, temperature=0.3)
        clean2, _ = split_actions(raw2)
        return clean2 or "Нашла результаты, но не смогла их свести. Спроси ещё раз."

    # ------------------------------------------------------ internet photo
    async def pic(self, bot, user: User, q: str, status: Status) -> Reply:
        q = q.strip()[:200]
        if not q:
            return Reply("Какое фото найти?")
        if msg := self.check_quota(user, "search"):
            return Reply(msg)
        v = safety.check_text(q)
        if not v.ok:
            await self.note(bot, user, "image_blocked", f"{v.code}: {q}")
            return Reply(v.message)
        try:
            await status("📷 Ищу фото…")
        except Exception:  # noqa: BLE001
            pass
        try:
            cands = await websearch.search_images(q)
        except websearch.SearchError as exc:
            await self.note(bot, user, "system", f"image search failed: {exc}")
            return Reply("Поиск картинок сейчас не отвечает, попробуй позже.")
        self.db.usage_incr(user.id, self.today(), "search")
        tried = 0
        for c in cands:
            if tried >= 6:
                break
            tried += 1
            try:
                data = await websearch.fetch_image(c["image"])
            except websearch.SearchError:
                continue
                if not self.is_owner(user):
                 verdict = await self.guard.acheck(data)
                if not verdict.ok:
                    continue
            self.ulog.save_image(user, data, "web", "jpg")
            await self.note(bot, user, "pic", f"{q}\n{c['title']}\n{c['url']}", photo=data)
            return Reply(photos=[Photo(data, f"📷 {c['title'][:150]}\n{c['url']}")])
        await self.note(bot, user, "pic", f"{q}\n(ничего подходящего)")
        return Reply("Не нашла подходящее фото. Попробуй уточнить запрос.")

    # ------------------------------------------------- generated picture
    async def engineer(self, idea: str, nude: bool = False) -> dict:
        system = prompts.ENGINEER + (prompts.ENGINEER_OWNER_NUDE if nude else "")
        msgs = [{"role": "system", "content": system}, {"role": "user", "content": idea[:1500]}]
        for _ in range(2):
            spec = parse_json_object(await self.brain.chat(msgs, json_mode=True, max_tokens=500, temperature=0.4))
            if spec and isinstance(spec.get("prompt"), str) and (spec["prompt"].strip() or spec.get("allowed") is False):
                prompt = fix_pose(idea, spec["prompt"].strip()[:900], nude)
                # a tag both wanted and unwanted cancels itself out (gemma wrote "1girl" into the negative of a 1girl picture)
                want = {t.strip().lower() for t in prompt.split(",")}
                spec["negative"] = ", ".join(t.strip() for t in str(spec.get("negative", "")).split(",")
                                             if t.strip() and t.strip().lower() not in want)
                return {
                    "style": pick_style(idea, str(spec.get("style", ""))),
                    "allowed": spec.get("allowed", True) is not False,
                    "reason": str(spec.get("reason", ""))[:200],
                    "prompt": prompt,
                    "negative": str(spec.get("negative", ""))[:300],
                    "aspect": pick_aspect(idea, prompt, str(spec.get("aspect", "square")).lower()),
                    "real_person": bool(spec.get("real_person", False)),
                }
        raise BrainError("prompt engineer returned no valid JSON")

    async def check_nude_output(self, data: bytes) -> safety.Verdict:
        """Owner nudity: NudeNet is skipped. Only clearly underage faces are blocked."""
        rep = await self.faces.aanalyze(data)
        if not rep.ok:
            # Детектор возраста упал с ошибкой (не «лица нет»: без лица rep.ok остаётся True) — пропускаем для владельца
            return safety.Verdict(True)
        if rep.minor_likely:
            return safety.Verdict(False, safety.REFUSE_NUDE_YOUTH, "nude_age", labels=[rep.reason])
        return safety.Verdict(True)

    async def draw(self, bot, user: User, idea: str, status: Status) -> Reply:
        idea = idea.strip()[:1500]
        if len(idea) < 3:
            return Reply("Что нарисовать? Опиши идею, например: «кот-самурай на крыше под дождём».")
        if not self.cfg.images_enabled:
            return Reply("Рисование картинок сейчас выключено.")
        if msg := self.check_quota(user, "img"):
            return Reply(msg)
        await self.note(bot, user, "image_req", idea)
        owner = self.is_owner(user)  # adult nudity from scratch: owner only, never for guests or photo edits
        v = safety.check_text(idea, allow_nude=owner)
        if not v.ok:
            await self.note(bot, user, "image_blocked", f"{v.code}: {idea}")
            return Reply(v.message)
        self.prewarm_images()
        await self._stage(status, f"⏳ Сейчас занята другой картинкой, ты в очереди ({self.gpu_waiting + 1})…"
                          if self.gpu.locked() else "🎨 Принято! Придумываю композицию")
        self.gpu_waiting += 1
        got = nude = False
        pos = neg = style = ""
        try:
            async with self.gpu:
                self.gpu_waiting -= 1
                got = True
                await self._stage(status, "🎨 Придумываю композицию")
                spec = await self.engineer(idea, nude=v.nude)
                if spec["real_person"] and not self.is_owner(user):
                    await self.note(bot, user, "image_blocked", f"real_person: {idea}")
                    return Reply(safety.REFUSE_REAL_PERSON)
                if not spec["allowed"]:
                    await self.note(bot, user, "image_blocked", f"engineer: {spec['reason']} | {idea}")
                    return Reply(spec["reason"] or safety.REFUSE_EXPLICIT)
                if v.nude:
                    spec["prompt"] = safety.adultify(spec["prompt"])
                v2 = safety.check_request_and_prompt(idea, spec["prompt"], allow_nude=owner)
                if not v2.ok:
                    await self.note(bot, user, "image_blocked", f"{v2.code}: {idea} → {spec['prompt']}")
                    return Reply(v2.message)
                nude = v2.nude
                neg_extra = ", ".join(x for x in (spec["negative"].strip(), extra_negative(idea)) if x)
                pos, neg = safety.harden_prompt(spec["prompt"], neg_extra, v.adult_tag or v2.adult_tag, nude=nude)
                self.db.usage_incr(user.id, self.today(), "img")  # counted only when the GPU is really used
                await self.brain.unload()
                style = spec["style"]
                await self._stage(status, "🎨 Рисую")
                data = await self.comfy.txt2img(pos, neg, spec["aspect"], style=style)
        except BrainError:
            return Reply("Не получилось подготовить промпт (мозг недоступен). Попробуй ещё раз чуть позже.")
        except ImageError as exc:
            self.comfy.last_error = str(exc)
            await self.note(bot, user, "system", f"image error: {exc}")
            return Reply("Рисовалка сейчас недоступна, владелец уже в курсе. Попробуй позже.")
        finally:
            if not got:
                self.gpu_waiting -= 1

        await self._stage(status, "🎨 Проверяю результат")
        if self.is_owner(user):
            # Владелец: NudeNet полностью пропускаем.
            # Если просили голую — только проверка возраста по лицу (18+).
            out = await self.check_nude_output(data) if nude else safety.Verdict(True)
        else:
            out = await self.check_nude_output(data) if nude else await self.guard.acheck(data)
        if not out.ok:
            await self.note(bot, user, "image_blocked", f"{out.code} {out.labels}: {idea}")
            return Reply(out.message)
        path = self.ulog.save_image(user, data, "gen")
        self.remember_draw(user.id, path.name, DrawMemo(idea, pos, neg, style, nude, time.time()))
        await self.note(bot, user, "image_ok", f"{idea}\n→ [{style}] {pos}\n(файл {path.name})", photo=data, spoiler=nude)
        return Reply(photos=[Photo(data, f"🎨 {idea[:200]}", file=path.name, spoiler=nude, hd=True)])

    # ------------------------------------------------- follow-ups to a drawing
    def remember_draw(self, uid: int, name: str, memo: DrawMemo) -> None:
        memos = self._draws[uid]
        memos[name] = memo
        while len(memos) > DRAW_MEMO_KEEP:
            memos.pop(next(iter(memos)))

    def last_draw(self, uid: int) -> DrawMemo | None:
        memos = self._draws.get(uid)
        if not memos:
            return None
        memo = memos[next(reversed(memos))]
        return memo if time.time() - memo.ts < DRAW_MEMO_TTL else None

    def redo_idea(self, uid: int, text: str) -> str:
        """«то же самое, но ночью» right after a drawing -> the old idea plus the change. The result goes through draw()
        again, so every check runs on the combined text. Empty string = not a follow-up."""
        memo = self.last_draw(uid)
        m = REDO_RX.match(text or "")
        if memo is None or m is None:
            return ""
        change = (m.group("change") or m.group("change2") or "").strip()
        if not change:
            return memo.idea
        return f"{memo.idea}\nПоправка к прошлой картинке (она важнее исходного описания): {change}"[:1500]

    async def hd(self, bot, user: User, name: str, status: Status) -> Reply:
        """«в HD» under a generated picture: 1.5x bigger with fresh detail, same prompt, same checks on the result."""
        memo = self._draws.get(user.id, {}).get(name)
        path = self.ulog.user_dir(user) / "images" / name
        if memo is None or not path.is_file():
            return Reply("Эту картинку я уже не помню (бот перезапускался или прошло много времени). Сгенерируй заново.")
        if msg := self.check_quota(user, "img"):
            return Reply(msg)
        try:
            w, h = await asyncio.to_thread(image_size, path.read_bytes())
            tw, th = hd_size(w, h)
            await self._stage(status, "🎨 Делаю HD-версию" if not self.gpu.locked() else "⏳ Видеокарта занята, ты в очереди…")
            async with self.gpu_slot():
                self.db.usage_incr(user.id, self.today(), "img")
                await self.brain.unload()
                await self._stage(status, "🎨 Увеличиваю и прорисовываю детали")
                async def on_tile(i: int, n: int) -> None:
                    await self._stage(status, f"🎨 HD: прорисовываю кусок {i}/{n}")

                data = await self.comfy.hd(path.read_bytes(), memo.pos, memo.neg, tw, th, style=memo.style, on_tile=on_tile)
        except ImageError as exc:
            self.comfy.last_error = str(exc)
            await self.note(bot, user, "system", f"hd error: {exc}")
            return Reply("HD сейчас не получилось, рисовалка недоступна. Попробуй позже.")
        if self.is_owner(user):
            out = await self.check_nude_output(data) if memo.nude else safety.Verdict(True)
        else:
            out = await self.check_nude_output(data) if memo.nude else await self.guard.acheck(data)
        if not out.ok:
            await self.note(bot, user, "image_blocked", f"hd {out.code} {out.labels}: {memo.idea}")
            return Reply(out.message)
        new = self.ulog.save_image(user, data, "hd")
        await self.note(bot, user, "image_ok", f"HD {tw}x{th}: {memo.idea}\n(файл {new.name})", photo=data, spoiler=memo.nude)
        return Reply(photos=[Photo(data, f"🔍 HD {tw}×{th}", file=new.name, spoiler=memo.nude)])

    # ------------------------------------------------------------ photo editing
    @asynccontextmanager
    async def gpu_slot(self):
        """One GPU job at a time; gpu_waiting is what /stats shows as the queue."""
        self.gpu_waiting += 1
        got = False
        try:
            async with self.gpu:
                self.gpu_waiting -= 1
                got = True
                yield
        finally:
            if not got:
                self.gpu_waiting -= 1

    def drop_pending(self, uid: int) -> None:
        """Forget the photo / file / page held in memory for the next request (the user asked to be forgotten)."""
        self._pending.pop(uid, None)
        self._sources.pop(uid, None)

    def _take_pending(self, uid: int, text: str) -> PendingPhoto | None:
        """The photo this text may be an edit request for (None = it is an ordinary message)."""
        p = self._pending.get(uid)
        if p is None:
            return None
        if time.time() - p.ts > PENDING_TTL:
            self._pending.pop(uid, None)
            return None
        if text.startswith("/"):
            return None
        return p if (p.awaiting or EDIT_HINT_RX.search(text)) else None

    async def receive_photo(self, bot, user: User, data: bytes, caption: str, status: Status, deliver=None) -> Reply:
        """A photo from the chat. With a caption it is edited right away, without one we ask what to change."""
        async with self._user_locks[user.id]:
            if not self.cfg.images_enabled:
                return Reply("Работа с фото сейчас выключена.")
            if msg := self.rate_limited(user):
                return Reply(msg)
            try:
                img = photoedit.load_image(data)
            except photoedit.BadImage as exc:
                await self.note(bot, user, "system", f"bad photo: {exc}")
                return Reply(f"Не смогла открыть фото: {exc}. Пришли другое (JPG или PNG).")
            caption = (caption or "").strip()
            pend = PendingPhoto(img.png, img.width, img.height, time.time(), awaiting=True, prior=self.fresh_prior(user.id))
            if not caption:
                self._pending[user.id] = pend
                self.ulog.save_image(user, img.png, "photo_in")
                await self.note(bot, user, "photo_in", "[фото без подписи — жду, что изменить]", photo=img.png)
                return Reply("Фото получила. Что на нём изменить? Например: " + EDIT_EXAMPLES + ".")
            reply = await self._photo_request(bot, user, pend, caption, status, False, deliver)
            return reply or Reply("Не поняла, что изменить. Например: " + EDIT_EXAMPLES + ".")

    async def edit_spec(self, request: str) -> photoedit.EditSpec | None:
        msgs = [{"role": "system", "content": prompts.EDIT_ENGINEER}, {"role": "user", "content": request[:800]}]
        for _ in range(2):
            spec = photoedit.parse_spec(parse_json_object(await self.brain.chat(msgs, json_mode=True, max_tokens=400, temperature=0.2)))
            if spec:
                return hairstyles.apply(spec, request)
        return None

    def prewarm_images(self) -> None:
        """The request passed the text checks: bring ComfyUI up now, while the chat model still plans the picture."""
        warm = getattr(self.comfy, "prewarm", None)
        if callable(warm):
            warm()

    async def _blocked(self, bot, user: User, why: str, request: str, text: str) -> Reply:
        await self.note(bot, user, "edit_blocked", f"{why}: {request}")
        return Reply(text)

    async def _edit(self, bot, user: User, pend: PendingPhoto, request: str, status: Status, from_pending: bool) -> Reply | None:
        """Photo + request -> edited photo. None = the text was not an edit request (only possible from_pending)."""
        request = request.strip()[:1000]
        if len(request) < 3:
            return Reply("Что изменить на фото? Например: " + EDIT_EXAMPLES + ".")
        if not self.cfg.images_enabled:
            return Reply("Работа с фото сейчас выключена.")
        if msg := self.check_quota(user, "img"):
            return Reply(msg)
        src = pend.png
        size = (pend.width, pend.height)
        self.ulog.save_image(user, src, "edit_in")
        await self.note(bot, user, "edit_req", request, photo=src)

        v = safety.check_edit_request(request, restricted=False, faces_present=False)  # the hard refusals, before any work
        if not v.ok:
            return await self._blocked(bot, user, v.code, request, v.message)
        await self._stage(status, "🖌 Принято. Смотрю фото")
        inp = await self.guard.acheck(src)
        if not inp.ok:
            text = safety.REFUSE_INPUT_NSFW if inp.code == "nsfw_output" else inp.message
            return await self._blocked(bot, user, f"input_{inp.code} {inp.labels}", request, text)
        faces = await self.faces.aanalyze(src)
        minors = faces.minor_likely or safety.minor_mentioned(request)
        restricted = faces.restricted or minors
        v = safety.check_edit_request(request, restricted=restricted, faces_present=bool(faces.faces))
        if not v.ok:
            text = v.message
            if v.code in ("restricted", "minor") and not minors:
                text = (f"Тут {faces.reason}, поэтому делаю только безобидные правки: фон, цвет одежды или волос, "
                        "простые аксессуары, стиль.")
            return await self._blocked(bot, user, f"{v.code} ({faces.reason or 'adult'})", request, text)

        self.prewarm_images()
        await self._stage(status, f"⏳ Сейчас занята другим запросом, ты в очереди ({self.gpu_waiting + 1})…"
                          if self.gpu.locked() else "🖌 Разбираю, что менять")
        try:
            async with self.gpu_slot():
                spec = await self.edit_spec(request)
                if spec is None:
                    return Reply("Не поняла, что именно изменить. Например: " + EDIT_EXAMPLES + ".")
                if not spec.edit:
                    return None if from_pending else Reply("Не поняла, что изменить. Например: " + EDIT_EXAMPLES + ".")
                if not spec.allowed:
                    return await self._blocked(bot, user, f"engineer: {spec.reason}", request, spec.reason or safety.REFUSE_UNDRESS)
                v2 = safety.check_edit_spec(request, spec.prompt, spec.target, restricted, bool(faces.faces))
                if not v2.ok:
                    return await self._blocked(bot, user, f"{v2.code} (plan): {spec.target} | {spec.prompt}", request, v2.message)
                # glasses and eye colour are cut from the face landmarks (the text->mask model cannot find eyes)
                eye_mode = "glasses" if spec.kind == "add" and photoedit.GLASSES_RX.search(f"{spec.target} {spec.prompt}") else (
                    "irises" if spec.kind == "recolor" and photoedit.EYE_COLOUR_RX.search(spec.target) else "")
                face_part = spec.face_part or bool(eye_mode)
                if restricted and face_part:
                    return await self._blocked(bot, user, f"restricted face part: {spec.target}", request, (
                        "Лицо на таком фото не трогаю. Могу сменить фон, цвет одежды или волос, добавить простой аксессуар или стиль."))
                style = pick_style(request, spec.style)
                params = spec.params
                # one flat new colour: the colour is transferred onto the masked pixels (shading and texture stay),
                # the inpainter is only used for what it is good at
                rgb = recolor.target_colour(spec.colour, request) if spec.kind == "recolor" else None
                if rgb is not None:
                    params = {**params, "grow_px": 1}
                pos, neg = safety.harden_edit_prompt(spec.positive(), spec.negative, style)

                await self.brain.unload()
                whole = spec.kind == "style"
                raw = None
                if not whole:
                    await self._stage(status, "🖌 Выделяю область для правки")
                    if eye_mode:
                        raw = photoedit.eye_mask(size, faces.faces, eye_mode, image=src)
                    if raw is None:
                        pick = "people" if spec.kind == "background" else ("all" if spec.kind == "remove" else "main")
                        raw = await self.comfy.segment(
                            src, spec.target, pick=pick, also=photoedit.HELD_OBJECTS if spec.kind == "background" else "")
                protect = photoedit.face_protect(size, faces.faces) if (params["protect"] and not face_part and faces.faces) else None
                mask = photoedit.finalize_mask(
                    raw, size, invert=spec.invert, whole=whole, grow_px=params["grow_px"],
                    grow_frac=photoedit.GROW[spec.grow] if spec.grow else params["grow_frac"], protect=protect,
                    close_frac=0.025 if rgb is not None else 0.0,  # a plain colour shows every gap SAM left in the object
                    min_found=0.0002 if eye_mode == "irises" else 0.0015)  # two irises are a tiny part of a picture
                if not mask.ok:
                    why = {
                        "not_found": f"Не нашла на фото то, что нужно изменить. Опиши иначе, например: {EDIT_EXAMPLES}.",
                        "too_large": "Эта правка затрагивает почти всю картинку — так остальное не сохранить. Для смены стиля напиши, например: «сделай в стиле аниме».",
                        "nothing_left": "Эту часть я не меняю: лицо людей на фото оставляю как есть.",
                    }.get(mask.reason, "Не получилось выделить область для правки.")
                    return await self._blocked(bot, user, f"mask {mask.reason} ({spec.target})", request, why)
                self.db.usage_incr(user.id, self.today(), "img")  # counted only when the GPU is really used
                if rgb is not None:
                    await self._stage(status, "🖌 Меняю цвет")
                    iris = eye_mode == "irises"  # an iris is small and dark: keep the pupil dark, give the colour some texture
                    data = await asyncio.to_thread(recolor.apply, src, mask.png, rgb, 0.55 if iris else None, 2.0 if iris else 1.0)
                else:
                    await self._stage(status, "🖌 Рисую правку")
                    data = await self.comfy.edit(
                        src, mask.png, pos, neg, style, strength=params["denoise"], prefill=params["prefill"], context=params["context"])
        except BrainError:
            return Reply("Не получилось разобрать запрос (мозг недоступен). Попробуй ещё раз чуть позже.")
        except ImageError as exc:
            self.comfy.last_error = str(exc)
            await self.note(bot, user, "system", f"photo edit error: {exc}")
            return Reply("Редактор фото сейчас недоступен, владелец уже в курсе. Попробуй позже.")

        await self._stage(status, "🖌 Проверяю результат")
        out = await self.guard.acheck_edit(src, data, strict=restricted)
        if not out.ok:
            self.ulog.save_image(user, data, "edit_rejected")
            return await self._blocked(bot, user, f"{out.code} {out.labels}", request, out.message)
        self.ulog.save_image(user, mask.png, "edit_mask")
        path = self.ulog.save_image(user, data, "edit_out")
        how = f"перенос цвета rgb{rgb}" if rgb is not None else pos
        plan = f"[{style}/{spec.kind}] target={spec.target!r} invert={spec.invert} → {how}\n(доля правки {mask.coverage:.0%}, файл {path.name})"
        await self.note(bot, user, "edit_ok", f"{request}\n{plan}", photo=data)
        self._pending[user.id] = PendingPhoto(data, pend.width, pend.height, time.time(), awaiting=False)
        return Reply(photos=[Photo(data, f"🖌 {request[:200]}", file=path.name)])

    # --------------------------------------------------------------- news
    async def news_digest(self, bot, user: User, topic: str) -> str:
        results = await websearch.search_news(topic, n=8)
        self.db.usage_incr(user.id, self.today(), "search")
        if not results:
            return f"📰 По теме «{topic}» свежего не нашла."
        raw = await self._llm(
            [
                {"role": "system", "content": "Ты помощник, который делает краткие точные дайджесты новостей на русском."},
                {"role": "user", "content": prompts.NEWS_DIGEST.format(topic=topic, results=websearch.format_results(results))},
            ],
            None, max_tokens=700, temperature=0.3,
        )
        text = f"📰 {topic}\n\n{split_actions(raw)[0]}"
        await self.note(bot, user, "news", f"[подписка] {topic}\n{text}")
        return text

    async def news_judge(self, topic: str, items: list[dict], known: list[str]) -> list[tuple[int, str]]:
        """Which of the new items matter to someone following `topic`: [(index in items, its own headline)].
        Raises BrainError when the model is down or does not answer in the agreed shape (the caller tries again later)."""
        listing = "\n".join(
            f"{i}. {r['title']}" + (f" ({r['source']})" if r.get("source") else "") + (f"\n   {r['body']}" if r.get("body") else "")
            for i, r in enumerate(items, 1))
        raw = await self._llm(
            [
                {"role": "system", "content": "Ты редактор ленты новостей. Отвечай только JSON."},
                {"role": "user", "content": prompts.NEWS_ALERT.format(
                    topic=topic, known="\n".join(f"- {t}" for t in known) or "—", items=listing)},
            ],
            None, json_mode=True, max_tokens=500, temperature=0.2,
        )
        data = parse_json_object(raw)
        if data is None or not isinstance(data.get("items"), list):
            raise BrainError("news judge: no JSON list")
        out: list[tuple[int, str]] = []
        used: set[int] = set()
        for it in data["items"]:
            try:
                n = int(it["n"])
            except (KeyError, TypeError, ValueError):
                continue
            if not 1 <= n <= len(items) or n in used:
                continue
            used.add(n)
            # The words shown with a link are the headline of that very link, never the model's retelling: a small model
            # was seen pairing the right number with another story's summary (live check 2026-10-16).
            out.append((n - 1, plain(items[n - 1]["title"]).replace("\n", " ")[:200]))
        return out
