"""Russian date/time phrase parser for reminders (stdlib only).

parse_reminder("завтра в 10:30 позвонить маме", tz, now) -> Parsed(dt, repeat, text)
Repeat values: none | daily | weekdays | weekly | monthly | every:<minutes>
"""

from __future__ import annotations

import calendar
import re
from dataclasses import dataclass
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

DEFAULT_HOUR = 9
WD_NAMES = ["пн", "вт", "ср", "чт", "пт", "сб", "вс"]

_WD_FORMS = {
    0: ["понедельника", "понедельник", "пн"],
    1: ["вторника", "вторник", "вт"],
    2: ["среды", "среду", "среда", "ср"],
    3: ["четверга", "четверг", "чт"],
    4: ["пятницы", "пятницу", "пятница", "пт"],
    5: ["субботы", "субботу", "суббота", "сб"],
    6: ["воскресенья", "воскресенье", "вс"],
}
_WD_LOOKUP = {form: idx for idx, forms in _WD_FORMS.items() for form in forms}
_WD_ALT = "|".join(sorted(_WD_LOOKUP, key=len, reverse=True))

_MONTHS = {
    "января": 1, "февраля": 2, "марта": 3, "апреля": 4, "мая": 5, "июня": 6,
    "июля": 7, "августа": 8, "сентября": 9, "октября": 10, "ноября": 11, "декабря": 12,
}
_NUM_WORDS = {
    "один": 1, "одну": 1, "одна": 1, "пару": 2, "пара": 2, "два": 2, "две": 2,
    "три": 3, "четыре": 4, "пять": 5, "несколько": 3, "десять": 10,
}


@dataclass
class Parsed:
    dt: datetime
    repeat: str
    text: str


def _cut(s: str, m: re.Match) -> str:
    return (s[: m.start()] + " " + s[m.end():]).strip()


def _clean_text(s: str) -> str:
    s = re.sub(
        r"^\s*(?:пожалуйста[,\s]+)?(?:напомни(?:ть)?|напоминай|поставь\s+напоминание)\s*(?:мне\s+)?"
        r"(?:о\s+том[,\s]+)?(?:что[,\s]+)?(?:чтобы\s+)?(?:про\s+)?",
        "",
        s,
        flags=re.IGNORECASE,
    )
    s = re.sub(r"\s+", " ", s)
    prev = None
    while prev != s:
        prev = s
        s = re.sub(r"^(?:в|во|на|к|и|а|что|чтобы|через)\s+", "", s.strip(" ,;:-—"), flags=re.IGNORECASE)
        s = re.sub(r"\s+(?:в|во|на|к|и|а|через)$", "", s.strip(" ,;:-—"), flags=re.IGNORECASE)
    return s.strip(" ,;:-—")


def extract_repeat(s: str) -> tuple[str, str, int | None, int | None]:
    """-> (repeat, cleaned_text, weekday_for_weekly, default_hour)"""
    low = s
    m = re.search(r"\bкаждые\s+(\d+)\s*(мин\w*|час\w*|ч)\b", low, re.IGNORECASE)
    if m:
        n = int(m.group(1))
        mult = 1 if m.group(2).lower().startswith("мин") else 60
        return f"every:{max(1, n * mult)}", _cut(low, m), None, None
    m = re.search(r"\bкаждые\s+полчаса\b", low, re.IGNORECASE)
    if m:
        return "every:30", _cut(low, m), None, None
    m = re.search(r"\bкаждый\s+час\b", low, re.IGNORECASE)
    if m:
        return "every:60", _cut(low, m), None, None
    m = re.search(r"\bкаждое\s+утро\b", low, re.IGNORECASE)
    if m:
        return "daily", _cut(low, m), None, 9
    m = re.search(r"\bкаждый\s+вечер\b", low, re.IGNORECASE)
    if m:
        return "daily", _cut(low, m), None, 19
    m = re.search(r"\b(?:каждый\s+день|ежедневно)\b", low, re.IGNORECASE)
    if m:
        return "daily", _cut(low, m), None, None
    m = re.search(r"\b(?:по\s+будням|в\s+будни|каждый\s+будн\w+\s+день)\b", low, re.IGNORECASE)
    if m:
        return "weekdays", _cut(low, m), None, None
    m = re.search(rf"\bкажд(?:ый|ую|ое)\s+({_WD_ALT})\b", low, re.IGNORECASE)
    if m:
        return "weekly", _cut(low, m), _WD_LOOKUP[m.group(1).lower()], None
    m = re.search(r"\b(?:еженедельно|каждую\s+неделю)\b", low, re.IGNORECASE)
    if m:
        return "weekly", _cut(low, m), None, None
    m = re.search(r"\b(?:ежемесячно|каждый\s+месяц)\b", low, re.IGNORECASE)
    if m:
        return "monthly", _cut(low, m), None, None
    return "none", s, None, None


def _num(tok: str) -> int | None:
    tok = tok.lower()
    if tok.isdigit():
        return int(tok)
    return _NUM_WORDS.get(tok)


def parse_reminder(raw: str, tz: ZoneInfo, now: datetime | None = None) -> Parsed | None:
    now = (now or datetime.now(tz)).astimezone(tz)
    s = " ".join((raw or "").split())
    if not s:
        return None

    repeat, s, rep_weekday, rep_default_hour = extract_repeat(s)

    rel_delta: timedelta | None = None
    rel_days = 0
    rel_months = 0
    base_date = None
    hour = minute = None
    daypart_hour: int | None = None

    # --- relative: "через 2 часа", "через полчаса", "через неделю"
    m = re.search(r"\bчерез\s+(полчаса|час|минуту|день|неделю|месяц)\b", s, re.IGNORECASE)
    if m:
        w = m.group(1).lower()
        if w == "полчаса":
            rel_delta = timedelta(minutes=30)
        elif w == "час":
            rel_delta = timedelta(hours=1)
        elif w == "минуту":
            rel_delta = timedelta(minutes=1)
        elif w == "день":
            rel_days = 1
        elif w == "неделю":
            rel_days = 7
        else:
            rel_months = 1
        s = _cut(s, m)
    else:
        m = re.search(
            r"\bчерез\s+(\d+|пару|пара|несколько|один|одну|одна|два|две|три|четыре|пять|десять)\s*"
            r"(мин\w*|час\w*|ч|дн\w*|день|недел\w*|нед|месяц\w*)\b",
            s,
            re.IGNORECASE,
        )
        if m:
            n = _num(m.group(1)) or 1
            unit = m.group(2).lower()
            if unit.startswith("мин"):
                rel_delta = timedelta(minutes=n)
            elif unit.startswith("час") or unit == "ч":
                rel_delta = timedelta(hours=n)
            elif unit.startswith(("дн", "ден")):
                rel_days = n
            elif unit.startswith("нед"):
                rel_days = 7 * n
            else:
                rel_months = n
            s = _cut(s, m)

    # --- day words
    m = re.search(r"\b(сегодня|завтра|послезавтра|после\s+завтра)\b", s, re.IGNORECASE)
    if m:
        w = m.group(1).lower().replace(" ", "")
        off = {"сегодня": 0, "завтра": 1, "послезавтра": 2}[w]
        base_date = (now + timedelta(days=off)).date()
        s = _cut(s, m)

    # --- explicit dates
    if base_date is None:
        m = re.search(
            r"\b(\d{1,2})\s+(" + "|".join(_MONTHS) + r")(?:\s+(\d{4}))?\b", s, re.IGNORECASE
        )
        if m:
            day, mon = int(m.group(1)), _MONTHS[m.group(2).lower()]
            year = int(m.group(3)) if m.group(3) else now.year
            try:
                d = datetime(year, mon, day, tzinfo=tz).date()
            except ValueError:
                return None
            if not m.group(3) and d < now.date():
                d = datetime(year + 1, mon, day, tzinfo=tz).date()
            base_date = d
            s = _cut(s, m)
    if base_date is None:
        m = re.search(r"(?<!\bв\s)(?<![:\d])\b(\d{1,2})[./](\d{1,2})(?:[./](\d{2,4}))?\b(?![:\d])", s)
        if m and 1 <= int(m.group(1)) <= 31 and 1 <= int(m.group(2)) <= 12:
            day, mon = int(m.group(1)), int(m.group(2))
            year = now.year
            if m.group(3):
                year = int(m.group(3))
                year += 2000 if year < 100 else 0
            try:
                d = datetime(year, mon, day, tzinfo=tz).date()
            except ValueError:
                return None
            if not m.group(3) and d < now.date():
                d = datetime(year + 1, mon, day, tzinfo=tz).date()
            base_date = d
            s = _cut(s, m)
    if base_date is None:
        m = re.search(r"\b(?:(?:в|на|к)\s+)?(\d{1,2})\s+числа\b", s, re.IGNORECASE)
        if m and 1 <= int(m.group(1)) <= 31:
            day = int(m.group(1))
            y, mo = now.year, now.month
            for _ in range(14):
                last = calendar.monthrange(y, mo)[1]
                if day <= last:
                    cand = datetime(y, mo, day, tzinfo=tz).date()
                    if cand >= now.date():
                        base_date = cand
                        break
                mo += 1
                if mo > 12:
                    mo, y = 1, y + 1
            s = _cut(s, m)

    # --- weekday ("в пятницу")
    wd_target = rep_weekday
    if base_date is None and wd_target is None:
        m = re.search(rf"\b(?:в|во|на|к)\s+({_WD_ALT})\b", s, re.IGNORECASE)
        if m:
            wd_target = _WD_LOOKUP[m.group(1).lower()]
            s = _cut(s, m)

    # --- time of day
    m = re.search(r"\b(?:в|к|около)?\s*(\d{1,2})[:.](\d{2})\s*(утра|дня|вечера|ночи)?(?!\d)", s, re.IGNORECASE)
    if m and int(m.group(1)) <= 23 and int(m.group(2)) <= 59:
        hour, minute = int(m.group(1)), int(m.group(2))
        part = (m.group(3) or "").lower()
        s = _cut(s, m)
    else:
        part = ""
        m = re.search(
            r"\b(?:в|к|около)\s+(\d{1,2})\s*(?:час(?:а|ов)?\b|ч\b)?\s*(утра|дня|вечера|ночи)?(?![\d:.])",
            s,
            re.IGNORECASE,
        )
        if m and int(m.group(1)) <= 24 and not re.match(
            r"\s*(?:раз|минут|мин|сек|штук|числа)", s[m.end():], re.IGNORECASE
        ):
            hour, minute = int(m.group(1)) % 24, 0
            part = (m.group(2) or "").lower()
            s = _cut(s, m)
    if hour is not None:
        if part in ("вечера", "дня") and hour < 12:
            hour += 12
        elif part == "ночи" and hour == 12:
            hour = 0
        elif part == "утра" and hour == 12:
            hour = 0
    else:
        m = re.search(r"\bв\s+полдень\b", s, re.IGNORECASE)
        if m:
            hour, minute = 12, 0
            s = _cut(s, m)
        else:
            m = re.search(r"\bв\s+полночь\b", s, re.IGNORECASE)
            if m:
                hour, minute = 0, 0
                if base_date is None:
                    base_date = (now + timedelta(days=1)).date()
                s = _cut(s, m)
            else:
                m = re.search(r"\b(?:с\s+утра|утром|днём|днем|вечером|ночью)\b", s, re.IGNORECASE)
                if m:
                    daypart_hour = {"утром": 9, "с утра": 9, "днём": 13, "днем": 13,
                                    "вечером": 19, "ночью": 23}[re.sub(r"\s+", " ", m.group(0).lower())]
                    s = _cut(s, m)

    text = _clean_text(s)

    # --- compose
    explicit_time = hour is not None
    if not explicit_time:
        if daypart_hour is not None:
            hour, minute = daypart_hour, 0
        elif rep_default_hour is not None:
            hour, minute = rep_default_hour, 0
        else:
            hour, minute = DEFAULT_HOUR, 0

    if rel_delta is not None:
        dt = now + rel_delta
        return Parsed(dt.replace(second=0, microsecond=0), repeat, text)

    if rel_days or rel_months:
        d = (now + timedelta(days=rel_days)).date()
        if rel_months:
            y, mo = now.year, now.month + rel_months
            y += (mo - 1) // 12
            mo = (mo - 1) % 12 + 1
            d = datetime(y, mo, min(now.day, calendar.monthrange(y, mo)[1]), tzinfo=tz).date()
        return Parsed(datetime(d.year, d.month, d.day, hour, minute, tzinfo=tz), repeat, text)

    if base_date is None and wd_target is not None:
        delta = (wd_target - now.weekday()) % 7
        cand = datetime.combine((now + timedelta(days=delta)).date(), datetime.min.time(), tz).replace(
            hour=hour, minute=minute
        )
        if delta == 0 and cand <= now:
            cand += timedelta(days=7)
        return Parsed(cand, repeat, text)

    if base_date is None:
        if not explicit_time and daypart_hour is None and rep_default_hour is None:
            if repeat == "none":
                return None  # nothing time-like at all
        cand = datetime.combine(now.date(), datetime.min.time(), tz).replace(hour=hour, minute=minute)
        if cand <= now + timedelta(seconds=30):
            cand += timedelta(days=1)
        return Parsed(cand, repeat, text)

    dt = datetime.combine(base_date, datetime.min.time(), tz).replace(hour=hour, minute=minute)
    if not explicit_time and daypart_hour is None and base_date == now.date() and dt <= now:
        return None  # "сегодня" without a usable time
    return Parsed(dt, repeat, text)


def next_due(repeat: str, prev: datetime, now: datetime) -> datetime | None:
    """Next occurrence strictly after `now`, anchored on the previous due time."""
    if not repeat or repeat == "none":
        return None
    tz = prev.tzinfo or now.tzinfo
    cur = prev.astimezone(tz)
    now = now.astimezone(tz)
    if repeat.startswith("every:"):
        minutes = max(1, int(repeat.split(":", 1)[1]))
        step = timedelta(minutes=minutes)
        if cur <= now:
            k = int((now - cur) / step) + 1
            cur = cur + step * k
        return cur
    for _ in range(800):
        if repeat == "daily":
            cur += timedelta(days=1)
        elif repeat == "weekdays":
            cur += timedelta(days=1)
            while cur.weekday() >= 5:
                cur += timedelta(days=1)
        elif repeat == "weekly":
            cur += timedelta(days=7)
        elif repeat == "monthly":
            y, mo = cur.year, cur.month + 1
            if mo > 12:
                mo, y = 1, y + 1
            cur = cur.replace(year=y, month=mo, day=min(cur.day, calendar.monthrange(y, mo)[1]))
        else:
            return None
        if cur > now:
            return cur
    return None


def repeat_label(repeat: str) -> str:
    if repeat == "daily":
        return "каждый день"
    if repeat == "weekdays":
        return "по будням"
    if repeat == "weekly":
        return "каждую неделю"
    if repeat == "monthly":
        return "каждый месяц"
    if repeat.startswith("every:"):
        n = int(repeat.split(":", 1)[1])
        if n % 60 == 0:
            return f"каждые {n // 60} ч"
        return f"каждые {n} мин"
    return ""


def fmt_when(ts: float, tz: ZoneInfo, now: datetime | None = None) -> str:
    now = (now or datetime.now(tz)).astimezone(tz)
    dt = datetime.fromtimestamp(ts, tz)
    days = (dt.date() - now.date()).days
    hhmm = dt.strftime("%H:%M")
    if days == 0:
        return f"сегодня в {hhmm}"
    if days == 1:
        return f"завтра в {hhmm}"
    if days == 2:
        return f"послезавтра в {hhmm}"
    return f"{WD_NAMES[dt.weekday()]} {dt.strftime('%d.%m')} в {hhmm}"


def parse_iso_local(s: str, tz: ZoneInfo) -> datetime | None:
    """'2026-10-17 10:00' / '2026-10-17T10:00' (+ optional tz offset) -> aware datetime."""
    s = (s or "").strip().replace("T", " ")
    for fmt in ("%Y-%m-%d %H:%M", "%Y-%m-%d %H:%M:%S"):
        try:
            return datetime.strptime(s[:19], fmt).replace(tzinfo=tz)
        except ValueError:
            continue
    return None
