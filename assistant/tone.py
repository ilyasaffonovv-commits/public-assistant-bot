"""Adapts the bot to the person: «ты» or «вы», short or detailed answers.

Two sources, the second one wins: what the person's own messages show (counted quietly, no questions asked),
and what they said outright ("обращайся на вы", "пиши короче") which the model records with the [[style]] action.
Nothing is stored except a few counters and the two choices; /forgetme and "забыть всё" wipe them.
"""

from __future__ import annotations

import re

from assistant.db import Database

FORMAL_RX = re.compile(
    r"(?<!\w)(?:вы|вас|вам|вами|ваш\w*|здравствуйте|добрый\s+(?:день|вечер)|доброе\s+утро|будьте\s+добры|"
    r"не\s+могли\s+бы|подскажите|скажите|помогите)(?!\w)", re.IGNORECASE)
CASUAL_RX = re.compile(
    r"(?<!\w)(?:ты|тебя|тебе|тобой|твой|твоя|твои|твоё|привет|прив|хай|здарова|здорово|дарова|чё|че|щас|спс|плиз|пжлст|"
    r"подскажи|скажи|помоги|кинь|глянь|давай)(?!\w)", re.IGNORECASE)

MIN_SIGNALS = 2      # formal/casual markers needed before the bot switches on its own
MIN_MESSAGES = 5     # messages needed before the length habit means anything
SHORT_AVG = 45       # average characters per message of someone who writes in short bursts
LONG_AVG = 220       # ... and of someone who writes whole paragraphs
EMA = 0.3

YOU = ("ты", "вы")
LENGTHS = ("short", "long")


def observe(db: Database, uid: int, text: str) -> None:
    """Count what one message shows about the person's way of writing."""
    text = (text or "").strip()
    if not text or text.startswith("/"):
        return
    st = db.style_get(uid)
    st["formal"] = int(st.get("formal", 0)) + len(FORMAL_RX.findall(text))
    st["casual"] = int(st.get("casual", 0)) + len(CASUAL_RX.findall(text))
    n = int(st.get("n", 0))
    avg = float(st.get("avg", 0.0))
    st["avg"] = round(len(text) if n == 0 else avg + EMA * (len(text) - avg), 1)
    st["n"] = n + 1
    db.style_set(uid, st)


def set_explicit(db: Database, uid: int, you: str | None = None, length: str | None = None) -> list[str]:
    """What the person asked for in words. 'auto' (or anything else) hands the choice back to the counters."""
    st = db.style_get(uid)
    said: list[str] = []
    if you is not None:
        you = you.strip().lower()
        if you in YOU:
            st["you"] = you
            said.append(f"буду обращаться на «{you}»")
        else:
            st.pop("you", None)
            said.append("обращение подстрою под тебя сама")
    if length is not None:
        length = length.strip().lower()
        if length in LENGTHS:
            st["len"] = length
            said.append("буду отвечать коротко" if length == "short" else "буду отвечать подробно")
        else:
            st.pop("len", None)
            said.append("длину ответов подстрою сама")
    db.style_set(uid, st)
    return said


def address(st: dict) -> str | None:
    """'ты' / 'вы' / None (no preference known: keep the default)."""
    if st.get("you") in YOU:
        return st["you"]
    formal, casual = int(st.get("formal", 0)), int(st.get("casual", 0))
    if formal >= MIN_SIGNALS and formal > casual:
        return "вы"
    if casual >= MIN_SIGNALS and casual > formal:
        return "ты"
    return None


def length(st: dict) -> str | None:
    """'short' / 'long' / None."""
    if st.get("len") in LENGTHS:
        return st["len"]
    if int(st.get("n", 0)) < MIN_MESSAGES:
        return None
    avg = float(st.get("avg", 0.0))
    if avg <= SHORT_AVG:
        return "short"
    if avg >= LONG_AVG:
        return "long"
    return None


def context(db: Database, uid: int) -> str | None:
    """One line for the prompt, or None while the person's style is still unknown."""
    st = db.style_get(uid)
    parts = []
    if (a := address(st)) == "вы":
        parts.append("обращайся к нему на «вы», вежливо и без панибратства")
    elif a == "ты":
        parts.append("обращайся к нему на «ты», просто и по-дружески")
    if (n := length(st)) == "short":
        parts.append("отвечай коротко: 1–3 предложения, без лишних вступлений и списков")
    elif n == "long":
        parts.append("отвечай подробно и обстоятельно, с пояснениями и примерами")
    return ("Как общаться с этим человеком: " + "; ".join(parts) + ".") if parts else None
