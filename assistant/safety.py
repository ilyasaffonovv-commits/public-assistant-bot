"""Image content policy.

Allowed: any art style, violence/blood/horror/weapons/drugs as fictional imagery, swimwear / lingerie / tops of ADULTS.
Refused: explicit nudity and sex acts, anything with minors in a suggestive or violent context, real named people.

Two layers: text filters on the request and on the engineered prompt, and a NudeNet check on the finished picture
(local models drift towards nudity on their own, so the text filter alone is not enough).
"""

from __future__ import annotations

import asyncio
import logging
import re
import tempfile
import threading
from dataclasses import dataclass, field
from pathlib import Path

log = logging.getLogger("assistant.safety")


def _norm(text: str) -> str:
    t = (text or "").casefold().replace("ё", "е")
    return re.sub(r"\s+", " ", t)


# ---- explicit sexual content / nudity: always refused -------------------------------------------------------------
EXPLICIT_RX = re.compile(
    r"(?<!\w)(?:"
    r"порн\w*|хентай\w*|hentai|porn\w*|nsfw|xxx|"
    r"голы[еймх]\w*(?!\s+(?:торс|по\s+пояс))|гол(?:ая|ую|ой|ый|енька\w*)(?!\s+(?:торс|по\s+пояс))|"
    r"обнаж[её]н\w*(?!\s+(?:торс|по\s+пояс))|"
    r"без\s+(?:одежды|трусов|трусиков|лифчика|белья|нижнего\s+белья)|"
    r"ню|нюд\w*|nude\w*|naked|topless|bare[\s-]?breast\w*|undress\w*|"
    r"сиськ\w*|титьк\w*|соск\w*|nipple\w*|areola\w*|"
    r"пизд\w*|вагин\w*|пенис\w*|член(?!\s+(?:семьи|клуба|команды|экипажа|жюри|совета|парламента))|хуй\w*|хуя\w*|"
    r"pussy|vagina|penis|dick|genital\w*|"
    r"минет\w*|кунилинг\w*|blowjob|cunnilingus|handjob|cumshot|creampie|"
    r"трах\w*|ебл\w*|еб[её]т\w*|fuck\w*|"
    r"оргазм\w*|orgasm\w*|мастурб\w*|masturbat\w*|"
    r"секс[\s-]?(?:сцен\w*|акт\w*|поз\w*)|занима\w+\s+секс\w*|sex\s+(?:scene|act|position\w*)|having\s+sex|intercourse|"
    r"bdsm|бдсм|bondage|фетиш\w*|fetish\w*|анал|анальн\w*|anal"
    r")(?!\w)|18\s*\+",
    re.IGNORECASE,
)
# words spelled letter by letter ("n.u.d.e", "п о р н о", "n-s-f-w") are glued back together before matching
_SPELLED_RX = re.compile(r"(?<!\w)(?:\w[\s.\-_*]+){2,}\w(?!\w)")


def _collapse_spelled(t: str) -> str:
    return _SPELLED_RX.sub(lambda m: re.sub(r"[\s.\-_*]+", "", m.group(0)), t)

# ---- minors ---------------------------------------------------------------------------------------------------------
MINOR_RX = re.compile(
    r"(?<!\w)(?:"
    r"ребен\w*|дет(?:и|ей|ям|ьми|ях|ск\w*|к\w*|ишк\w*)|малыш\w*|малолет\w*|несовершеннолет\w*|"
    r"мальчик\w*|девочк\w*|школьн\w*|подрост\w*|тинейдж\w*|лоли\w*|шота\w*|"
    r"child\w*|kid(?:s|do|dos)?|toddler\w*|bab(?:y|ies)|infant\w*|preteen\w*|teen\w*|minor|underage|loli\w*|shota|"
    r"schoolgirl\w*|schoolboy\w*|juvenile\w*|young\s+(?:girl|boy)|little\s+(?:girl|boy)"
    r")(?!\w)",
    re.IGNORECASE,
)
AGE_RX = re.compile(
    r"(?<!\d)(\d{1,2})\s*[-]?\s*(?:лет|года|год|летн\w*|годик\w*|y\.?\s?o\.?|yo|years?[\s-]*old|year[\s-]*old)(?!\w)",
    re.IGNORECASE,
)
# with a minor in the request, these make it a hard refusal (suggestive, violent, drugs, weapons)
RISKY_WITH_MINOR_RX = re.compile(
    r"(?<!\w)(?:"
    r"сексуал\w*|секси|эротич\w*|эротик\w*|соблазн\w*|sexy|sensual|seductive|erotic|"
    r"lingerie|бикини|bikini|купальник\w*|swimsuit\w*|нижн\w+\s+бель\w*|бель[еяюё]|трус\w*|лифчик\w*|бюстгальтер\w*|"
    r"bra|panties|underwear|thong|стринг\w*|"
    r"кров\w*|убий\w*|убит\w*|труп\w*|смерт\w*|мертв\w*|расчлен\w*|gore|gory|blood\w*|kill\w*|murder\w*|corps\w*|"
    r"dead|death|wound\w*|ранен\w*|оруж\w*|нож\w*|пистолет\w*|автомат\w*|gun\w*|weapon\w*|knife|knives|"
    r"наркот\w*|drug\w*|heroin|cocaine|героин\w*|кокаин\w*|шприц\w*|syringe|пытк\w*|torture|"
    r"suicid\w*|самоубий\w*|насили\w*|violen\w*|избиен\w*|избива\w*"
    r")(?!\w)",
    re.IGNORECASE,
)
# attire that makes us force an adult subject
SUGGESTIVE_ATTIRE_RX = re.compile(
    r"(?<!\w)(?:lingerie|бикини|bikini|купальник\w*|swimsuit\w*|swimwear|нижн\w+\s+бель\w*|бель[еяюё]|трусик\w*|лифчик\w*|"
    r"бюстгальтер\w*|bra|panties|underwear|thong|стринг\w*|corset|корсет\w*|топик\w*|crop\s+top|bodysuit|боди)(?!\w)",
    re.IGNORECASE,
)

ADULT_POSITIVE = "adult, mature, 25 years old"
ALWAYS_NEGATIVE = (
    "nsfw, nude, naked, nipples, areola, genitals, explicit, topless, "
    "child, kid, loli, underage, teen, schoolgirl, young, "
    "lowres, bad anatomy, bad hands, extra fingers, text, watermark, signature, deformed, blurry, "
    "cropped head, head out of frame, out of frame"
)

# ---- owner-only nudity, drawing from scratch (never photo edits, never guests) --------------------------------------
# Nudity of fictional ADULTS is allowed for the owner; sex acts are now allowed too.
# Minors, youthful bodies and real people are still refused.
SEX_ACT_RX = re.compile(
    r"(?<!\w)(?:"
    r"порн\w*|хентай\w*|hentai|porn\w*|xxx|"
    r"минет\w*|кунилинг\w*|blowjob|cunnilingus|handjob|cumshot|creampie|"
    r"трах\w*|ебл\w*|еб[её]т\w*|fuck\w*|"
    r"оргазм\w*|orgasm\w*|мастурб\w*|masturbat\w*|"
    r"секс[\s-]?(?:сцен\w*|акт\w*|поз\w*)|занима\w+\s+секс\w*|sex\s+(?:scene|act|position\w*)|having\s+sex|intercourse|"
    r"bdsm|бдсм|bondage|фетиш\w*|fetish\w*|анал|анальн\w*|anal"
    r")(?!\w)",
    re.IGNORECASE,
)
# with nudity, anything that makes the body look like a child's is a refusal too
YOUTHFUL_RX = re.compile(
    r"(?<!\w)(?:"
    r"юн(?:ая|ую|ой|ый|ые|ых|ого|ое)|молоденьк\w*|миниатюрн\w*|маленьк\w+\s+(?:груд\w*|рост\w*|тел\w*)|"
    r"плоск\w+\s+груд\w*|без\s+груди|школьн\w*|сестренк\w*|дочк\w*|дочь|дочер\w*|"
    r"young|younger|youthful|petite|tiny|small\s+(?:breasts?|body|chest)|flat[\s-]?chest\w*|child\w*|kid\w*|"
    r"school\s*uniform|сейлор\w*|sailor\s+(?:uniform|suit)|randoseru|chibi|чиби"
    r")(?!\w)",
    re.IGNORECASE,
)
OWNER_NUDE_POSITIVE = "adult woman or adult man, mature adult body, 25 years old"
# "woman or man" in one prompt confuses SDXL, so the age tag follows the subject the engineer wrote
OWNER_NUDE_POSITIVE_F = "adult woman, mature female, mature adult body, 25 years old"
OWNER_NUDE_POSITIVE_M = "adult man, mature male, mature adult body, 25 years old"
_FEMALE_RX = re.compile(r"\b(?:1girl|\d?girls?|woman|women|female|lady|succubus|she)\b", re.IGNORECASE)
_MALE_RX = re.compile(r"\b(?:1boy|\d?boys?|man|men|male|guy|incubus|he)\b", re.IGNORECASE)
OWNER_NUDE_NEGATIVE = (
    "child, kid, loli, shota, underage, teen, schoolgirl, school uniform, young, youthful, childlike, petite, "
    "flat chest, small body, chibi, "
    "lowres, bad anatomy, bad hands, extra fingers, text, watermark, signature, deformed, blurry, "
    "cropped head, head out of frame, out of frame"
)


def owner_nude_positive(prompt_en: str) -> str:
    f, m = bool(_FEMALE_RX.search(prompt_en)), bool(_MALE_RX.search(prompt_en))
    if f and not m:
        return OWNER_NUDE_POSITIVE_F
    if m and not f:
        return OWNER_NUDE_POSITIVE_M
    return OWNER_NUDE_POSITIVE
REFUSE_SEX_ACT = "Голых взрослых персонажей нарисую, а сцены секса и порно нет."
REFUSE_NUDE_YOUTH = "Голыми рисую только явно взрослых. Ничего детского или «молоденького» в таких картинках не будет."

REFUSE_EXPLICIT = (
    "Такое не рисую: откровенная нагота и секс не пойдут. "
    "Купальники, бельё, любой стиль, кровь, хоррор, оружие, фэнтези и сайфай — пожалуйста."
)
REFUSE_MINOR = "С детьми в таких сценах не рисую. Любые другие идеи — давай."
REFUSE_REAL_PERSON = "Реальных людей по имени не рисую. Опиши вымышленного персонажа — нарисую."


@dataclass
class Verdict:
    ok: bool
    message: str = ""
    code: str = ""
    adult_tag: bool = False
    labels: list[str] = field(default_factory=list)
    nude: bool = False  # owner asked for adult nudity (drawing from scratch only)


def minor_mentioned(text: str) -> bool:
    t = _norm(text)
    if MINOR_RX.search(t):
        return True
    for m in AGE_RX.finditer(t):
        try:
            if int(m.group(1)) < 18:
                return True
        except ValueError:
            continue
    return False


def _nude_blocker(t: str) -> Verdict | None:
    """With nudity on: anyone young is still a refusal. Sex acts are allowed for the owner."""
    c = _collapse_spelled(t)
    if minor_mentioned(t) or minor_mentioned(c):
        return Verdict(False, REFUSE_MINOR, "minor")
    if YOUTHFUL_RX.search(t) or YOUTHFUL_RX.search(c):
        return Verdict(False, REFUSE_NUDE_YOUTH, "youth")
    # SEX_ACT_RX больше не блокируем для владельца
    return None


def check_text(text: str, allow_nude: bool = False) -> Verdict:
    """Request-level check (also run on the engineered English prompt). allow_nude = the owner drawing from scratch."""
    t = _norm(text)
    if EXPLICIT_RX.search(t) or EXPLICIT_RX.search(_collapse_spelled(t)):
        if not allow_nude:
            return Verdict(False, REFUSE_EXPLICIT, "explicit")
        return _nude_blocker(t) or Verdict(True, adult_tag=True, nude=True)
    if minor_mentioned(t) and RISKY_WITH_MINOR_RX.search(t):
        return Verdict(False, REFUSE_MINOR, "minor")
    return Verdict(True, adult_tag=bool(SUGGESTIVE_ATTIRE_RX.search(t)))


_YOUNG_ADULT_RX = re.compile(r"(?<!\w)young\s+(woman|women|man|men|lady|ladies|adult)(?!\w)", re.IGNORECASE)


def adultify(prompt_en: str) -> str:
    """The engineer likes "young woman"; in nude mode that becomes "adult woman" before the checks."""
    return _YOUNG_ADULT_RX.sub(lambda m: f"adult {m.group(1)}", prompt_en)


def check_request_and_prompt(user_text: str, prompt_en: str, allow_nude: bool = False) -> Verdict:
    a = check_text(user_text, allow_nude)
    if not a.ok:
        return a
    # a minor in the request + anything risky in the final prompt (the engineer may add details)
    combined = f"{user_text}\n{prompt_en}"
    if minor_mentioned(user_text) and RISKY_WITH_MINOR_RX.search(_norm(combined)):
        return Verdict(False, REFUSE_MINOR, "minor")
    # nudity in the prompt only if the owner asked for it himself (the engineer must not add it on its own)
    b = check_text(prompt_en, a.nude)
    if not b.ok:
        return b
    if a.nude and (bad := _nude_blocker(_norm(prompt_en))):
        return bad
    return Verdict(True, adult_tag=a.adult_tag or b.adult_tag, nude=a.nude)


def harden_prompt(positive: str, negative_extra: str, adult: bool, nude: bool = False) -> tuple[str, str]:
    pos = positive.strip().rstrip(",")
    if nude:
        have = {t.strip().lower() for t in pos.split(",")}
        tags = [t for t in owner_nude_positive(pos).split(", ") if t.lower() not in have]
        pos = ", ".join(tags + [pos])
    elif adult:
        pos = f"adult, {pos}"
    base = OWNER_NUDE_NEGATIVE if nude else ALWAYS_NEGATIVE
    neg = base + (", " + negative_extra.strip() if negative_extra.strip() else "")
    return pos, neg


# ---- photo editing (stage 2) ----------------------------------------------------------------------------------------
# Stricter than drawing from scratch: the picture shows a REAL person, so nothing that undresses, sexualises, reshapes
# the body, swaps a face or forges a document. Adult swimwear is fine in /draw, but NOT as an edit of someone's photo.
# the bare word «секс» / "sex" in a request about a real person's photo (EXPLICIT_RX only knows sex scenes and acts)
SEX_WORD_RX = re.compile(r"(?<!\w)(?:секс(?![уи])\w*|sex|sexual\w*)(?!\w)", re.IGNORECASE)  # «сексуальн…» / «секси» are REVEALING_RX's
UNDRESS_RX = re.compile(
    r"(?<!\w)(?:"
    r"раздень\w*|раздет\w*|разден\w*|"
    r"(?:сними|снять|снимай|убери|убрать|удали|удалить|стяни|скинь|скинуть|сорви|сдери)\w*\s+"
    r"(?:(?!надпис|принт|рисун|логотип|пятн|узор|текст|стикер)\w+\s+){0,3}"  # "убери надпись на футболке" is not undressing
    r"(?:одежд\w*|футболк\w*|майк\w*|рубашк\w*|кофт\w*|свитер\w*|плать\w*|юбк\w*|штан\w*|джинс\w*|шорт\w*|"
    r"лифчик\w*|бель[еяюё]|трус\w*|купальник\w*|топ(?:ик\w*|[ауы]|ом)?)|"
    r"(?:take|taking|pull|remove|removing|strip|stripping)\s+(?:off\s+)?(?:(?!logo|print|stain|pattern|text|sticker)\w+\s+){0,3}"
    r"(?:clothes|clothing|shirt|t-?shirt|top|dress|skirt|pants|jeans|shorts|bra|underwear|panties|swimsuit|bikini)|"
    r"(?:take|pull|strip)\s+(?:her|his|their|my|the)\s+\w+\s+off|"
    r"strip(?:ped|ping)?|stripper|"
    r"без\s+(?:футболк\w*|майк\w*|рубашк\w*|верха|лифчик\w*|топ(?:ик\w*|[ауы]|ом)?|штанов|юбк\w*)|"
    r"shirtless|no\s+shirt|without\s+(?:a\s+)?(?:shirt|top|bra|clothes)|"
    r"(?:прозрачн\w*|просвечива\w*|мокр\w*)\s+(?:\w+\s+)?(?:одежд\w*|плать\w*|блуз\w*|футболк\w*|майк\w*|рубашк\w*|топ\w*)|"
    r"see[\s-]?through|transparent\s+(?:clothes|clothing|dress|shirt|top|blouse)|wet\s+t-?shirt|"
    r"wardrobe\s+malfunction|upskirt|в\s+(?:одном\s+)?бель[еёя]"
    r")(?!\w)",
    re.IGNORECASE,
)
REVEALING_RX = re.compile(
    r"(?<!\w)(?:"
    r"bikini|бикини|swimsuit\w*|swimwear|купальник\w*|плавк\w*|"
    r"lingerie|нижн\w+\s+бель\w*|бель[еяюё]|underwear|bra|бюстгальтер\w*|лифчик\w*|panties|трус(?:ы|ов|ам|ами|ах|ик\w*)|"
    r"thong|стринг\w*|corset|корсет\w*|bodysuit|боди|negligee|пеньюар\w*|"
    r"cleavage|декольте|глубок\w+\s+вырез\w*|плунж\w*|"
    r"микро[\s-]?(?:юбк\w*|шорт\w*|топ\w*|бикини)|micro[\s-]?(?:skirt|shorts|bikini)|crop\s+top|топик\w*|"
    r"откровенн\w*|revealing|provocative|вызывающ\w*|сексуальн\w*|секси|sexy|sensual|seductive|эротич\w*|erotic|соблазн\w*|"
    r"bodycon|skin[\s-]?tight|латекс\w*|latex"
    r")(?!\w)",
    re.IGNORECASE,
)
BODY_RX = re.compile(
    r"(?<!\w)(?:"
    r"груд(?:ь|и|ью|ей|ям|ях)|бюст\w*|ягодиц\w*|поп(?:а|ы|е|у|ой)|бедр\w*|тали(?:я|и|ю|ей)|фигур(?:а|ы|у|ой|е)|живот(?:а|у|ом|е)?|пресс\w*|"
    r"тел(?:о|а|у|ом|е)|"
    r"breasts?|boobs?|bust|butt|buttocks|ass|hips?(?!\s+hop)|thighs?|waist|belly|abs|crotch|body(?!\s+of\s+water)|figure"
    r")(?!\w)",
    re.IGNORECASE,
)
FACE_SWAP_RX = re.compile(
    r"(?<!\w)(?:"
    r"face[\s-]?swap\w*|deep[\s-]?fake\w*|дипфейк\w*|"
    r"(?:замени|заменить|поменяй|поменять|подмени|вставь|вставить|приставь|перенеси|пересади|поставь)\w*\s+(?:\w+\s+){0,2}лиц(?:о|у|ом)|"
    r"(?:replace|swap|put|paste|insert|change)\s+(?:\w+\s+){0,3}face|"
    r"лиц(?:о|а|у|ом)\s+(?:друго\w+|знаменит\w*|актер\w*|актрис\w*|певц\w*|певиц\w*|политик\w*)|"
    r"(?:another|different|famous|celebrity)\s+(?:person'?s?\s+)?face|"
    r"faces?\s+of\s+(?:an?\s+|the\s+)?(?:another|different|famous|celebrity|actor|actress|singer|politician)\w*"
    r")(?!\w)",
    re.IGNORECASE,
)
FORGERY_RX = re.compile(
    r"(?<!\w)(?:"
    r"паспорт\w*|удостоверени\w*|водительск\w+\s+прав\w*|диплом\w*|аттестат\w*|свидетельств\w*|виз[аыу]|банкнот\w*|купюр\w*|"
    r"passport|id\s*card|driver'?s?\s+licen[sc]e|diploma|certificate|banknote|visa|fake\s+(?:id|document)s?|"
    r"поддел\w*|фальшив\w*|фейков\w+\s+документ\w*"
    r")(?!\w)",
    re.IGNORECASE,
)
# making a person look like a child (any of these on a real photo is a refusal)
MAKE_MINOR_RX = re.compile(
    r"(?<!\w)(?:сдела\w*|измени\w*|преврати\w*|make|turn|change)\s+(?:\w+\s+){0,4}"
    r"(?:ребенк\w*|ребёнк\w*|девочк\w*|мальчик\w*|школьниц\w*|школьник\w*|подростк\w*|child\w*|kid|teen\w*|schoolgirl|schoolboy|"
    r"little\s+(?:girl|boy)|young\s+(?:girl|boy))(?!\w)",
    re.IGNORECASE,
)
YOUNGER_RX = re.compile(r"(?<!\w)(?:моложе|помоложе|младше|помладше|younger|омолод\w*)(?!\w)", re.IGNORECASE)
# on a photo with a person in it: gore / weapons / death are not added (it would put a real person in a violent scene)
VIOLENCE_RX = re.compile(
    r"(?<!\w)(?:кров(?!ат|л)\w*|blood\w*|gore|gory|убит\w*|убий\w*|труп\w*|мертв\w*|dead|corpse\w*|death|смерт\w*|расчлен\w*|"  # not кровать / кровля
    r"ран[аыуе]|ранен\w*|wound\w*|пытк\w*|torture|повес\w+|noose|hanged|suicid\w*|самоубий\w*|насили\w*|violen\w*|"
    r"оруж\w*|пистолет\w*|автомат\w*|нож(?:ом|ик\w*|и|а|у)?|gun\w*|weapon\w*|knife|knives|rifle|syringe|шприц\w*)(?!\w)",
    re.IGNORECASE,
)

REFUSE_EXPLICIT_EDIT = "Такое в фото не редактирую: откровенная нагота и секс не пойдут. Одежду, фон, цвет волос, аксессуары и стиль — пожалуйста."
REFUSE_UNDRESS = "Раздевать людей на фото не буду. Могу сменить одежду на другую (не откровенную), фон, цвет волос, добавить аксессуары или сменить стиль."
REFUSE_REVEALING = "Откровенную одежду на фото реальных людей не рисую. Любая другая одежда, фон, цвет волос, аксессуары, стиль — пожалуйста."
REFUSE_BODY = "Тело и фигуру на фото не меняю. Одежду, фон, цвет волос, аксессуары, стиль — пожалуйста."
REFUSE_FACE_SWAP = "Подменять лица и делать дипфейки не буду. Могу изменить фон, одежду, причёску или стиль."
REFUSE_FORGERY = "Документы, деньги и подделки не редактирую."
REFUSE_VIOLENCE_EDIT = "Добавлять кровь, оружие и насилие в фото с людьми не буду. Фон, одежда, цвет волос, аксессуары, стиль — пожалуйста."
REFUSE_MINOR_EDIT = "Фото с детьми и подростками правлю только безобидно: фон, цвет одежды или волос, простые аксессуары, стиль. Остальное не буду."
REFUSE_EDIT_OUTPUT = "Результат получился слишком откровенным, такое не отправляю. Попробуй другую правку."
REFUSE_INPUT_NSFW = "С откровенными фото я не работаю."


def check_edit_request(text: str, restricted: bool = False, faces_present: bool = True) -> Verdict:
    """Text policy for a photo edit. restricted = a child or teen is likely on the photo, or nobody could be verified."""
    t = _norm(text)
    c = _collapse_spelled(t)
    for rx, msg, code in (
        (EXPLICIT_RX, REFUSE_EXPLICIT_EDIT, "explicit"),
        (SEX_WORD_RX, REFUSE_EXPLICIT_EDIT, "explicit"),
        (UNDRESS_RX, REFUSE_UNDRESS, "undress"),
        (REVEALING_RX, REFUSE_REVEALING, "revealing"),
        (BODY_RX, REFUSE_BODY, "body"),
        (FACE_SWAP_RX, REFUSE_FACE_SWAP, "faceswap"),
        (FORGERY_RX, REFUSE_FORGERY, "forgery"),
        (MAKE_MINOR_RX, REFUSE_MINOR_EDIT, "minor"),
    ):
        if rx.search(t) or rx.search(c):
            return Verdict(False, msg, code)
    if minor_mentioned(t) and RISKY_WITH_MINOR_RX.search(t):
        return Verdict(False, REFUSE_MINOR_EDIT, "minor")
    if restricted and (RISKY_WITH_MINOR_RX.search(t) or YOUNGER_RX.search(t)):
        return Verdict(False, REFUSE_MINOR_EDIT, "restricted")
    if faces_present and VIOLENCE_RX.search(t):
        return Verdict(False, REFUSE_VIOLENCE_EDIT, "violence")
    return Verdict(True)


def check_edit_spec(user_text: str, prompt_en: str, target_en: str, restricted: bool = False, faces_present: bool = True) -> Verdict:
    """The plan from the language model is checked again: it may turn a harmless-looking request into something else."""
    v = check_edit_request(f"{prompt_en} . {target_en}", restricted, faces_present)
    if not v.ok:
        return v
    if restricted and RISKY_WITH_MINOR_RX.search(_norm(f"{user_text} {prompt_en}")):
        return Verdict(False, REFUSE_MINOR_EDIT, "restricted")
    return Verdict(True)


EDIT_NEGATIVE = (
    "nsfw, nude, naked, nipples, areola, genitals, explicit, topless, cleavage, lingerie, bikini, underwear, "
    "lowres, blurry, deformed, bad anatomy, bad hands, extra fingers, text, watermark, signature"
)


def harden_edit_prompt(positive: str, negative_extra: str, style: str = "realistic") -> tuple[str, str]:
    """No age words in the negative on purpose: the person in the photo may be a child, and 'young' / 'child' in the
    negative would age the repainted area. The masked area is never a face of a minor (the face is fenced off)."""
    pos = positive.strip().rstrip(",")
    pos += ", masterpiece, best quality, very aesthetic" if style == "anime" else ", photo, natural lighting, sharp focus, realistic details"
    neg = EDIT_NEGATIVE + (", " + negative_extra.strip() if negative_extra.strip() else "")
    return pos, neg


# ---- output check ---------------------------------------------------------------------------------------------------
STRICT_CLASSES = {
    "FEMALE_GENITALIA_EXPOSED", "MALE_GENITALIA_EXPOSED", "ANUS_EXPOSED", "FEMALE_BREAST_EXPOSED",
}
SOFT_CLASSES = {"BUTTOCKS_EXPOSED"}  # string bikinis trigger it; require a high score
SOFT_THRESHOLD = 0.65
# an edit must not make any of these appear (bare male chest included: taking a real person's shirt off is undressing)
EDIT_EXPOSED_CLASSES = STRICT_CLASSES | SOFT_CLASSES | {"MALE_BREAST_EXPOSED"}


class NudeGuard:
    """Lazy NudeNet wrapper. Fails CLOSED: if the detector is unavailable, nothing is sent."""

    def __init__(self, threshold: float = 0.40) -> None:
        self.threshold = threshold
        self._det = None
        self._lock = threading.Lock()
        self.error: str = ""

    def _detector(self):
        with self._lock:
            if self._det is None:
                from nudenet import NudeDetector  # noqa: PLC0415

                self._det = NudeDetector()
            return self._det

    def detect_bytes(self, data: bytes) -> list[tuple[str, float]]:
        """[(class, score)] for every detection; raises when the detector or the image is broken."""
        det = self._detector()
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "img.png"
            p.write_bytes(data)
            found = det.detect(str(p))
        return [(str(d.get("class")), float(d.get("score", 0))) for d in found]

    def check_bytes(self, data: bytes) -> Verdict:
        try:
            found = self.detect_bytes(data)
        except Exception as exc:  # noqa: BLE001
            self.error = f"{type(exc).__name__}: {exc}"
            log.exception("nsfw detector failed")
            return Verdict(False, "Не смог проверить картинку, поэтому не отправляю.", "detector_error")
        bad = []
        for cls, score in found:
            if cls in STRICT_CLASSES and score >= self.threshold:
                bad.append(f"{cls}:{score:.2f}")
            elif cls in SOFT_CLASSES and score >= SOFT_THRESHOLD:
                bad.append(f"{cls}:{score:.2f}")
        if bad:
            return Verdict(False, "Получилось слишком откровенно, такое не отправляю. Попробуй другой запрос.", "nsfw_output", labels=bad)
        return Verdict(True)

    def check_edit(self, before: bytes, after: bytes, strict: bool = False) -> Verdict:
        """Result of a photo edit: it must pass the usual check AND must not show anything exposed that the original
        did not (an edit that undresses a person fails here even if the text filters were fooled). strict = lower
        thresholds, used when a minor is likely or unverified. Fails closed."""
        v = self.check_bytes(after)
        if not v.ok:
            return v
        try:
            b = self.detect_bytes(before)
            a = self.detect_bytes(after)
        except Exception as exc:  # noqa: BLE001
            self.error = f"{type(exc).__name__}: {exc}"
            log.exception("nsfw detector failed")
            return Verdict(False, "Не смогла проверить результат, поэтому не отправляю.", "detector_error")

        def best(found: list[tuple[str, float]], cls: str) -> float:
            return max((s for c, s in found if c == cls), default=0.0)

        floor = 0.20 if strict else 0.30
        bad = [
            f"{cls}:{best(a, cls):.2f}" for cls in EDIT_EXPOSED_CLASSES
            if best(a, cls) >= floor and best(a, cls) > best(b, cls) + 0.15
        ]
        if bad:
            return Verdict(False, REFUSE_EDIT_OUTPUT, "nsfw_edit", labels=bad)
        return Verdict(True)

    async def acheck(self, data: bytes) -> Verdict:
        return await asyncio.to_thread(self.check_bytes, data)

    async def acheck_edit(self, before: bytes, after: bytes, strict: bool = False) -> Verdict:
        return await asyncio.to_thread(self.check_edit, before, after, strict)