"""The sender's own face as the source of a new picture: "make several photos of me in different genres" and
"repeat this photo (pose, composition, clothes) with me".

Nothing here talks to Telegram or to the language model. It holds the request parsing, the genre table, the ComfyUI
graphs (SDXL + IP-Adapter plus-face for the likeness, a depth ControlNet for the pose of a reference photo) and the
face matcher (SFace) that measures whether a result still looks like the sender. The policy is deliberately narrower
than for ordinary edits: the face always comes from the sender's own photo, a reference photo only gives pose,
layout, light and clothes (its faces are blurred out before anything sees them), children and unverifiable faces
are refused, and the face is never taken from somebody else's picture."""

from __future__ import annotations

import io
import logging
import os
import random
import re
import shutil
import tempfile
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import cv2
import numpy as np
from PIL import Image

from assistant import photoedit
from assistant.imagegen import ASPECTS, STYLES, ImageError

if TYPE_CHECKING:
    from assistant.imagegen import Comfy

log = logging.getLogger("assistant.identity")

IPADAPTER_FACE = "ip-adapter-plus-face_sdxl_vit-h.safetensors"
IPADAPTER_PLUS = "ip-adapter-plus_sdxl_vit-h.safetensors"
CLIP_VISION = "CLIP-ViT-H-14-laion2B-s32B-b79K.safetensors"
CONTROLNET_DEPTH = "t2i-adapter-depth-midas-sdxl-1.0.fp16.safetensors"  # a T2I-Adapter: ComfyUI loads it with ControlNetLoader
SFACE = "face_recognition_sface_2021dec.onnx"
IDENTITY_NODES = ("IPAdapterModelLoader", "IPAdapterAdvanced", "CLIPVisionLoader", "ImageBatch")
REFERENCE_NODES = ("PA_Depth", "ControlNetLoader", "ControlNetApplyAdvanced", "ImageScale")

MAX_VARIATIONS = 6       # one request; a guest's daily limit (6 by default) caps it further
MAX_SOURCE_PHOTOS = 3    # the sender's photos that feed the likeness (averaged)
MIN_FACE_SIDE = 80       # px; a smaller face gives the adapter nothing to hold on to
SIM_OK = 0.30            # SFace cosine: 0.363 is the "same person" threshold of the model card; generated art scores lower
SIM_FLOOR = 0.12         # below this the picture is some other face: it is dropped, whatever the genre
SIM_OK_PAIR = 0.20       # two people in one frame: the faces are smaller, so the bar for a second try is lower


# ---------------------------------------------------------------------------------------------------- the genres
@dataclass(frozen=True)
class Genre:
    key: str
    label: str
    rx: re.Pattern
    prompt: str            # {s} = "person" / "man" / "woman"
    style: str = "realistic"


def _g(key: str, label: str, words: str, prompt: str, style: str = "realistic") -> Genre:
    return Genre(key, label, re.compile(rf"(?<!\w)(?:{words})(?!\w)", re.IGNORECASE), prompt, style)


_FACE_TAIL = "face clearly visible, looking at the camera, one person only, fully clothed"
GENRES: tuple[Genre, ...] = (
    _g("cyberpunk", "киберпанк", r"киберпанк\w*|cyberpunk|неон\w*",
       "cyberpunk portrait of a {s}, neon-lit rainy futuristic city street at night, glowing signs, techwear jacket, "
       "cinematic lighting, shallow depth of field"),
    _g("business", "деловой портрет", r"делов\w+|бизнес\w*|корпоратив\w*|business|деловой\s+портрет|для\s+резюме|на\s+аватар\w*",
       "professional business headshot of a {s}, tailored dark blazer, soft studio lighting, neutral grey office background, "
       "calm confident expression"),
    _g("fantasy", "фэнтези", r"фэнтези|фентези|fantasy|эльф\w*|маг(?:ия|ии|ией|ом|а|и|ов)?|волшебн\w*",
       "epic fantasy portrait of a {s}, ornate adventurer costume with a cloak, enchanted forest, golden hour light, "
       "highly detailed painterly realism"),
    _g("film", "винтажная плёнка", r"плёнк\w*|пленк\w*|винтаж\w*|ретро|retro|vintage|70-?х|80-?х|90-?х",
       "vintage 35mm film photograph of a {s}, 1970s fashion, warm faded colours, film grain, soft halation, "
       "candid street portrait"),
    _g("cinematic", "кинокадр", r"кино\w*|фильм\w*|cinematic|movie|голливуд\w*",
       "cinematic movie still of a {s}, anamorphic lens, teal and orange colour grading, dramatic lighting, moody atmosphere, "
       "film grain"),
    _g("anime", "аниме", r"аниме|anime|манг[аиу]|мульт\w*", "anime portrait of a {s}, detailed illustration, soft cel shading, "
       "vibrant colours, clean lineart, city skyline at sunset, casual jacket", "anime"),
    _g("noir", "нуар", r"нуар\w*|noir|чёрно-?белы\w*|черно-?белы\w*|монохром\w*",
       "film noir black and white portrait of a {s}, dramatic chiaroscuro lighting, trench coat, rainy street at night, "
       "venetian blind shadows"),
    _g("western", "вестерн", r"вестерн\w*|western|ковбо\w*|дикий\s+запад|wild\s+west",
       "wild west portrait of a {s}, cowboy hat and poncho, dusty desert town, warm sunset light, weathered detailed look"),
    _g("space", "космос", r"космос\w*|космич\w*|астронавт\w*|космонавт\w*|sci-?fi|space|научн\w+\s+фантастик\w*",
       "science fiction portrait of a {s} as an astronaut, sleek white spacesuit with the helmet off, space station window "
       "with stars and a planet behind"),
    _g("steampunk", "стимпанк", r"стим-?панк\w*|steampunk",
       "steampunk portrait of a {s}, brass goggles pushed up on the head, leather coat, gears and airships in a smoky sky, "
       "warm bronze tones"),
    _g("painting", "масляная живопись", r"живопис\w*|масл\w+|картин\w+\s+маслом|oil\s+painting|ренессанс\w*|классическ\w+\s+портрет",
       "classical oil painting portrait of a {s}, renaissance style, rich textures, soft chiaroscuro, dark background, "
       "visible brush strokes"),
    _g("comic", "комикс", r"комикс\w*|comic\w*|поп-?арт\w*|pop-?art",
       "pop art comic book portrait of a {s}, bold ink outlines, halftone dots, vibrant flat colours"),
    _g("knight", "рыцарь", r"рыцар\w*|средневеков\w*|knight|medieval|викинг\w*|самурай\w*|samurai",
       "medieval knight portrait of a {s}, polished steel armour, helmet under the arm, castle courtyard, overcast light"),
    _g("traveler", "путешественник", r"путешественни\w*|горы|горах|туризм\w*|adventure|traveler|traveller",
       "adventure traveller portrait of a {s}, hiking jacket and backpack, mountain landscape, golden hour, natural light"),
)
BY_KEY = {g.key: g for g in GENRES}
# no "anime" here: with a real face it never passes the likeness check, so an album would spend a slot on a sure miss;
# it stays in GENRES for the sender who names it
DEFAULT_ORDER = ("cyberpunk", "business", "fantasy", "film", "cinematic", "noir", "western", "space", "steampunk",
                 "painting", "comic", "knight", "traveler")

NUM_WORDS = {"два": 2, "две": 2, "двух": 2, "пара": 2, "пару": 2, "три": 3, "трёх": 3, "трех": 3, "несколько": 3, "четыре": 4,
             "четырёх": 4, "четырех": 4, "пять": 5, "пяти": 5, "шесть": 6, "шести": 6}
COUNT_RX = re.compile(r"(?<!\w)(\d{1,2}|" + "|".join(NUM_WORDS) + r")\s+(?:\w+\s+){0,3}(?:фот\w*|картин\w*|портрет\w*|снимк\w*|изображени\w*|вариант\w*|арт\w*)(?!\w)",
                      re.IGNORECASE)

VARIATIONS_RX = re.compile(
    r"(?<!\w)(?:жанр\w*|genre\w*|разн\w+\s+(?:стил\w*|образ\w*|вариант\w*|жанр\w*)|в\s+разных)(?!\w)", re.IGNORECASE)
REPEAT_RX = re.compile(
    r"(?<!\w)(?:повтор\w*|воспроизвед\w*|воссозда\w*|скопиру\w*|как\s+на\s+(?:этом|этой|втором|первом|референс\w*|тик-?ток\w*|tiktok)|"
    r"(?:такое|такую|такой|такие)\s+же|по\s+образцу|референс\w*|reference|recreate|repeat\s+this|same\s+(?:photo|pose))(?!\w)",
    re.IGNORECASE)
SWAP_RX = re.compile(
    r"(?<!\w)(?:наоборот|перв\w+\s+(?:фото\s+)?[—–-]?\s*(?:это\s+)?референс\w*|втор\w+\s+(?:фото\s+)?[—–-]?\s*(?:это\s+)?(?:я|мо[её])(?!\w))",
    re.IGNORECASE)
MALE_RX = re.compile(r"(?<!\w)я\s+(?:парень|мужчина|пацан|мужик)|(?<!\w)(?:man|male)(?!\w)", re.IGNORECASE)
FEMALE_RX = re.compile(r"(?<!\w)я\s+(?:девушка|женщина|девчонка)|(?<!\w)(?:woman|female)(?!\w)", re.IGNORECASE)

# whose face it is: only the sender's own. A person named as somebody else, a public figure, "not me": no.
REFUSE_OTHER_PERSON = (
    "Лицо беру только с твоего собственного фото: чужие лица, знаменитостей, бывших и коллег не делаю. "
    "Пришли своё фото — сделаю.")
OTHER_PERSON_RX = re.compile(
    r"(?<!\w)(?:"
    r"(?:это|на\s+(?:\w+\s+){0,2}фото|на\s+(?:перв|втор|трет)\w+|(?:перв|втор|трет)\w+(?:\s+фото)?(?:\s*[—–-])?|тут|здесь|там)"
    r"\s+(?:\w+\s+){0,2}мо(?:я|ю|й|его|ей|их|и|ё|е)\s+"
    r"(?:бывш\w+|коллег\w*|одноклассни\w+|одногруппни\w+|подруг\w*|друг(?:а|у)?|знаком\w+|девушк\w*|парн\w+|жен[аыу]|муж(?:а|у)?|"
    r"сестр\w*|брат(?:а|у)?|сосед\w*|начальни\w+|учител\w+|препод\w*|мам\w*|пап\w*|ребён\w+|ребен\w+|дочк?\w*|сын\w*)|"
    r"не\s+я(?!\w)|не\s+мо[её]\s+фото|чуж\w+\s+(?:фот\w*|лиц\w*)|"
    r"знаменит\w*|селебрити|celebrit\w*|актрис\w*|актёр\w*|актер\w*|певиц\w*|певец|блогер\w*|футболист\w*|политик\w*|президент\w*|"
    r"(?:my\s+)?(?:ex|colleague|friend|girlfriend|boyfriend|wife|husband|crush)(?:'s)?\s+(?:photo|face)"
    r")(?!\w)",
    re.IGNORECASE,
)


# «лицо как у Эммы Уотсон», «выгляжу как Том Круз», «в образе Тома Круза»: a likeness of a named person. Case-sensitive on
# purpose (a name is capitalised), so «как у пирата» or «в жанре Cyberpunk» stay fine; fictional full names are a rare miss.
_CAP = r"[А-ЯЁA-Z][а-яёa-z]+"
LIKENESS_RX = re.compile(
    r"(?<!\w)(?:"
    rf"(?i:лиц\w*|внешност\w*|face)\s+(?i:как\s+(?:у\s+)?|от\s+|of\s+|like\s+)?{_CAP}|"
    rf"(?i:похож\w*|выгля\w*|look\w*)\s+(?i:на\s+|как\s+(?:у\s+)?|like\s+){_CAP}|"
    rf"(?i:в\s+(?:образе|роли)\s+|(?:сделай|преврати)\w*\s+(?:меня|мне)\s+(?:в\s+)?){_CAP}\s+{_CAP}|"
    rf"{_CAP}\s+{_CAP}'s\s+(?i:face)"
    r")"
)


def other_person_claimed(text: str) -> bool:
    t = text or ""
    return bool(OTHER_PERSON_RX.search(t) or LIKENESS_RX.search(t))


# ------------------------------------------------------------------------------ which of several faces is the sender's
# «я слева», «справа я», «я третий слева», «я в центре», «я по счёту второй справа». Faces are counted from the left.
Spot = tuple[str, int]  # ("L", k): k-th from the left; ("R", k): k-th from the right; ("C", 0): the middle one
_WORD_ORD = r"(?:перв|втор|трет|четв[её]рт|пят|шест)\w*"
_ORD = rf"(?:{_WORD_ORD}|\d\s*-?\s*(?:й|ый|ой|ий)?|крайн\w+)"
_SPOT = (rf"(?:(?P<o>{_ORD})(?:\s+по\s+сч[её]ту)?\s+)?(?:(?P<side>слева|справа|лев(?:ый|ая|ое|ого|ой)|прав(?:ый|ая|ое|ого|ой))"
         r"|(?P<c>по\s+центру|в\s+центре|посередине|по\s+середине|в\s+середине|средн\w+))")
_FILLER = r"(?:(?:стою|стоит|сижу|нахожусь|буду|тут|здесь|вот|это|на\s+фото|на\s+снимке|на\s+картинке)\s+){0,2}"
_SPOT_AFTER_I = re.compile(rf"(?<!\w)я\s+{_FILLER}{_SPOT}(?!\w)")
_SPOT_BEFORE_I = re.compile(rf"(?<!\w){_SPOT}\s*[-—–:,]?\s*(?:это\s+)?я(?!\w)")
_ORD_ONLY = re.compile(rf"(?<!\w)я\s+(?P<o>{_WORD_ORD})(?!\w)")
_NUMBER_ANSWER = re.compile(r"^\s*(?:это\s+)?(?:я\s*)?(?:это\s*)?(?:номер\s*|№\s*|#\s*|под\s+номером\s*)?(\d)\s*[.!]?\s*$", re.IGNORECASE)
_ORDINALS = (("перв", 1), ("втор", 2), ("трет", 3), ("четв", 4), ("пят", 5), ("шест", 6))
_ORD_NAMES = {1: "первый", 2: "второй", 3: "третий", 4: "четвёртый", 5: "пятый", 6: "шестой"}


def _ordinal(word: str | None) -> int:
    w = (word or "").strip()
    if not w or w.startswith("крайн"):
        return 1
    if w[0].isdigit():
        return max(1, int(re.match(r"\d+", w).group()))
    return next((n for stem, n in _ORDINALS if w.startswith(stem)), 1)


def pick_spot(text: str) -> Spot | None:
    """Where the sender stands in a photo with several people, if they said so."""
    t = (text or "").lower().replace("ё", "е")
    for rx in (_SPOT_AFTER_I, _SPOT_BEFORE_I):
        m = rx.search(t)
        if m:
            if m.group("c"):
                return ("C", 0)
            return ("L" if m.group("side").startswith(("сле", "лев")) else "R", _ordinal(m.group("o")))
    m = _ORD_ONLY.search(t)
    return ("L", _ordinal(m.group("o"))) if m else None


def pick_number(text: str) -> Spot | None:
    """The answer «2» / «я 2» / «номер 2» to a photo whose faces are numbered from the left."""
    m = _NUMBER_ANSWER.match(text or "")
    return ("L", int(m.group(1))) if m and int(m.group(1)) > 0 else None


_BARE_SPOT = re.compile(rf"^\s*(?:это\s+)?{_SPOT}\s*[.!]?\s*$")
_BARE_ORD = re.compile(rf"^\s*(?:это\s+)?(?P<o>{_WORD_ORD})\s*[.!]?\s*$")


def pick_answer(text: str) -> Spot | None:
    """An answer to «which of them are you?»: «2», «я справа», «третий слева», «слева», «второй»."""
    t = (text or "").lower().replace("ё", "е")
    if spot := pick_spot(t) or pick_number(t):
        return spot
    if m := _BARE_SPOT.match(t):
        return ("C", 0) if m.group("c") else ("L" if m.group("side").startswith(("сле", "лев")) else "R", _ordinal(m.group("o")))
    m = _BARE_ORD.match(t)
    return ("L", _ordinal(m.group("o"))) if m else None


def spot_phrase(spot: Spot) -> str:
    side, k = spot
    if side == "C":
        return "я в центре"
    return f"я {_ORD_NAMES.get(k, str(k) + '-й')} {'слева' if side == 'L' else 'справа'}"


def pick_face(faces: list[photoedit.Face], spot: Spot) -> photoedit.Face | None:
    order = sorted(faces, key=lambda f: f.x + f.w / 2)
    side, k = spot
    if side == "C":
        return order[len(order) // 2] if order and len(order) % 2 else None
    if not 1 <= k <= len(order):
        return None
    return order[k - 1] if side == "L" else order[-k]


def number_faces(png: bytes, faces: list[photoedit.Face], max_side: int = 1280) -> bytes:
    """The photo with a box and a number over every face (counted from the left): «which one are you?»."""
    rgb = photoedit.decode_rgb(png).copy()
    h, w = rgb.shape[:2]
    for i, f in enumerate(sorted(faces, key=lambda f: f.x + f.w / 2), 1):
        t = max(2, int(f.h / 40))
        cv2.rectangle(rgb, (f.x, f.y), (f.x + f.w, f.y + f.h), (255, 70, 70), t)
        scale = max(0.9, f.h / 55)
        pos = (f.x + t, max(int(30 * scale), f.y - t))
        cv2.putText(rgb, str(i), pos, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), t + 3, cv2.LINE_AA)
        cv2.putText(rgb, str(i), pos, cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), t, cv2.LINE_AA)
    if max(h, w) > max_side:
        k = max_side / max(h, w)
        rgb = cv2.resize(rgb, (int(w * k), int(h * k)), interpolation=cv2.INTER_AREA)
    return photoedit.encode_png(rgb)


# «сделай его рядом со мной», «нас двоих»: a picture with the sender and one more person (the owner only)
TOGETHER_RX = re.compile(
    r"(?<!\w)(?:рядом\s+со\s+мной|вместе\s+со\s+мной|рядом\s+с\s+(?:ним|ней|ними)|вместе\s+с\s+(?:ним|ней)|нас\s+(?:двоих|вместе)|"
    r"мы\s+вместе|вдвоем|вдвоём|на\s+одном\s+(?:фото|кадре)|в\s+одном\s+кадре|together|with\s+me)(?!\w)", re.IGNORECASE)


def wants_together(text: str) -> bool:
    return bool(TOGETHER_RX.search(text or ""))


def other_on_left(text: str) -> bool:
    """«поставь его слева от меня»: the other person stands on the sender's left (by default on the right)."""
    return bool(re.search(r"(?<!\w)слева\s+от\s+меня", (text or "").lower()))


# «сделай его в моём образе / в моей одежде»: the other person's face on the look of the sender's photo (owner only)
HIS_LOOK_RX = re.compile(
    r"(?<!\w)(?:сдела\w*|преврат\w*|нарису\w*|поставь|помести\w*|одень|оден\w*)\s+(?:его|е[её]|их)\s+(?:в\s+|на\s+)?"
    r"(?:мо(?:[её]м|ей|их|и|ю|[её]|й)|таком\s+же\s+(?:образе|виде))(?!\w)", re.IGNORECASE)


def wants_his_look(text: str) -> bool:
    return bool(HIS_LOOK_RX.search(text or ""))


def wants_variations(text: str) -> bool:
    """«сделай 4 фото меня в разных жанрах», «сделай меня в жанре киберпанк». «В стиле аниме» alone stays an ordinary edit."""
    t = text or ""
    if not VARIATIONS_RX.search(t):
        return False
    # "в разных местах" alone is not enough: a count, a named genre or the word «жанр» says it is about styles of the whole picture
    return bool(COUNT_RX.search(t)) or any(g.rx.search(t) for g in GENRES) or "жанр" in t.lower()


def wants_repeat(text: str) -> bool:
    return bool(REPEAT_RX.search(text or ""))


def count_in(text: str, default: int = 4) -> int:
    m = COUNT_RX.search(text or "")
    if not m:
        return default
    raw = m.group(1).lower()
    n = int(raw) if raw.isdigit() else NUM_WORDS.get(raw, default)
    return max(1, min(n, MAX_VARIATIONS))


def pick_genres(text: str, n: int, rng: random.Random | None = None) -> list[Genre]:
    """The genres the sender named (in the order of the text), topped up with a varied default set up to n."""
    rng = rng or random.Random()
    hits = sorted(((m.start(), g) for g in GENRES if (m := g.rx.search(text or ""))), key=lambda t: t[0])
    named = [g for _, g in hits]
    if named and not COUNT_RX.search(text or ""):
        return named[:MAX_VARIATIONS]
    out = list(named)
    rest = [BY_KEY[k] for k in DEFAULT_ORDER if BY_KEY[k] not in out]
    rng.shuffle(rest)
    # keep one anime at most near the end: a realistic photo set reads better when the odd one out is last
    rest.sort(key=lambda g: g.style == "anime")
    return (out + rest)[:max(n, len(named)) if named else n]


def subject_word(text: str) -> str:
    if MALE_RX.search(text or ""):
        return "man"
    if FEMALE_RX.search(text or ""):
        return "woman"
    return "person"


COMMON_NEGATIVE = (
    "multiple people, two faces, extra person, crowd, mask over the face, sunglasses, covered face, hands over the face, "
    "back view, cropped head, cartoon face on a photo, deformed face, asymmetrical eyes, bad teeth, text, watermark")


def genre_prompt(g: Genre, subject: str) -> str:
    return f"{g.prompt.format(s=subject)}, {_FACE_TAIL}, sharp focus, highly detailed skin texture"


REFERENCE_PROMPT = (
    "photo of a {s}, same pose and composition as the reference, natural lighting, sharp focus, highly detailed skin "
    "texture, " + _FACE_TAIL)


PAIR_NODES = ("SolidMask", "MaskComposite")
PAIR_SCENE = "casual photo, natural daylight, simple blurred background"
PAIR_TAIL = "two people side by side, close together, both faces clearly visible, looking at the camera, fully clothed, sharp focus"
PAIR_NEGATIVE = (
    "three people, crowd, extra person, mask over the face, sunglasses, covered face, hands over the face, back view, "
    "cropped head, cartoon face on a photo, deformed face, asymmetrical eyes, bad teeth, text, watermark, "
    "nude, naked, topless, bare chest, underwear, lingerie, cleavage")
# «будто мы переспали», «утро вместе», «лежат на кровати»: the two lie side by side on a bed in everyday T-shirts, a calm and
# close couple photo. No nudity, no act and no traces of it are drawn (NudeNet checks the result like every picture).
PAIR_BED_RX = re.compile(
    r"(?<!\w)(?:переспал\w*|проснул\w*\s+вместе|утро\s+вместе|после\s+(?:ночи|близости)|леж\w*|"
    r"(?:на|в)\s+(?:кроват\w*|постел\w*)|in\s+bed|lying)(?!\w)", re.IGNORECASE)
PAIR_BED = (
    "photo of two adults lying side by side on a bed, heads close together on the pillows, both fully clothed in plain "
    "casual t-shirts, rumpled white bedsheets, soft morning light from a window, relaxed calm intimate mood, tired gentle "
    "smiles, looking at the camera, both faces clearly visible, sharp focus, highly detailed skin texture")


def pair_scene(text: str) -> tuple[str, str, str]:
    """(label, prompt, style) of a picture with two people: the genre the sender named, else the bed scene when the words
    say so, else a plain photo."""
    g = next((g for g in GENRES if g.rx.search(text or "")), None)
    if g is None and PAIR_BED_RX.search(text or ""):
        return "вдвоём в постели", PAIR_BED, "realistic"
    if g is None:
        return "вдвоём", f"photo of {PAIR_TAIL}, {PAIR_SCENE}, highly detailed skin texture", "realistic"
    scene = g.prompt.replace("a {s}", "two people").replace("{s}", "people")
    return f"вдвоём: {g.label}", f"{scene}, {PAIR_TAIL}", g.style


def prompt_with_user_words(base: str, extra: str) -> str:
    """The sender's own wording (already screened by the caller) goes in front: «but in a red jacket»."""
    extra = (extra or "").strip().strip(",")
    return f"{extra}, {base}" if extra else base


# --------------------------------------------------------------------------------------------------- face images
def _square_crop(rgb: np.ndarray, cx: float, cy: float, side: float, size: int) -> np.ndarray:
    h, w = rgb.shape[:2]
    half = side / 2
    x0, y0, x1, y1 = int(round(cx - half)), int(round(cy - half)), int(round(cx + half)), int(round(cy + half))
    pad = max(0, -x0, -y0, x1 - w, y1 - h)
    if pad:
        rgb = cv2.copyMakeBorder(rgb, pad, pad, pad, pad, cv2.BORDER_REFLECT_101)
        x0, y0, x1, y1 = x0 + pad, y0 + pad, x1 + pad, y1 + pad
    crop = rgb[y0:y1, x0:x1]
    return cv2.resize(crop, (size, size), interpolation=cv2.INTER_AREA if crop.shape[0] > size else cv2.INTER_CUBIC)


def face_crop(png: bytes, face: photoedit.Face, size: int = 512, context: float = 1.9) -> bytes:
    """Square crop around a face (forehead to chin plus a little hair and neck): what the likeness adapter looks at."""
    rgb = photoedit.decode_rgb(png)
    crop = _square_crop(rgb, face.x + face.w / 2, face.y + face.h / 2, max(face.w, face.h) * context, size)
    return photoedit.encode_png(crop)


def blank_faces(png: bytes, faces: list[photoedit.Face], grow: float = 1.45) -> bytes:
    """The reference photo with every face smeared into a skin-coloured blur, so that no identity from it can reach
    the likeness of the result (the pose, light, clothes and background stay)."""
    rgb = photoedit.decode_rgb(png)
    h, w = rgb.shape[:2]
    mask = np.zeros((h, w), np.uint8)
    for f in faces:
        cv2.ellipse(mask, (int(f.x + f.w / 2), int(f.y + f.h / 2)),
                    (max(2, int(f.w / 2 * grow)), max(2, int(f.h / 2 * grow * 1.1))), 0, 0, 360, 255, -1)
    if not mask.any():
        return png
    k = max(15, (max(f.w for f in faces) // 2) | 1)
    blurred = cv2.GaussianBlur(rgb, (0, 0), sigmaX=k / 2.0)
    # a blur of the whole picture drags in the background around the head: blur only inside the mask, then smooth the seam
    soft = cv2.GaussianBlur(mask, (0, 0), sigmaX=max(3, k / 6)).astype(np.float32)[..., None] / 255.0
    out = rgb.astype(np.float32) * (1 - soft) + blurred.astype(np.float32) * soft
    return photoedit.encode_png(np.clip(out, 0, 255).astype(np.uint8))


def pick_aspect_for(width: int, height: int) -> str:
    r = width / max(1, height)
    return "landscape" if r > 1.15 else ("portrait" if r < 0.87 else "square")


# ------------------------------------------------------------------------------------------------------ likeness
def _ascii_copy(src: Path) -> Path:
    """OpenCV on Windows cannot open files under a non-ASCII folder (this project's path is Cyrillic): a copy in a plain one."""
    base = Path(tempfile.gettempdir())
    if not str(base).isascii():
        base = Path(os.environ.get("PROGRAMDATA", "C:/ProgramData"))
    dst = base / f"pa_{src.stem}.onnx"
    if not dst.is_file() or dst.stat().st_size != src.stat().st_size:
        shutil.copyfile(src, dst)
    return dst


class FaceMatcher:
    """SFace (OpenCV zoo, Apache-2.0): 128-d face embeddings on the CPU. Used to measure, never to identify anyone:
    the vectors live only for the duration of one comparison and are not stored. The one exception is the owner's own
    reference vector (a local .npy), read by owner_similarity."""

    def __init__(self, folder: Path) -> None:
        self.folder = folder
        self._lock = threading.Lock()
        self._det = None
        self._rec = None

    def available(self) -> bool:
        return all((self.folder / n).is_file() for n in ("face_detection_yunet_2023mar.onnx", SFACE))

    def _load(self) -> None:
        if self._rec is not None:
            return
        yunet = (self.folder / "face_detection_yunet_2023mar.onnx").read_bytes()
        self._det = cv2.FaceDetectorYN.create("onnx", yunet, b"", (320, 320), 0.6, 0.3, 5000)
        self._rec = cv2.FaceRecognizerSF.create(str(_ascii_copy(self.folder / SFACE)), "")

    def _embed(self, png: bytes) -> np.ndarray | None:
        bgr = cv2.cvtColor(photoedit.decode_rgb(png), cv2.COLOR_RGB2BGR)
        self._det.setInputSize((bgr.shape[1], bgr.shape[0]))
        _, rows = self._det.detect(bgr)
        if rows is None or not len(rows):
            return None
        row = max(rows, key=lambda r: float(r[2]) * float(r[3]))  # the biggest face
        return self._rec.feature(self._rec.alignCrop(bgr, row))

    @staticmethod
    def owner_refs(ref_path: Path | None) -> list[Path]:
        """The owner's reference vector plus any extra ones next to it (owner_sface_2.npy, ...: other angles, glasses,
        a beard): a guest's face is compared with all of them and the closest one counts."""
        if ref_path is None or not ref_path.is_file():
            return []
        extra = sorted(p for p in ref_path.parent.glob(f"{ref_path.stem}*.npy") if p != ref_path)
        return [ref_path, *extra][:8]

    def owner_similarity(self, png: bytes, ref_path: Path | None) -> float | None:
        """Cosine similarity of the biggest face of `png` to the owner's stored vector(s), the best of them; None = no
        reference, no face or no model (callers treat None as "not the owner"). Nothing about the picture is stored or
        logged."""
        refs = self.owner_refs(ref_path)
        if not refs or not self.available():
            return None
        try:
            with self._lock:
                self._load()
                e = self._embed(png)
                if e is None:
                    return None
                best = None
                for r in refs:
                    ref = np.load(r).astype(np.float32).reshape(1, -1)
                    s = float(self._rec.match(e, ref, cv2.FaceRecognizerSF_FR_COSINE))
                    best = s if best is None or s > best else best
                return best
        except Exception:  # noqa: BLE001
            log.warning("owner face check failed")
            return None

    def add_owner_reference(self, png: bytes, dest: Path) -> bool:
        """Store the biggest face of `png` as one more reference vector at `dest` (a .npy of 128 numbers; the photo itself
        is not kept). False = no face / no model."""
        if not self.available():
            return False
        with self._lock:
            self._load()
            e = self._embed(png)
        if e is None:
            return False
        np.save(dest, np.asarray(e, np.float32).reshape(-1))
        return True

    def similarity(self, a: bytes, b: bytes) -> float | None:
        """Cosine similarity of the biggest faces of two pictures; None = a face was not found / the model is absent."""
        if not self.available():
            return None
        try:
            with self._lock:
                self._load()
                ea, eb = self._embed(a), self._embed(b)
                if ea is None or eb is None:
                    return None
                return float(self._rec.match(ea, eb, cv2.FaceRecognizerSF_FR_COSINE))
        except Exception:  # noqa: BLE001
            log.exception("face match failed")
            return None


# ------------------------------------------------------------------------------------------------------- graphs
def build_identity(
    ckpt: str, faces: list[str], positive: str, negative: str, width: int, height: int, steps: int, cfg: float,
    sampler: str, scheduler: str, seed: int, clip_skip: int = 0, weight: float = 0.85, end_at: float = 1.0,
    reference: dict | None = None, prefix: str = "pa_id",
) -> dict:
    """SDXL text-to-image whose model is patched by an IP-Adapter plus-face fed with the sender's face crops (node "23").
    With `reference` ({"image": name of the face-blanked reference, "ip_weight", "strength", "end"}): a second IP-Adapter
    brings the clothes, light and background of the reference, and its depth map steers the pose (ControlNet).
    Result: SaveImage node "7"."""
    clip = ["1", 1]
    g: dict = {}
    if clip_skip:
        g["8"] = {"class_type": "CLIPSetLastLayer", "inputs": {"clip": ["1", 1], "stop_at_clip_layer": -clip_skip}}
        clip = ["8", 0]
    g["1"] = {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": ckpt}}
    g["2"] = {"class_type": "CLIPTextEncode", "inputs": {"text": positive, "clip": clip}}
    g["3"] = {"class_type": "CLIPTextEncode", "inputs": {"text": negative, "clip": clip}}
    # the sender's photos: one image, or a batch of crops of equal size
    img = ["30", 0]
    g["30"] = {"class_type": "LoadImage", "inputs": {"image": faces[0]}}
    for i, name in enumerate(faces[1:], 1):
        g[f"3{i}"] = {"class_type": "LoadImage", "inputs": {"image": name}}
        g[f"4{i}"] = {"class_type": "ImageBatch", "inputs": {"image1": img, "image2": [f"3{i}", 0]}}
        img = [f"4{i}", 0]
    g["21"] = {"class_type": "IPAdapterModelLoader", "inputs": {"ipadapter_file": IPADAPTER_FACE}}
    g["22"] = {"class_type": "CLIPVisionLoader", "inputs": {"clip_name": CLIP_VISION}}
    g["23"] = {"class_type": "IPAdapterAdvanced", "inputs": {
        "model": ["1", 0], "ipadapter": ["21", 0], "image": img, "weight": weight, "weight_type": "linear",
        "combine_embeds": "average" if len(faces) > 1 else "concat", "start_at": 0.0, "end_at": end_at,
        "embeds_scaling": "V only", "clip_vision": ["22", 0]}}
    model, pos, neg = ["23", 0], ["2", 0], ["3", 0]
    if reference:
        g["50"] = {"class_type": "LoadImage", "inputs": {"image": reference["image"]}}
        if reference.get("ip", True):  # without the plain adapter only the pose follows the reference
            g["51"] = {"class_type": "IPAdapterModelLoader", "inputs": {"ipadapter_file": IPADAPTER_PLUS}}
            g["52"] = {"class_type": "IPAdapterAdvanced", "inputs": {
                "model": model, "ipadapter": ["51", 0], "image": ["50", 0], "weight": reference.get("ip_weight", 0.5),
                "weight_type": "linear", "combine_embeds": "concat", "start_at": 0.0, "end_at": reference.get("ip_end", 0.7),
                "embeds_scaling": "V only", "clip_vision": ["22", 0]}}
            model = ["52", 0]
        g["53"] = {"class_type": "ImageScale", "inputs": {
            "image": ["50", 0], "upscale_method": "lanczos", "width": width, "height": height, "crop": "center"}}
        g["54"] = {"class_type": "PA_Depth", "inputs": {"image": ["53", 0]}}
        g["55"] = {"class_type": "ControlNetLoader", "inputs": {"control_net_name": CONTROLNET_DEPTH}}
        g["56"] = {"class_type": "ControlNetApplyAdvanced", "inputs": {
            "positive": pos, "negative": neg, "control_net": ["55", 0], "image": ["54", 0],
            "strength": reference.get("strength", 0.75), "start_percent": 0.0, "end_percent": reference.get("end", 0.8),
            "vae": ["1", 2]}}
        pos, neg = ["56", 0], ["56", 1]
    g["4"] = {"class_type": "EmptyLatentImage", "inputs": {"width": width, "height": height, "batch_size": 1}}
    g["5"] = {"class_type": "KSampler", "inputs": {
        "model": model, "positive": pos, "negative": neg, "latent_image": ["4", 0], "seed": seed, "steps": steps,
        "cfg": cfg, "sampler_name": sampler, "scheduler": scheduler, "denoise": 1.0}}
    g["6"] = {"class_type": "VAEDecode", "inputs": {"samples": ["5", 0], "vae": ["1", 2]}}
    g["7"] = {"class_type": "SaveImage", "inputs": {"images": ["6", 0], "filename_prefix": prefix}}
    return g


def build_together(
    ckpt: str, face_a: str, face_b: str, positive: str, negative: str, width: int, height: int, steps: int, cfg: float,
    sampler: str, scheduler: str, seed: int, clip_skip: int = 0, weight: float = 0.85, end_at: float = 1.0,
    b_left: bool = False, prefix: str = "pa_pair",
) -> dict:
    """SDXL text-to-image of two people: two IP-Adapters (plus-face) chained, each limited by an attention mask to its own
    side of the frame (A on the left, B on the right; the other way round when b_left; the halves overlap a little in the
    middle), so the two faces do not blend. Result: SaveImage node "7"."""
    clip = ["1", 1]
    g: dict = {}
    if clip_skip:
        g["8"] = {"class_type": "CLIPSetLastLayer", "inputs": {"clip": ["1", 1], "stop_at_clip_layer": -clip_skip}}
        clip = ["8", 0]
    g["1"] = {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": ckpt}}
    g["2"] = {"class_type": "CLIPTextEncode", "inputs": {"text": positive, "clip": clip}}
    g["3"] = {"class_type": "CLIPTextEncode", "inputs": {"text": negative, "clip": clip}}
    g["21"] = {"class_type": "IPAdapterModelLoader", "inputs": {"ipadapter_file": IPADAPTER_FACE}}
    g["22"] = {"class_type": "CLIPVisionLoader", "inputs": {"clip_name": CLIP_VISION}}
    g["30"] = {"class_type": "LoadImage", "inputs": {"image": face_a}}
    g["31"] = {"class_type": "LoadImage", "inputs": {"image": face_b}}
    cut = int(width * 0.55)
    g["40"] = {"class_type": "SolidMask", "inputs": {"value": 0.0, "width": width, "height": height}}
    g["41"] = {"class_type": "SolidMask", "inputs": {"value": 1.0, "width": cut, "height": height}}
    g["42"] = {"class_type": "MaskComposite", "inputs": {"destination": ["40", 0], "source": ["41", 0], "x": 0, "y": 0, "operation": "add"}}
    g["43"] = {"class_type": "SolidMask", "inputs": {"value": 1.0, "width": width - int(width * 0.45), "height": height}}
    g["44"] = {"class_type": "MaskComposite", "inputs": {
        "destination": ["40", 0], "source": ["43", 0], "x": int(width * 0.45), "y": 0, "operation": "add"}}
    left_mask, right_mask = ["42", 0], ["44", 0]
    for node, src, model, mask in (("23", "30", ["1", 0], right_mask if b_left else left_mask),
                                   ("24", "31", ["23", 0], left_mask if b_left else right_mask)):
        g[node] = {"class_type": "IPAdapterAdvanced", "inputs": {
            "model": model, "ipadapter": ["21", 0], "image": [src, 0], "weight": weight, "weight_type": "linear",
            "combine_embeds": "concat", "start_at": 0.0, "end_at": end_at, "embeds_scaling": "V only",
            "clip_vision": ["22", 0], "attn_mask": mask}}
    g["4"] = {"class_type": "EmptyLatentImage", "inputs": {"width": width, "height": height, "batch_size": 1}}
    g["5"] = {"class_type": "KSampler", "inputs": {
        "model": ["24", 0], "positive": ["2", 0], "negative": ["3", 0], "latent_image": ["4", 0], "seed": seed, "steps": steps,
        "cfg": cfg, "sampler_name": sampler, "scheduler": scheduler, "denoise": 1.0}}
    g["6"] = {"class_type": "VAEDecode", "inputs": {"samples": ["5", 0], "vae": ["1", 2]}}
    g["7"] = {"class_type": "SaveImage", "inputs": {"images": ["6", 0], "filename_prefix": prefix}}
    return g


async def missing(comfy: "Comfy", reference: bool = False, pair: bool = False) -> list[str]:
    """What is not installed for this feature (empty = ready). The node check needs ComfyUI to be running."""
    models = comfy.cfg.models_dir
    need = [("ipadapter", IPADAPTER_FACE), ("clip_vision", CLIP_VISION)]
    if reference:  # the plain IP-Adapter (clothes / background look) is optional: without it only the pose follows
        need += [("controlnet", CONTROLNET_DEPTH)]
    miss = [f"models/{sub}/{name}" for sub, name in need if not (models / sub / name).is_file()]
    if reference and not (models / "depth" / "depth-anything-v2-small" / "model.safetensors").is_file():
        miss.append("models/depth/depth-anything-v2-small")
    import httpx  # noqa: PLC0415

    try:
        async with httpx.AsyncClient(timeout=20) as c:
            r = await c.get(f"{comfy.cfg.comfy_url}/object_info")
        have = set(r.json()) if r.status_code == 200 else set()
    except (httpx.HTTPError, ValueError):
        have = set()
    nodes = IDENTITY_NODES + (REFERENCE_NODES if reference else ()) + (PAIR_NODES if pair else ())
    return miss + [f"node {n}" for n in nodes if have and n not in have]


async def generate(
    comfy: "Comfy", faces: list[bytes], positive: str, negative: str, style: str = "realistic", aspect: str = "portrait",
    seed: int | None = None, weight: float = 0.85, reference: bytes | None = None,
    ref_params: dict | None = None, partner: bytes | None = None, partner_left: bool = False,
) -> bytes:
    """One picture with the sender's face (and, with `reference` = a face-blanked photo, its pose and look). With
    `partner` (a crop of a second person's face) a picture of the two side by side: the sender on the left."""
    style = style if style in STYLES else "realistic"
    preset = STYLES[style]
    await comfy.ensure_running()
    miss = await missing(comfy, reference is not None, pair=partner is not None)
    if miss:
        raise ImageError("не установлено: " + ", ".join(miss) + " (tools/download_models.py)")
    ckpt = await comfy.pick_checkpoint(style)
    models = comfy.cfg.models_dir
    w, h = ASPECTS.get(aspect, ASPECTS["portrait"])
    names = [await comfy.upload(f) for f in faces]
    ref_name = await comfy.upload(reference) if reference is not None else None
    partner_name = await comfy.upload(partner) if partner is not None else None
    cfg = comfy.cfg
    neg = f"{negative}, {preset['neg']}" if negative else preset["neg"]
    steps, cfg_scale = cfg.img_steps or preset["steps"], cfg.img_cfg or preset["cfg"]
    sampler, scheduler = cfg.img_sampler or preset["sampler"], cfg.img_scheduler or preset["scheduler"]
    seed = seed if seed is not None else random.randint(0, 2**31 - 1)
    if partner_name:
        graph = build_together(ckpt, names[0], partner_name, positive, neg, w, h, steps, cfg_scale, sampler, scheduler, seed,
                               clip_skip=preset["clip_skip"], weight=weight, b_left=partner_left)
    else:
        graph = build_identity(
            ckpt, names, positive, neg, w, h, steps, cfg_scale, sampler, scheduler, seed,
            clip_skip=preset["clip_skip"], weight=weight,
            reference={"image": ref_name, "ip": (models / "ipadapter" / IPADAPTER_PLUS).is_file(), **(ref_params or {})}
            if ref_name else None,
        )
    log.info("identity style=%s ckpt=%s %dx%d faces=%d reference=%s partner=%s weight=%.2f",
             style, ckpt, w, h, len(faces), bool(ref_name), bool(partner_name), weight)
    try:
        return await comfy.run_graph(graph)
    finally:
        comfy._forget(*names, *[n for n in (ref_name, partner_name) if n])  # noqa: SLF001
        await comfy.free()


def jpeg_preview(png: bytes, side: int = 512) -> bytes:
    """Small JPEG of a picture (for logs and tests)."""
    im = Image.open(io.BytesIO(png)).convert("RGB")
    im.thumbnail((side, side))
    out = io.BytesIO()
    im.save(out, "JPEG", quality=85)
    return out.getvalue()
