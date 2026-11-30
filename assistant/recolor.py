"""Recolouring by colour transfer instead of diffusion: hair, clothes, furniture, irises.

A diffusion inpainter keeps the old colour of the pixels it repaints (a grey hoodie "painted red" comes out grey-blue or
maroon), and it redraws the texture. Here the shading and the texture of the masked area are kept exactly as they are
(the L channel of Lab) and only the hue and saturation are replaced, so folds, hair strands and lighting stay and the
requested colour is the colour you get. Needs no GPU. Pixels outside the (feathered) mask are not touched.
"""

from __future__ import annotations

import io
import re

import cv2
import numpy as np
from PIL import Image

from assistant import photoedit

# name -> RGB. Plain colour words an LLM or a user is likely to use; "dark"/"light"/"pale" modifiers are applied on top.
COLOURS: dict[str, tuple[int, int, int]] = {
    "red": (200, 28, 36), "crimson": (170, 20, 45), "scarlet": (225, 35, 30), "burgundy": (105, 20, 38), "maroon": (110, 22, 32),
    "wine": (115, 25, 50), "orange": (240, 125, 25), "coral": (245, 105, 90), "peach": (250, 180, 140), "yellow": (245, 210, 40),
    "gold": (212, 168, 40), "mustard": (210, 165, 30), "lime": (150, 210, 40), "green": (40, 150, 70), "emerald": (20, 140, 85),
    "olive": (110, 120, 45), "khaki": (160, 150, 90), "mint": (150, 225, 190), "teal": (25, 135, 140), "turquoise": (45, 190, 180),
    "cyan": (30, 190, 220), "aqua": (50, 200, 210), "blue": (40, 90, 205), "navy": (22, 38, 105), "royal blue": (45, 75, 200),
    "sky blue": (125, 185, 235), "light blue": (140, 190, 235), "purple": (125, 55, 165), "violet": (140, 70, 200),
    "lilac": (190, 150, 220), "lavender": (185, 165, 225), "magenta": (205, 35, 150), "fuchsia": (220, 40, 160),
    "pink": (240, 115, 170), "hot pink": (255, 55, 145), "rose": (225, 90, 130), "brown": (105, 66, 38), "chocolate": (85, 50, 30),
    "chestnut": (120, 60, 35), "auburn": (130, 55, 30), "copper": (185, 90, 45), "ginger": (190, 85, 35),
    "blonde": (225, 190, 120), "blond": (225, 190, 120), "platinum": (235, 228, 205), "beige": (215, 195, 160), "cream": (245, 235, 205),
    "tan": (190, 150, 105), "black": (22, 22, 26), "white": (242, 242, 242), "grey": (128, 128, 128), "gray": (128, 128, 128),
    "silver": (192, 195, 200), "charcoal": (60, 62, 66),
}
_HEX_RX = re.compile(r"^#?([0-9a-f]{6})$", re.IGNORECASE)

# Russian colour words for when the language model forgot to name the colour (only the endings of adjectives, so that
# "сердце" or "белка" are not colours).
_END = r"(?:ый|ий|ая|яя|ое|ее|ые|ие|ого|его|ую|юю|ой|ей|ым|им|ых|их|ом|ем|ыми|ими)(?!\w)"
RU_COLOURS: tuple[tuple[re.Pattern, str], ...] = tuple(
    (re.compile(rf"(?<!\w){pat}", re.IGNORECASE), name) for pat, name in (
        (rf"бордов{_END}", "burgundy"), (rf"малинов{_END}", "magenta"), (rf"розов{_END}", "pink"), (rf"красн{_END}", "red"),
        (rf"ал{_END}", "scarlet"), (rf"оранжев{_END}", "orange"), (rf"рыж{_END}", "ginger"), (rf"ж[её]лт{_END}", "yellow"),
        (rf"золот{_END}", "gold"), (rf"салатов{_END}", "lime"), (rf"зел[её]н{_END}", "green"), (rf"изумрудн{_END}", "emerald"),
        (rf"бирюзов{_END}", "turquoise"), (rf"голуб{_END}", "sky blue"), (rf"син{_END}", "blue"),
        (rf"фиолетов{_END}", "violet"), (rf"пурпурн{_END}", "purple"), (rf"сиренев{_END}", "lilac"), (rf"лавандов{_END}", "lavender"),
        (rf"коричнев{_END}", "brown"), (rf"каштанов{_END}", "chestnut"), (rf"шоколадн{_END}", "chocolate"),
        (r"блонд\w*", "blonde"), (rf"рус{_END}", "blonde"), (rf"платинов{_END}", "platinum"), (rf"бежев{_END}", "beige"),
        (rf"ч[её]рн{_END}", "black"), (rf"бел{_END}", "white"), (rf"сер{_END}", "grey"), (rf"серебрян{_END}", "silver"),
    )
)


def resolve_colour(text: object) -> tuple[int, int, int] | None:
    """'bright red' / 'dark blue' / 'pale pink' / '#c81c24' -> RGB, or None for anything that is not one plain colour."""
    t = re.sub(r"[^a-z0-9# ]+", " ", str(text or "").lower()).strip()
    t = re.sub(r"\s+", " ", t)
    if not t:
        return None
    if m := _HEX_RX.match(t):
        h = m.group(1)
        return int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
    if t in COLOURS:  # "light blue", "sky blue", "hot pink" are entries of their own
        return COLOURS[t]
    dark = bool(re.search(r"\b(?:dark|deep|darker)\b", t))
    light = bool(re.search(r"\b(?:light|pale|pastel|lighter|soft)\b", t))
    t = re.sub(r"\b(?:dark|deep|darker|light|pale|pastel|lighter|soft|bright|vivid|vibrant|neon|strong|rich|hair|colou?r|shade|of)\b", " ", t)
    t = re.sub(r"\s+", " ", t).strip()
    base = COLOURS.get(t)
    if base is None:
        words = {w for w in t.split() if w in COLOURS}
        if words == {"platinum", "blonde"}:
            words = {"platinum"}
        if len(words) != 1 or len(t.split()) > 2:  # "red and blue", "rainbow", "ombre": not one plain colour
            return None
        base = COLOURS[next(iter(words))]
    r, g, b = base
    if dark:
        r, g, b = (int(c * 0.62) for c in (r, g, b))
    elif light:
        r, g, b = (int(c + (255 - c) * 0.45) for c in (r, g, b))
    return r, g, b


def colour_from_text(text: str) -> tuple[int, int, int] | None:
    """The colour named in the user's own words (Russian or English), only when exactly one is named."""
    t = text.lower()
    found: set[str] = {name for rx, name in RU_COLOURS if rx.search(t)}
    for name in COLOURS:
        if re.search(rf"(?<![a-z]){re.escape(name)}(?![a-z])", t):
            found.add(name)
    if {"blonde", "platinum"} <= found:  # "платиновый блонд" is one colour
        found.discard("blonde")
    found = {n for n in found if not any(n != o and f" {n} " in f" {o} " for o in found)}  # "light blue" contains "blue"
    if len(found) != 1:
        return None
    name = next(iter(found))
    dark = bool(re.search(r"(?<!\w)(?:тёмн|темн|dark)", t))
    light = bool(re.search(r"(?<!\w)(?:светл|бледн|пастел|light|pale)", t)) and name not in ("light blue", "sky blue")  # already light
    return resolve_colour(f"{'dark ' if dark else ''}{'light ' if light and not dark else ''}{name}")


# one flat colour is the only thing colour transfer can do; these words mean a pattern or several colours: draw it instead
FANCY_RX = re.compile(
    r"(?<!\w)(?:ombre|gradient|rainbow|multi\W?colou?r\w*|two\W?tone|streaks?|stripes?|striped|highlights|dip\W?dye\w*|pattern\w*|"
    r"print\w*|омбре|градиент\w*|радуж\w*|разноцветн\w*|мелиров\w*|полоск\w*|полосат\w*|узор\w*|принт\w*|кончик\w*|пряд\w*)",
    re.IGNORECASE)


def target_colour(colour: str, request: str) -> tuple[int, int, int] | None:
    """The one flat colour to paint with, or None (a pattern, several colours, an unknown colour: use the inpainter).
    The plan's own colour field wins over the words of the request, because "перекрась красную куртку в синюю" names both."""
    if FANCY_RX.search(colour or "") or FANCY_RX.search(request or ""):
        return None
    return resolve_colour(colour) or colour_from_text(request)


def colorize(
    rgb: np.ndarray, mask: np.ndarray, target: tuple[int, int, int], feather: float = 1.2, follow: float | None = None,
    gain: float = 1.0,
) -> np.ndarray:
    """rgb: HxWx3 uint8, mask: HxW (0..255 or 0..1). Same-size uint8 result, the shading kept, the colour replaced.
    follow: how far the lightness of the area moves towards the target's (0 = keep, 1 = all the way); the default
    lets hair and cloth lighten or darken, a small value keeps the pupil and the glints of an iris dark.
    gain: contrast of the relief inside the area (1 = as it was); a dark iris has almost none and looks flat otherwise."""
    m = mask.astype(np.float32)
    if m.max() > 1.0:
        m /= 255.0
    hard = m > 0.5
    if not hard.any():
        return rgb.copy()
    src = rgb.astype(np.float32) / 255.0
    lab = cv2.cvtColor(src, cv2.COLOR_RGB2LAB)
    tl, ta, tb = cv2.cvtColor(np.array([[target]], np.float32) / 255.0, cv2.COLOR_RGB2LAB)[0, 0]
    lum = lab[..., 0]
    mean_l = float(lum[hard].mean())
    # lightness follows the target (black hair -> blonde needs to get lighter) while the relief around it stays;
    # near-black and near-white targets follow it more strictly
    if follow is None:
        follow = 0.92 if (tl < 25 or tl > 85) else 0.70
    new_l = np.clip(mean_l + (lum - mean_l) * gain + (tl - mean_l) * follow, 0, 100)
    # colour fades in deep shadow and in highlights, like real dyed fabric or hair
    k = 0.45 + 0.55 * np.sin(np.pi * np.clip(new_l, 0, 100) / 100.0)
    out_lab = np.stack([new_l, ta * k, tb * k], axis=-1).astype(np.float32)
    out = np.clip(cv2.cvtColor(out_lab, cv2.COLOR_LAB2RGB), 0, 1)
    soft = cv2.GaussianBlur(m, (0, 0), feather) if feather > 0 else m
    soft = np.where(hard, np.maximum(soft, 0.0), soft)[..., None]
    mixed = src * (1 - soft) + out * soft
    return (np.clip(mixed, 0, 1) * 255 + 0.5).astype(np.uint8)


def apply(src_png: bytes, mask_png: bytes, target: tuple[int, int, int], follow: float | None = None, gain: float = 1.0) -> bytes:
    """PNG + PNG mask (white = recolour) -> PNG of the same size."""
    img = photoedit.decode_rgb(src_png)
    h, w = img.shape[:2]
    m = np.asarray(Image.open(io.BytesIO(mask_png)).convert("L").resize((w, h), Image.NEAREST))
    return photoedit.encode_png(colorize(img, m, target, follow=follow, gain=gain))
