"""Catalog of hairstyle requests. The language model plans a photo edit from one vague line ("new haircut or hair length"),
so «сделай косы» came back as a generic "braided hair" and the inpainter repainted the same braid. Here every common
hairstyle has its own concrete prompt, a negative prompt and how much room the mask needs; a request that names a known
style overrides the model's wording, because the catalog is deterministic and the model is not."""
from __future__ import annotations

import re
from dataclasses import dataclass

from .photoedit import GROW, EditSpec

REALISM = "natural hair texture, individual strands, photo, natural lighting, sharp focus"
KEEP_FACE_NEG = "deformed, bad hair, wig, hat, blurry, extra fingers, different face"


@dataclass(frozen=True)
class Style:
    key: str
    rx: re.Pattern
    prompt: str
    negative: str = ""
    grow: str = "large"  # the new hair may stick out of the old silhouette (shoulders, volume): the mask needs room


def _rx(s: str) -> re.Pattern:
    return re.compile(s, re.IGNORECASE)


# the order matters: the first match wins, so specific styles come before the generic «коса/косы»
CATALOG: tuple[Style, ...] = (
    Style("dreads", _rx(r"дред|dread|rasta|раст[аы]"),
          "long dreadlocks, thick locs hanging down over the shoulders", "loose hair, straight hair"),
    Style("box_braids", _rx(r"афро\s*кос|афрокос|мелк\w*\s+кос|кос\w*\s+мелк|тонк\w*\s+кос|box\s*braid|микро\s*кос"),
          "many thin box braids, long braids hanging down over the shoulders, neat parting lines on the scalp",
          "loose hair, one single braid, dreadlocks"),
    Style("cornrows", _rx(r"колос|корнроу|cornrow|косички\s+по\s+голове|кос\w*\s+вдоль|плетени\w*\s+к[оа]с\w*\s+к\s+голове"),
          "tight cornrow braids close to the scalp, neat parallel rows from the forehead to the back",
          "loose hair, long hanging hair"),
    Style("french_braid", _rx(r"француз\w*\s+кос|француж\w*\s+кос|french\s*braid|голландск\w*\s+кос|dutch\s*braid|спинк\w*\s+кос|кос\w*\s+с\s+подхват"),
          "a long french braid starting at the crown and falling over one shoulder, neat plaited sections",
          "loose hair, messy hair, two braids"),
    Style("fishtail", _rx(r"рыб\w*\s+хвост|fishtail|кос\w*\s+рыб"),
          "a long fishtail braid falling over one shoulder, fine interlaced plaits",
          "loose hair, french braid, two braids"),
    Style("two_braids", _rx(r"две\s+кос|двух\s+кос|две\s+косич|двумя\s+кос|2\s+кос|pigtail|two\s+braids|косы\s+по\s+бокам"),
          "two long braids, one over each shoulder, symmetrical center parting, neat plaits tied with small hair ties",
          "one braid, loose hair, ponytail"),
    Style("braid_single", _rx(r"(?<!\w)кос(?:а|у|е|ой)(?!\w)|косичк[ауе](?!\w)|одн\w*\s+кос|single\s+braid|(?<!\w)plait|"
                              r"(?<!\w)braid(?!s)(?!\w)"),
          "one long thick braid hanging over one shoulder, neat plaited sections, hair tie at the end",
          "loose hair, two braids, ponytail"),
    Style("braids", _rx(r"(?<!\w)кос[ыиой]\w*|косичк\w*|плет\w*|braid"),
          "two long braids falling over both shoulders, neat plaited sections, hair ties at the ends",
          "loose hair, one braid, ponytail"),
    Style("bun", _rx(r"пучок|булк|гульк|bun\b|top\s*knot|man\s*bun|пучк"),
          "hair tied up in a neat bun on top of the head, tidy hairline, a few loose strands",
          "loose long hair, braid, ponytail"),
    Style("ponytail", _rx(r"хвост|ponytail|pony\s*tail"),
          "hair pulled back into a high ponytail, smooth hairline, ponytail hanging behind the head",
          "loose hair, braid, bun"),
    Style("bald", _rx(r"лыс|бритый\s*налысо|без\s+волос|bald|shaved\s+head|налысо"),
          "a completely bald head, smooth shaved scalp, natural skin texture, subtle highlights on the scalp",
          "hair, stubble, hat, beanie", "medium"),
    Style("buzz", _rx(r"ёжик|ежик|машинк\w*\s+под|под\s+ноль|buzz\s*cut|crew\s*cut|crewcut|военн\w*\s+стрижк"),
          "a very short buzz cut, hair a few millimetres long, clean edges", "long hair, bald, hat"),
    Style("undercut", _rx(r"андеркат|undercut|выбрит\w*\s+(?:виск|бок)|фейд|fade|фэйд"),
          "an undercut: shaved sides with a smooth fade, longer hair on top combed to the side",
          "long hair on the sides, hat", "medium"),
    Style("mohawk", _rx(r"ирокез|mohawk|мохавк"),
          "a tall mohawk, shaved sides, a strip of upright hair along the middle of the head",
          "long hair, hat"),
    Style("mullet", _rx(r"маллет|mullet|мюллет"),
          "a mullet haircut, short on the top and sides, long at the back falling to the neck",
          "uniform length, bald, hat"),
    Style("bob", _rx(r"(?<!\w)кар[её]\b|(?<!\w)боб\b|bob\s*cut|\bbob\b|каре"),
          "a chin-length bob haircut, straight smooth hair, clean blunt ends", "long hair, ponytail, braid"),
    Style("short", _rx(r"коротк\w*\s+(?:стрижк|волос)|подстриг|короче|short\s*hair|short\s*haircut|обрез\w*\s+волос|стрижк"),
          "a short neat haircut, short hair above the ears and collar", "long hair, hat, bald", "medium"),
    Style("long", _rx(r"длинн\w*\s+волос|длиннее|отрасти|нарасти|long\s*hair|до\s+пояса|до\s+плеч|до\s+лопаток"),
          "long straight hair falling past the shoulders, healthy shine, natural flow", "short hair, hat, ponytail"),
    Style("curly", _rx(r"кудр|завит|локон|curly|curls|афро\b|afro"),
          "voluminous natural curls, defined curly hair, springy ringlets", "straight hair, flat hair, braid"),
    Style("wavy", _rx(r"волн|wavy|waves|пляжн\w*\s+волн"),
          "soft loose waves, wavy hair with natural volume", "straight hair, tight curls, braid"),
    Style("straight", _rx(r"прям\w*\s+волос|выпрям|гладк\w*\s+волос|straight\s*hair|sleek"),
          "smooth sleek straight hair, glossy, neatly combed", "curls, waves, frizz"),
    Style("bangs", _rx(r"чёлк|челк|bangs|fringe"),
          "a full fringe of bangs across the forehead, neatly cut", "no bangs, hat", "medium"),
    Style("messy", _rx(r"растрёпан|растрепан|взъерош|messy\s*hair|небрежн\w*\s+причёск"),
          "messy tousled hair, loose strands in every direction, casual look", "neat hair, slicked back"),
    Style("slick", _rx(r"зачёс|зачес|назад\s+волос|slick(?:ed)?\s*back"),
          "hair slicked back with gel, neat combed-back style, glossy hair", "messy hair, bangs, hat", "medium"),
    Style("hair_down", _rx(r"распусти|распущен|loose\s*hair|hair\s+down"),
          "loose hair falling freely over the shoulders, natural flow", "braid, bun, ponytail, tied hair"),
)

# user words that say "this is about hair at all" (the model sometimes files a haircut under another kind)
HAIR_WORDS = _rx(r"волос|причёск|прическ|стрижк|hair|hairstyle|haircut|кос[аыиуе]|косичк|дред|хвост|пучок|чёлк|челк|кудр")
HAIR_TARGET = _rx(r"hair|braid|bang|fringe|head|scalp|ponytail|bun\b")
# one flat colour or a colour change belongs to the recolor path, not to a new style
COLOUR_ONLY = _rx(r"перекрас|покрас|в\s+\w+(?:ый|ой|ий|ое|ую)?\s+цвет|окрас|осветл|затемн|dye\b|recolou?r")


def find_style(request: str) -> Style | None:
    text = (request or "").strip()
    if not text:
        return None
    for st in CATALOG:
        if st.rx.search(text):
            return st
    return None


def apply(spec: EditSpec, request: str) -> EditSpec:
    """Replace the model's vague hair plan by the catalog entry that matches the request. Other edits pass unchanged."""
    if not spec.edit or not spec.allowed:
        return spec
    st = find_style(request)
    if st is None:
        return spec
    # only plans about hair: «убери хвост» (a dog's tail) or «добавь пучок цветов» must not become a haircut
    if spec.kind != "hairstyle" and not HAIR_TARGET.search(spec.target):
        return spec
    if spec.kind in ("remove", "background", "style", "clothes"):
        return spec
    # «перекрась косу в розовый» stays a recolour: the shape is not asked for
    if spec.kind == "recolor" and COLOUR_ONLY.search(request):
        return spec
    colour = f"{spec.colour} coloured " if spec.colour else ""
    spec.kind = "hairstyle"
    spec.target = "hair"
    spec.invert = False
    spec.prompt = f"{colour}{st.prompt}, {REALISM}".strip(", ")
    spec.negative = ", ".join(x for x in (spec.negative, st.negative, KEEP_FACE_NEG) if x)[:300]
    spec.grow = st.grow if st.grow in GROW else "large"
    spec.colour = ""
    return spec
