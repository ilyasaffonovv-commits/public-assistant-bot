"""Photo editing, the part that runs inside the bot (CPU only): image intake, who is on the photo (face + age check),
the edit plan from the language model, and the mask clean-up between "text -> mask" and "inpaint".

The editing itself is mask-first: GroundingDINO + SAM cut out exactly what the user named, the face of every person is
fenced off (unless the user asked to change something on the face), and only the masked pixels are repainted. Everything
else is returned unchanged by the stitch node, so the face, the details and the background survive."""

from __future__ import annotations

import asyncio
import io
import json
import logging
import re
import threading
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps

log = logging.getLogger("assistant.photoedit")

MAX_BYTES = 20 * 1024 * 1024
MAX_PIXELS = 60_000_000  # refuse decompression bombs before decoding
MAX_SIDE = 1536
MIN_SIDE = 96


class BadImage(Exception):
    pass


# ------------------------------------------------------------------------------------------------------------ intake
@dataclass
class Intake:
    png: bytes
    width: int
    height: int
    resized: bool = False


def load_image(data: bytes) -> Intake:
    """Any photo -> upright RGB PNG, long side <= 1536 (Telegram photos are <= 1280, documents may be huge)."""
    if not data or len(data) > MAX_BYTES:
        raise BadImage("файл слишком большой (максимум 20 МБ)")
    try:
        im = Image.open(io.BytesIO(data))
        if im.width * im.height > MAX_PIXELS:
            raise BadImage("слишком большое разрешение")
        im = ImageOps.exif_transpose(im)  # phones store rotation in EXIF
        if im.mode in ("RGBA", "LA") or (im.mode == "P" and "transparency" in im.info):
            rgba = im.convert("RGBA")
            bg = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
            im = Image.alpha_composite(bg, rgba)
        im = im.convert("RGB")
    except BadImage:
        raise
    except Exception as exc:  # noqa: BLE001  (PIL raises a dozen different types for broken files)
        raise BadImage("не смогла открыть файл как картинку") from exc
    if min(im.size) < MIN_SIDE:
        raise BadImage("картинка слишком маленькая")
    resized = False
    if max(im.size) > MAX_SIDE:
        k = MAX_SIDE / max(im.size)
        im = im.resize((round(im.width * k), round(im.height * k)), Image.LANCZOS)
        resized = True
    out = io.BytesIO()
    im.save(out, "PNG")
    return Intake(out.getvalue(), im.width, im.height, resized)


def decode_rgb(png: bytes) -> np.ndarray:
    return np.asarray(Image.open(io.BytesIO(png)).convert("RGB"))


def encode_png(arr: np.ndarray) -> bytes:
    out = io.BytesIO()
    Image.fromarray(arr).save(out, "PNG")
    return out.getvalue()


# ------------------------------------------------------------------------------------------------- faces and age
@dataclass
class Face:
    x: int
    y: int
    w: int
    h: int
    score: float
    minor_prob: float = 0.0
    reliable: bool = True
    eyes: tuple[tuple[float, float], tuple[float, float]] | None = None  # landmarks, for glasses and eye colour


@dataclass
class FaceReport:
    faces: list[Face] = field(default_factory=list)
    ok: bool = True  # False = the detector or the age model failed (we then assume the worst)
    error: str = ""

    @property
    def minor_likely(self) -> bool:
        return any(f.minor_prob >= MINOR_THRESHOLD for f in self.faces)

    @property
    def restricted(self) -> bool:
        """Only harmless edits are allowed: a child or teen is likely there, or we cannot tell who is there."""
        return (not self.ok) or (not self.faces) or self.minor_likely or any(not f.reliable for f in self.faces)

    @property
    def reason(self) -> str:
        if not self.ok:
            return f"проверка возраста недоступна ({self.error})"
        if self.minor_likely:
            return "на фото, вероятно, ребёнок или подросток"
        if not self.faces:
            return "на фото не видно лица"
        if any(not f.reliable for f in self.faces):
            return "лицо слишком мелкое, чтобы оценить возраст"
        return ""


MINOR_THRESHOLD = 0.30  # P(age < 20); deliberately low: a false alarm only means "harmless edits only"
MINOR_LABELS = {"0-2", "3-9", "10-19"}
MIN_FACE_PX = 40  # below this the age estimate means nothing


class FaceAge:
    """YuNet face detector (OpenCV) + FairFace age classifier (onnxruntime), both on CPU. Never raises: on any
    failure the report says ok=False and the pipeline falls back to harmless edits only."""

    def __init__(self, folder: Path, det_score: float = 0.6) -> None:
        self.folder, self.det_score = folder, det_score
        self._lock = threading.Lock()
        self._det = None
        self._age = None
        self._labels: list[str] = []

    def available(self) -> bool:
        return all((self.folder / n).is_file() for n in ("face_detection_yunet_2023mar.onnx", "fairface_age.onnx", "fairface_age.config.json"))

    def _load(self) -> None:
        if self._det is not None:
            return
        import onnxruntime as ort  # noqa: PLC0415

        # from a buffer, not a path: OpenCV on Windows cannot open files under a non-ASCII folder (this project's path is Cyrillic)
        yunet = (self.folder / "face_detection_yunet_2023mar.onnx").read_bytes()
        det = cv2.FaceDetectorYN.create("onnx", yunet, b"", (320, 320), self.det_score, 0.3, 5000)
        cfg = json.loads((self.folder / "fairface_age.config.json").read_text(encoding="utf-8"))
        id2label = cfg.get("id2label") or {}
        labels = [str(id2label[str(i)]) for i in range(len(id2label))]
        if not labels:
            raise RuntimeError("fairface config has no id2label")
        sess = ort.InferenceSession(str(self.folder / "fairface_age.onnx"), providers=["CPUExecutionProvider"])
        self._age, self._labels, self._det = sess, labels, det

    def _detect(self, bgr: np.ndarray) -> list[tuple]:
        """[(x, y, w, h, score, eyes)] with eyes = ((x, y), (x, y)) in image pixels."""
        h, w = bgr.shape[:2]
        found: list[tuple] = []
        scales = [1.0] + ([2.0] if max(h, w) <= 1100 else [])
        for s in scales:
            img = bgr if s == 1.0 else cv2.resize(bgr, None, fx=s, fy=s, interpolation=cv2.INTER_CUBIC)
            self._det.setInputSize((img.shape[1], img.shape[0]))
            _, rows = self._det.detect(img)
            for r in (rows if rows is not None else []):
                x, y, bw, bh = (float(v) / s for v in r[:4])
                eyes = ((float(r[4]) / s, float(r[5]) / s), (float(r[6]) / s, float(r[7]) / s))
                found.append((int(x), int(y), int(bw), int(bh), float(r[-1]), eyes))
            if found:
                break  # the 2x pass is only for photos where the first one saw nobody
        return found

    def _minor_prob(self, rgb: np.ndarray, box: tuple[int, int, int, int]) -> float:
        h, w = rgb.shape[:2]
        x, y, bw, bh = box
        cx, cy, side = x + bw / 2, y + bh / 2, max(bw, bh) * 1.6  # FairFace crops include some context around the face
        x0, y0 = max(0, int(cx - side / 2)), max(0, int(cy - side / 2))
        x1, y1 = min(w, int(cx + side / 2)), min(h, int(cy + side / 2))
        crop = cv2.resize(rgb[y0:y1, x0:x1], (224, 224), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
        crop = ((crop - 0.5) / 0.5).transpose(2, 0, 1)[None]
        logits = self._age.run(None, {self._age.get_inputs()[0].name: crop})[0][0].astype(np.float64)
        p = np.exp(logits - logits.max())
        p /= p.sum()
        return float(sum(p[i] for i, name in enumerate(self._labels) if name in MINOR_LABELS))

    def analyze(self, png: bytes) -> FaceReport:
        try:
            with self._lock:
                self._load()
                rgb = decode_rgb(png)
                boxes = self._detect(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
                faces = []
                for x, y, bw, bh, score, eyes in boxes:
                    if bw <= 0 or bh <= 0:
                        continue
                    reliable = min(bw, bh) >= MIN_FACE_PX
                    faces.append(Face(x, y, bw, bh, score, self._minor_prob(rgb, (x, y, bw, bh)), reliable, eyes))
            log.info("faces: %s", [(f.w, f.h, round(f.score, 2), round(f.minor_prob, 2)) for f in faces])
            return FaceReport(faces)
        except Exception as exc:  # noqa: BLE001
            log.exception("face/age check failed")
            return FaceReport(ok=False, error=f"{type(exc).__name__}: {exc}"[:200])

    async def aanalyze(self, png: bytes) -> FaceReport:
        return await asyncio.to_thread(self.analyze, png)


def face_protect(size: tuple[int, int], faces: list[Face], grow: float = 1.12) -> np.ndarray:
    """uint8 HxW (255 = keep as is): one ellipse inscribed in every face box, a bit enlarged. Hair stays editable."""
    w, h = size
    m = np.zeros((h, w), np.uint8)
    for f in faces:
        cv2.ellipse(m, (int(f.x + f.w / 2), int(f.y + f.h / 2)), (max(1, int(f.w / 2 * grow)), max(1, int(f.h / 2 * grow * 1.05))),
                    0, 0, 360, 255, -1)
    return m


GLASSES_RX = re.compile(r"(?<!\w)(?:glasses|sunglasses|spectacles|eyewear|goggles|shades)(?!\w)", re.IGNORECASE)
EYE_COLOUR_RX = re.compile(r"(?<!\w)(?:eyes?|irises|iris|pupils?)(?!\w)", re.IGNORECASE)


def _iris_region(gray: np.ndarray, cx: float, cy: float, r: int) -> np.ndarray | None:
    """The dark disc of the iris near an eye landmark (landmarks are a few pixels off), as a boolean mask of the whole
    picture. None = no clear dark disc of the right size there (the caller falls back to a plain circle)."""
    h, w = gray.shape
    big = int(r * 1.7)
    x0, y0, x1, y1 = max(0, int(cx) - big), max(0, int(cy) - big), min(w, int(cx) + big + 1), min(h, int(cy) + big + 1)
    if x1 - x0 < 6 or y1 - y0 < 6:
        return None
    crop = cv2.GaussianBlur(gray[y0:y1, x0:x1], (0, 0), max(0.8, r / 8))
    thr, _ = cv2.threshold(crop, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    dark = (crop < thr).astype(np.uint8)
    yy, xx = np.mgrid[y0:y1, x0:x1]
    dark[(xx - cx) ** 2 + (yy - cy) ** 2 > big * big] = 0
    n, lab, stats, cen = cv2.connectedComponentsWithStats(dark, connectivity=8)
    best, score = 0, 0.0
    for i in range(1, n):  # the biggest dark piece that sits closest to the landmark (lashes and brows are further out)
        s = stats[i, cv2.CC_STAT_AREA] / (1.0 + float(np.hypot(cen[i][0] + x0 - cx, cen[i][1] + y0 - cy)) / r)
        if s > score:
            best, score = i, s
    if not best:
        return None
    comp = (lab == best).astype(np.uint8)
    comp = cv2.morphologyEx(comp, cv2.MORPH_CLOSE, _kernel(max(1, r // 3)))  # the catchlight is part of the iris
    inner = comp.astype(bool) & ((xx - cx) ** 2 + (yy - cy) ** 2 <= (1.25 * r) ** 2)
    if not inner.any():
        return None
    mx, my = float(xx[inner].mean()), float(yy[inner].mean())
    region = comp.astype(bool) & ((xx - mx) ** 2 + (yy - my) ** 2 <= (1.05 * r) ** 2)  # drops lash / lid shadow
    if not (0.4 * np.pi * r * r <= region.sum() <= 2.2 * np.pi * r * r):
        return None
    out = np.zeros((h, w), bool)
    out[y0:y1, x0:x1] = region
    return out


def eye_mask(size: tuple[int, int], faces: list[Face], mode: str = "glasses", image: bytes | None = None) -> bytes | None:
    """Mask built from the face landmarks (the text->mask model cannot find eyes): both lenses plus the bridge for
    glasses, the two irises for eye colour (snapped to the dark disc in `image` when it is given, else plain circles).
    None = no face has landmarks."""
    w, h = size
    m = np.zeros((h, w), np.uint8)
    n = 0
    gray = cv2.cvtColor(decode_rgb(image), cv2.COLOR_RGB2GRAY) if (image and mode != "glasses") else None
    if gray is not None and gray.shape != (h, w):
        gray = None
    for f in faces:
        if not f.eyes:
            continue
        (rx, ry), (lx, ly) = f.eyes
        d = float(np.hypot(lx - rx, ly - ry))
        if d < 8:
            continue
        if mode == "glasses":
            angle = float(np.degrees(np.arctan2(ly - ry, lx - rx)))
            axes = (max(2, int(d * 0.46)), max(2, int(d * 0.34)))  # a lens is a bit larger than the eye socket
            for cx, cy in ((rx, ry), (lx, ly)):
                cv2.ellipse(m, (int(cx), int(cy)), axes, angle, 0, 360, 255, -1)
            cv2.line(m, (int(rx), int(ry)), (int(lx), int(ly)), 255, max(2, int(d * 0.12)))
        else:
            r = max(2, int(d * 0.095))  # an iris is ~0.09 of the eye distance
            for cx, cy in ((rx, ry), (lx, ly)):
                region = _iris_region(gray, cx, cy, r) if gray is not None else None
                if region is not None:
                    m[region] = 255
                else:
                    cv2.circle(m, (int(cx), int(cy)), r, 255, -1)
        n += 1
    return encode_png(m) if n else None


# ---------------------------------------------------------------------------------------------------------- mask
@dataclass
class MaskResult:
    png: bytes = b""
    coverage: float = 0.0  # share of the picture that will be repainted
    found: float = 0.0  # share covered by the text-mask before any change (0 = the target was not found)
    ok: bool = True
    reason: str = ""


GROW = {"none": 0.0, "small": 0.04, "medium": 0.10, "large": 0.22}


def _kernel(r: int) -> np.ndarray:
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))


def finalize_mask(
    mask_png: bytes | None, size: tuple[int, int], *, invert: bool = False, grow_px: int = 0, grow_frac: float = 0.0,
    protect: np.ndarray | None = None, whole: bool = False, min_found: float = 0.0015, max_cover: float = 0.92,
    close_frac: float = 0.0,
) -> MaskResult:
    """Text-mask -> mask for the inpaint graph (white = repaint).

    whole: repaint the entire picture (restyle). invert: repaint everything EXCEPT the target (background swap);
    grow_*: widen the area (px, and as a share of the target's longer side); protect: pixels that must never change;
    close_frac: fill gaps narrower than this share of the target's longer side (SAM leaves the darkest folds of a dark
    sofa out; an inpainter hides such gaps, a plain colour transfer would show them)."""
    w, h = size
    if whole:
        m = np.full((h, w), 255, np.uint8)
        return MaskResult(encode_png(m), 1.0, 1.0)
    raw = np.asarray(Image.open(io.BytesIO(mask_png)).convert("L").resize((w, h), Image.NEAREST)) > 127
    found = float(raw.mean())
    if found < min_found:
        return MaskResult(ok=False, found=found, reason="not_found")
    # drop specks that SAM left around the real object (keep at least the biggest piece)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(raw.astype(np.uint8), connectivity=8)
    if n > 2:
        areas = stats[1:, cv2.CC_STAT_AREA]
        # specks are small in absolute terms AND next to the biggest piece (the two irises of a small face are both "small")
        keep = np.flatnonzero(areas >= max(24, min(0.0004 * w * h, 0.25 * int(areas.max())))) + 1
        if len(keep) == 0:
            keep = np.array([1 + int(np.argmax(areas))])
        raw = np.isin(lab, keep)
    ys, xs = np.nonzero(raw)
    span = max(int(xs.max() - xs.min()), int(ys.max() - ys.min()), 1)
    if close_frac > 0:
        if (rc := min(int(round(close_frac * span)), 40)) >= 2:
            raw = cv2.morphologyEx(raw.astype(np.uint8), cv2.MORPH_CLOSE, _kernel(rc)) > 0
        # small islands of "not the object" inside it (a dark patch SAM skipped) are part of it; big ones (a cushion) are not
        n, lab, stats, _ = cv2.connectedComponentsWithStats((~raw).astype(np.uint8), connectivity=4)
        if n > 1:
            x, y, bw, bh, area = (stats[1:, i] for i in range(5))
            inside = (x > 0) & (y > 0) & (x + bw < w) & (y + bh < h)
            fill = np.flatnonzero(inside & (area < 0.02 * int(raw.sum()))) + 1
            raw = raw | np.isin(lab, fill)
    r = int(round(grow_px + grow_frac * span))
    m = cv2.dilate(raw.astype(np.uint8) * 255, _kernel(r)) if r > 0 else raw.astype(np.uint8) * 255
    if invert:
        m = 255 - m
    if protect is not None:
        m[cv2.dilate(protect, _kernel(3)) > 0] = 0
    m = cv2.GaussianBlur(m, (0, 0), 1.5)  # smooth the jaggies; the crop node feathers the edge on top of that
    m = (m > 127).astype(np.uint8) * 255
    cover = float((m > 0).mean())
    if cover < min_found:
        return MaskResult(ok=False, found=found, coverage=cover, reason="nothing_left")
    if cover > max_cover and not invert:
        return MaskResult(ok=False, found=found, coverage=cover, reason="too_large")
    return MaskResult(encode_png(m), cover, found)


# ------------------------------------------------------------------------------------------------------ edit plan
EDIT_KINDS = ("recolor", "hairstyle", "clothes", "background", "add", "remove", "style")
# per kind: denoise, prefill, grow_px, grow_frac, context factor, protect the faces
KIND_PARAMS = {
    "recolor":    {"denoise": 0.80, "prefill": "", "grow_px": 3, "grow_frac": 0.0, "context": 1.3, "protect": True},
    "hairstyle":  {"denoise": 1.00, "prefill": "", "grow_px": 6, "grow_frac": 0.06, "context": 1.6, "protect": True},
    "clothes":    {"denoise": 1.00, "prefill": "", "grow_px": 6, "grow_frac": 0.01, "context": 1.5, "protect": True},
    "background": {"denoise": 1.00, "prefill": "", "grow_px": 5, "grow_frac": 0.0, "context": 1.0, "protect": True},
    "add":        {"denoise": 1.00, "prefill": "", "grow_px": 4, "grow_frac": 0.10, "context": 1.8, "protect": True},
    "remove":     {"denoise": 1.00, "prefill": "telea", "grow_px": 10, "grow_frac": 0.03, "context": 2.0, "protect": True},
    "style":      {"denoise": 0.60, "prefill": "", "grow_px": 0, "grow_frac": 0.0, "context": 1.0, "protect": False},
}
# the user asked to change something ON the face, so the face fence must not cover it
FACE_PART_RX = re.compile(
    r"(?<!\w)(?:eyes?|eyebrows?|eyelashes|glasses|sunglasses|spectacles|face|lips?|mouth|teeth|beard|mustache|moustache|"
    r"stubble|nose|cheeks?|forehead|chin|skin|makeup|freckles|wrinkles?)(?!\w)", re.IGNORECASE)


@dataclass
class EditSpec:
    edit: bool = True  # False: the message was not a photo-edit request at all
    allowed: bool = True
    reason: str = ""
    kind: str = "clothes"
    target: str = ""  # English phrase for the text->mask model
    invert: bool = False
    prompt: str = ""
    negative: str = ""
    grow: str = ""
    style: str = "realistic"
    colour: str = ""  # recolor only: the one flat new colour ("red", "#c81c24"); empty = a pattern or unknown (inpaint it)

    @property
    def face_part(self) -> bool:
        return bool(FACE_PART_RX.search(self.target))

    @property
    def params(self) -> dict:
        return KIND_PARAMS[self.kind]

    def positive(self) -> str:
        """The prompt for the sampler. A new colour of a garment or hair is weighted up: the old colour of the
        masked pixels pulls the result back otherwise."""
        p = self.prompt.strip().rstrip(",")
        if self.kind in ("recolor", "clothes") and p and "(" not in p:
            head, _, tail = p.partition(",")
            p = f"({head.strip()}:1.3)" + (f", {tail.strip()}" if tail.strip() else "")
        return p


def _clean_phrase(s: object, limit: int = 80) -> str:
    return re.sub(r"[^a-z0-9 ,.'\-]+", " ", str(s or "").lower()).strip(" .,")[:limit].strip()


# things people hold or sit with; they stay with the person when the background is replaced
HELD_OBJECTS = "cup . mug . glass . bottle . phone . bag . backpack . laptop . book . umbrella . guitar . camera . dog . cat"
# an emptied spot tends to get "some other object" (a stool where a table was); keep it empty
REMOVE_NEGATIVE = "another object, furniture, stool, ottoman, pouf, bowl, box, vase, pot"
# a diffusion model draws what the prompt names, even after "no" / "without": such clauses go to the negative prompt
NEGATION_RX = re.compile(r"^(?:no|without|not|free of|minus)\s+(?:an?\s+|the\s+|any\s+)?(.+)$", re.IGNORECASE)


def split_negations(prompt: str) -> tuple[str, list[str]]:
    """'empty table, clean surface, no mug' -> ('empty table, clean surface', ['mug'])."""
    keep: list[str] = []
    neg: list[str] = []
    for part in prompt.split(","):
        part = part.strip()
        if m := NEGATION_RX.match(part):
            neg.append(m.group(1).strip())
        elif part:
            keep.append(part)
    return ", ".join(keep), neg


def parse_spec(obj: dict | None) -> EditSpec | None:
    """Validate what the language model returned. None = unusable (the caller may retry)."""
    if not isinstance(obj, dict):
        return None
    if obj.get("edit", True) is False:
        return EditSpec(edit=False)
    if obj.get("allowed", True) is False:
        return EditSpec(allowed=False, reason=str(obj.get("reason", ""))[:200])
    kind = str(obj.get("kind", "")).strip().lower()
    if kind == "hair":
        kind = "hairstyle"
    if kind not in EDIT_KINDS:
        return None
    prompt = str(obj.get("prompt", "")).strip()[:600]
    target = _clean_phrase(obj.get("target"))
    invert = bool(obj.get("invert", False)) or kind == "background"
    if kind == "background" and not target:
        target = "person"
    if kind != "style" and not target:
        return None
    if not prompt and kind != "remove":
        return None
    grow = str(obj.get("grow", "")).strip().lower()
    negative = str(obj.get("negative", ""))[:300].strip(" ,")
    stripped, moved = split_negations(prompt)
    if stripped or kind == "remove":
        prompt = stripped
    negative = ", ".join(x for x in [negative, *moved] if x)
    if kind == "remove":  # what is deleted must not come back, and nothing else should grow in its place
        gone = [t.strip() for t in target.split(".") if t.strip()]
        negative = ", ".join(x for x in [negative, *gone, REMOVE_NEGATIVE] if x)
        prompt = prompt or "the same surroundings continue naturally, empty space"
    return EditSpec(
        kind=kind, target=target, invert=invert and kind != "style", prompt=prompt,
        negative=negative[:300], grow=grow if grow in GROW else "",
        style="anime" if str(obj.get("style", "")).strip().lower() == "anime" else "realistic",
        colour=re.sub(r"[^a-z0-9# ]+", " ", str(obj.get("colour") or obj.get("color") or "").lower()).strip()[:30]
        if kind == "recolor" else "",
    )
