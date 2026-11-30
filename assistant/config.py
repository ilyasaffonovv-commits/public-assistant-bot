"""Configuration from .env / environment. Everything except the token is optional."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parent.parent


def _load_env_file(path: Path) -> dict[str, str]:
    out: dict[str, str] = {}
    if not path.is_file():
        return out
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        v = v.strip()
        if len(v) >= 2 and v[0] == v[-1] and v[0] in "\"'":
            v = v[1:-1]
        out[k.strip()] = v
    return out


def _bool(v: str | None, default: bool) -> bool:
    if v is None or v == "":
        return default
    return v.strip().lower() in ("1", "true", "yes", "on", "да")


def _int(v: str | None, default: int) -> int:
    try:
        return int(str(v).strip())
    except (TypeError, ValueError):
        return default


def _float(v: str | None, default: float) -> float:
    try:
        return float(str(v).strip())
    except (TypeError, ValueError):
        return default


@dataclass
class Config:
    root: Path
    token: str
    owner_id: int
    bot_name: str
    tz_name: str
    # brain
    ollama_url: str
    model: str
    num_ctx: int
    keep_alive: str
    history_turns: int
    # limits (per user, per day; owner is exempt)
    max_msgs_day: int
    max_images_day: int
    max_searches_day: int
    max_per_minute: int
    # logs
    log_retention_days: int
    log_chat_id: int | None
    # image generation
    images_enabled: bool
    comfy_dir: Path
    comfy_python: Path
    comfy_url: str
    comfy_autostart: bool
    comfy_idle_min: int
    comfy_checkpoint: str  # fallback for any style
    comfy_ckpt_anime: str  # part of the file name, e.g. "anime"
    comfy_ckpt_realistic: str  # e.g. "realistic"
    comfy_extra_ckpt_dirs: list[str]
    # optional overrides of the per-style presets in imagegen.STYLES (None = use the preset)
    img_steps: int | None
    img_cfg: float | None
    img_sampler: str
    img_scheduler: str
    img_timeout: int
    nsfw_threshold: float
    # misc
    lock_port: int
    env: dict[str, str] = field(default_factory=dict, repr=False)
    # second 'detail' pass of text-to-image: scale factor of the latent upscale (0 = off). Fixes eyes, paws, small faces.
    img_hires: float = 1.35
    # «в HD»: enlarge anime with the ESRGAN model before the tile pass (slow on a laptop GPU, so off by default)
    img_hd_esrgan: bool = False
    # the owner's SFace vector (a .npy made once from his own photo). Local only; guests may not use his face as "their own"
    owner_face_ref: Path | None = None

    @property
    def tz(self) -> ZoneInfo:
        return ZoneInfo(self.tz_name)

    @property
    def data_dir(self) -> Path:
        return self.root / "data"

    @property
    def logs_dir(self) -> Path:
        return self.data_dir / "userlogs"

    @property
    def db_path(self) -> Path:
        return self.data_dir / "assistant.sqlite3"

    @property
    def models_dir(self) -> Path:
        return self.root / "models"


def load(root: Path | None = None) -> Config:
    root = root or ROOT
    env = _load_env_file(root / ".env")
    env.update({k: v for k, v in os.environ.items() if k in env or k.startswith(("PA_", "PUBLIC_BOT_"))})

    def g(key: str, default: str = "") -> str:
        return env.get(key, default)

    comfy_dir = Path(g("COMFY_DIR", r"C:\ComfyUI"))
    log_chat = g("LOG_CHAT_ID").strip()
    return Config(
        root=root,
        token=g("PUBLIC_BOT_TOKEN"),
        owner_id=_int(g("OWNER_ID"), 0),
        bot_name=g("BOT_NAME", "Помощник"),
        tz_name=g("DEFAULT_TIMEZONE", "Asia/Almaty"),
        ollama_url=g("OLLAMA_URL", "http://127.0.0.1:11434").rstrip("/"),
        model=g("GUEST_MODEL", "max-general:latest"),
        num_ctx=_int(g("NUM_CTX"), 4096),
        keep_alive=g("OLLAMA_KEEP_ALIVE", "10m"),
        history_turns=_int(g("HISTORY_TURNS"), 10),
        max_msgs_day=_int(g("MAX_MSGS_DAY"), 150),
        max_images_day=_int(g("MAX_IMAGES_DAY"), 6),
        max_searches_day=_int(g("MAX_SEARCHES_DAY"), 40),
        max_per_minute=_int(g("MAX_PER_MINUTE"), 10),
        log_retention_days=_int(g("LOG_RETENTION_DAYS"), 30),
        log_chat_id=int(log_chat) if re_int(log_chat) else None,
        images_enabled=_bool(g("IMAGES_ENABLED"), True),
        comfy_dir=comfy_dir,
        comfy_python=Path(g("COMFY_PYTHON", str(comfy_dir / "venv" / "Scripts" / "python.exe"))),
        comfy_url=g("COMFY_URL", "http://127.0.0.1:8189").rstrip("/"),
        comfy_autostart=_bool(g("COMFY_AUTOSTART"), True),
        comfy_idle_min=_int(g("COMFY_IDLE_MIN"), 10),
        comfy_checkpoint=g("COMFY_CHECKPOINT"),
        comfy_ckpt_anime=g("COMFY_CKPT_ANIME"),
        comfy_ckpt_realistic=g("COMFY_CKPT_REALISTIC"),
        comfy_extra_ckpt_dirs=[p for p in g("COMFY_EXTRA_CKPT_DIRS").split(";") if p.strip()],
        img_steps=_int(g("IMG_STEPS"), 0) or None,
        img_cfg=_float(g("IMG_CFG"), 0.0) or None,
        img_sampler=g("IMG_SAMPLER"),
        img_scheduler=g("IMG_SCHEDULER"),
        img_timeout=_int(g("IMG_TIMEOUT"), 420),
        nsfw_threshold=_float(g("NSFW_THRESHOLD"), 0.40),
        lock_port=_int(g("LOCK_PORT"), 47832),
        env=env,
        img_hires=_float(g("IMG_HIRES"), 1.35),
        owner_face_ref=Path(g("OWNER_FACE_REF", r"D:\AI_MODELS\owner_face\owner_sface.npy")),
    )


def re_int(s: str) -> bool:
    s = s.strip()
    return s.lstrip("-").isdigit() and s not in ("", "-")
