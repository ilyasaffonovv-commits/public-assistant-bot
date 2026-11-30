"""Local image generation through ComfyUI (HTTP API). ComfyUI is started on demand and stopped when idle,
so it does not hold the 8 GB of VRAM that the chat model needs."""

from __future__ import annotations

import asyncio
import io
import logging
import math
import os
import random
import subprocess
import time
import uuid
from pathlib import Path
from typing import Awaitable, Callable
from urllib.parse import urlparse

import httpx
import numpy as np
from PIL import Image

from assistant.config import Config

log = logging.getLogger("assistant.imagegen")

ASPECTS = {"square": (1024, 1024), "portrait": (832, 1216), "landscape": (1216, 832)}
CREATE_NO_WINDOW = 0x08000000


class ImageError(Exception):
    pass


# Per-style presets (sources: model-card / community defaults). Realistic = a photoreal SDXL model,
# anime = WAI-Illustrious-type. "neg" is appended to the safety negative prompt.
STYLES = {
    "realistic": {
        "steps": 30, "cfg": 4.5, "sampler": "dpmpp_2m_sde", "scheduler": "karras", "clip_skip": 0,
        "neg": "cartoon, anime, illustration, painting, 3d render, lowres, blurry, deformed, disfigured, mutated, "
               "bad anatomy, bad proportions, extra limbs, missing limbs, malformed limbs, long neck, twisted body, "
               "bad hands, extra fingers, fused fingers, cross-eyed, poorly drawn face, watermark, text, signature",
    },
    "anime": {
        "steps": 28, "cfg": 6.0, "sampler": "euler_ancestral", "scheduler": "normal", "clip_skip": 2,
        "neg": "lowres, worst quality, bad quality, bad anatomy, bad hands, extra fingers, jpeg artifacts, "
               "watermark, text, signature, realistic photo",
    },
}


def build_txt2img(
    ckpt: str, positive: str, negative: str, width: int, height: int,
    steps: int, cfg: float, sampler: str, scheduler: str, seed: int, prefix: str = "pa", clip_skip: int = 0,
    hires: float = 0.0, hires_denoise: float = 0.45,
) -> dict:
    """Plain SDXL text-to-image graph in ComfyUI API format (clip_skip=2 adds a CLIPSetLastLayer node "8").

    hires > 1: detail pass with core nodes only. The latent is upscaled by that factor and sampled again with a low
    denoise (nodes "20"/"21"), then decoded in tiles so 8 GB of VRAM are enough. Small things drawn at 1024 px (eyes,
    paws, faces in the distance) come out clean instead of smeared."""
    clip = ["1", 1]
    extra: dict = {}
    if clip_skip:
        extra["8"] = {"class_type": "CLIPSetLastLayer", "inputs": {"clip": ["1", 1], "stop_at_clip_layer": -clip_skip}}
        clip = ["8", 0]
    if hires and hires > 1.0:
        extra["20"] = {"class_type": "LatentUpscaleBy", "inputs": {
            "samples": ["5", 0], "upscale_method": "bislerp", "scale_by": float(hires)}}
        extra["21"] = {"class_type": "KSampler", "inputs": {
            "model": ["1", 0], "positive": ["2", 0], "negative": ["3", 0], "latent_image": ["20", 0],
            "seed": seed, "steps": max(14, int(steps * 0.7)), "cfg": cfg, "sampler_name": sampler,
            "scheduler": scheduler, "denoise": hires_denoise}}
        decode = {"class_type": "VAEDecodeTiled", "inputs": {
            "samples": ["21", 0], "vae": ["1", 2], "tile_size": 768, "overlap": 96,
            "temporal_size": 64, "temporal_overlap": 8}}
    else:
        decode = {"class_type": "VAEDecode", "inputs": {"samples": ["5", 0], "vae": ["1", 2]}}
    return {
        **extra,
        "1": {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": ckpt}},
        "2": {"class_type": "CLIPTextEncode", "inputs": {"text": positive, "clip": clip}},
        "3": {"class_type": "CLIPTextEncode", "inputs": {"text": negative, "clip": clip}},
        "4": {"class_type": "EmptyLatentImage", "inputs": {"width": width, "height": height, "batch_size": 1}},
        "5": {
            "class_type": "KSampler",
            "inputs": {
                "model": ["1", 0], "positive": ["2", 0], "negative": ["3", 0], "latent_image": ["4", 0],
                "seed": seed, "steps": steps, "cfg": cfg, "sampler_name": sampler, "scheduler": scheduler,
                "denoise": 1.0,
            },
        },
        "6": decode,
        "7": {"class_type": "SaveImage", "inputs": {"images": ["6", 0], "filename_prefix": prefix}},
    }


HD_SCALE, HD_MAX_SIDE = 1.5, 2560  # "в HD": 1.5x of the generated picture
HD_UPSCALER = "4x-AnimeSharp.pth"  # ESRGAN model in ComfyUI/models/upscale_models; only for anime (it smooths photos)
HD_TILE, HD_OVERLAP, HD_DENOISE = 1024, 160, 0.3


def hd_size(width: int, height: int) -> tuple[int, int]:
    k = min(HD_SCALE, HD_MAX_SIDE / max(width, height))
    return max(64, round(width * k / 8) * 8), max(64, round(height * k / 8) * 8)


def tile_starts(length: int, tile: int = HD_TILE, overlap: int = HD_OVERLAP) -> list[int]:
    """Evenly spread tile origins covering 0..length, neighbours overlapping by at least `overlap`."""
    if length <= tile:
        return [0]
    n = math.ceil((length - overlap) / (tile - overlap))
    return [round(i * (length - tile) / (n - 1)) for i in range(n)]


def feather(w: int, h: int, left: bool, top: bool, right: bool, bottom: bool, ramp: int = HD_OVERLAP) -> np.ndarray:
    """Blend weight of one tile: 1 inside, a linear ramp on the sides that overlap a neighbour."""
    wx, wy = np.ones(w, np.float32), np.ones(h, np.float32)
    r = np.linspace(0.02, 1.0, ramp, dtype=np.float32)
    if left:
        wx[:ramp] = np.minimum(wx[:ramp], r)
    if right:
        wx[-ramp:] = np.minimum(wx[-ramp:], r[::-1])
    if top:
        wy[:ramp] = np.minimum(wy[:ramp], r)
    if bottom:
        wy[-ramp:] = np.minimum(wy[-ramp:], r[::-1])
    return wy[:, None] * wx[None, :]


def build_model_upscale(image: str, upscaler: str, width: int, height: int, prefix: str = "pa_up") -> dict:
    """ESRGAN 4x, then down to width x height (pixels only, no diffusion)."""
    return {
        "1": {"class_type": "LoadImage", "inputs": {"image": image}},
        "2": {"class_type": "UpscaleModelLoader", "inputs": {"model_name": upscaler}},
        "3": {"class_type": "ImageUpscaleWithModel", "inputs": {"upscale_model": ["2", 0], "image": ["1", 0]}},
        "4": {"class_type": "ImageScale", "inputs": {
            "image": ["3", 0], "upscale_method": "lanczos", "width": width, "height": height, "crop": "disabled"}},
        "7": {"class_type": "SaveImage", "inputs": {"images": ["4", 0], "filename_prefix": prefix}},
    }


def build_img2img(
    ckpt: str, image: str, positive: str, negative: str, steps: int, cfg: float, sampler: str, scheduler: str,
    seed: int, clip_skip: int = 0, denoise: float = HD_DENOISE, prefix: str = "pa_tile",
) -> dict:
    """A light re-draw of one HD tile with the picture's own prompt: keeps the content, adds fine detail."""
    clip = ["1", 1]
    g: dict = {}
    if clip_skip:
        g["8"] = {"class_type": "CLIPSetLastLayer", "inputs": {"clip": ["1", 1], "stop_at_clip_layer": -clip_skip}}
        clip = ["8", 0]
    g.update({
        "1": {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": ckpt}},
        "10": {"class_type": "LoadImage", "inputs": {"image": image}},
        "4": {"class_type": "VAEEncode", "inputs": {"pixels": ["10", 0], "vae": ["1", 2]}},
        "2": {"class_type": "CLIPTextEncode", "inputs": {"text": positive, "clip": clip}},
        "3": {"class_type": "CLIPTextEncode", "inputs": {"text": negative, "clip": clip}},
        "5": {"class_type": "KSampler", "inputs": {
            "model": ["1", 0], "positive": ["2", 0], "negative": ["3", 0], "latent_image": ["4", 0],
            "seed": seed, "steps": steps, "cfg": cfg, "sampler_name": sampler, "scheduler": scheduler, "denoise": denoise}},
        "6": {"class_type": "VAEDecode", "inputs": {"samples": ["5", 0], "vae": ["1", 2]}},
        "7": {"class_type": "SaveImage", "inputs": {"images": ["6", 0], "filename_prefix": prefix}},
    })
    return g


INPAINT_HEAD = "fooocus_inpaint_head.pth"
INPAINT_PATCH = "inpaint_v26.fooocus.patch"
EDIT_NODES = ("PA_TextMask", "INPAINT_LoadFooocusInpaint", "INPAINT_ApplyFooocusInpaint",
              "INPAINT_VAEEncodeInpaintConditioning", "INPAINT_MaskedFill", "InpaintCropImproved", "InpaintStitchImproved")
# custom-node folders that ComfyUI may load for the bot (everything else in the user's custom_nodes is switched off)
BOT_NODE_FOLDERS = ("pa_nodes", "comfyui-inpaint-nodes", "ComfyUI-Inpaint-CropAndStitch", "ComfyUI_IPAdapter_plus")


def build_textmask(image: str, phrase: str, box_threshold: float = 0.30, text_threshold: float = 0.25,
                   pick: str = "all", prefix: str = "pa_mask", also: str = "") -> dict:
    """Text -> mask (GroundingDINO + SAM). The mask comes back as a black/white PNG from node "4".
    also: objects that join the mask when they overlap what was found (a cup held by the "person")."""
    return {
        "1": {"class_type": "LoadImage", "inputs": {"image": image}},
        "2": {"class_type": "PA_TextMask", "inputs": {
            "image": ["1", 0], "phrase": phrase, "box_threshold": box_threshold, "text_threshold": text_threshold, "pick": pick,
            "also": also}},
        "3": {"class_type": "MaskToImage", "inputs": {"mask": ["2", 0]}},
        "4": {"class_type": "SaveImage", "inputs": {"images": ["3", 0], "filename_prefix": prefix}},
    }


def build_inpaint(
    ckpt: str, image: str, mask: str, positive: str, negative: str, steps: int, cfg: float, sampler: str,
    scheduler: str, seed: int, denoise: float = 1.0, clip_skip: int = 0, prefill: str = "", context: float = 1.5,
    size: int = 1024, blend: int = 24, prefix: str = "pa_edit",
) -> dict:
    """Crop around the mask (with context) -> Fooocus-patched SDXL inpaint -> stitch back. Everything outside the
    mask stays byte-identical to the original at its original resolution. Result: SaveImage node "7".

    prefill: "" (use the current content, good for recolouring), "telea" / "navier-stokes" (fill the hole from the
    surroundings first, good for removing things) or "neutral" (grey)."""
    clip = ["1", 1]
    extra: dict = {}
    if clip_skip:
        extra["8"] = {"class_type": "CLIPSetLastLayer", "inputs": {"clip": ["1", 1], "stop_at_clip_layer": -clip_skip}}
        clip = ["8", 0]
    pixels = ["12", 1]
    if prefill:
        extra["17"] = {"class_type": "INPAINT_MaskedFill", "inputs": {
            "image": ["12", 1], "mask": ["12", 2], "fill": prefill, "falloff": 0}}
        pixels = ["17", 0]
    return {
        **extra,
        "1": {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": ckpt}},
        "2": {"class_type": "CLIPTextEncode", "inputs": {"text": positive, "clip": clip}},
        "3": {"class_type": "CLIPTextEncode", "inputs": {"text": negative, "clip": clip}},
        "10": {"class_type": "LoadImage", "inputs": {"image": image}},
        "11": {"class_type": "LoadImageMask", "inputs": {"image": mask, "channel": "red"}},
        "12": {"class_type": "InpaintCropImproved", "inputs": {
            "image": ["10", 0], "mask": ["11", 0],
            "downscale_algorithm": "bilinear", "upscale_algorithm": "bicubic",
            "preresize": False, "preresize_mode": "ensure minimum resolution",
            "preresize_min_width": 1024, "preresize_min_height": 1024,
            "preresize_max_width": 8192, "preresize_max_height": 8192,
            "mask_fill_holes": True, "mask_expand_pixels": 0, "mask_invert": False,
            "mask_blend_pixels": blend, "mask_hipass_filter": 0.1,
            "extend_for_outpainting": False, "extend_up_factor": 1.0, "extend_down_factor": 1.0,
            "extend_left_factor": 1.0, "extend_right_factor": 1.0,
            "context_from_mask_extend_factor": context,
            "output_resize_to_target_size": True, "output_target_width": size, "output_target_height": size,
            "output_padding": "32", "device_mode": "cpu (compatible)"}},
        "13": {"class_type": "INPAINT_LoadFooocusInpaint", "inputs": {"head": INPAINT_HEAD, "patch": INPAINT_PATCH}},
        "14": {"class_type": "INPAINT_VAEEncodeInpaintConditioning", "inputs": {
            "positive": ["2", 0], "negative": ["3", 0], "vae": ["1", 2], "pixels": pixels, "mask": ["12", 2]}},
        "15": {"class_type": "INPAINT_ApplyFooocusInpaint", "inputs": {
            "model": ["1", 0], "patch": ["13", 0], "latent": ["14", 2]}},
        "5": {"class_type": "KSampler", "inputs": {
            "model": ["15", 0], "positive": ["14", 0], "negative": ["14", 1], "latent_image": ["14", 3],
            "seed": seed, "steps": steps, "cfg": cfg, "sampler_name": sampler, "scheduler": scheduler,
            "denoise": denoise}},
        "6": {"class_type": "VAEDecode", "inputs": {"samples": ["5", 0], "vae": ["1", 2]}},
        "16": {"class_type": "InpaintStitchImproved", "inputs": {"stitcher": ["12", 0], "inpainted_image": ["6", 0]}},
        "7": {"class_type": "SaveImage", "inputs": {"images": ["16", 0], "filename_prefix": prefix}},
    }


class Comfy:
    def __init__(self, cfg: Config) -> None:
        self.cfg = cfg
        self._proc: subprocess.Popen | None = None
        self._we_started = False
        self._start_lock = asyncio.Lock()
        self.last_used = 0.0
        self.last_error = ""
        self._warm: asyncio.Task | None = None

    # -------------------------------------------------------------- files
    @property
    def out_dir(self) -> Path:
        return self.cfg.data_dir / "comfy_out"

    @property
    def in_dir(self) -> Path:
        return self.cfg.data_dir / "comfy_in"

    @property
    def yaml_path(self) -> Path:
        return self.cfg.data_dir / "extra_model_paths.yaml"

    @property
    def nodes_dir(self) -> Path:
        return self.cfg.root / "comfy_nodes"

    def write_model_paths(self) -> Path:
        ck = self.cfg.models_dir / "checkpoints"
        ck.mkdir(parents=True, exist_ok=True)
        entries = ["checkpoints"] + [d.strip().replace("\\", "/") for d in self.cfg.comfy_extra_ckpt_dirs]
        body = "\n".join(f"        {e}" for e in entries)
        self.yaml_path.write_text(
            "pa:\n"
            f"    base_path: {str(self.cfg.models_dir).replace(chr(92), '/')}\n"
            "    checkpoints: |\n"
            f"{body}\n"
            "    inpaint: inpaint\n"
            "    segment: segment\n"
            "    ipadapter: ipadapter\n"
            "    clip_vision: clip_vision\n"
            "    controlnet: controlnet\n"
            f"    custom_nodes: {str(self.nodes_dir).replace(chr(92), '/')}\n",
            encoding="utf-8",
        )
        return self.yaml_path

    # ------------------------------------------------------------ process
    async def alive(self) -> bool:
        try:
            async with httpx.AsyncClient(timeout=3) as c:
                r = await c.get(f"{self.cfg.comfy_url}/system_stats")
            return r.status_code == 200
        except httpx.HTTPError:
            return False

    def prewarm(self) -> None:
        """Start ComfyUI in the background (cold start takes 20-80 s) while the bot is still busy with the chat model:
        parsing the request, composing the prompt, checking the photo. Safe to call any time: errors are swallowed, a
        later real call reports them; a second call while one is running does nothing."""
        t = self._warm
        if not self.cfg.images_enabled or (t is not None and not t.done()):
            return

        async def go() -> None:
            try:
                await self.ensure_running()
            except Exception as exc:  # noqa: BLE001
                log.info("prewarm skipped: %s", exc)

        try:
            self._warm = asyncio.get_running_loop().create_task(go())
        except RuntimeError:
            self._warm = None

    async def ensure_running(self) -> None:
        async with self._start_lock:
            if await self.alive():
                self.last_used = time.time()
                return
            if not self.cfg.comfy_autostart:
                raise ImageError("ComfyUI не запущен")
            py, root = self.cfg.comfy_python, self.cfg.comfy_dir
            if not py.is_file() or not (root / "main.py").is_file():
                raise ImageError(f"ComfyUI не найден ({root})")
            self.out_dir.mkdir(parents=True, exist_ok=True)
            self.in_dir.mkdir(parents=True, exist_ok=True)
            (self.cfg.root / "logs").mkdir(parents=True, exist_ok=True)
            logf = open(self.cfg.root / "logs" / "comfy.log", "ab")  # noqa: SIM115 (handed to the child process)
            port = urlparse(self.cfg.comfy_url).port or 8189
            args = [
                str(py), "main.py", "--listen", "127.0.0.1", "--port", str(port),
                "--extra-model-paths-config", str(self.write_model_paths()),
                "--output-directory", str(self.out_dir),
                "--input-directory", str(self.in_dir),
                "--temp-directory", str(self.cfg.data_dir / "comfy_tmp"),
                "--database-url", f"sqlite:///{(self.cfg.data_dir / 'comfy.db').as_posix()}",  # the user's own ComfyUI holds the default one
                # the bot's ComfyUI loads only its own nodes: faster start, and the user's custom_nodes stay untouched
                "--disable-all-custom-nodes", "--whitelist-custom-nodes", *BOT_NODE_FOLDERS,
                "--disable-auto-launch",
            ]
            env = {**os.environ, "PA_SEGMENT_DIR": str(self.cfg.models_dir / "segment"), "PA_DEPTH_DIR": str(self.cfg.models_dir / "depth"),
                   "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "PYTHONIOENCODING": "utf-8"}
            log.info("starting ComfyUI on port %s", port)
            self._proc = subprocess.Popen(  # noqa: S603
                args, cwd=str(root), stdout=logf, stderr=subprocess.STDOUT, env=env, creationflags=CREATE_NO_WINDOW
            )
            self._we_started = True
            deadline = time.time() + 240
            while time.time() < deadline:
                if self._proc.poll() is not None:
                    raise ImageError(f"ComfyUI завершился при запуске (код {self._proc.returncode}), см. logs/comfy.log")
                if await self.alive():
                    self.last_used = time.time()
                    log.info("ComfyUI is up")
                    return
                await asyncio.sleep(2)
            self.stop()
            raise ImageError("ComfyUI не запустился за 4 минуты")

    def stop(self) -> None:
        if self._proc and self._we_started and self._proc.poll() is None:
            subprocess.run(["taskkill", "/PID", str(self._proc.pid), "/T", "/F"], capture_output=True, check=False)  # noqa: S603,S607
        self._proc = None
        self._we_started = False

    def stop_if_idle(self) -> bool:
        if self._proc and self._we_started and time.time() - self.last_used > self.cfg.comfy_idle_min * 60:
            log.info("ComfyUI idle, stopping to free VRAM")
            self.stop()
            return True
        return False

    # ---------------------------------------------------------------- api
    async def checkpoints(self) -> list[str]:
        async with httpx.AsyncClient(timeout=20) as c:
            r = await c.get(f"{self.cfg.comfy_url}/object_info/CheckpointLoaderSimple")
        r.raise_for_status()
        return list(r.json()["CheckpointLoaderSimple"]["input"]["required"]["ckpt_name"][0])

    def wanted_checkpoint(self, style: str) -> str:
        """Name fragment for the style; falls back to COMFY_CHECKPOINT, then to the other style's model."""
        mine = self.cfg.comfy_ckpt_anime if style == "anime" else self.cfg.comfy_ckpt_realistic
        other = self.cfg.comfy_ckpt_realistic if style == "anime" else self.cfg.comfy_ckpt_anime
        return mine or self.cfg.comfy_checkpoint or other

    async def pick_checkpoint(self, style: str = "realistic") -> str:
        have = await self.checkpoints()
        if not have:
            raise ImageError("в ComfyUI нет ни одного чекпоинта (положи .safetensors в models/checkpoints)")
        want = self.wanted_checkpoint(style)
        if want:
            low = want.casefold()
            for h in have:
                if h == want or low in h.casefold():
                    return h
            raise ImageError(f"чекпоинт {want!r} ({style}) не найден, есть: {', '.join(have[:5])}")
        return have[0]

    async def free(self) -> None:
        try:
            async with httpx.AsyncClient(timeout=15) as c:
                await c.post(f"{self.cfg.comfy_url}/free", json={"unload_models": True, "free_memory": True})
        except httpx.HTTPError as exc:
            log.warning("comfy /free failed: %s", exc)

    async def run_graph(self, graph: dict, output_node: str = "7") -> bytes:
        client_id = uuid.uuid4().hex
        async with httpx.AsyncClient(timeout=60) as c:
            r = await c.post(f"{self.cfg.comfy_url}/prompt", json={"prompt": graph, "client_id": client_id})
            if r.status_code != 200:
                raise ImageError(f"ComfyUI отклонил задачу: {r.text[:300]}")
            pid = r.json()["prompt_id"]
            deadline = time.time() + self.cfg.img_timeout
            poll = 0.4
            while time.time() < deadline:
                await asyncio.sleep(poll)
                poll = min(1.5, poll + 0.25)  # short graphs (masks, ESRGAN) finish in a second: look often at first
                h = await c.get(f"{self.cfg.comfy_url}/history/{pid}")
                hist = h.json().get(pid)
                if not hist:
                    continue
                status = hist.get("status", {})
                if status.get("status_str") == "error":
                    msgs = [m for m in status.get("messages", []) if m and m[0] == "execution_error"]
                    raise ImageError("ошибка генерации: " + (str(msgs[0][1].get("exception_message", ""))[:300] if msgs else "unknown"))
                imgs = (hist.get("outputs", {}).get(output_node) or {}).get("images") or []
                if imgs:
                    im = imgs[0]
                    v = await c.get(
                        f"{self.cfg.comfy_url}/view",
                        params={"filename": im["filename"], "subfolder": im.get("subfolder", ""), "type": im.get("type", "output")},
                    )
                    v.raise_for_status()
                    try:
                        (self.out_dir / im.get("subfolder", "") / im["filename"]).unlink(missing_ok=True)
                    except OSError:
                        pass
                    self.last_used = time.time()
                    return v.content
            raise ImageError("генерация заняла слишком много времени")

    async def txt2img(
        self, positive: str, negative: str, aspect: str = "square", seed: int | None = None, style: str = "realistic",
    ) -> bytes:
        style = style if style in STYLES else "realistic"
        preset = STYLES[style]
        await self.ensure_running()
        ckpt = await self.pick_checkpoint(style)
        w, h = ASPECTS.get(aspect, ASPECTS["square"])
        graph = build_txt2img(
            ckpt, positive, f"{negative}, {preset['neg']}" if negative else preset["neg"], w, h,
            self.cfg.img_steps or preset["steps"], self.cfg.img_cfg or preset["cfg"],
            self.cfg.img_sampler or preset["sampler"], self.cfg.img_scheduler or preset["scheduler"],
            seed if seed is not None else random.randint(0, 2**31 - 1), clip_skip=preset["clip_skip"],
            hires=self.cfg.img_hires,
        )
        log.info("txt2img style=%s ckpt=%s %dx%d hires=%s", style, ckpt, w, h, self.cfg.img_hires)
        try:
            return await self.run_graph(graph)
        finally:
            await self.free()

    async def upscalers(self) -> list[str]:
        async with httpx.AsyncClient(timeout=20) as c:
            r = await c.get(f"{self.cfg.comfy_url}/object_info/UpscaleModelLoader")
        if r.status_code != 200:
            return []
        try:
            opt = r.json()["UpscaleModelLoader"]["input"]["required"]["model_name"]
            return list(opt[1].get("options", []) if len(opt) > 1 and isinstance(opt[1], dict) and opt[0] == "COMBO" else opt[0])
        except (KeyError, IndexError, TypeError, ValueError):
            return []

    async def hd(
        self, image: bytes, positive: str, negative: str, width: int, height: int, style: str = "realistic",
        on_tile: Callable[[int, int], Awaitable[None]] | None = None,
    ) -> bytes:
        """The picture at width x height with fresh detail. A whole 2500 px picture does not fit SDXL into 8 GB (it
        crawls at minutes per step), so it is enlarged first (ESRGAN for anime, lanczos for photos) and then re-drawn
        in 1024 px tiles with a low denoise; the tiles are blended back with feathered seams."""
        style = style if style in STYLES else "realistic"
        preset = STYLES[style]
        await self.ensure_running()
        ckpt = await self.pick_checkpoint(style)
        names: list[str] = []
        try:
            # ESRGAN 4x of a 1100x1600 picture takes minutes on this laptop GPU; lanczos is instant and the tile pass
            # below draws the real detail anyway (build_model_upscale stays for a faster card: HD_UPSCALER)
            if self.cfg.img_hd_esrgan and style == "anime" and HD_UPSCALER in await self.upscalers():
                names.append(await self.upload(image))
                big = Image.open(io.BytesIO(await self.run_graph(build_model_upscale(names[-1], HD_UPSCALER, width, height))))
            else:
                big = Image.open(io.BytesIO(image)).convert("RGB").resize((width, height), Image.LANCZOS)
            big = big.convert("RGB")
            src = np.asarray(big, np.float32)
            acc = np.zeros_like(src)
            wsum = np.zeros(src.shape[:2], np.float32)
            xs, ys = tile_starts(width), tile_starts(height)
            tw, th = min(HD_TILE, width), min(HD_TILE, height)
            seed, total, i = random.randint(0, 2**31 - 1), len(xs) * len(ys), 0
            neg = f"{negative}, {preset['neg']}" if negative else preset["neg"]
            steps = max(12, int((self.cfg.img_steps or preset["steps"]) * 0.5))
            log.info("hd style=%s ckpt=%s %dx%d tiles=%d", style, ckpt, width, height, total)
            for y in ys:
                for x in xs:
                    i += 1
                    if on_tile:
                        await on_tile(i, total)
                    buf = io.BytesIO()
                    big.crop((x, y, x + tw, y + th)).save(buf, "PNG")
                    names.append(await self.upload(buf.getvalue()))
                    out = await self.run_graph(build_img2img(
                        ckpt, names[-1], positive, neg, steps, self.cfg.img_cfg or preset["cfg"],
                        self.cfg.img_sampler or preset["sampler"], self.cfg.img_scheduler or preset["scheduler"],
                        seed, clip_skip=preset["clip_skip"]))
                    tile = np.asarray(Image.open(io.BytesIO(out)).convert("RGB").resize((tw, th)), np.float32)
                    m = feather(tw, th, x > 0, y > 0, x + tw < width, y + th < height)
                    acc[y:y + th, x:x + tw] += tile * m[..., None]
                    wsum[y:y + th, x:x + tw] += m
            res = np.clip(acc / np.maximum(wsum, 1e-6)[..., None], 0, 255).astype(np.uint8)
            out_buf = io.BytesIO()
            Image.fromarray(res).save(out_buf, "PNG")
            return out_buf.getvalue()
        finally:
            self._forget(*names)
            await self.free()

    # ------------------------------------------------------------ photo editing
    async def missing_for_edit(self) -> list[str]:
        """What is not installed for photo editing (empty list = ready). Needs ComfyUI to be running for the node check."""
        miss = [f"models/inpaint/{f}" for f in (INPAINT_HEAD, INPAINT_PATCH) if not (self.cfg.models_dir / "inpaint" / f).is_file()]
        for sub in ("grounding-dino-tiny", "sam-vit-base"):
            if not (self.cfg.models_dir / "segment" / sub / "model.safetensors").is_file():
                miss.append(f"models/segment/{sub}")
        try:
            async with httpx.AsyncClient(timeout=20) as c:
                r = await c.get(f"{self.cfg.comfy_url}/object_info")
            have = set(r.json()) if r.status_code == 200 else set()
        except (httpx.HTTPError, ValueError):
            have = set()
        miss += [f"node {n}" for n in EDIT_NODES if have and n not in have]
        return miss

    async def upload(self, data: bytes, name: str | None = None) -> str:
        """Put an image into ComfyUI's input folder (the bot's own, data/comfy_in) and return its name."""
        name = name or f"pa_{uuid.uuid4().hex}.png"
        async with httpx.AsyncClient(timeout=60) as c:
            r = await c.post(
                f"{self.cfg.comfy_url}/upload/image", data={"type": "input", "overwrite": "true"},
                files={"image": (name, data, "image/png")},
            )
        if r.status_code != 200:
            raise ImageError(f"не удалось передать фото в ComfyUI: {r.text[:200]}")
        return r.json()["name"]

    def _forget(self, *names: str) -> None:
        for n in names:
            try:
                (self.in_dir / n).unlink(missing_ok=True)
            except OSError:
                pass

    async def _ready_for_edit(self) -> None:
        await self.ensure_running()
        miss = await self.missing_for_edit()
        if miss:
            raise ImageError("редактор фото не установлен: " + ", ".join(miss) + " (tools/download_models.py)")

    async def segment(self, image: bytes, phrase: str, pick: str = "all", also: str = "") -> bytes:
        """Mask (black/white PNG, same size as the image) of everything matching an English phrase."""
        await self._ready_for_edit()
        name = await self.upload(image)
        try:
            return await self.run_graph(build_textmask(name, phrase, pick=pick, also=also), "4")
        finally:
            self._forget(name)
            await self.free()

    async def edit(
        self, image: bytes, mask: bytes, positive: str, negative: str, style: str = "realistic",
        strength: float = 1.0, seed: int | None = None, prefill: str = "", context: float = 1.5,
    ) -> bytes:
        """Inpaint `mask` (white = change) of `image`; the rest of the photo is returned untouched."""
        style = style if style in STYLES else "realistic"
        preset = STYLES[style]
        await self._ready_for_edit()
        ckpt = await self.pick_checkpoint(style)
        img_name, mask_name = await self.upload(image), await self.upload(mask)
        graph = build_inpaint(
            ckpt, img_name, mask_name, positive, f"{negative}, {preset['neg']}" if negative else preset["neg"],
            self.cfg.img_steps or preset["steps"], self.cfg.img_cfg or preset["cfg"],
            self.cfg.img_sampler or preset["sampler"], self.cfg.img_scheduler or preset["scheduler"],
            seed if seed is not None else random.randint(0, 2**31 - 1), denoise=strength,
            clip_skip=preset["clip_skip"], prefill=prefill, context=context,
        )
        log.info("edit style=%s ckpt=%s denoise=%.2f prefill=%s", style, ckpt, strength, prefill or "-")
        try:
            return await self.run_graph(graph)
        finally:
            self._forget(img_name, mask_name)
            await self.free()
