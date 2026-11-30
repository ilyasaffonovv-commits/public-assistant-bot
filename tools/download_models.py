"""Downloads the models used by photo editing (stage 2) and by pictures with the sender's face (stage 3) into ./models.
Free sources only (HuggingFace).

    venv\\Scripts\\python.exe tools\\download_models.py            # everything needed
    venv\\Scripts\\python.exe tools\\download_models.py --list     # what would be downloaded
    venv\\Scripts\\python.exe tools\\download_models.py --only inpaint faces identity depth reference

Groups: inpaint, segment, faces (stage 2); identity (IP-Adapter plus-face + CLIP-H + SFace), depth (Depth Anything V2 small
+ T2I-Adapter depth), reference (a second IP-Adapter for clothes / background of a reference photo, optional) (stage 3).

Files are resumable and verified (size, and sha256 for large files when HuggingFace publishes it).
Nothing outside ./models is touched.
"""

from __future__ import annotations

import argparse
import hashlib
import sys
import time
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parent.parent
MODELS = ROOT / "models"
HF = "https://huggingface.co"

# group -> list of (repo, file in repo, destination relative to ./models, licence note)
MANIFEST: dict[str, list[tuple[str, str, str, str]]] = {
    # Fooocus inpaint patch for any regular SDXL checkpoint (OpenRAIL)
    "inpaint": [
        ("lllyasviel/fooocus_inpaint", "fooocus_inpaint_head.pth", "inpaint/fooocus_inpaint_head.pth", "OpenRAIL"),
        ("lllyasviel/fooocus_inpaint", "inpaint_v26.fooocus.patch", "inpaint/inpaint_v26.fooocus.patch", "OpenRAIL"),
    ],
    # text -> object boxes (GroundingDINO tiny) and boxes -> masks (SAM base); both Apache-2.0, loaded by transformers
    "segment": [
        *[("IDEA-Research/grounding-dino-tiny", f, f"segment/grounding-dino-tiny/{f}", "Apache-2.0") for f in (
            "config.json", "preprocessor_config.json", "tokenizer.json", "tokenizer_config.json", "vocab.txt",
            "special_tokens_map.json", "added_tokens.json", "model.safetensors")],
        *[("facebook/sam-vit-base", f, f"segment/sam-vit-base/{f}", "Apache-2.0") for f in (
            "config.json", "preprocessor_config.json", "model.safetensors")],
    ],
    # face detector (MIT) and age bucket classifier for the "no suggestive edits of minors" rule (Apache-2.0)
    "faces": [
        ("opencv/face_detection_yunet", "face_detection_yunet_2023mar.onnx", "faces/face_detection_yunet_2023mar.onnx", "MIT"),
        ("onnx-community/fairface_age_image_detection-ONNX", "onnx/model.onnx", "faces/fairface_age.onnx", "Apache-2.0"),
        ("onnx-community/fairface_age_image_detection-ONNX", "config.json", "faces/fairface_age.config.json", "Apache-2.0"),
    ],
    # identity guidance (Apache-2.0), used by IPAdapter_plus: "the same face" in genre variations and reference repeats;
    # SFace (OpenCV zoo, Apache-2.0) measures how close a result's face is to the sender's (a quality gate, never stored)
    "identity": [
        ("opencv/face_recognition_sface", "face_recognition_sface_2021dec.onnx",
         "faces/face_recognition_sface_2021dec.onnx", "Apache-2.0"),
        ("h94/IP-Adapter", "sdxl_models/ip-adapter-plus-face_sdxl_vit-h.safetensors",
         "ipadapter/ip-adapter-plus-face_sdxl_vit-h.safetensors", "Apache-2.0"),
        ("h94/IP-Adapter", "models/image_encoder/model.safetensors",
         "clip_vision/CLIP-ViT-H-14-laion2B-s32B-b79K.safetensors", "Apache-2.0"),
    ],
    # "repeat this photo" (pose + composition of a reference, the sender's face): depth map (Depth Anything V2 small)
    # drives a T2I-Adapter depth for SDXL (TencentARC, Apache-2.0; 158 MB, light on an 8 GB card); a second IP-Adapter
    # (the reference with its faces blurred out) carries the clothes, light and background
    "depth": [
        *[("depth-anything/Depth-Anything-V2-Small-hf", f, f"depth/depth-anything-v2-small/{f}", "Apache-2.0") for f in (
            "config.json", "preprocessor_config.json", "model.safetensors")],
        ("TencentARC/t2i-adapter-depth-midas-sdxl-1.0", "diffusion_pytorch_model.fp16.safetensors",
         "controlnet/t2i-adapter-depth-midas-sdxl-1.0.fp16.safetensors", "Apache-2.0"),
    ],
    "reference": [
        ("h94/IP-Adapter", "sdxl_models/ip-adapter-plus_sdxl_vit-h.safetensors",
         "ipadapter/ip-adapter-plus_sdxl_vit-h.safetensors", "Apache-2.0"),
    ],
    # voice messages -> text (faster-whisper small, CTranslate2 int8 on the CPU, MIT; ~480 MB), see assistant/voice.py
    "voice": [
        *[("Systran/faster-whisper-small", f, f"whisper/small/{f}", "MIT") for f in (
            "config.json", "tokenizer.json", "vocabulary.txt", "model.bin")],
    ],
}


def remote_meta(client: httpx.Client, repo: str, path: str) -> tuple[int, str]:
    """(size, sha256 or '') from the HuggingFace tree API."""
    folder, _, _name = path.rpartition("/")
    for attempt in range(1, 9):  # the first TLS handshake to the API sometimes drops
        try:
            r = client.get(f"{HF}/api/models/{repo}/tree/main/{folder}".rstrip("/"))
            r.raise_for_status()
            break
        except httpx.HTTPError as exc:
            if attempt == 8:
                raise
            print(f"  {repo}: {type(exc).__name__}, retry {attempt}/8", flush=True)
            time.sleep(3 * attempt)
    for item in r.json():
        if item.get("path") == path:
            return int(item.get("size", 0)), (item.get("lfs") or {}).get("oid", "")
    raise SystemExit(f"{repo}/{path}: not found on HuggingFace")


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def fetch(client: httpx.Client, repo: str, path: str, dest: Path) -> None:
    size, sha = remote_meta(client, repo, path)
    if dest.is_file() and dest.stat().st_size == size and (not sha or sha256_of(dest) == sha):
        print(f"ok      {dest.relative_to(ROOT)} ({size / 1e6:.1f} MB)")
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    for attempt in range(1, 31):  # connections to the CDN drop now and then: resume where we stopped
        have = part.stat().st_size if part.is_file() else 0
        if have == size:
            break
        headers = {"Range": f"bytes={have}-"} if have else {}
        try:
            with client.stream("GET", f"{HF}/{repo}/resolve/main/{path}", headers=headers, follow_redirects=True) as r:
                if r.status_code == 416:  # already complete
                    break
                r.raise_for_status()
                resumed = bool(have) and r.status_code == 206
                with part.open("ab" if resumed else "wb") as f:
                    done = have if resumed else 0
                    last = 0.0
                    for block in r.iter_bytes(1 << 20):
                        f.write(block)
                        done += len(block)
                        if done - last >= 25e6:
                            last = done
                            print(f"  {dest.name}: {done / 1e6:8.1f} / {size / 1e6:.1f} MB", flush=True)
        except httpx.HTTPError as exc:
            print(f"  {dest.name}: {type(exc).__name__}, retry {attempt}/30 (resuming)", flush=True)
            time.sleep(min(5 * attempt, 30))
    if part.stat().st_size != size:
        raise SystemExit(f"{dest.name}: size mismatch ({part.stat().st_size} != {size}), run again to resume")
    if sha and sha256_of(part) != sha:
        part.unlink()
        raise SystemExit(f"{dest.name}: sha256 mismatch, file removed, run again")
    part.replace(dest)
    print(f"done    {dest.relative_to(ROOT)} ({size / 1e6:.1f} MB)")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="+", choices=sorted(MANIFEST), help="download only these groups")
    ap.add_argument("--list", action="store_true")
    args = ap.parse_args()
    groups = args.only or list(MANIFEST)
    if args.list:
        for g in MANIFEST:
            print(f"[{g}]{'' if g in groups else '  (not selected)'}")
            for repo, path, dest, lic in MANIFEST[g]:
                print(f"  {repo}/{path} -> models/{dest}  [{lic}]")
        return 0
    with httpx.Client(timeout=httpx.Timeout(60, read=120), headers={"User-Agent": "PublicAssistant-model-fetch"}) as client:
        for g in groups:
            print(f"== {g}")
            for repo, path, dest, _lic in MANIFEST[g]:
                fetch(client, repo, path, MODELS / dest)
    return 0


if __name__ == "__main__":
    sys.exit(main())
