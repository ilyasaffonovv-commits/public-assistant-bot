r"""Timing of the bot's picture path on a free machine: python -X utf8 tools/bench_images.py [N]
Refuses to run unless >= 5 GB RAM is free, nobody holds the GPU lock (GPU_LOCK_DIR) and no game is running.
Takes the lock itself while it works. Writes nothing but numbers (seconds): cold start of ComfyUI, first picture
(models loading), then N more pictures with the same settings (fixed seeds). Pictures are not saved."""
from __future__ import annotations

import os
import asyncio
import ctypes
import shutil
import statistics
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from assistant import config, imagegen  # noqa: E402

LOCK = Path(os.environ.get("GPU_LOCK_DIR", "gpu.lock.d"))


def free_ram_gb() -> float:
    class MS(ctypes.Structure):
        _fields_ = [("len", ctypes.c_ulong), ("load", ctypes.c_ulong), ("total", ctypes.c_ulonglong), ("avail", ctypes.c_ulonglong),
                    ("tp", ctypes.c_ulonglong), ("ap", ctypes.c_ulonglong), ("tv", ctypes.c_ulonglong), ("av", ctypes.c_ulonglong),
                    ("ext", ctypes.c_ulonglong)]
    m = MS()
    m.len = ctypes.sizeof(MS)
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
    return m.avail / 2**30


async def main(n: int) -> int:
    if free_ram_gb() < 5:
        print(f"Свободно ОЗУ {free_ram_gb():.1f} ГБ < 5: замер был бы нечестным, не запускаю.")
        return 1
    if "dota2.exe" in subprocess.run(["tasklist"], capture_output=True, text=True, check=False).stdout.lower():
        print("Запущена Dota, не запускаю.")
        return 1
    try:
        LOCK.mkdir()
    except FileExistsError:
        print("GPU занят другой сессией (gpu.lock.d есть), не запускаю.")
        return 1
    cfg = config.load()
    comfy = imagegen.Comfy(cfg)
    try:
        t = time.time()
        await comfy.ensure_running()
        print(f"старт ComfyUI: {time.time() - t:.1f} с")
        times = []
        for i in range(n + 1):
            t = time.time()
            await comfy.txt2img("a red fox in a snowy forest, photo, sharp focus", "", "portrait", seed=1000 + i)
            times.append(time.time() - t)
            print(f"картинка {i}: {times[-1]:.1f} с" + (" (первая, загрузка моделей)" if i == 0 else ""))
        if n:
            print(f"в среднем после первой: {statistics.mean(times[1:]):.1f} с")
    finally:
        comfy.stop()
        shutil.rmtree(LOCK, ignore_errors=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main(int(sys.argv[1]) if len(sys.argv) > 1 else 3)))
