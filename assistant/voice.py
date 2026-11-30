"""Voice messages -> text with a local Whisper (faster-whisper, CPU, int8). Free, nothing leaves the machine.

The model (Systran/faster-whisper-small, ~480 MB) lives in models/whisper/small and is loaded on the first voice message;
it is dropped again after a few idle minutes so it does not hold RAM for nothing. One recording at a time."""

from __future__ import annotations

import asyncio
import importlib.util
import io
import logging
from dataclasses import dataclass
from pathlib import Path

log = logging.getLogger("assistant.voice")

SAMPLE_RATE = 16000
MAX_SECONDS_GUEST = 180
MAX_SECONDS_OWNER = 600
IDLE_UNLOAD = 600.0
TRANSCRIBE_TIMEOUT = 420.0


class VoiceError(Exception):
    """The message is safe to show to the user."""


@dataclass
class Transcript:
    text: str
    language: str
    seconds: float


class Transcriber:
    def __init__(self, model_dir: Path, idle_unload: float = IDLE_UNLOAD) -> None:
        self.model_dir = model_dir
        self.idle_unload = idle_unload
        self._model = None
        self._lock = asyncio.Lock()
        self._timer: asyncio.TimerHandle | None = None

    @property
    def waiting(self) -> bool:
        return self._lock.locked()

    def available(self) -> bool:
        return (self.model_dir / "model.bin").is_file() and importlib.util.find_spec("faster_whisper") is not None

    def _load(self):
        if self._model is None:
            from faster_whisper import WhisperModel
            self._model = WhisperModel(str(self.model_dir), device="cpu", compute_type="int8", cpu_threads=4)
            log.info("whisper loaded from %s", self.model_dir)
        return self._model

    def unload(self) -> None:
        if self._model is not None:
            self._model = None
            log.info("whisper unloaded (idle)")

    def _work(self, data: bytes, max_seconds: int) -> Transcript:
        from faster_whisper.audio import decode_audio
        try:
            audio = decode_audio(io.BytesIO(data), sampling_rate=SAMPLE_RATE)
        except Exception:  # noqa: BLE001 - PyAV raises many kinds of errors for a broken file
            raise VoiceError("Не смогла открыть это аудио. Пришли голосовое ещё раз или напиши текстом.") from None
        seconds = len(audio) / SAMPLE_RATE
        if seconds < 0.4:
            raise VoiceError("Голосовое слишком короткое, ничего не расслышала.")
        if seconds > max_seconds + 3:
            raise VoiceError(f"Голосовое длиннее {max_seconds // 60} мин — такие не расшифровываю. Раздели на части или напиши текстом.")
        model = self._load()
        segments, info = model.transcribe(audio, beam_size=2, vad_filter=True, condition_on_previous_text=False,
                                          temperature=0.0)
        text = " ".join(s.text.strip() for s in segments).strip()
        return Transcript(text, getattr(info, "language", "") or "", seconds)

    async def transcribe(self, data: bytes, max_seconds: int = MAX_SECONDS_GUEST) -> Transcript:
        if not self.available():
            raise VoiceError("Расшифровка голосовых сейчас не установлена. Напиши текстом, пожалуйста.")
        async with self._lock:
            if self._timer:
                self._timer.cancel()
            try:
                tr = await asyncio.wait_for(asyncio.to_thread(self._work, data, max_seconds), TRANSCRIBE_TIMEOUT)
            except asyncio.TimeoutError:
                self.unload()
                raise VoiceError("Расшифровка заняла слишком много времени. Попробуй короче или напиши текстом.") from None
            except VoiceError:
                raise
            except Exception as exc:  # noqa: BLE001
                log.exception("whisper failed")
                self.unload()
                raise VoiceError("Не получилось расшифровать голосовое. Напиши текстом, пожалуйста.") from exc
            finally:
                self._timer = asyncio.get_running_loop().call_later(self.idle_unload, self.unload)
        if not tr.text:
            raise VoiceError("Не расслышала речь в этом голосовом. Скажи ещё раз поближе к микрофону или напиши текстом.")
        return tr
