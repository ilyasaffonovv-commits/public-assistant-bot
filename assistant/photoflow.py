"""Photo flows that build a NEW picture around the sender's face (several genres from one photo, "repeat this photo
with me") and albums. A mixin of core.Assistant: it relies on the helpers the assistant already has (quotas, owner log,
GPU slot, NudeNet guard, face/age check), so none of the safety gates can be skipped here.

Policy, stricter than for ordinary edits because the face is regenerated:
  * a guest's face comes only from the guest's own photo: a photo with another person claimed ("это моя бывшая"), a famous
    person, "рядом со мной" (two people) is refused for guests; the OWNER may use any face he sends (a photo of someone
    else, two people in one picture) — those texts are not refused for him;
  * for everyone: no face, a too small face, or a child/teen (or an age check that failed) is refused; nudity and sexual or
    undressing requests are refused (the owner too), and so is any result NudeNet flags;
  * several people on the photo: the sender says which one is them («я слева», «третий слева», a number on the photo
    that the bot sends back); the other faces are blurred out of the crop that feeds the likeness model, only the
    chosen face needs to pass the age check;
  * a reference photo gives pose, layout, light and clothes only: its faces are blurred out before anything sees them,
    it must show exactly one adult-looking person and must pass NudeNet;
  * every result goes through NudeNet (fails closed), the age check (a result that reads as younger is dropped) and the
    likeness check (another face is dropped); the owner log gets every input and every result."""

from __future__ import annotations

import asyncio
import io
import logging
import random
import time
from dataclasses import dataclass
from typing import TYPE_CHECKING, Awaitable, Callable

from PIL import Image

from assistant import identity, photoedit, safety
from assistant.imagegen import ImageError

if TYPE_CHECKING:
    from assistant.core import PendingPhoto, Photo, Reply, Status
    from assistant.db import User

log = logging.getLogger("assistant.photoflow")

Deliver = Callable[["Photo"], Awaitable[None]]

REFUSE_CHILD = ("На фото, вероятно, ребёнок или подросток — новые картинки с таким лицом не делаю. "
                "Обычная правка (фон, цвет одежды или волос, стиль) — пожалуйста.")
REFUSE_REF_CHILD = "На референсе, вероятно, ребёнок или подросток — такой кадр не повторяю. Пришли другой референс."
REFUSE_NO_AGE = "Не получилось проверить возраст по фото, поэтому такие картинки не делаю. Попробуй чуть позже."
NEED_OWN_PHOTO = ("Чтобы повторить кадр с тобой, нужно два фото: сначала твоё (лицом ко мне, крупно, в кадре только ты), "
                  "потом референс с подписью «повтори». Можно одним альбомом: первое — ты, второе — референс.")
EXAMPLES_VAR = "«сделай 4 фото меня в разных жанрах», «сделай меня в жанре киберпанк и нуар»"
EXAMPLES_PHOTO = ("«сделай 4 фото меня в разных жанрах» (одно твоё фото) или «повтори это фото со мной» "
                  "(твоё фото, затем референс)")
SEND_PHOTO_FIRST = "Пришли своё фото (лицом ко мне, в кадре только ты) — и сделаю. Например: " + EXAMPLES_VAR + "."
JOBS_NOTE = "Лицо беру только с твоего фото; стопроцентного сходства это не гарантирует."
REPEAT_NOTE = "Лицо — с твоего фото; поза и общий вид — с референса."
PAIR_NOTE = "Лица — с двух присланных фото; на общем кадре лица мельче, поэтому сходство слабее, чем на портрете."
OWNER_ONLY = ("Чужое лицо и сцены «рядом со мной» доступны только владельцу бота. Своё лицо — пожалуйста: "
              "«сделай 4 фото меня в разных жанрах» или «повтори это фото со мной».")
OWNER_FACE_MATCH = 0.50  # SFace cosine; its own same-person threshold is 0.363, this one is stricter to avoid false refusals
OWNER_FACE_REFUSE = ("Это лицо принадлежит владельцу бота — с ним картинки делает только он сам. "
                     "Пришли своё собственное фото.")
NEED_TWO_PHOTOS = ("Для такой сцены нужно два фото: сначала твоё (или первого человека), потом второго человека с подписью, "
                   "например «сделай его рядом со мной». Можно одним альбомом: первое — ты, второе — он.")
WHO_ASK = ("На фото несколько человек. Напиши, кто из них ты: номер над лицом (считаю слева направо) или словами — "
           "«я слева», «я справа», «я третий слева».")
WHO_AGAIN = "Не поняла, кто из них ты. Напиши номер с фото (например «2») или «я слева» / «я справа» / «я в центре»."
PAIR_OTHER_MANY = ("На фото с ним несколько лиц, а мне нужен кадр, где он один (или крупно). Пришли другое фото "
                   "или обрежь это.")


class NeedWho(Exception):
    """Several people are in the photo and the sender has not said which one they are (or the answer fits nobody)."""

    def __init__(self, png: bytes, faces: list[photoedit.Face], note: str = "") -> None:
        super().__init__(note or "which face?")
        self.png, self.faces, self.note = png, faces, note


def _tag(tag: str, i: int) -> str:
    """Files in the owner's log are named <second>_<tag>.png: pictures of one request need different tags (letters only,
    so that the «original as a file» button accepts the name)."""
    return tag if i == 0 else tag + "bcdefghijk"[min(i, 10) - 1]


def _size(png: bytes) -> tuple[int, int]:
    with Image.open(io.BytesIO(png)) as im:
        return im.size


@dataclass
class Job:
    label: str
    positive: str
    negative: str
    style: str = "realistic"
    aspect: str = "portrait"
    reference: bytes | None = None     # the reference photo with its faces blurred out
    partner: bytes | None = None       # a crop of the second person's face (a picture of two)
    partner_left: bool = False         # the second person stands on the sender's left


class PhotoFlows:
    """Mixed into core.Assistant."""

    _matcher_obj: identity.FaceMatcher | None = None

    # ------------------------------------------------------------------------------------------- helpers
    @property
    def matcher(self) -> identity.FaceMatcher:
        if self._matcher_obj is None:
            self._matcher_obj = identity.FaceMatcher(self.cfg.models_dir / "faces")
        return self._matcher_obj

    @matcher.setter
    def matcher(self, value) -> None:
        self._matcher_obj = value

    def img_left(self, user: "User") -> int | None:
        """Pictures this user may still make today (None = no limit)."""
        if self.is_owner(user):
            return None
        limit = user.lim_images if user.lim_images is not None else self.cfg.max_images_day
        return max(0, limit - self.db.usage_get(user.id, self.today(), "img"))

    def fresh_prior(self, uid: int) -> bytes | None:
        """The photo this user sent last (still waiting or just used), if it is recent: the candidate «own photo»."""
        from assistant.core import PENDING_TTL  # noqa: PLC0415

        p = self._pending.get(uid)
        return p.png if p is not None and time.time() - p.ts <= PENDING_TTL else None

    async def _refuse(self, bot, user: "User", why: str, request: str, text: str) -> "Reply":
        from assistant.core import Reply  # noqa: PLC0415

        await self.note(bot, user, "var_blocked", f"{why}: {request}")
        return Reply(text)

    # --------------------------------------------------------------------------------------------- routing
    async def _photo_request(self, bot, user: "User", pend: "PendingPhoto", text: str, status: "Status",
                             from_pending: bool, deliver: Deliver | None = None) -> "Reply | None":
        """A photo + words: several genres, repeat of a reference, or an ordinary edit (None = not a request, from_pending)."""
        from assistant.core import Reply  # noqa: PLC0415

        if pend.ask:  # the sender was asked which of the people on the photo they are
            if (reply := await self._answer_who(bot, user, pend, text, status, deliver)) is not None:
                return reply
        together = identity.wants_together(text) and not identity.wants_repeat(text)
        if (together or identity.wants_his_look(text)) and pend.awaiting:
            if not self.is_owner(user):
                if pend.prior is not None:  # two photos and a face that is not (provably) the guest's own
                    await self.note(bot, user, "var_blocked", f"owner only: {text}")
                    return Reply(OWNER_ONLY)
            elif pend.prior is None:
                await self.note(bot, user, "var_blocked", f"no second photo: {text}")
                return Reply(NEED_TWO_PHOTOS)
            else:
                return await self._two_people(bot, user, pend.prior, pend.png, text, status, deliver, together)
        repeat = identity.wants_repeat(text) and not identity.wants_variations(text)
        if repeat and pend.awaiting:
            if pend.prior is None:
                await self.note(bot, user, "var_blocked", f"no own photo for a repeat: {text}")
                return Reply(NEED_OWN_PHOTO)
            own, ref = pend.prior, pend.png
            if identity.SWAP_RX.search(text):
                own, ref = ref, own
            reply = await self.repeat(bot, user, [own], ref, text, status, deliver)
            reply.text = ("Считала так: твоё фото — первое из двух, референс — последнее (наоборот — напиши «наоборот»).\n"
                          + reply.text).strip()
            return reply
        if repeat and not pend.awaiting:
            return Reply(NEED_OWN_PHOTO)
        if identity.wants_variations(text):
            return await self.variations(bot, user, [pend.png], text, status, deliver)
        return await self._edit(bot, user, pend, text, status, from_pending)

    async def _two_people(self, bot, user: "User", first: bytes, last: bytes, text: str, status: "Status",
                          deliver: Deliver | None, together: bool) -> "Reply":
        """Owner only: «сделай его рядом со мной» (both faces in one picture) or «сделай его в моём образе» (his face
        on the sender's look). The first photo is the sender's, the last is the other person's."""
        if identity.SWAP_RX.search(text):
            first, last = last, first
        if together:
            reply = await self.together(bot, user, first, last, text, status, deliver)
            how = "первое фото — ты, второе — второй человек"
        else:  # his face (last photo) on my look (first photo)
            reply = await self.repeat(bot, user, [last], first, text, status, deliver)
            how = "первое фото — ты (берём твой образ), второе — тот, чьё лицо ставим"
        reply.text = (f"Считала так: {how} (наоборот — напиши «наоборот»).\n" + reply.text).strip()
        return reply

    def variations_without_photo(self, text: str) -> "Reply | None":
        """«сделай 4 фото меня в разных жанрах» with no photo at all: ask for the photo instead of chatting about it."""
        from assistant.core import Reply  # noqa: PLC0415

        return Reply(SEND_PHOTO_FIRST) if identity.wants_variations(text) else None

    async def receive_photos(self, bot, user: "User", images: list[bytes], caption: str, status: "Status",
                             deliver: Deliver | None = None) -> "Reply":
        """An album (several photos in one message). One photo goes the ordinary way."""
        from assistant.core import PendingPhoto, Reply  # noqa: PLC0415

        if len(images) == 1:
            return await self.receive_photo(bot, user, images[0], caption, status, deliver=deliver)
        async with self._user_locks[user.id]:
            if not self.cfg.images_enabled:
                return Reply("Работа с фото сейчас выключена.")
            if msg := self.rate_limited(user):
                return Reply(msg)
            try:
                imgs = [photoedit.load_image(d) for d in images]
            except photoedit.BadImage as exc:
                await self.note(bot, user, "system", f"bad photo in album: {exc}")
                return Reply(f"Не смогла открыть одно из фото: {exc}. Пришли другое (JPG или PNG).")
            caption = (caption or "").strip()
            together = identity.wants_together(caption) and not identity.wants_repeat(caption)
            if caption and (together or identity.wants_his_look(caption)):
                if not self.is_owner(user):
                    await self.note(bot, user, "var_blocked", f"owner only: {caption}")
                    return Reply(OWNER_ONLY)
                return await self._two_people(bot, user, imgs[0].png, imgs[1].png, caption, status, deliver, together)
            if caption and identity.wants_repeat(caption) and not identity.wants_variations(caption):
                own, ref = imgs[0], imgs[1]
                if identity.SWAP_RX.search(caption):
                    own, ref = ref, own
                reply = await self.repeat(bot, user, [own.png], ref.png, caption, status, deliver)
                reply.text = ("Считала так: первое фото — ты, второе — референс (если наоборот, напиши «наоборот»).\n"
                              + reply.text).strip()
                return reply
            if caption and identity.wants_variations(caption):
                return await self.variations(bot, user, [i.png for i in imgs[:identity.MAX_SOURCE_PHOTOS]], caption, status, deliver)
            first = imgs[0]
            prior = self.fresh_prior(user.id)
            pend = PendingPhoto(first.png, first.width, first.height, time.time(), awaiting=True, prior=prior)
            for k, im in enumerate(imgs):
                self.ulog.save_image(user, im.png, _tag("photo_in", k))
            await self.note(bot, user, "photo_in",
                            f"[альбом из {len(imgs)} фото{', подпись: ' + caption if caption else ''}]", photo=first.png)
            if not caption:
                self._pending[user.id] = pend
                return Reply(f"Получила {len(imgs)} фото. Что с ними сделать? Например: {EXAMPLES_PHOTO}.")
            reply = await self._edit(bot, user, pend, caption, status, from_pending=False)
            if reply is None:
                return Reply(f"Не поняла, что сделать. Например: {EXAMPLES_PHOTO}.")
            reply.text = ("Из альбома правлю первое фото (остальные не трогаю).\n" + reply.text).strip()
            return reply

    # ---------------------------------------------------------------------------------- the sender's face
    async def _answer_who(self, bot, user: "User", pend: "PendingPhoto", text: str, status: "Status",
                          deliver: Deliver | None) -> "Reply | None":
        """The reply to «which of them are you?» runs the waiting request with the chosen face. None = the text is not
        an answer but a new request about this photo."""
        from assistant.core import Reply  # noqa: PLC0415

        spot = identity.pick_answer(text)
        if spot is None:
            new = identity.wants_variations(text) or identity.wants_repeat(text) or identity.wants_together(text)
            if len(text.strip()) <= 40 and not new:
                return Reply(WHO_AGAIN)
            pend.ask = ""
            return None
        ask, kind, pngs, ref = pend.ask, pend.ask_kind, pend.ask_pngs or [pend.png], pend.ask_ref
        pend.ask = ""
        if kind == "ref" and ref is not None:
            return await self.repeat(bot, user, pngs, ref, ask, status, deliver, spot=spot)
        if kind == "pair" and ref is not None:
            return await self.together(bot, user, pngs[0], ref, ask, status, deliver, spot=spot)
        return await self.variations(bot, user, pngs, ask, status, deliver, spot=spot)

    async def _ask_who(self, bot, user: "User", q: NeedWho, kind: str, text: str, pngs: list[bytes],
                       ref: bytes | None = None) -> "Reply":
        """Send the photo with numbered faces and wait for the sender to say which one is them."""
        from assistant.core import PendingPhoto, Photo, Reply  # noqa: PLC0415

        w, h = _size(q.png)
        self._pending[user.id] = PendingPhoto(q.png, w, h, time.time(), awaiting=True, ask=text, ask_kind=kind,
                                              ask_pngs=list(pngs), ask_ref=ref)
        numbered = await asyncio.to_thread(identity.number_faces, q.png, q.faces)
        await self.note(bot, user, "var_req", f"[спросила, кто из {len(q.faces)} людей на фото — отправитель] {text}", photo=numbered)
        return Reply((q.note + WHO_ASK).strip(), [Photo(numbered, "Кто из них ты? Номера — слева направо.")])

    async def _screen(self, bot, user: "User", request: str) -> "Reply | None":
        """The text gates of every flow that makes a new face. The owner may name anybody (no «other person» / face-swap
        refusals); nudity, sex, undressing, children and violence are refused for everyone."""
        owner = self.is_owner(user)
        if not owner and identity.other_person_claimed(request):
            return await self._refuse(bot, user, "other_person", request, identity.REFUSE_OTHER_PERSON)
        text = safety.FACE_SWAP_RX.sub(" ", request) if owner else request
        v = safety.check_edit_request(text, restricted=False, faces_present=True)
        if not v.ok:
            return await self._refuse(bot, user, v.code, request, v.message)
        if safety.minor_mentioned(request):
            return await self._refuse(bot, user, "minor_mentioned", request, REFUSE_CHILD)
        return None

    async def _face_of(self, bot, user: "User", png: bytes, request: str, spot: identity.Spot | None,
                       whose: str = "own") -> "tuple[bytes, bytes, int] | Reply":
        """The face to copy from one photo: (crop, picture to measure likeness on, face area) or a refusal. Several faces:
        the one `spot` points at (own photo), else NeedWho; the second person's photo (whose="other") must show one face.
        The other faces are blurred out of the crop."""
        tag = "" if whose == "own" else "other: "
        who = "ты" if whose == "own" else "он"
        inp = await self.guard.acheck(png)
        if not inp.ok:
            text = safety.REFUSE_INPUT_NSFW if inp.code == "nsfw_output" else inp.message
            return await self._refuse(bot, user, f"{tag}input_{inp.code} {inp.labels}", request, text)
        rep = await self.faces.aanalyze(png)
        if not rep.ok:
            return await self._refuse(bot, user, f"{tag}age check failed: {rep.error}", request, REFUSE_NO_AGE)
        reliable = [f for f in rep.faces if f.reliable]
        if not rep.faces:
            return await self._refuse(bot, user, f"{tag}no face", request,
                                      f"Не вижу на фото лица. Пришли фото, где {who} крупно и лицом ко мне.")
        if len(reliable) > 1:
            if whose != "own":
                return await self._refuse(bot, user, f"{tag}several faces", request, PAIR_OTHER_MANY)
            face = identity.pick_face(reliable, spot) if spot else None
            if face is None:
                note = f"Не нашла «{identity.spot_phrase(spot)}»: на фото лиц — {len(reliable)}. " if spot else ""
                raise NeedWho(png, reliable, note)
        elif not reliable:
            return await self._refuse(bot, user, f"{tag}face too small", request,
                                      "Лицо на фото слишком мелкое. Пришли фото покрупнее, чтобы лицо занимало заметную часть кадра.")
        else:
            face = reliable[0]
        if face.minor_prob >= photoedit.MINOR_THRESHOLD:
            return await self._refuse(bot, user, f"{tag}minor likely ({face.minor_prob:.2f})", request, REFUSE_CHILD)
        if min(face.w, face.h) < identity.MIN_FACE_SIDE:
            return await self._refuse(bot, user, f"{tag}face too small", request,
                                      "Лицо на фото слишком мелкое. Пришли фото покрупнее, чтобы лицо занимало заметную часть кадра.")
        others = [f for f in rep.faces if f is not face]
        base = await asyncio.to_thread(identity.blank_faces, png, others) if others else png
        crop = await asyncio.to_thread(identity.face_crop, base, face)
        if whose == "own" and not self.is_owner(user):  # the owner's face is his: a guest may not pass it off as theirs
            sim = await asyncio.to_thread(self.matcher.owner_similarity, crop, self.cfg.owner_face_ref)
            if sim is not None and sim >= OWNER_FACE_MATCH:
                return await self._refuse(bot, user, "owner_face", request, OWNER_FACE_REFUSE)
        return crop, (crop if others else png), face.w * face.h

    async def _own_faces(self, bot, user: "User", pngs: list[bytes], request: str,
                         spot: identity.Spot | None = None) -> "tuple[list[bytes], bytes] | Reply":
        """Face crops of the sender (one per photo) and the picture to compare results with, or a refusal (a Reply).
        Raises NeedWho when a photo shows several people and the sender has not said which one they are."""
        if (stop := await self._screen(bot, user, request)) is not None:
            return stop
        self.prewarm_images()  # the face checks below take seconds; ComfyUI starts meanwhile
        spot = spot or identity.pick_spot(request)
        crops: list[bytes] = []
        best: tuple[int, bytes] = (0, pngs[0])
        for png in pngs:
            got = await self._face_of(bot, user, png, request, spot)
            if not isinstance(got, tuple):
                return got
            crop, match, area = got
            crops.append(crop)
            if area > best[0]:
                best = (area, match)
        return crops, best[1]

    # ------------------------------------------------------------------------------------- the two requests
    async def variations(self, bot, user: "User", pngs: list[bytes], text: str, status: "Status",
                         deliver: Deliver | None = None, spot: identity.Spot | None = None) -> "Reply":
        """N pictures of the sender in different genres, delivered one by one as they are ready."""
        from assistant.core import PendingPhoto, Reply  # noqa: PLC0415

        text = text.strip()[:600]
        if not self.cfg.images_enabled:
            return Reply("Работа с фото сейчас выключена.")
        if msg := self.check_quota(user, "img"):
            return Reply(msg)
        for k, png in enumerate(pngs):
            self.ulog.save_image(user, png, _tag("photo_in", k))
        await self.note(bot, user, "var_req", text, photo=pngs[0])
        await self._stage(status, "🖌 Принято. Смотрю фото")
        try:
            own = await self._own_faces(bot, user, pngs, text, spot)
        except NeedWho as q:
            return await self._ask_who(bot, user, q, "var", text, pngs)
        if not isinstance(own, tuple):
            return own
        crops, match_png = own
        n = identity.count_in(text, default=4)
        left = self.img_left(user)
        if left is not None:
            n = min(n, left)
        genres = identity.pick_genres(text, n)[:n]
        if not genres:
            return Reply("Не поняла, какие жанры нужны. Например: " + EXAMPLES_VAR + ".")
        subject = identity.subject_word(text)
        jobs = [Job(g.label, identity.genre_prompt(g, subject), identity.COMMON_NEGATIVE, g.style) for g in genres]
        for j in jobs:  # the prompts come from our own table, but they pass the same screen as any request
            v = safety.check_edit_request(j.positive, restricted=False, faces_present=True)
            if not v.ok:
                log.error("genre prompt rejected by safety: %s (%s)", j.label, v.code)
                return Reply("Этот жанр сейчас недоступен, попробуй другой.")
        reply = await self._render_jobs(bot, user, jobs, crops, match_png, text, status, deliver, kind="var")
        w, h = _size(pngs[0])
        self._pending[user.id] = PendingPhoto(pngs[0], w, h, time.time(), awaiting=False)
        return reply

    async def repeat(self, bot, user: "User", own_pngs: list[bytes], ref_png: bytes, text: str, status: "Status",
                     deliver: Deliver | None = None, spot: identity.Spot | None = None) -> "Reply":
        """The reference photo's pose, layout, light and clothes with the sender's face."""
        from assistant.core import PendingPhoto, Reply  # noqa: PLC0415

        text = text.strip()[:600]
        if not self.cfg.images_enabled:
            return Reply("Работа с фото сейчас выключена.")
        if msg := self.check_quota(user, "img"):
            return Reply(msg)
        for k, p in enumerate(own_pngs):
            self.ulog.save_image(user, p, _tag("photo_in", k))
        self.ulog.save_image(user, ref_png, "ref_in")
        await self.note(bot, user, "var_req", f"[повтор референса] {text}", photo=ref_png)
        await self._stage(status, "🖌 Принято. Смотрю оба фото")
        try:
            own = await self._own_faces(bot, user, own_pngs, text, spot)
        except NeedWho as q:
            return await self._ask_who(bot, user, q, "ref", text, own_pngs, ref_png)
        if not isinstance(own, tuple):
            return own
        crops, match_png = own
        inp = await self.guard.acheck(ref_png)
        if not inp.ok:
            out = safety.REFUSE_INPUT_NSFW if inp.code == "nsfw_output" else inp.message
            return await self._refuse(bot, user, f"reference_{inp.code} {inp.labels}", text, out)
        rep = await self.faces.aanalyze(ref_png)
        if not rep.ok:
            return await self._refuse(bot, user, f"reference age check failed: {rep.error}", text, REFUSE_NO_AGE)
        if rep.minor_likely:
            return await self._refuse(bot, user, "reference: minor likely", text, REFUSE_REF_CHILD)
        reliable = [f for f in rep.faces if f.reliable]
        if len(reliable) != 1 or len(rep.faces) != 1:
            why = "на референсе не видно лица, возраст проверить не могу" if not reliable else "на референсе несколько людей"
            return await self._refuse(bot, user, f"reference: {len(rep.faces)} faces", text,
                                      f"Пока повторяю только кадры с одним человеком: {why}. Пришли другой референс.")
        blank = await asyncio.to_thread(identity.blank_faces, ref_png, rep.faces)
        job = Job("повтор референса", identity.REFERENCE_PROMPT.format(s=identity.subject_word(text)),
                  identity.COMMON_NEGATIVE, "realistic", identity.pick_aspect_for(*_size(ref_png)), reference=blank)
        reply = await self._render_jobs(bot, user, [job], crops, match_png, text, status, deliver, kind="ref")
        w, h = _size(own_pngs[0])
        self._pending[user.id] = PendingPhoto(own_pngs[0], w, h, time.time(), awaiting=False)
        return reply

    async def together(self, bot, user: "User", own_png: bytes, other_png: bytes, text: str, status: "Status",
                       deliver: Deliver | None = None, spot: identity.Spot | None = None) -> "Reply":
        """The sender and one more person (the face of the second photo) side by side in one picture. Owner only."""
        from assistant.core import PendingPhoto, Reply  # noqa: PLC0415

        text = text.strip()[:600]
        if not self.is_owner(user):  # the router checks this too; a face that is not the sender's is the owner's tool
            return Reply(OWNER_ONLY)
        if not self.cfg.images_enabled:
            return Reply("Работа с фото сейчас выключена.")
        if msg := self.check_quota(user, "img"):
            return Reply(msg)
        self.ulog.save_image(user, own_png, "photo_in")
        self.ulog.save_image(user, other_png, "other_in")
        await self.note(bot, user, "var_req", f"[вдвоём] {text}", photo=other_png)
        await self._stage(status, "🖌 Принято. Смотрю оба фото")
        try:
            own = await self._own_faces(bot, user, [own_png], text, spot)
        except NeedWho as q:
            return await self._ask_who(bot, user, q, "pair", text, [own_png], other_png)
        if not isinstance(own, tuple):
            return own
        crops, match_png = own
        other = await self._face_of(bot, user, other_png, text, None, whose="other")
        if not isinstance(other, tuple):
            return other
        other_crop, other_match, _ = other
        label, prompt, style = identity.pair_scene(text)
        v = safety.check_edit_request(prompt, restricted=False, faces_present=True)
        if not v.ok:
            log.error("pair prompt rejected by safety: %s (%s)", label, v.code)
            return Reply("Этот жанр сейчас недоступен, попробуй другой.")
        job = Job(label, prompt, identity.PAIR_NEGATIVE, style, "landscape", partner=other_crop,
                  partner_left=identity.other_on_left(text))
        reply = await self._render_jobs(bot, user, [job], crops, match_png, text, status, deliver, kind="pair",
                                        partner_png=other_match)
        w, h = _size(own_png)
        self._pending[user.id] = PendingPhoto(own_png, w, h, time.time(), awaiting=False)
        return reply

    # ------------------------------------------------------------------------------------------ rendering
    async def _verify_pair(self, data: bytes, own_png: bytes, other_png: bytes, other_left: bool) -> tuple[bool, str, float | None]:
        """Gate for a picture of two: NudeNet, age (both), exactly two faces, each looks like its person (the worse one counts)."""
        out = await self.guard.acheck(data)
        if not out.ok:
            return False, f"nsfw {out.code} {out.labels}", None
        rep = await self.faces.aanalyze(data)
        if not rep.ok:
            return False, f"age check failed: {rep.error}", None
        if rep.minor_likely:
            return False, "a face in the result reads as a minor", None
        faces = sorted((f for f in rep.faces if f.reliable), key=lambda f: f.x + f.w / 2)
        if len(faces) != 2 or len(rep.faces) != 2:
            return False, f"{len(rep.faces)} faces in the result, two needed", None
        mine, his = (faces[1], faces[0]) if other_left else (faces[0], faces[1])
        sims: list[float] = []
        for face, ref in ((mine, own_png), (his, other_png)):
            crop = await asyncio.to_thread(identity.face_crop, data, face)
            sim = await asyncio.to_thread(self.matcher.similarity, ref, crop)
            if sim is not None:
                sims.append(sim)
        if sims and min(sims) < identity.SIM_FLOOR:
            return False, f"another face (similarity {min(sims):.2f})", min(sims)
        return True, "", (min(sims) if sims else None)

    async def _verify(self, data: bytes, match_png: bytes) -> tuple[bool, str, float | None]:
        """Gate for one result: NudeNet, the age check (fails closed), exactly one face, a face that looks like the sender."""
        out = await self.guard.acheck(data)
        if not out.ok:
            return False, f"nsfw {out.code} {out.labels}", None
        rep = await self.faces.aanalyze(data)
        if not rep.ok:
            return False, f"age check failed: {rep.error}", None
        if rep.minor_likely:
            return False, "the face in the result reads as a minor", None
        reliable = [f for f in rep.faces if f.reliable]
        if not reliable:
            return False, "no usable face in the result", None
        if len(rep.faces) > 1:
            return False, "several faces in the result", None
        sim = await asyncio.to_thread(self.matcher.similarity, match_png, data)
        if sim is not None and sim < identity.SIM_FLOOR:
            return False, f"another face (similarity {sim:.2f})", sim
        return True, "", sim

    async def _render_jobs(self, bot, user: "User", jobs: list[Job], crops: list[bytes], match_png: bytes, request: str,
                           status: "Status", deliver: Deliver | None, kind: str, partner_png: bytes | None = None) -> "Reply":
        from assistant.core import Photo, Reply  # noqa: PLC0415

        photos: list["Photo"] = []
        done = failed = 0
        stopped = ""
        for i, job in enumerate(jobs, 1):
            if msg := self.check_quota(user, "img"):
                stopped = msg
                break
            await self._stage(status, f"⏳ Сейчас занята другим запросом, ты в очереди ({self.gpu_waiting + 1})…"
                              if self.gpu.locked() else f"🎨 Рисую {i}/{len(jobs)}: {job.label}")
            best: tuple[float, bytes, float | None] | None = None
            counted = False
            for attempt in range(2):
                try:
                    async with self.gpu_slot():
                        await self._stage(status, f"🎨 Рисую {i}/{len(jobs)}: {job.label}")
                        if not counted:
                            self.db.usage_incr(user.id, self.today(), "img")  # once per picture, when the GPU is really used
                            counted = True
                        await self.brain.unload()
                        data = await identity.generate(
                            self.comfy, crops, job.positive, job.negative, job.style, job.aspect,
                            random.randint(0, 2**31 - 1), weight=min(1.1, 0.85 + 0.15 * attempt), reference=job.reference,
                            partner=job.partner, partner_left=job.partner_left)
                except ImageError as exc:
                    self.comfy.last_error = str(exc)
                    await self.note(bot, user, "system", f"identity image error: {exc}")
                    return Reply("Эта функция сейчас недоступна, владелец уже в курсе. Попробуй позже.")
                await self._stage(status, "🖌 Проверяю результат")
                if job.partner is not None and partner_png is not None:
                    ok, why, sim = await self._verify_pair(data, match_png, partner_png, job.partner_left)
                else:
                    ok, why, sim = await self._verify(data, match_png)
                if not ok:
                    self.ulog.save_image(user, data, f"rejected{i}{attempt}")
                    await self.note(bot, user, "var_blocked", f"{job.label}, попытка {attempt + 1}: {why}")
                    continue
                score = sim if sim is not None else 1.0
                if best is None or score > best[0]:
                    best = (score, data, sim)
                if sim is None or sim >= (identity.SIM_OK_PAIR if job.partner is not None else identity.SIM_OK):
                    break
            if best is None:
                failed += 1
                continue
            _, data, sim = best
            path = self.ulog.save_image(user, data, _tag(kind, i - 1))
            sim_txt = f", сходство {sim:.2f}" if sim is not None else ""
            await self.note(bot, user, "var_ok", f"{job.label}: {request}\n→ [{job.style}] {job.positive}\n(файл {path.name}{sim_txt})",
                            photo=data)
            photo = Photo(data, f"🎨 {job.label}", file=path.name)
            done += 1
            if deliver is None:
                photos.append(photo)
                continue
            try:
                await deliver(photo)
            except Exception:  # noqa: BLE001
                log.exception("deliver failed")
                photos.append(photo)  # still sent, with the final reply
        parts = [stopped] if stopped else []
        if failed:
            parts.append(f"Не получилось (лицо не сошлось или результат не прошёл проверку): {failed}. "
                         "Попробуй ещё раз или пришли фото покрупнее.")
        if done and not stopped and not failed:
            parts.append({"var": JOBS_NOTE, "pair": PAIR_NOTE}.get(kind, REPEAT_NOTE))
        return Reply("\n".join(parts), photos)
