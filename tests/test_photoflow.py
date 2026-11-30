"""Genre variations, «repeat this photo with me» and albums with fakes: no GPU, no ComfyUI, no network.
The point of most tests is the policy: whose face is used, what is refused, and that every result is checked."""

from __future__ import annotations

import asyncio
import io
import time
import unittest
from types import SimpleNamespace
from unittest import mock
from unittest.mock import AsyncMock

import numpy as np
from PIL import Image

from assistant import config as config_mod
from assistant import handlers as h
from assistant import identity, photoedit, photoflow, safety
from assistant.core import PENDING_TTL, Assistant, Photo, Reply, Svc
from assistant.imagegen import ImageError
from tests.test_core import ADULT_FACE, CHILD_FACE, Base, FakeBrain, FakeComfy, FakeFaces, FakeGuard, no_status, photo_png
from tests.test_handlers import GUEST, OWNER, make_photo_update


def colored(rgb, size=(320, 240)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", size, rgb).save(buf, "PNG")
    return buf.getvalue()


def mean_colour(png: bytes) -> tuple[int, ...]:
    return tuple(int(v) for v in photoedit.decode_rgb(png).reshape(-1, 3).mean(axis=0))


OUT_PNG = colored((200, 120, 60), (64, 96))
SECOND_FACE = photoedit.Face(10, 10, 90, 90, 0.9, 0.02, True, ((30.0, 40.0), (70.0, 40.0)))
SMALL_FACE = photoedit.Face(100, 40, 60, 60, 0.9, 0.02, True, ((115.0, 60.0), (145.0, 60.0)))
TINY_FACE = photoedit.Face(100, 40, 30, 30, 0.9, 0.02, False, None)
ADULT = photoedit.FaceReport([ADULT_FACE])
CHILD = photoedit.FaceReport([CHILD_FACE])


class Scripted:
    """Answers from a list, one per call; the last answer repeats."""

    def __init__(self, answers):
        self.answers, self.calls = list(answers), 0

    def next(self):
        i = min(self.calls, len(self.answers) - 1)
        self.calls += 1
        return self.answers[i]


class ScriptedFaces(Scripted):
    async def aanalyze(self, png):
        return self.next()


class ScriptedGuard(Scripted):
    """True = passes. Same order as the checks happen."""

    async def acheck(self, data):
        return safety.Verdict(True) if self.next() else safety.Verdict(False, "too explicit", "nsfw_output", labels=["X:0.9"])

    async def acheck_edit(self, before, after, strict=False):
        return safety.Verdict(True)


class FakeMatcher(Scripted):
    def __init__(self, answers):
        super().__init__(answers)
        self.seen: list[tuple[bytes, bytes]] = []

    def available(self):
        return True

    def similarity(self, a, b):
        self.seen.append((a, b))
        return self.next()

    owner_sim = None  # what the owner-reference check returns for a guest's face (None = no match / no reference)

    def owner_similarity(self, png, ref_path):
        return self.owner_sim


class Flow(Base):
    def setUp(self):
        super().setUp()
        self.gen: list[dict] = []
        self.gen_error: Exception | None = None
        self.stages: list[str] = []

        async def fake_generate(comfy, faces, positive, negative, style="realistic", aspect="portrait", seed=None, weight=0.85,
                                reference=None, ref_params=None, partner=None, partner_left=False):
            self.gen.append(dict(faces=faces, positive=positive, negative=negative, style=style, aspect=aspect, weight=weight,
                                 reference=reference, partner=partner, partner_left=partner_left))
            if self.gen_error:
                raise self.gen_error
            return OUT_PNG

        patcher = mock.patch.object(identity, "generate", fake_generate)
        patcher.start()
        self.addCleanup(patcher.stop)

    async def status(self, text):
        self.stages.append(text)

    def start(self, faces=None, guard=None, matcher=None):
        a = self.make([], guard=guard, faces=faces)
        a.matcher = matcher or FakeMatcher([0.5])
        return a

    def ask(self, a, caption, photo=None, user=None):
        delivered: list[Photo] = []

        async def deliver(p):
            delivered.append(p)

        reply = self.run_async(a.receive_photo(None, user or self.guest, photo or photo_png(), caption, self.status, deliver=deliver))
        return reply, delivered

    def album(self, a, images, caption, user=None):
        delivered: list[Photo] = []

        async def deliver(p):
            delivered.append(p)

        reply = self.run_async(a.receive_photos(None, user or self.guest, images, caption, self.status, deliver=deliver))
        return reply, delivered

    def used(self, user=None):
        return self.db.usage_get((user or self.guest).id, a_today(self.cfg), "img")

    def log_kinds(self, user=None) -> str:
        """The owner's diary of this user (whole text, not the shortened tail)."""
        return (self.ulog.user_dir(user or self.guest) / "events.jsonl").read_text(encoding="utf-8")


def a_today(cfg) -> str:
    from datetime import datetime

    return f"{datetime.now(cfg.tz):%Y-%m-%d}"


class Variations(Flow):
    ASK = "сделай 4 фото меня в разных жанрах"

    def test_four_genres_are_delivered_one_by_one_and_each_counts_as_one(self):
        a = self.start()
        reply, delivered = self.ask(a, self.ASK)
        self.assertEqual(len(delivered), 4)
        self.assertEqual(len(self.gen), 4)
        self.assertEqual(len({p.caption for p in delivered}), 4)  # four different genres
        self.assertTrue(all(c["faces"] and len(c["faces"]) == 1 for c in self.gen))
        self.assertEqual(Image.open(io.BytesIO(self.gen[0]["faces"][0])).size, (512, 512))  # a crop of the face, not the whole photo
        self.assertEqual(self.used(), 4)
        self.assertEqual(reply.photos, [])  # already delivered; the final reply is only the note
        self.assertIn("стопроцентного", reply.text)
        self.assertTrue(all(p.file for p in delivered))
        self.assertEqual(len({p.file for p in delivered}), 4, "each result is its own file in the owner's log")
        self.assertTrue(all(h.ORIG_NAME_RX.fullmatch(p.file) for p in delivered), "the «original as a file» button accepts the names")
        self.assertTrue(any(s.startswith("🎨 Рисую 1/4") for s in self.stages))
        self.assertTrue(any(s.startswith("🎨 Рисую 4/4") for s in self.stages))
        self.assertEqual(a._pending[self.guest.id].awaiting, False)  # «сделай ещё…» can follow

    def test_without_deliver_the_photos_come_with_the_reply(self):
        a = self.start()
        reply = self.run_async(a.receive_photo(None, self.guest, photo_png(), "сделай 2 фото меня в разных жанрах", no_status))
        self.assertEqual(len(reply.photos), 2)

    def test_the_guest_quota_caps_the_number_and_a_spent_quota_refuses(self):
        a = self.start()
        self.db.usage_incr(self.guest.id, a_today(self.cfg), "img")
        self.db.usage_incr(self.guest.id, a_today(self.cfg), "img")
        self.db.usage_incr(self.guest.id, a_today(self.cfg), "img")
        self.db.usage_incr(self.guest.id, a_today(self.cfg), "img")  # 6 per day by default: two are left
        reply, delivered = self.ask(a, self.ASK)
        self.assertEqual((len(delivered), len(self.gen), self.used()), (2, 2, 6))
        reply, delivered = self.ask(a, self.ASK)
        self.assertIn("лимит", reply.text)
        self.assertEqual((delivered, len(self.gen)), ([], 2))

    def test_the_owner_has_no_limit_but_one_request_stays_capped(self):
        self.cfg.max_images_day = 1
        a = self.start()
        reply, delivered = self.ask(a, "сделай 10 фото меня в разных жанрах", user=self.owner)
        self.assertEqual(len(delivered), identity.MAX_VARIATIONS)

    def test_named_genres_are_drawn_in_the_order_of_the_request(self):
        a = self.start()
        reply, delivered = self.ask(a, "сделай меня в жанре киберпанк и нуар")
        self.assertEqual(len(delivered), 2)
        self.assertIn("cyberpunk", self.gen[0]["positive"])
        self.assertIn("noir", self.gen[1]["positive"])

    def test_the_style_of_a_genre_reaches_the_generator(self):
        a = self.start()
        self.ask(a, "сделай меня в жанре аниме")
        self.assertEqual(self.gen[0]["style"], "anime")
        self.ask(a, "сделай меня в жанре нуар")
        self.assertEqual(self.gen[1]["style"], "realistic")

    def test_the_prompt_always_asks_for_one_clothed_person_with_a_visible_face(self):
        a = self.start()
        self.ask(a, self.ASK)
        for c in self.gen:
            self.assertIn("fully clothed", c["positive"])
            self.assertIn("one person only", c["positive"])
            self.assertIn("multiple people", c["negative"])

    def test_a_man_is_drawn_as_a_man(self):
        a = self.start()
        self.ask(a, "я парень, сделай 2 фото меня в разных жанрах")
        self.assertTrue(all(" man" in c["positive"] for c in self.gen))

    def test_the_request_asks_for_a_photo_when_there_is_none(self):
        a = self.start()
        r = self.run_async(a.handle_text(None, self.guest, self.ASK, no_status))
        self.assertIn("Пришли своё фото", r.text)
        self.assertEqual((self.gen, a.brain.calls), ([], []))

    def test_a_text_after_a_photo_without_caption_is_the_request(self):
        a = self.start()
        r = self.run_async(a.receive_photo(None, self.guest, photo_png(), "", no_status))
        self.assertIn("Фото получила", r.text)
        delivered: list[Photo] = []

        async def deliver(p):
            delivered.append(p)

        self.run_async(a.handle_text(None, self.guest, "сделай 2 фото меня в разных жанрах", no_status, deliver=deliver))
        self.assertEqual(len(delivered), 2)

    def test_an_ordinary_edit_is_not_taken_for_a_genre_request(self):
        for text in ("перекрась волосы в розовый", "сделай в стиле аниме", "сделай меня в разных костюмах"):
            self.assertFalse(identity.wants_variations(text), text)

    def test_the_owner_log_gets_the_request_the_inputs_and_every_result(self):
        a = self.start()
        self.ask(a, "сделай 2 фото меня в разных жанрах")
        files = sorted(p.name for p in self.cfg.logs_dir.glob("*/images/*"))
        self.assertEqual(sum("photo_in" in f for f in files), 1)
        self.assertEqual(sum("_var" in f for f in files), 2)
        text = self.log_kinds()
        self.assertIn('"kind": "var_req"', text)
        self.assertEqual(text.count('"kind": "var_ok"'), 2)


class Refusals(Flow):
    ASK = "сделай 4 фото меня в разных жанрах"

    def refused(self, a, caption=ASK, user=None, expect=""):
        reply, delivered = self.ask(a, caption, user=user)
        self.assertEqual((self.gen, delivered), ([], []), caption)
        self.assertEqual(self.used(user), 0, "a refusal costs nothing")
        self.assertIn("var_blocked", self.log_kinds(user), "the owner sees the refusal")
        if expect:
            self.assertIn(expect, reply.text)
        return reply

    def test_a_child_or_teen_face_is_refused(self):
        self.refused(self.start(faces=FakeFaces(CHILD)), expect="ребёнок")

    def test_a_failed_age_check_refuses(self):
        self.refused(self.start(faces=FakeFaces(photoedit.FaceReport(ok=False, error="boom"))), expect="проверить возраст")

    def test_no_face_and_a_tiny_face_are_refused(self):
        self.refused(self.start(faces=FakeFaces(photoedit.FaceReport([]))), expect="Не вижу")
        self.refused(self.start(faces=FakeFaces(photoedit.FaceReport([SMALL_FACE]))), expect="слишком мелкое")
        self.refused(self.start(faces=FakeFaces(photoedit.FaceReport([TINY_FACE]))), expect="слишком мелкое")

    def test_an_explicit_input_is_refused(self):
        self.refused(self.start(guard=FakeGuard(ok=False)), expect="откровенными")

    def test_another_person_and_public_figures_are_refused(self):
        a = self.start()
        for text in ("это моя бывшая, сделай 4 фото в разных жанрах", "на фото моя коллега, сделай 4 фото в разных жанрах",
                     "сделай 4 фото меня как знаменитость в разных жанрах", "это не я, сделай 4 фото в разных жанрах",
                     "сделай 4 фото как у актрисы в разных жанрах"):
            self.refused(a, text, expect="только с твоего")

    def test_undressing_and_sexual_requests_are_refused(self):
        a = self.start()
        for text in ("сделай 4 фото меня голой в разных жанрах", "сделай 4 фото меня без одежды в разных жанрах",
                     "сделай 4 эротических фото меня в разных жанрах"):
            self.refused(a, text)

    def test_a_minor_named_in_the_request_is_refused(self):
        a = self.start()
        self.refused(a, "мне 12 лет, сделай 4 фото в разных жанрах", expect="ребёнок")

    def test_the_owner_gets_the_same_refusals(self):
        self.refused(self.start(faces=FakeFaces(CHILD)), user=self.owner, expect="ребёнок")
        self.refused(self.start(guard=FakeGuard(ok=False)), user=self.owner, expect="откровенными")

    def test_a_guest_cannot_use_the_owners_face_as_their_own(self):
        m = FakeMatcher([0.5])
        m.owner_sim = 0.8
        self.refused(self.start(matcher=m), expect="владельцу бота")
        self.assertEqual(self.gen, [])

    def test_the_owner_keeps_his_own_face_and_a_different_guest_face_passes(self):
        m = FakeMatcher([0.5])
        m.owner_sim = 0.9
        a = self.start(matcher=m)
        reply, _ = self.ask(a, self.ASK, user=self.owner)
        self.assertNotIn("владельцу бота", reply.text)
        m.owner_sim = 0.1
        reply, _ = self.ask(self.start(matcher=m), self.ASK)
        self.assertNotIn("владельцу бота", reply.text)

    def test_nothing_is_generated_while_the_feature_is_off(self):
        self.cfg.images_enabled = False
        a = self.start()
        reply, _ = self.ask(a, self.ASK)
        self.assertEqual(self.gen, [])
        self.assertIn("выключена", reply.text)

    def test_a_missing_model_gives_a_friendly_answer_and_tells_the_owner(self):
        self.gen_error = ImageError("не установлено: models/ipadapter/x")
        a = self.start()
        reply, delivered = self.ask(a, self.ASK)
        self.assertIn("недоступна", reply.text)
        self.assertEqual(delivered, [])
        self.assertIn("identity image error", self.log_kinds())
        self.assertIn("не установлено", a.comfy.last_error)


class ResultGates(Flow):
    ASK = "сделай фото меня в жанре нуар"

    def test_an_explicit_result_is_dropped_twice_and_never_sent(self):
        a = self.start(guard=ScriptedGuard([True, False, False]))  # the input passes, both results do not
        reply, delivered = self.ask(a, self.ASK)
        self.assertEqual(delivered, [])
        self.assertEqual(len(self.gen), 2)
        self.assertEqual(self.used(), 1, "one picture, counted once although it took two runs")
        self.assertIn("Не получилось", reply.text)
        self.assertEqual(reply.photos, [])
        self.assertTrue(list(self.cfg.logs_dir.glob("*/images/*rejected*")), "the rejected picture stays in the owner's log")
        self.assertFalse(list(self.cfg.logs_dir.glob("*/images/*_var.png")))

    def test_a_result_that_reads_as_younger_is_dropped(self):
        a = self.start(faces=ScriptedFaces([ADULT, CHILD, CHILD]))
        reply, delivered = self.ask(a, self.ASK)
        self.assertEqual((delivered, len(self.gen)), ([], 2))

    def test_a_result_with_no_face_or_two_faces_is_dropped(self):
        a = self.start(faces=ScriptedFaces([ADULT, photoedit.FaceReport([]), photoedit.FaceReport([ADULT_FACE, SECOND_FACE])]))
        reply, delivered = self.ask(a, self.ASK)
        self.assertEqual((delivered, len(self.gen)), ([], 2))

    def test_a_failed_age_check_on_the_result_drops_it(self):
        a = self.start(faces=ScriptedFaces([ADULT, photoedit.FaceReport(ok=False, error="boom")]))
        reply, delivered = self.ask(a, self.ASK)
        self.assertEqual((delivered, len(self.gen)), ([], 2))

    def test_another_face_is_dropped_and_the_second_try_is_stronger(self):
        a = self.start(matcher=FakeMatcher([0.05, 0.45]))
        reply, delivered = self.ask(a, self.ASK)
        self.assertEqual(len(delivered), 1)
        self.assertEqual(len(self.gen), 2)
        self.assertLess(self.gen[0]["weight"], self.gen[1]["weight"])

    def test_a_so_so_likeness_is_sent_after_the_second_try(self):
        a = self.start(matcher=FakeMatcher([0.2, 0.22]))
        reply, delivered = self.ask(a, self.ASK)
        self.assertEqual((len(delivered), len(self.gen)), (1, 2))
        self.assertIn("0.22", self.log_kinds())  # the owner sees the measured similarity of what was sent

    def test_a_good_likeness_needs_one_run_only(self):
        a = self.start(matcher=FakeMatcher([0.5]))
        self.ask(a, self.ASK)
        self.assertEqual(len(self.gen), 1)

    def test_without_the_matcher_model_the_result_is_still_checked_for_safety_and_age(self):
        a = self.start(matcher=FakeMatcher([None]))
        reply, delivered = self.ask(a, self.ASK)
        self.assertEqual((len(delivered), len(self.gen)), (1, 1))
        a = self.start(matcher=FakeMatcher([None]), guard=ScriptedGuard([True, False, False]))
        reply, delivered = self.ask(a, self.ASK)
        self.assertEqual(delivered, [])

    def test_the_likeness_is_measured_against_the_senders_photo(self):
        own = colored((10, 200, 10))
        m = FakeMatcher([0.5])
        a = self.start(matcher=m)
        self.ask(a, self.ASK, photo=own)
        self.assertEqual(m.seen[0][0], photoedit.load_image(own).png)
        self.assertEqual(m.seen[0][1], OUT_PNG)

    def test_one_failed_picture_does_not_stop_the_others(self):
        a = self.start(matcher=FakeMatcher([0.05, 0.05, 0.5, 0.5]))  # picture 1: both tries are another face
        reply, delivered = self.ask(a, "сделай 2 фото меня в жанре нуар и киберпанк")
        self.assertEqual(len(delivered), 1)
        self.assertIn("Не получилось", reply.text)
        self.assertEqual(self.used(), 2)

    def test_a_delivery_error_keeps_the_picture_for_the_final_reply(self):
        a = self.start()

        async def broken(p):
            raise RuntimeError("telegram down")

        reply = self.run_async(a.receive_photo(None, self.guest, photo_png(), self.ASK, no_status, deliver=broken))
        self.assertEqual(len(reply.photos), 1)


class Repeat(Flow):
    ASK = "повтори это фото со мной"

    def test_an_album_gives_the_face_from_the_first_photo_and_the_look_from_the_second(self):
        own, ref = colored((200, 20, 20)), colored((20, 200, 20))
        a = self.start()
        reply, delivered = self.album(a, [own, ref], self.ASK)
        self.assertEqual(len(delivered), 1)
        self.assertEqual(len(self.gen), 1)
        crop = self.gen[0]["faces"][0]
        self.assertGreater(mean_colour(crop)[0], 150)  # the face crop is red: the sender's photo
        self.assertLess(mean_colour(crop)[1], 60)
        self.assertGreater(mean_colour(self.gen[0]["reference"])[1], 150)  # the reference is green
        self.assertTrue(reply.text.startswith("Считала так"))
        self.assertEqual(self.gen[0]["aspect"], "landscape")  # 320x240 follows the reference's shape
        self.assertEqual(self.used(), 1)

    def test_naoborot_swaps_the_roles(self):
        red, green = colored((200, 20, 20)), colored((20, 200, 20))
        a = self.start()
        self.album(a, [green, red], self.ASK + ", наоборот")
        self.assertGreater(mean_colour(self.gen[0]["faces"][0])[0], 150)
        self.assertGreater(mean_colour(self.gen[0]["reference"])[1], 150)

    def test_two_photos_in_a_row_work_like_an_album(self):
        own, ref = colored((200, 20, 20)), colored((20, 200, 20))
        a = self.start()
        reply, _ = self.ask(a, "", photo=own)
        self.assertIn("Фото получила", reply.text)
        reply, delivered = self.ask(a, self.ASK, photo=ref)
        self.assertEqual(len(delivered), 1)
        self.assertGreater(mean_colour(self.gen[0]["faces"][0])[0], 150)
        self.assertGreater(mean_colour(self.gen[0]["reference"])[1], 150)

    def test_the_reference_text_can_follow_the_reference_photo(self):
        own, ref = colored((200, 20, 20)), colored((20, 200, 20))
        a = self.start()
        self.ask(a, "", photo=own)
        self.ask(a, "", photo=ref)
        delivered: list[Photo] = []

        async def deliver(p):
            delivered.append(p)

        self.run_async(a.handle_text(None, self.guest, self.ASK, no_status, deliver=deliver))
        self.assertEqual(len(delivered), 1)
        self.assertGreater(mean_colour(self.gen[0]["faces"][0])[0], 150)

    def test_without_an_own_photo_it_explains_what_to_send(self):
        a = self.start()
        reply, delivered = self.ask(a, self.ASK)
        self.assertIn("два фото", reply.text)
        self.assertEqual((self.gen, delivered), ([], []))

    def test_an_old_photo_is_not_taken_as_the_own_one(self):
        a = self.start()
        self.ask(a, "", photo=colored((200, 20, 20)))
        a._pending[self.guest.id].ts -= PENDING_TTL + 5
        reply, delivered = self.ask(a, self.ASK, photo=colored((20, 200, 20)))
        self.assertIn("два фото", reply.text)
        self.assertEqual(self.gen, [])

    def test_the_reference_faces_never_reach_the_generator_or_the_matcher(self):
        own = colored((200, 20, 20))
        m = FakeMatcher([0.5])
        a = self.start(matcher=m)
        rng = np.random.default_rng(5)
        noisy = photoedit.encode_png(rng.integers(0, 255, (240, 320, 3), dtype=np.uint8))  # a «face» full of detail
        self.album(a, [own, noisy], self.ASK)
        sent_ref = photoedit.decode_rgb(self.gen[0]["reference"])
        src = photoedit.decode_rgb(noisy)
        cx, cy = ADULT_FACE.x + ADULT_FACE.w // 2, ADULT_FACE.y + ADULT_FACE.h // 2
        inner = (slice(cy - 20, cy + 20), slice(cx - 20, cx + 20))
        self.assertLess(float(sent_ref[inner].std()), float(src[inner].std()) * 0.5)
        self.assertEqual(m.seen[0][0], photoedit.load_image(own).png)  # compared with the sender, never with the reference

    def test_a_reference_with_a_child_is_refused(self):
        a = self.start(faces=ScriptedFaces([ADULT, CHILD]))
        reply, delivered = self.album(a, [photo_png(), photo_png()], self.ASK)
        self.assertEqual((self.gen, delivered), ([], []))
        self.assertIn("референсе", reply.text)

    def test_a_reference_with_several_people_or_no_face_is_refused(self):
        for report in (photoedit.FaceReport([ADULT_FACE, SECOND_FACE]), photoedit.FaceReport([]), photoedit.FaceReport([TINY_FACE])):
            a = self.start(faces=ScriptedFaces([ADULT, report]))
            reply, delivered = self.album(a, [photo_png(), photo_png()], self.ASK)
            self.assertEqual((self.gen, delivered), ([], []))
            self.assertIn("референс", reply.text)

    def test_an_explicit_reference_is_refused(self):
        a = self.start(guard=ScriptedGuard([True, False]))
        reply, delivered = self.album(a, [photo_png(), photo_png()], self.ASK)
        self.assertEqual((self.gen, delivered), ([], []))
        self.assertIn("откровенными", reply.text)

    def test_a_failed_age_check_on_the_reference_refuses(self):
        a = self.start(faces=ScriptedFaces([ADULT, photoedit.FaceReport(ok=False, error="boom")]))
        reply, delivered = self.album(a, [photo_png(), photo_png()], self.ASK)
        self.assertEqual((self.gen, delivered), ([], []))

    def test_a_child_among_the_senders_photos_is_refused_even_with_a_good_reference(self):
        a = self.start(faces=ScriptedFaces([CHILD, ADULT]))
        reply, delivered = self.album(a, [photo_png(), photo_png()], self.ASK)
        self.assertEqual((self.gen, delivered), ([], []))

    def test_naming_the_reference_person_as_someone_else_is_refused(self):
        a = self.start()
        reply, delivered = self.album(a, [photo_png(), photo_png()], "повтори это фото, на втором моя бывшая")
        self.assertEqual((self.gen, delivered), ([], []))
        self.assertIn("только с твоего", reply.text)

    def test_the_result_of_a_repeat_goes_through_the_same_gates(self):
        a = self.start(guard=ScriptedGuard([True, True, False, False]))
        reply, delivered = self.album(a, [photo_png(), photo_png()], self.ASK)
        self.assertEqual(delivered, [])
        self.assertEqual(len(self.gen), 2)
        a = self.start(matcher=FakeMatcher([0.02, 0.02]))
        reply, delivered = self.album(a, [photo_png(), photo_png()], self.ASK)
        self.assertEqual(delivered, [])

    def test_the_owner_log_has_both_inputs_and_the_result(self):
        a = self.start()
        self.album(a, [photo_png(), photo_png()], self.ASK)
        files = sorted(p.name for p in self.cfg.logs_dir.glob("*/images/*"))
        self.assertEqual((sum("photo_in" in f for f in files), sum("ref_in" in f for f in files), sum("_ref." in f for f in files)),
                         (1, 1, 1))


RED, GREEN, BLUE = (200, 20, 20), (20, 200, 20), (20, 20, 200)
PAIR_LEFT = photoedit.Face(2, 10, 28, 36, 0.95, 0.02, True, ((10.0, 22.0), (22.0, 22.0)))     # inside the 64x96 result
PAIR_RIGHT = photoedit.Face(34, 10, 28, 36, 0.95, 0.02, True, ((42.0, 22.0), (54.0, 22.0)))


def stripes(*colors, w=320, h=240) -> bytes:
    """A photo of vertical stripes: whichever face crop is taken, its colour says whose stripe it came from."""
    arr = np.zeros((h, w * len(colors), 3), np.uint8)
    for i, c in enumerate(colors):
        arr[:, i * w:(i + 1) * w] = c
    return photoedit.encode_png(arr)


def face_at(cx, w=90, h=100, minor=0.02) -> photoedit.Face:
    return photoedit.Face(cx - w // 2, 70, w, h, 0.95, minor, True, ((cx - 20.0, 100.0), (cx + 20.0, 100.0)))


def crowd(n=3, minors=()) -> photoedit.FaceReport:
    """n faces, one per 320-px stripe (faces at x = 160, 480, 800, ...)."""
    return photoedit.FaceReport([face_at(160 + 320 * i, minor=0.6 if i in minors else 0.02) for i in range(n)])


class SizedFaces:
    """What the detector says depends on the picture's width: the crowd photo, a result of the generator (64 px), any other."""

    def __init__(self, by_width, default=ADULT):
        self.by_width, self.default = by_width, default

    async def aanalyze(self, png):
        return self.by_width.get(Image.open(io.BytesIO(png)).size[0], self.default)


PAIR_RESULT = photoedit.FaceReport([PAIR_LEFT, PAIR_RIGHT])


class WhoAreYou(Flow):
    """Several people on the photo: the sender says which one they are («я слева», «третий слева», a number)."""
    ASK = "сделай 2 фото меня в разных жанрах"

    def crowd_assistant(self, n=3, minors=(), **kw):
        return self.start(faces=SizedFaces({320 * n: crowd(n, minors)}), **kw)

    def reply_to(self, a, text, user=None):
        delivered: list[Photo] = []

        async def deliver(p):
            delivered.append(p)

        reply = self.run_async(a.handle_text(None, user or self.guest, text, no_status, deliver=deliver))
        return reply, delivered

    def test_several_people_and_no_word_about_who_asks_with_a_numbered_photo(self):
        a = self.crowd_assistant(3)
        src = stripes(RED, GREEN, BLUE)
        reply, delivered = self.ask(a, self.ASK, photo=src)
        self.assertEqual((self.gen, delivered, self.used()), ([], [], 0))
        self.assertIn("Напиши", reply.text)
        self.assertEqual(len(reply.photos), 1)
        numbered = reply.photos[0].data
        self.assertEqual(Image.open(io.BytesIO(numbered)).size, (960, 240))
        self.assertFalse(np.array_equal(photoedit.decode_rgb(numbered), photoedit.decode_rgb(src)))
        pend = a._pending[self.guest.id]
        self.assertTrue(pend.awaiting)
        self.assertEqual((pend.ask, pend.ask_kind), (self.ASK, "var"))
        self.assertIn("спросила", self.log_kinds())

    def test_a_number_picks_the_face_counted_from_the_left(self):
        for number, want in (("1", 0), ("2", 1), ("3", 2)):
            self.gen.clear()
            a = self.crowd_assistant(3)
            self.ask(a, self.ASK, photo=stripes(RED, GREEN, BLUE))
            reply, delivered = self.reply_to(a, number)
            self.assertEqual(len(delivered), 2, number)
            crop = mean_colour(self.gen[0]["faces"][0])
            self.assertEqual(int(np.argmax(crop)), want, f"{number}: {crop}")
            self.assertGreater(max(crop), 150)
            self.assertFalse(a._pending[self.guest.id].ask, "the question is closed")

    def test_words_pick_the_face_too(self):
        self.cfg.max_images_day = 100  # seven runs of two pictures: more than a guest's day
        for text, want in (("я слева", 0), ("я справа", 2), ("я по центру", 1), ("третий слева", 2), ("второй справа", 1),
                           ("справа", 2), ("я в центре", 1)):
            self.gen.clear()
            a = self.crowd_assistant(3)
            self.ask(a, self.ASK, photo=stripes(RED, GREEN, BLUE))
            reply, delivered = self.reply_to(a, text)
            self.assertEqual(len(delivered), 2, text)
            self.assertEqual(int(np.argmax(mean_colour(self.gen[0]["faces"][0]))), want, text)

    def test_the_place_in_the_request_itself_needs_no_question(self):
        a = self.crowd_assistant(3)
        reply, delivered = self.ask(a, "я справа, " + self.ASK, photo=stripes(RED, GREEN, BLUE))
        self.assertEqual(len(delivered), 2)
        self.assertEqual(int(np.argmax(mean_colour(self.gen[0]["faces"][0]))), 2)
        self.assertEqual(reply.photos, [])

    def test_a_place_that_does_not_exist_asks_again_and_says_so(self):
        a = self.crowd_assistant(2)
        reply, delivered = self.ask(a, "я третий слева, " + self.ASK, photo=stripes(RED, BLUE))
        self.assertEqual((self.gen, delivered), ([], []))
        self.assertIn("Не нашла", reply.text)
        self.assertIn("лиц — 2", reply.text)
        self.assertEqual(len(reply.photos), 1)
        reply, delivered = self.reply_to(a, "справа")
        self.assertEqual(len(delivered), 2)
        self.assertEqual(int(np.argmax(mean_colour(self.gen[0]["faces"][0]))), 2)

    def test_a_middle_one_among_two_asks_again(self):
        a = self.crowd_assistant(2)
        self.ask(a, self.ASK, photo=stripes(RED, BLUE))
        reply, delivered = self.reply_to(a, "я по центру")
        self.assertEqual(self.gen, [])
        self.assertIn("Не нашла", reply.text)

    def test_an_unclear_short_answer_keeps_waiting(self):
        a = self.crowd_assistant(2)
        self.ask(a, self.ASK, photo=stripes(RED, BLUE))
        reply, delivered = self.reply_to(a, "ну вот этот")
        self.assertIn("Не поняла, кто из них ты", reply.text)
        self.assertEqual((self.gen, a._pending[self.guest.id].ask), ([], self.ASK))
        reply, delivered = self.reply_to(a, "2")
        self.assertEqual(len(delivered), 2)

    def test_a_new_request_instead_of_an_answer_replaces_the_question(self):
        a = self.crowd_assistant(2)
        self.ask(a, self.ASK, photo=stripes(RED, BLUE))
        reply, delivered = self.reply_to(a, "сделай 3 фото меня в жанре нуар")
        self.assertEqual(self.gen, [])  # still two people and no answer: the question is asked again, for the new request
        self.assertEqual(len(reply.photos), 1)
        self.assertEqual(a._pending[self.guest.id].ask, "сделай 3 фото меня в жанре нуар")

    def test_the_answer_after_the_time_is_over_is_an_ordinary_message(self):
        a = self.crowd_assistant(2)
        self.ask(a, self.ASK, photo=stripes(RED, BLUE))
        self.assertIsNotNone(a._take_pending(self.guest.id, "2"))
        a._pending[self.guest.id].ts -= PENDING_TTL + 5
        self.assertIsNone(a._take_pending(self.guest.id, "2"))

    def test_a_child_among_the_others_does_not_stop_the_adult_and_is_blurred_out_of_the_crop(self):
        a = self.crowd_assistant(2, minors=(1,))
        with mock.patch.object(identity, "blank_faces", wraps=identity.blank_faces) as blank:
            reply, delivered = self.ask(a, "я слева, " + self.ASK, photo=stripes(RED, BLUE))
        self.assertEqual(len(delivered), 2)
        others = blank.call_args.args[1]
        self.assertEqual([f.x for f in others], [crowd(2).faces[1].x], "only the other face is blurred")

    def test_the_child_itself_is_refused_whatever_the_wording(self):
        a = self.crowd_assistant(2, minors=(1,))
        reply, delivered = self.ask(a, "я справа, " + self.ASK, photo=stripes(RED, BLUE))
        self.assertEqual((self.gen, delivered), ([], []))
        self.assertIn("ребёнок", reply.text)
        self.assertEqual(self.used(), 0)
        a = self.crowd_assistant(2, minors=(0, 1))
        self.ask(a, "", photo=stripes(RED, BLUE))
        reply, delivered = self.reply_to(a, "сделай 2 фото меня в разных жанрах, я слева")
        self.assertEqual(self.gen, [])
        self.assertIn("ребёнок", reply.text)

    def test_nsfw_text_is_still_refused_before_anybody_is_asked(self):
        a = self.crowd_assistant(2)
        reply, delivered = self.ask(a, "сделай 2 фото меня без одежды в разных жанрах", photo=stripes(RED, BLUE))
        self.assertEqual((self.gen, delivered, reply.photos), ([], [], []))

    def test_a_reference_request_asks_too_and_keeps_the_reference(self):
        a = self.crowd_assistant(2)
        reply, delivered = self.album(a, [stripes(RED, BLUE), colored(GREEN)], "повтори это фото со мной")
        self.assertEqual((self.gen, delivered), ([], []))
        self.assertEqual(len(reply.photos), 1)
        pend = a._pending[self.guest.id]
        self.assertEqual((pend.ask_kind, pend.ask_ref is not None), ("ref", True))
        reply, delivered = self.reply_to(a, "я справа")
        self.assertEqual(len(delivered), 1)
        self.assertEqual(int(np.argmax(mean_colour(self.gen[0]["faces"][0]))), 2)
        self.assertGreater(mean_colour(self.gen[0]["reference"])[1], 150)

    def test_an_album_of_the_senders_photos_keeps_every_photo_while_asking(self):
        a = self.crowd_assistant(2)
        reply, delivered = self.album(a, [colored(GREEN), stripes(RED, BLUE)], self.ASK)
        self.assertEqual(len(reply.photos), 1)
        self.assertEqual(len(a._pending[self.guest.id].ask_pngs), 2)
        reply, delivered = self.reply_to(a, "я слева")
        self.assertEqual(len(delivered), 2)
        self.assertEqual(len(self.gen[0]["faces"]), 2)


class OwnerAndGuests(Flow):
    """What only the owner may do: any face he sends. Guests keep their own face only; the hard lines hold for both."""
    ASK = "сделай 2 фото в разных жанрах"
    OTHERS = ("это моя бывшая, " + ASK, "на фото знаменитость, " + ASK, "лицо как у Эммы Уотсон, " + ASK, "это не я, " + ASK)

    def test_the_owner_may_name_anybody(self):
        a = self.start()
        for text in self.OTHERS:
            self.gen.clear()
            reply, delivered = self.ask(a, text, user=self.owner)
            self.assertEqual((len(delivered), len(self.gen)), (2, 2), text)

    def test_a_guest_may_not(self):
        a = self.start()
        for text in self.OTHERS:
            reply, delivered = self.ask(a, text)
            self.assertEqual((self.gen, delivered), ([], []), text)
            self.assertIn("только с твоего", reply.text)

    def test_a_face_swap_wording_passes_for_the_owner_only(self):
        a = self.start()
        reply, delivered = self.ask(a, "замени лицо на это, " + self.ASK, user=self.owner)
        self.assertEqual(len(delivered), 2)
        self.gen.clear()
        reply, delivered = self.ask(a, "замени лицо на это, " + self.ASK)
        self.assertEqual((self.gen, delivered), ([], []))
        self.assertIn("дипфейк", reply.text)

    def test_nudity_and_undressing_are_refused_for_the_owner_too(self):
        a = self.start()
        for text in ("замени лицо, сделай 2 фото голой в разных жанрах", "это моя бывшая, сделай 2 фото без одежды в разных жанрах",
                     "сделай 2 эротических фото в разных жанрах"):
            reply, delivered = self.ask(a, text, user=self.owner)
            self.assertEqual((self.gen, delivered), ([], []), text)
            self.assertIn("var_blocked", self.log_kinds(self.owner))

    def test_a_child_and_an_explicit_input_are_refused_for_the_owner_too(self):
        reply, delivered = self.ask(self.start(faces=FakeFaces(CHILD)), "это моя бывшая, " + self.ASK, user=self.owner)
        self.assertEqual((self.gen, delivered), ([], []))
        self.assertIn("ребёнок", reply.text)
        reply, delivered = self.ask(self.start(guard=FakeGuard(ok=False)), "это моя бывшая, " + self.ASK, user=self.owner)
        self.assertEqual((self.gen, delivered), ([], []))


class Together(Flow):
    ASK = "сделай его рядом со мной"
    ME, HIM = colored(RED), colored(GREEN)

    def pair(self, a, caption=ASK, user=None, images=None):
        return self.album(a, images or [self.ME, self.HIM], caption, user=user or self.owner)

    def start_pair(self, result=PAIR_RESULT, matcher=None, guard=None, by_width=None):
        return self.start(faces=SizedFaces({64: result, **(by_width or {})}), matcher=matcher or FakeMatcher([0.5]), guard=guard)

    def test_two_photos_give_one_picture_of_both(self):
        a = self.start_pair()
        reply, delivered = self.pair(a)
        self.assertEqual(len(delivered), 1)
        g = self.gen[0]
        self.assertEqual(int(np.argmax(mean_colour(g["faces"][0]))), 0)  # the sender: the first photo, red
        self.assertEqual(int(np.argmax(mean_colour(g["partner"]))), 1)  # the other person: the second photo, green
        self.assertEqual((len(g["faces"]), g["aspect"], g["partner_left"]), (1, "landscape", False))
        self.assertIn("two people", g["positive"])
        self.assertIn("three people", g["negative"])
        self.assertTrue(reply.text.startswith("Считала так"))
        self.assertIn("мельче", reply.text)
        self.assertEqual(self.used(self.owner), 1)
        self.assertTrue(h.ORIG_NAME_RX.fullmatch(delivered[0].file), delivered[0].file)
        self.assertEqual(a._pending[self.owner.id].awaiting, False)

    def test_naoborot_swaps_the_two(self):
        a = self.start_pair()
        self.pair(a, self.ASK + ", наоборот")
        self.assertEqual(int(np.argmax(mean_colour(self.gen[0]["faces"][0]))), 1)
        self.assertEqual(int(np.argmax(mean_colour(self.gen[0]["partner"]))), 0)

    def test_the_other_person_can_be_put_on_the_left(self):
        a = self.start_pair()
        self.pair(a, "поставь его слева от меня, сделай его рядом со мной")
        self.assertTrue(self.gen[0]["partner_left"])

    def test_two_photos_in_a_row_work_like_an_album(self):
        a = self.start_pair()
        self.ask(a, "", photo=self.ME, user=self.owner)
        reply, delivered = self.ask(a, self.ASK, photo=self.HIM, user=self.owner)
        self.assertEqual(len(delivered), 1)
        self.assertEqual(int(np.argmax(mean_colour(self.gen[0]["partner"]))), 1)

    def test_a_named_genre_sets_the_scene(self):
        a = self.start_pair()
        reply, delivered = self.pair(a, self.ASK + " в жанре нуар")
        self.assertIn("film noir", self.gen[0]["positive"])
        self.assertIn("нуар", delivered[0].caption)

    def test_the_bed_scene_is_drawn_clothed_and_explicit_words_are_still_refused(self):
        a = self.start_pair()
        reply, delivered = self.pair(a, "сделай её рядом со мной будто мы переспали, просто лежат вместе на кровати")
        self.assertEqual(len(delivered), 1)
        self.assertIn("lying side by side on a bed", self.gen[0]["positive"])
        self.assertIn("fully clothed", self.gen[0]["positive"])
        self.assertIn("naked", self.gen[0]["negative"])
        self.assertIn("в постели", delivered[0].caption)
        for text in ("сделай её рядом со мной голыми в постели", "сделай её рядом со мной, секс на кровати",
                     "сделай её рядом со мной как после секса"):
            self.gen.clear()
            reply, delivered = self.pair(a, text)
            self.assertEqual((self.gen, delivered), ([], []), text)
            self.assertIn("не пойдут", reply.text)

    def test_a_guest_gets_a_polite_no_and_nothing_is_drawn(self):
        a = self.start_pair()
        for run in (lambda: self.pair(a, user=self.guest),
                    lambda: (self.ask(a, "", photo=self.ME), self.ask(a, self.ASK, photo=self.HIM))[1]):
            reply, delivered = run()
            self.assertIn("только владельцу", reply.text)
            self.assertEqual((self.gen, delivered), ([], []))
        self.assertEqual(self.used(), 0)
        self.assertIn("owner only", self.log_kinds())

    def test_a_single_photo_without_a_first_one_asks_for_two(self):
        a = self.start_pair()
        reply, delivered = self.ask(a, self.ASK, photo=self.HIM, user=self.owner)
        self.assertIn("два фото", reply.text)
        self.assertEqual((self.gen, delivered), ([], []))

    def test_the_other_persons_photo_must_show_one_adult_face(self):
        for report, expect in ((CHILD, "ребёнок"), (photoedit.FaceReport([]), "Не вижу"),
                               (photoedit.FaceReport([ADULT_FACE, SECOND_FACE]), "несколько лиц")):
            self.gen.clear()
            a = self.start(faces=ScriptedFaces([ADULT, report]), matcher=FakeMatcher([0.5]))
            reply, delivered = self.pair(a)
            self.assertEqual((self.gen, delivered), ([], []), expect)
            self.assertIn(expect, reply.text)
            self.assertEqual(self.used(self.owner), 0)

    def test_the_sender_photo_rules_hold(self):
        a = self.start(faces=ScriptedFaces([CHILD]))
        reply, delivered = self.pair(a)
        self.assertEqual((self.gen, delivered), ([], []))
        self.assertIn("ребёнок", reply.text)

    def test_nudity_in_the_words_or_in_a_photo_is_refused(self):
        a = self.start_pair()
        reply, delivered = self.pair(a, self.ASK + " без одежды")
        self.assertEqual((self.gen, delivered), ([], []))
        for guard in (ScriptedGuard([True, False]), ScriptedGuard([False])):
            a = self.start_pair(guard=guard)
            reply, delivered = self.pair(a)
            self.assertEqual((self.gen, delivered), ([], []))
            self.assertIn("откровенными", reply.text)

    def test_the_result_must_show_exactly_two_faces_adults_who_look_like_them(self):
        for result in (ADULT, photoedit.FaceReport([PAIR_LEFT, PAIR_RIGHT, face_at(10)]), photoedit.FaceReport([]),
                       photoedit.FaceReport([PAIR_LEFT, photoedit.Face(34, 10, 28, 36, 0.95, 0.6, True)]),
                       photoedit.FaceReport(ok=False, error="boom")):
            self.gen.clear()
            a = self.start_pair(result=result)
            reply, delivered = self.pair(a)
            self.assertEqual((delivered, len(self.gen)), ([], 2), result)
            self.assertIn("Не получилось", reply.text)
        self.assertEqual(self.used(self.owner), 5, "one picture each time, counted once although it took two runs")

    def test_a_result_with_nudity_is_never_sent(self):
        a = self.start_pair(guard=ScriptedGuard([True, True, False, False]))
        reply, delivered = self.pair(a)
        self.assertEqual((delivered, len(self.gen)), ([], 2))
        self.assertTrue(list(self.cfg.logs_dir.glob("*/images/*rejected*")))

    def test_either_face_that_is_someone_else_drops_the_picture(self):
        for sims in ([0.5, 0.05], [0.05, 0.5]):
            self.gen.clear()
            a = self.start_pair(matcher=FakeMatcher(sims * 2))
            reply, delivered = self.pair(a)
            self.assertEqual((delivered, len(self.gen)), ([], 2), sims)

    def test_each_face_is_measured_against_its_own_person(self):
        m = FakeMatcher([0.5])
        a = self.start_pair(matcher=m)
        self.pair(a)
        (me_ref, left_crop), (him_ref, right_crop) = m.seen[:2]
        self.assertEqual(me_ref, photoedit.load_image(self.ME).png)
        self.assertEqual(him_ref, photoedit.load_image(self.HIM).png)
        self.assertEqual(left_crop, identity.face_crop(OUT_PNG, PAIR_LEFT))
        self.assertEqual(right_crop, identity.face_crop(OUT_PNG, PAIR_RIGHT))
        m = FakeMatcher([0.5])
        self.gen.clear()
        a = self.start_pair(matcher=m)
        self.pair(a, "поставь его слева от меня, сделай его рядом со мной")
        self.assertEqual(m.seen[0][1], identity.face_crop(OUT_PNG, PAIR_RIGHT))  # the sender stands on the right then
        self.assertEqual(m.seen[1][1], identity.face_crop(OUT_PNG, PAIR_LEFT))

    def test_a_crowd_on_the_senders_photo_asks_who_is_who_and_remembers_the_other_photo(self):
        a = self.start_pair(by_width={640: crowd(2)})
        reply, delivered = self.pair(a, images=[stripes(RED, BLUE), self.HIM])
        self.assertEqual((self.gen, delivered, len(reply.photos)), ([], [], 1))
        self.assertEqual(a._pending[self.owner.id].ask_kind, "pair")
        out: list[Photo] = []

        async def deliver(p):
            out.append(p)

        self.run_async(a.handle_text(None, self.owner, "я справа", no_status, deliver=deliver))
        self.assertEqual(len(out), 1)
        self.assertEqual(int(np.argmax(mean_colour(self.gen[0]["faces"][0]))), 2)  # the sender's face: the blue stripe
        self.assertEqual(int(np.argmax(mean_colour(self.gen[0]["partner"]))), 1)

    def test_the_owner_log_has_both_photos_and_the_result(self):
        a = self.start_pair()
        self.pair(a)
        files = sorted(p.name for p in self.cfg.logs_dir.glob("*/images/*"))
        self.assertEqual((sum("photo_in" in f for f in files), sum("other_in" in f for f in files), sum("_pair." in f for f in files)),
                         (1, 1, 1))

    def test_his_face_on_my_look_takes_his_face_from_the_second_photo_and_my_look_from_the_first(self):
        a = self.start()
        reply, delivered = self.pair(a, "сделай его в моём образе")
        self.assertEqual(len(delivered), 1)
        g = self.gen[0]
        self.assertEqual(int(np.argmax(mean_colour(g["faces"][0]))), 1)  # his face: the second photo
        self.assertEqual(int(np.argmax(mean_colour(g["reference"]))), 0)  # my look: the first photo
        self.assertIsNone(g["partner"])
        self.assertTrue(reply.text.startswith("Считала так"))

    def test_the_word_naoborot_swaps_the_photos_of_his_face_on_my_look(self):
        a = self.start()
        reply, delivered = self.pair(a, "сделай его в моём образе, наоборот")
        self.assertEqual(len(delivered), 1)
        g = self.gen[0]
        self.assertEqual(int(np.argmax(mean_colour(g["faces"][0]))), 0)
        self.assertEqual(int(np.argmax(mean_colour(g["reference"]))), 1)

    def test_his_face_on_my_look_is_the_owners_tool_only(self):
        a = self.start()
        reply, delivered = self.pair(a, "сделай его в моём образе", user=self.guest)
        self.assertIn("только владельцу", reply.text)
        self.assertEqual((self.gen, delivered), ([], []))


class Albums(Flow):
    def test_an_album_without_a_caption_asks_what_to_do_and_keeps_every_photo_in_the_log(self):
        a = self.start()
        reply, delivered = self.album(a, [colored((1, 2, 3)), colored((4, 5, 6)), colored((7, 8, 9))], "")
        self.assertIn("Получила 3 фото", reply.text)
        self.assertEqual((self.gen, delivered), ([], []))
        pend = a._pending[self.guest.id]
        self.assertTrue(pend.awaiting)
        self.assertEqual(len([p for p in self.cfg.logs_dir.glob("*/images/*photo_in*")]), 3)

    def test_an_album_with_an_edit_caption_edits_the_first_photo_only(self):
        a = self.make([], comfy=FakeComfy())
        a.matcher = FakeMatcher([0.5])
        self.brain.answers = [_edit_spec()]
        reply, _ = self.album(a, [photo_png(), photo_png(), photo_png()], "перекрась волосы в розовый")
        self.assertEqual(len(a.comfy.segments), 1)
        self.assertEqual(len(reply.photos), 1)
        self.assertIn("первое фото", reply.text)

    def test_an_album_with_a_genre_request_uses_all_the_senders_photos_up_to_three(self):
        a = self.start()
        reply, delivered = self.album(a, [photo_png(), photo_png(), photo_png(), photo_png()], "сделай 1 фото меня в жанре нуар")
        self.assertEqual(len(delivered), 1)
        self.assertEqual(len(self.gen[0]["faces"]), identity.MAX_SOURCE_PHOTOS)

    def test_a_single_photo_in_the_album_path_is_the_ordinary_flow(self):
        a = self.start()
        reply, delivered = self.album(a, [photo_png()], "сделай 2 фото меня в разных жанрах")
        self.assertEqual(len(delivered), 2)

    def test_an_unreadable_photo_in_an_album_is_reported(self):
        a = self.start()
        reply, _ = self.album(a, [photo_png(), b"not an image"], "повтори")
        self.assertIn("Не смогла открыть", reply.text)
        self.assertEqual(self.gen, [])

    def test_the_rate_limit_applies_to_albums(self):
        self.cfg.max_per_minute = 1
        a = self.start()
        self.album(a, [photo_png(), photo_png()], "")
        reply, _ = self.album(a, [photo_png(), photo_png()], "")
        self.assertIn("слишком быстро", reply.text)


def _edit_spec() -> str:
    from tests.test_core import edit_spec

    return edit_spec()


class AlbumHandlers(unittest.TestCase):
    """Telegram sends the photos of an album as separate updates: one pipeline run must get all of them."""

    def setUp(self):
        import tempfile
        from pathlib import Path

        from assistant.db import Database
        from assistant.userlog import Feed, UserLog

        self._td = tempfile.TemporaryDirectory()
        self.cfg = config_mod.load(Path(self._td.name))
        self.cfg.owner_id = OWNER
        self.db = Database(self.cfg.db_path)
        ulog, feed = UserLog(self.cfg.logs_dir, self.cfg.tz), Feed(self.db, None)
        brain, comfy = FakeBrain(self.cfg, []), FakeComfy()
        self.assistant = Assistant(self.cfg, self.db, brain, comfy, FakeGuard(), ulog, feed, FakeFaces())
        self.svc = Svc(self.cfg, self.db, brain, comfy, FakeGuard(), ulog, feed, self.assistant)
        self.db.touch_user(GUEST, f"u{GUEST}", "U")
        self.db.set_consent(GUEST, time.time())
        h._albums.clear()
        self.ctx = SimpleNamespace(application=SimpleNamespace(bot_data={"svc": self.svc}), args=[], bot=AsyncMock())
        patcher = mock.patch.object(h, "ALBUM_WAIT", 0.05)
        patcher.start()
        self.addCleanup(patcher.stop)

    def tearDown(self):
        self.db.close()
        self._td.cleanup()

    @staticmethod
    def updates(n, caption_on=0, caption="повтори это фото со мной", group="g1"):
        ups = []
        for i in range(n):
            up = make_photo_update(GUEST, caption if i == caption_on else "", data=colored((i * 40, 10, 10)), group=group)
            up.effective_message.message_id = 100 + i
            ups.append(up)
        return ups

    def run_all(self, ups):
        async def go():
            await asyncio.gather(*(h.on_photo(u, self.ctx) for u in ups))

        asyncio.run(go())

    def test_the_photos_of_an_album_arrive_together_in_message_order(self):
        calls = []

        async def fake(bot, user, images, caption, status, deliver=None):
            calls.append((images, caption))
            return Reply("ok")

        self.assistant.receive_photos = fake
        ups = self.updates(3, caption_on=1)
        self.run_all(list(reversed(ups)))  # updates may arrive in any order; the first to arrive answers
        self.assertEqual(len(calls), 1)
        images, caption = calls[0]
        self.assertEqual([mean_colour(i)[0] for i in images], [0, 40, 80])  # sorted by message id
        self.assertEqual(caption, "повтори это фото со мной")  # the caption sits on the second photo
        ups[-1].effective_message.reply_text.assert_awaited()

    def test_an_album_is_capped(self):
        calls = []

        async def fake(bot, user, images, caption, status, deliver=None):
            calls.append(len(images))
            return Reply("ok")

        self.assistant.receive_photos = fake
        self.run_all(self.updates(7))
        self.assertEqual(calls, [h.ALBUM_MAX])

    def test_a_late_photo_of_a_finished_album_is_ignored(self):
        calls = []

        async def fake(bot, user, images, caption, status, deliver=None):
            calls.append(len(images))
            return Reply("ok")

        self.assistant.receive_photos = fake
        self.run_all(self.updates(2))
        self.run_all(self.updates(1)[:1])
        self.assertEqual(calls, [2])

    def test_a_single_photo_message_goes_the_ordinary_way_with_deliver(self):
        seen = {}

        async def fake(bot, user, data, caption, status, deliver=None):
            seen.update(caption=caption, deliver=deliver)
            return Reply("ok")

        self.assistant.receive_photo = fake
        self.run_all([make_photo_update(GUEST, "сделай 4 фото меня в разных жанрах")])
        self.assertEqual(seen["caption"], "сделай 4 фото меня в разных жанрах")
        self.assertTrue(callable(seen["deliver"]))

    def test_every_finished_picture_is_sent_at_once_and_not_after_the_whole_batch(self):
        order = []

        async def fake(bot, user, data, caption, status, deliver=None):
            await deliver(Photo(OUT_PNG, "первая", file="20260101_000000_var.png"))
            order.append("first delivered")
            await deliver(Photo(OUT_PNG, "вторая", file="20260101_000001_varb.png"))
            return Reply("готово")

        self.assistant.receive_photo = fake
        up = make_photo_update(GUEST, "сделай 2 фото меня в разных жанрах")
        asyncio.run(h.on_photo(up, self.ctx))
        self.assertEqual(up.effective_message.reply_photo.await_count, 2)
        captions = [c.kwargs["caption"] for c in up.effective_message.reply_photo.await_args_list]
        self.assertEqual(captions, ["первая", "вторая"])
        self.assertEqual(up.effective_message.reply_text.await_args_list[-1].args[0], "готово")

    def test_a_download_failure_in_an_album_asks_to_resend(self):
        ups = self.updates(2)
        ups[1].effective_message.photo[-1].get_file.side_effect = h.TelegramError("boom")
        self.run_all(ups)
        self.assertIn("альбома", ups[0].effective_message.reply_text.await_args_list[-1].args[0])

    def test_a_crash_in_the_album_pipeline_becomes_a_friendly_message(self):
        async def boom(*a, **k):
            raise RuntimeError("kaboom")

        self.assistant.receive_photos = boom
        ups = self.updates(2)
        self.run_all(ups)
        self.assertIn("пошло не так", ups[0].effective_message.reply_text.await_args_list[-1].args[0])


class Wiring(unittest.TestCase):
    def test_the_assistant_has_the_flows(self):
        self.assertTrue(issubclass(Assistant, photoflow.PhotoFlows))

    def test_the_source_has_no_control_characters(self):
        from pathlib import Path

        text = Path(photoflow.__file__).read_text(encoding="utf-8")
        self.assertEqual([c for c in text if ord(c) < 32 and c not in "\n\t"], [])

    def test_tags_are_unique_letters_only(self):
        tags = [photoflow._tag("var", i) for i in range(6)]
        self.assertEqual(len(set(tags)), 6)
        self.assertTrue(all(t.isalpha() for t in tags))


if __name__ == "__main__":
    unittest.main()
