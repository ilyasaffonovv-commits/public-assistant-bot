"""Handler-level checks with fake Telegram objects: consent gate, ban, admin-only commands, button ownership."""

from __future__ import annotations

import asyncio
import io
import json
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

from PIL import Image
from telegram.error import BadRequest, TimedOut

from assistant import config as config_mod
from assistant import handlers as h
from assistant.core import Assistant, Photo, Reply, Svc
from assistant.db import Database
from assistant.userlog import Feed, UserLog
from tests.test_core import FakeBrain, FakeComfy, FakeFaces, FakeGuard, edit_spec, photo_png

OWNER, GUEST, OTHER = 1, 2, 3


def make_update(uid, text="", chat_type="private", chat_id=None, name="User"):
    sent = AsyncMock()
    msg = SimpleNamespace(
        text=text, reply_text=AsyncMock(return_value=sent), reply_photo=AsyncMock(), reply_document=AsyncMock(),
    )
    return SimpleNamespace(
        effective_user=SimpleNamespace(id=uid, username=f"u{uid}", first_name=name, is_bot=False),
        effective_message=msg,
        effective_chat=SimpleNamespace(id=chat_id or uid, type=chat_type, is_forum=False),
    )


def make_photo_update(uid, caption="", data=None, group=None, size=None, mime=None, replying_to=None, text=None):
    """A message with a photo (or, with mime, an image sent as a file); data is what Telegram would hand out."""
    data = data if data is not None else photo_png()
    tg = SimpleNamespace(
        file_size=size if size is not None else len(data), mime_type=mime,
        get_file=AsyncMock(return_value=SimpleNamespace(download_as_bytearray=AsyncMock(return_value=bytearray(data)))),
    )
    up = make_update(uid, text or "")
    up.effective_message.caption = caption
    up.effective_message.media_group_id = group
    up.effective_message.photo = [] if mime else [tg]
    up.effective_message.document = tg if mime else None
    up.effective_message.reply_to_message = replying_to
    return up


def make_callback(uid, data):
    q = SimpleNamespace(
        data=data, answer=AsyncMock(), edit_message_text=AsyncMock(),
        from_user=SimpleNamespace(id=uid, username=f"u{uid}", first_name="U"),
        message=SimpleNamespace(chat_id=uid, text="⏰ таблетки"),
    )
    return SimpleNamespace(callback_query=q), q


class HandlerTests(unittest.TestCase):
    def setUp(self):
        self._td = tempfile.TemporaryDirectory()
        self.cfg = config_mod.load(Path(self._td.name))
        self.cfg.owner_id = OWNER
        self.db = Database(self.cfg.db_path)
        self.ulog, self.feed = UserLog(self.cfg.logs_dir, self.cfg.tz), Feed(self.db, None)
        self.brain, self.comfy = FakeBrain(self.cfg, []), FakeComfy()
        self.guard, self.faces = FakeGuard(), FakeFaces()
        self.assistant = Assistant(self.cfg, self.db, self.brain, self.comfy, self.guard, self.ulog, self.feed, self.faces)
        self.svc = Svc(self.cfg, self.db, self.brain, self.comfy, self.guard, self.ulog, self.feed, self.assistant)
        h._albums.clear()
        self.bot = AsyncMock()
        self.ctx = SimpleNamespace(application=SimpleNamespace(bot_data={"svc": self.svc}), args=[], bot=self.bot)

    def tearDown(self):
        self.db.close()
        self._td.cleanup()

    def call(self, fn, *a):
        return asyncio.run(fn(*a))

    def consent(self, uid):
        self.db.touch_user(uid, f"u{uid}", "U")
        self.db.set_consent(uid, time.time())

    # ------------------------------------------------------------------------------------------------ gate
    def test_new_guest_gets_consent_prompt_and_nothing_is_stored(self):
        self.brain.answers = ["should not be used"]
        up = make_update(GUEST, "привет")
        self.call(h.on_text, up, self.ctx)
        args, kw = up.effective_message.reply_text.call_args
        self.assertIn("18", args[0])
        self.assertIn("видит твои запросы", args[0])  # the guest is told that the owner sees the log
        self.assertIsNotNone(kw.get("reply_markup"))
        self.assertEqual(self.db.history(GUEST, 10), [])
        self.assertEqual(self.brain.calls, [])

    def test_consent_button_enables_chat_and_notifies_owner(self):
        up, q = make_callback(GUEST, "consent:yes")
        self.call(h.on_consent, up, self.ctx)
        self.assertIsNotNone(self.db.get_user(GUEST).consent_ts)
        self.assertEqual(self.bot.send_message.call_args_list[-1].args[0], OWNER)
        self.assertIn("Новый пользователь", self.bot.send_message.call_args_list[-1].args[1])

    def test_declining_consent_stores_nothing(self):
        up, q = make_callback(GUEST, "consent:no")
        self.call(h.on_consent, up, self.ctx)
        self.assertIsNone(self.db.get_user(GUEST).consent_ts)

    def test_banned_user_is_refused(self):
        self.consent(GUEST)
        self.db.set_banned(GUEST, True, "спам")
        self.brain.answers = ["no"]
        up = make_update(GUEST, "привет")
        self.call(h.on_text, up, self.ctx)
        self.assertIn("закрыт", up.effective_message.reply_text.call_args.args[0])
        self.assertEqual(self.brain.calls, [])

    def test_owner_is_auto_consented_and_chat_works(self):
        self.brain.answers = ["Привет, босс!"]
        up = make_update(OWNER, "привет")
        self.call(h.on_text, up, self.ctx)
        self.assertEqual(up.effective_message.reply_text.call_args.args[0], "Привет, босс!")

    def test_draw_reply_sends_a_photo(self):
        self.consent(GUEST)
        self.brain.answers = [json.dumps({"allowed": True, "prompt": "a cat", "negative": "", "aspect": "square", "real_person": False})]
        up = make_update(GUEST, "")
        self.ctx.args = ["кот", "на", "крыше"]
        self.call(h._command("draw"), up, self.ctx)
        up.effective_message.reply_photo.assert_awaited_once()

    def test_empty_command_shows_hint(self):
        self.consent(GUEST)
        up = make_update(GUEST)
        self.call(h._command("find"), up, self.ctx)
        self.assertIn("/find", up.effective_message.reply_text.call_args.args[0])
        self.assertEqual(self.brain.calls, [])

    # ---------------------------------------------------------------------------------------------- admin
    def test_admin_commands_are_owner_only(self):
        self.consent(GUEST)
        for fn in (h.cmd_users, h.cmd_user, h.cmd_ban, h.cmd_unban, h.cmd_limit, h.cmd_stats):
            up = make_update(GUEST)
            self.ctx.args = [str(OTHER)]
            self.call(fn, up, self.ctx)
            self.assertIn("только для владельца", up.effective_message.reply_text.call_args.args[0], fn.__name__)

    def test_owner_can_ban_but_not_himself(self):
        self.db.touch_user(GUEST, "u2", "Гость")
        up = make_update(OWNER)
        self.ctx.args = [str(GUEST), "спам"]
        self.call(h.cmd_ban, up, self.ctx)
        self.assertTrue(self.db.get_user(GUEST).banned)
        self.assertEqual(self.db.get_user(GUEST).ban_reason, "спам")
        up = make_update(OWNER)
        self.ctx.args = [str(OWNER)]
        self.call(h.cmd_ban, up, self.ctx)
        self.assertFalse(self.db.get_user(OWNER).banned)

    def test_limit_command_sets_personal_limits(self):
        self.db.touch_user(GUEST, "u2", "Гость")
        up = make_update(OWNER)
        self.ctx.args = [str(GUEST), "5", "-"]
        self.call(h.cmd_limit, up, self.ctx)
        u = self.db.get_user(GUEST)
        self.assertEqual((u.lim_msgs, u.lim_images), (5, None))

    def test_user_card_shows_log_tail(self):
        self.consent(GUEST)
        self.brain.answers = ["ответ гостю"]
        self.call(h.on_text, make_update(GUEST, "секретный вопрос гостя"), self.ctx)
        up = make_update(OWNER)
        self.ctx.args = [str(GUEST)]
        self.call(h.cmd_user, up, self.ctx)
        card = up.effective_message.reply_text.call_args.args[0]
        self.assertIn("секретный вопрос гостя", card)
        self.assertIn("ответ гостю", card)

    def test_logchat_only_owner_can_bind_a_group(self):
        up = make_update(GUEST, chat_type="supergroup", chat_id=-1001)
        self.call(h.cmd_logchat, up, self.ctx)
        self.assertIsNone(self.feed.chat_id)
        up = make_update(OWNER, chat_type="supergroup", chat_id=-1001)
        self.call(h.cmd_logchat, up, self.ctx)
        self.assertEqual(self.feed.chat_id, -1001)
        up = make_update(OWNER)
        self.ctx.args = ["off"]
        self.call(h.cmd_logchat, up, self.ctx)
        self.assertIsNone(self.feed.chat_id)

    # ----------------------------------------------------------------------------------------- buttons / privacy
    def test_reminder_button_checks_ownership(self):
        self.consent(GUEST)
        rid = self.db.add_reminder(GUEST, "таблетки", time.time() + 3600)
        up, q = make_callback(OTHER, f"rem:snz:{rid}:10")
        self.call(h.on_reminder_button, up, self.ctx)
        self.assertTrue(q.answer.call_args.kwargs.get("show_alert"))
        self.assertEqual(len(self.db.pending_reminders(OTHER)), 0)
        up, q = make_callback(GUEST, f"rem:snz:{rid}:10")
        self.call(h.on_reminder_button, up, self.ctx)
        self.assertEqual(len(self.db.pending_reminders(GUEST)), 2)  # original + snoozed copy

    def test_forgetme_erases_memory_of_that_user_only(self):
        self.consent(GUEST)
        self.consent(OTHER)
        self.db.add_fact(GUEST, "a")
        self.db.add_fact(OTHER, "b")
        up, q = make_callback(GUEST, "forget:yes")
        self.call(h.on_forget, up, self.ctx)
        self.assertEqual(self.db.list_facts(GUEST), [])
        self.assertEqual(len(self.db.list_facts(OTHER)), 1)
        self.assertIsNone(self.db.get_user(GUEST).consent_ts)

    def test_remind_command_uses_user_timezone(self):
        self.consent(GUEST)
        self.db.set_tz(GUEST, "Europe/Moscow")
        up = make_update(GUEST)
        self.ctx.args = ["через", "2", "часа", "позвонить", "маме"]
        self.call(h.cmd_remind, up, self.ctx)
        rems = self.db.pending_reminders(GUEST)
        self.assertEqual(len(rems), 1)
        self.assertAlmostEqual(rems[0].due_ts, time.time() + 7200, delta=120)
        self.assertIn("маме", rems[0].text)

    # ------------------------------------------------------------------------------------------------ photo editing
    def test_photo_with_a_caption_is_edited_and_sent_back(self):
        self.consent(GUEST)
        self.brain.answers = [edit_spec()]
        self.comfy.edited = photo_png()  # a real picture, so that it can be re-encoded for Telegram
        up = make_photo_update(GUEST, "перекрась волосы в розовый")
        self.call(h.on_photo, up, self.ctx)
        up.effective_message.reply_photo.assert_awaited_once()
        self.assertEqual(len(self.comfy.segments), 1)  # "pink hair" is a flat colour: cut out, then recoloured on the CPU
        args, kw = up.effective_message.reply_photo.call_args
        self.assertTrue(args[0].startswith(b"\xff\xd8"), "sent as a JPEG picture")
        self.assertIn("orig:", kw["reply_markup"].inline_keyboard[0][0].callback_data)  # the original file stays one tap away

    def test_photo_without_a_caption_asks_and_the_next_text_is_the_request(self):
        self.consent(GUEST)
        self.brain.answers = [edit_spec()]
        up = make_photo_update(GUEST)
        self.call(h.on_photo, up, self.ctx)
        self.assertIn("Что на нём изменить", up.effective_message.reply_text.call_args.args[0])
        self.assertEqual((self.comfy.edits, self.brain.calls), ([], []))
        up2 = make_update(GUEST, "перекрась волосы в розовый")
        self.call(h.on_text, up2, self.ctx)
        up2.effective_message.reply_photo.assert_awaited_once()

    def test_text_in_reply_to_a_photo_edits_that_photo(self):
        self.consent(GUEST)
        self.brain.answers = [edit_spec()]
        old = make_photo_update(GUEST, data=photo_png((400, 300))).effective_message
        up = make_photo_update(GUEST, text="перекрась волосы в розовый", replying_to=old)
        up.effective_message.photo = []  # the reply itself is plain text
        self.call(h.on_text, up, self.ctx)
        up.effective_message.reply_photo.assert_awaited_once()
        self.assertEqual(Image.open(io.BytesIO(self.comfy.segments[0][0])).size, (400, 300))

    def test_only_the_first_photo_of_an_album_is_edited(self):
        self.consent(GUEST)
        self.brain.answers = [edit_spec(), edit_spec()]
        for _ in range(3):
            self.call(h.on_photo, make_photo_update(GUEST, "перекрась волосы в розовый", group="album-1"), self.ctx)
        self.assertEqual(len(self.comfy.segments), 1)

    def test_image_sent_as_a_file_works_too(self):
        self.consent(GUEST)
        self.brain.answers = [edit_spec()]
        up = make_photo_update(GUEST, "перекрась волосы в розовый", mime="image/png")
        self.call(h.on_photo, up, self.ctx)
        up.effective_message.reply_photo.assert_awaited_once()

    def test_too_big_file_and_failed_download_get_a_clear_answer(self):
        self.consent(GUEST)
        up = make_photo_update(GUEST, "перекрась волосы", size=h.PHOTO_MAX_BYTES + 1)
        self.call(h.on_photo, up, self.ctx)
        self.assertIn("20 МБ", up.effective_message.reply_text.call_args.args[0])
        up = make_photo_update(GUEST, "перекрась волосы")
        up.effective_message.photo[-1].get_file.side_effect = TimedOut("Timed out")
        self.call(h.on_photo, up, self.ctx)
        self.assertIn("скачать", up.effective_message.reply_text.call_args.args[0])
        self.assertEqual(self.comfy.edits, [])

    def test_photo_from_someone_who_has_not_consented_is_not_processed_or_stored(self):
        up = make_photo_update(GUEST, "перекрась волосы в розовый")
        self.call(h.on_photo, up, self.ctx)
        self.assertIn("18", up.effective_message.reply_text.call_args.args[0])
        self.assertEqual((self.comfy.segments, self.brain.calls, self.faces.calls), ([], [], 0))
        up.effective_message.photo[-1].get_file.assert_not_awaited()  # not even downloaded
        self.assertEqual(list(self.cfg.logs_dir.glob("*/images/*")), [])

    def test_a_crash_in_the_pipeline_becomes_a_friendly_message(self):
        self.consent(GUEST)

        async def boom(*a, **k):
            raise RuntimeError("kaboom")

        self.assistant.receive_photo = boom
        up = make_photo_update(GUEST, "перекрась волосы в розовый")
        self.call(h.on_photo, up, self.ctx)
        self.assertIn("пошло не так", up.effective_message.reply_text.call_args.args[0])

    def test_forgetting_the_user_drops_the_photo_held_for_the_next_edit(self):
        self.consent(GUEST)
        self.call(h.on_photo, make_photo_update(GUEST), self.ctx)
        self.assertIn(GUEST, self.assistant._pending)
        up, q = make_callback(GUEST, "forget:mem")
        self.call(h.on_forget, up, self.ctx)
        self.assertNotIn(GUEST, self.assistant._pending)

    def test_help_and_consent_tell_about_photo_editing_and_that_the_owner_sees_photos(self):
        self.assertIn("фото", h.help_text(self.svc, False))
        self.assertIn("фото, которые ты мне присылаешь", h.consent_text(self.svc))

    def test_chunk_splits_long_text_on_newlines(self):
        parts = h.chunk(("строка " * 20 + "\n") * 60, 500)
        self.assertTrue(all(len(p) <= 500 for p in parts))
        self.assertGreater(len(parts), 3)

    # ------------------------------------------------------------------------------------------ forget all
    def test_forget_all_in_words_asks_for_confirmation_instead_of_chatting(self):
        self.consent(GUEST)
        self.brain.answers = ["must not be used"]
        up = make_update(GUEST, "привет, забудь все")
        self.call(h.on_text, up, self.ctx)
        self.assertEqual(self.brain.calls, [])
        kb = up.effective_message.reply_text.call_args.kwargs["reply_markup"]
        self.assertEqual([b.callback_data for row in kb.inline_keyboard for b in row], ["forget:mem", "forget:yes", "forget:no"])

    def test_forget_mem_wipes_memory_and_history_but_keeps_reminders_and_consent(self):
        self.consent(GUEST)
        self.db.add_fact(GUEST, "любит шахматы")
        self.db.add_message(GUEST, "user", "чайник")
        self.db.add_reminder(GUEST, "таблетки", time.time() + 3600)
        up, q = make_callback(GUEST, "forget:mem")
        self.call(h.on_forget, up, self.ctx)
        self.assertEqual(self.db.list_facts(GUEST), [])
        self.assertEqual(self.db.history(GUEST, 10), [])
        self.assertEqual(len(self.db.pending_reminders(GUEST)), 1)
        self.assertIsNotNone(self.db.get_user(GUEST).consent_ts)

    # ----------------------------------------------------------------------------------- photo delivery
    @staticmethod
    def png() -> bytes:
        buf = io.BytesIO()
        Image.new("RGB", (64, 64), "red").save(buf, "PNG")
        return buf.getvalue()

    def test_photo_goes_out_as_jpeg_with_a_button_for_the_original(self):
        up = make_update(GUEST)
        self.call(h.send_reply, up, Reply(photos=[Photo(self.png(), "кот", file="20261016_173200_gen.png")]))
        args, kw = up.effective_message.reply_photo.call_args
        self.assertTrue(args[0].startswith(b"\xff\xd8"))
        self.assertEqual(kw["reply_markup"].inline_keyboard[0][0].callback_data, "orig:20261016_173200_gen.png")
        up.effective_message.reply_document.assert_not_awaited()

    def test_upload_timeout_does_not_produce_a_duplicate_document(self):
        up = make_update(GUEST)
        up.effective_message.reply_photo.side_effect = TimedOut("Timed out")
        self.call(h.send_reply, up, Reply(photos=[Photo(self.png(), "кот", file="20261016_173200_gen.png")]))
        up.effective_message.reply_document.assert_not_awaited()

    def test_rejected_photo_falls_back_to_the_original_as_a_document(self):
        up = make_update(GUEST)
        up.effective_message.reply_photo.side_effect = BadRequest("Image_process_failed")
        data = self.png()
        self.call(h.send_reply, up, Reply(photos=[Photo(data, "кот", file="20261016_173200_gen.png")]))
        args, kw = up.effective_message.reply_document.call_args
        self.assertEqual((args[0], kw["filename"]), (data, "20261016_173200_gen.png"))

    def test_original_button_serves_only_the_owners_own_files(self):
        self.consent(GUEST)
        self.consent(OTHER)
        saved = self.ulog.save_image(self.db.get_user(GUEST), b"PNGDATA", "gen")
        up, q = make_callback(GUEST, f"orig:{saved.name}")
        q.edit_message_reply_markup = AsyncMock()
        self.call(h.on_orig, up, self.ctx)
        self.bot.send_document.assert_awaited_once()
        self.assertEqual(self.bot.send_document.call_args.args[1], b"PNGDATA")
        for who, data in ((OTHER, f"orig:{saved.name}"), (GUEST, "orig:../../secrets.png"), (GUEST, "orig:" + "a" * 70)):
            up, q = make_callback(who, data)
            self.call(h.on_orig, up, self.ctx)
            self.assertTrue(q.answer.call_args.kwargs.get("show_alert"), data)
        self.bot.send_document.assert_awaited_once()  # nothing else was sent

    # ------------------------------------------------------------------------------------- animation
    def test_progress_bar_grows_but_never_fills(self):
        self.assertEqual(h.progress_bar(0), "▱" * 10)
        self.assertLess(h.progress_bar(5).count("▰"), h.progress_bar(40).count("▰"))
        self.assertLess(h.progress_bar(10_000).count("▰"), 10)

    def test_progress_animates_picture_stages_and_stops_for_other_texts(self):
        async def go():
            sent = AsyncMock()
            prog = h.Progress(SimpleNamespace(reply_text=AsyncMock(return_value=sent)), interval=0.01)
            await prog("🎨 Рисую")
            self.assertTrue(prog.animating)
            await asyncio.sleep(0.1)
            self.assertGreaterEqual(sent.edit_text.await_count, 3)
            frames = {c.args[0] for c in sent.edit_text.await_args_list}
            self.assertGreater(len(frames), 2)  # the picture actually changes
            await prog("🔎 Ищу в интернете…")
            self.assertFalse(prog.animating)
            n = sent.edit_text.await_count
            await asyncio.sleep(0.05)
            self.assertEqual(sent.edit_text.await_count, n)
            await prog.clear()
            sent.delete.assert_awaited_once()

        asyncio.run(go())

    # ----------------------------------------------------------------------------------- admin panel
    def test_owner_gets_the_admin_keyboard_guest_does_not(self):
        up = make_update(OWNER)
        self.call(h.cmd_start, up, self.ctx)
        self.assertIs(up.effective_message.reply_text.call_args.kwargs["reply_markup"], h.ADMIN_KB)
        self.assertTrue(self.ctx.application.bot_data["owner_menu"])  # command menu is set lazily on the owner's first message
        self.consent(GUEST)
        up = make_update(GUEST)
        self.call(h.cmd_start, up, self.ctx)
        self.assertIsNone(up.effective_message.reply_text.call_args.kwargs["reply_markup"])

    def test_admin_keyboard_buttons_work_for_owner_only(self):
        self.consent(GUEST)
        self.brain.answers = ["обычный ответ"]
        up = make_update(OWNER, h.BTN_USERS)
        self.call(h.on_text, up, self.ctx)
        self.assertIn("Пользователи", up.effective_message.reply_text.call_args.args[0])
        self.assertEqual(self.brain.calls, [])
        up = make_update(GUEST, h.BTN_USERS)  # a guest typing the same words is just chatting
        self.call(h.on_text, up, self.ctx)
        self.assertEqual(up.effective_message.reply_text.call_args.args[0], "обычный ответ")

    def test_admin_panel_buttons_are_owner_only(self):
        self.consent(GUEST)
        up, q = make_callback(GUEST, f"adm:ban:{GUEST}")
        self.call(h.on_admin, up, self.ctx)
        self.assertTrue(q.answer.call_args.kwargs.get("show_alert"))
        q.edit_message_text.assert_not_awaited()
        self.assertFalse(self.db.get_user(GUEST).banned)

    def test_panel_ban_unban_limits_and_self_protection(self):
        self.consent(GUEST)
        self.db.touch_user(OWNER, "boss", "Boss")
        for data, check in (
            (f"adm:ban:{GUEST}", lambda u: u.banned),
            (f"adm:unban:{GUEST}", lambda u: not u.banned),
            (f"adm:sm:{GUEST}:30", lambda u: u.lim_msgs == 30),
            (f"adm:si:{GUEST}:0", lambda u: u.lim_images == 0 and u.lim_msgs == 30),
            (f"adm:si:{GUEST}:d", lambda u: u.lim_images is None and u.lim_msgs == 30),
        ):
            up, q = make_callback(OWNER, data)
            self.call(h.on_admin, up, self.ctx)
            self.assertTrue(check(self.db.get_user(GUEST)), data)
            q.edit_message_text.assert_awaited_once()
        up, q = make_callback(OWNER, f"adm:ban:{OWNER}")
        self.call(h.on_admin, up, self.ctx)
        self.assertFalse(self.db.get_user(OWNER).banned)

    def test_panel_lists_users_and_shows_a_card_with_the_log(self):
        self.consent(GUEST)
        self.brain.answers = ["ответ гостю"]
        self.call(h.on_text, make_update(GUEST, "вопрос гостя"), self.ctx)
        up, q = make_callback(OWNER, "adm:users:0")
        self.call(h.on_admin, up, self.ctx)
        kb = q.edit_message_text.call_args.kwargs["reply_markup"]
        self.assertIn(f"adm:u:{GUEST}", [b.callback_data for row in kb.inline_keyboard for b in row])
        up, q = make_callback(OWNER, f"adm:u:{GUEST}")
        self.call(h.on_admin, up, self.ctx)
        self.assertIn("вопрос гостя", q.edit_message_text.call_args.args[0])
        up, q = make_callback(OWNER, f"adm:log:{GUEST}")
        self.call(h.on_admin, up, self.ctx)
        self.assertTrue(self.bot.send_document.call_args.kwargs["filename"].startswith(f"{GUEST}_"))


if __name__ == "__main__":
    unittest.main()
