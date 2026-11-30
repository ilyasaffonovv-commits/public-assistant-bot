"""Tone adaptation: «ты»/«вы» and short/detailed answers, learned from how the person writes or set outright."""

from __future__ import annotations

import unittest

from assistant import tone
from assistant.core import split_actions
from tests.test_core import Base, no_status

MARK = "вежливо и без панибратства"  # only the generated context line has this, the system prompt does not


class Learning(Base):
    def see(self, texts, uid=2):
        for t in texts:
            tone.observe(self.db, uid, t)

    def test_nothing_is_known_at_first(self):
        self.assertIsNone(tone.context(self.db, 2))

    def test_polite_writer_gets_vy(self):
        self.see(["Здравствуйте, подскажите, как мне быть", "Вы не могли бы помочь?"])
        self.assertEqual(tone.address(self.db.style_get(2)), "вы")
        self.assertIn("«вы»", tone.context(self.db, 2))

    def test_casual_writer_gets_ty(self):
        self.see(["привет, скажи а ты знаешь", "чё как, помоги мне"])
        self.assertEqual(tone.address(self.db.style_get(2)), "ты")
        self.assertIn("«ты»", tone.context(self.db, 2))

    def test_one_marker_is_not_enough(self):
        self.see(["Вы"])
        self.assertIsNone(tone.address(self.db.style_get(2)))

    def test_a_tie_decides_nothing(self):
        self.see(["вы вы", "ты ты"])
        self.assertIsNone(tone.address(self.db.style_get(2)))

    def test_commands_are_not_counted(self):
        self.see(["/start", "/subscribe футбол", "   "])
        self.assertEqual(self.db.style_get(2), {})

    def test_words_inside_other_words_are_not_markers(self):
        self.see(["вышивка и ваза, ветры, тыква, стыд"])
        self.assertIsNone(tone.address(self.db.style_get(2)))

    def test_short_writer_gets_short_answers(self):
        self.see(["ок", "да", "а потом?", "ясно", "спс"])
        self.assertEqual(tone.length(self.db.style_get(2)), "short")
        self.assertIn("коротко", tone.context(self.db, 2))

    def test_long_writer_gets_detailed_answers(self):
        self.see(["Я долго думал о том, как лучше организовать свой день, и мне хотелось бы обсудить это подробно. " * 3] * 5)
        self.assertEqual(tone.length(self.db.style_get(2)), "long")
        self.assertIn("подробно", tone.context(self.db, 2))

    def test_few_messages_say_nothing_about_length(self):
        self.see(["ок", "да", "ага"])
        self.assertIsNone(tone.length(self.db.style_get(2)))

    def test_ordinary_length_changes_nothing(self):
        self.see(["Подскажи, пожалуйста, как лучше приготовить рис, чтобы он не слипался и получился рассыпчатым"] * 6)
        self.assertIsNone(tone.length(self.db.style_get(2)))

    def test_what_the_person_says_beats_what_the_counters_think(self):
        self.see(["привет, скажи а ты знаешь", "чё как, помоги мне"])
        said = tone.set_explicit(self.db, 2, you="вы", length="short")
        self.assertEqual(len(said), 2)
        st = self.db.style_get(2)
        self.assertEqual(tone.address(st), "вы")
        self.assertEqual(tone.length(st), "short")

    def test_auto_hands_the_choice_back_to_the_counters(self):
        self.see(["привет, скажи а ты знаешь", "чё как, помоги мне"])
        tone.set_explicit(self.db, 2, you="вы")
        tone.set_explicit(self.db, 2, you="auto", length="whatever")
        st = self.db.style_get(2)
        self.assertEqual(tone.address(st), "ты")
        self.assertNotIn("len", st)

    def test_people_do_not_share_a_style(self):
        self.see(["Здравствуйте, подскажите, как мне быть", "Вы не могли бы помочь?"])
        self.assertIsNone(tone.context(self.db, 3))


class InTheBot(Base):
    def test_style_action_is_saved_and_confirmed(self):
        a = self.make([])
        notes = a.execute_actions(self.guest, split_actions('[[style: {"you":"вы","len":"short"}]]')[1])
        self.assertEqual(len(notes), 1)
        self.assertIn("«вы»", notes[0])
        self.assertIn("коротко", notes[0])
        self.assertEqual(self.db.style_get(2)["you"], "вы")
        self.assertEqual(self.db.style_get(3), {})

    def test_empty_style_action_does_nothing(self):
        a = self.make([])
        self.assertEqual(a.execute_actions(self.guest, split_actions("[[style: {}]]")[1]), [])
        self.assertEqual(self.db.style_get(2), {})

    def test_prompt_carries_the_style_only_for_that_person(self):
        a = self.make([])
        a.execute_actions(self.guest, split_actions('[[style: {"you":"вы"}]]')[1])
        self.assertIn(MARK, a.build_messages(self.guest, "привет")[0]["content"])
        self.assertNotIn(MARK, a.build_messages(self.other, "привет")[0]["content"])

    def test_chat_learns_from_the_persons_own_messages(self):
        a = self.make(["Конечно.", "Да."])
        self.run_async(a.handle_text(None, self.guest, "Здравствуйте, подскажите, пожалуйста", no_status))
        self.run_async(a.handle_text(None, self.guest, "Вы можете мне помочь?", no_status))
        self.assertEqual(tone.address(self.db.style_get(2)), "вы")
        self.assertEqual(self.db.style_get(3), {})
        self.assertIn(MARK, a.build_messages(self.guest, "ещё вопрос")[0]["content"])

    def test_style_can_be_cleared(self):
        self.db.style_set(2, {"you": "вы"})
        self.db.style_clear(2)
        self.assertEqual(self.db.style_get(2), {})

    def test_forgetme_wipes_the_style_of_that_person_only(self):
        self.db.style_set(2, {"you": "вы"})
        self.db.style_set(3, {"you": "ты"})
        self.db.erase_user_content(2)
        self.assertEqual(self.db.style_get(2), {})
        self.assertEqual(self.db.style_get(3), {"you": "ты"})

    def test_damaged_style_record_is_ignored(self):
        self.db.kv_set("style:2", "{not json")
        self.assertEqual(self.db.style_get(2), {})
        self.db.kv_set("style:2", "[1, 2]")
        self.assertEqual(self.db.style_get(2), {})


if __name__ == "__main__":
    unittest.main()
