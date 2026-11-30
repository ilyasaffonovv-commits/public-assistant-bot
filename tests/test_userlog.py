"""The log feed follows the group's Topics switch on its own (no repeated /logchat), one topic per user."""

from __future__ import annotations

import asyncio
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from telegram.error import TelegramError

from assistant import config as config_mod
from assistant.db import Database
from assistant.userlog import FORUM_RECHECK_SEC, Feed

CHAT = -1001234567890


class FakeBot:
    def __init__(self, forum: bool) -> None:
        self.forum = forum
        self.get_chat_fails = False
        self.topic_fails = False
        self.get_chat_calls = 0
        self.topics: list[str] = []
        self.sent: list[dict] = []

    async def get_chat(self, chat_id):
        self.get_chat_calls += 1
        if self.get_chat_fails:
            raise TelegramError("network down")
        return SimpleNamespace(id=chat_id, is_forum=self.forum)

    async def create_forum_topic(self, chat_id, name):
        if self.topic_fails:
            raise TelegramError("not enough rights to create a topic")
        self.topics.append(name)
        return SimpleNamespace(message_thread_id=100 + len(self.topics))

    async def send_message(self, **kw):
        self.sent.append({"kind": "text", **kw})

    async def send_photo(self, **kw):
        self.sent.append({"kind": "photo", **kw})


class FeedForumTests(unittest.TestCase):
    def setUp(self):
        self._td = tempfile.TemporaryDirectory()
        self.cfg = config_mod.load(Path(self._td.name))
        self.db = Database(self.cfg.db_path)
        self.feed = Feed(self.db, None)
        self.feed.set_chat(CHAT, forum=False)  # /logchat was sent before Topics were switched on
        self.alice = self.db.touch_user(2, "alice", "Alice")
        self.bob = self.db.touch_user(3, "bob", "Bob")

    def tearDown(self):
        self.db.close()
        self._td.cleanup()

    def post(self, bot, user, text="hi"):
        asyncio.run(self.feed.post(bot, user, "in", text))

    def test_topics_switched_on_later_are_noticed_without_logchat(self):
        bot = FakeBot(forum=True)
        self.post(bot, self.alice)
        self.assertEqual(bot.sent[0]["message_thread_id"], 101)
        self.assertEqual(self.db.kv_get("log_forum"), "1")
        self.assertIn("<code>2</code>", bot.sent[0]["text"])  # the card names the user even inside a topic

    def test_card_shows_name_username_and_id(self):
        bot = FakeBot(forum=True)
        self.post(bot, self.alice)
        head = bot.sent[0]["text"].splitlines()[0]
        self.assertIn("<b>Alice</b>", head)
        self.assertIn("@alice", head)
        self.assertIn("<code>2</code>", head)
        self.assertEqual(bot.topics, ["Alice (@alice) · 2"])

    def test_user_without_username_is_marked_as_such(self):
        nameless = self.db.touch_user(4, "", "Dima")
        bot = FakeBot(forum=True)
        self.post(bot, nameless)
        self.assertIn("без @username", bot.sent[0]["text"])
        self.assertIn("<code>4</code>", bot.sent[0]["text"])

    def test_names_and_text_are_html_escaped(self):
        sly = self.db.touch_user(5, "x", "<b>Eve</b> & co")
        bot = FakeBot(forum=True)
        self.post(bot, sly, "<script>")
        text = bot.sent[0]["text"]
        self.assertIn("&lt;b&gt;Eve&lt;/b&gt; &amp; co", text)
        self.assertIn("&lt;script&gt;", text)

    def test_plain_group_gets_the_user_in_the_card(self):
        bot = FakeBot(forum=False)
        self.post(bot, self.alice)
        self.assertIsNone(bot.sent[0]["message_thread_id"])
        self.assertIn("<code>2</code>", bot.sent[0]["text"])
        self.assertEqual(bot.topics, [])

    def test_one_topic_per_user_and_reused(self):
        bot = FakeBot(forum=True)
        self.post(bot, self.alice)
        self.post(bot, self.alice, "again")
        self.post(bot, self.bob)
        self.assertEqual([m["message_thread_id"] for m in bot.sent], [101, 101, 102])
        self.assertEqual(len(bot.topics), 2)

    def test_group_is_not_asked_on_every_message(self):
        bot = FakeBot(forum=True)
        for _ in range(5):
            self.post(bot, self.alice)
        self.assertEqual(bot.get_chat_calls, 1)

    def test_switching_topics_off_is_noticed_after_the_interval(self):
        bot = FakeBot(forum=True)
        self.post(bot, self.alice)
        bot.forum = False
        self.post(bot, self.alice)  # inside the interval: still the topic
        self.assertEqual(bot.sent[1]["message_thread_id"], 101)
        self.feed._forum_checked -= FORUM_RECHECK_SEC + 1
        self.post(bot, self.alice)
        self.assertIsNone(bot.sent[2]["message_thread_id"])
        self.assertEqual(self.db.kv_get("log_forum"), "0")

    def test_failed_lookup_keeps_the_saved_mode(self):
        self.feed.set_chat(CHAT, forum=True)
        bot = FakeBot(forum=False)
        bot.get_chat_fails = True
        self.post(bot, self.alice)
        self.assertEqual(bot.sent[0]["message_thread_id"], 101)

    def test_topic_creation_failure_falls_back_to_the_general_chat_with_the_user_named(self):
        bot = FakeBot(forum=True)
        bot.topic_fails = True
        self.post(bot, self.alice)
        self.assertIsNone(bot.sent[0]["message_thread_id"])
        self.assertIn("<code>2</code>", bot.sent[0]["text"])

    def test_photos_go_into_the_users_topic(self):
        bot = FakeBot(forum=True)
        asyncio.run(self.feed.post_photo(bot, self.alice, b"\xff\xd8", "a cat"))
        self.assertEqual(bot.sent[0]["kind"], "photo")
        self.assertEqual(bot.sent[0]["message_thread_id"], 101)
        self.assertIn("@alice", bot.sent[0]["caption"])
        self.assertIn("<code>2</code>", bot.sent[0]["caption"])
        self.assertTrue(bot.sent[0]["caption"].endswith("a cat"))

    def test_long_card_stays_within_telegrams_limit_and_keeps_entities_whole(self):
        bot = FakeBot(forum=True)
        self.post(bot, self.alice, "&" * 5000)
        text = bot.sent[0]["text"]
        self.assertLessEqual(len(text), 4096)
        self.assertNotRegex(text, r"&(?!amp;)(?!lt;)(?!gt;)(?!quot;)(?!#)")  # no cut-off entity like "&am"

    def test_long_photo_caption_stays_within_telegrams_limit(self):
        bot = FakeBot(forum=True)
        asyncio.run(self.feed.post_photo(bot, self.alice, b"\xff\xd8", "&" * 2000))
        self.assertLessEqual(len(bot.sent[0]["caption"]), 1024)

    def test_switched_off_feed_sends_nothing(self):
        self.feed.set_chat(None)
        bot = FakeBot(forum=True)
        self.post(bot, self.alice)
        self.assertEqual(bot.sent, [])
        self.assertEqual(bot.get_chat_calls, 0)


if __name__ == "__main__":
    unittest.main()
