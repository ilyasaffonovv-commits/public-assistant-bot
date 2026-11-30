"""Fast news watch: only new and important items, links from the search result, silent at night, no repeats."""

from __future__ import annotations

import sqlite3
import unittest
from datetime import datetime, timezone
from pathlib import Path
from unittest import mock

from telegram.error import Forbidden, TelegramError

from assistant import livenews, websearch
from assistant.brain import BrainError
from assistant.core import Svc, split_actions
from assistant.db import MAX_LIVE, MAX_SUBS, Database
from assistant.handlers import SUB_RX
from tests.test_core import Base

TOPIC = "нейросети"


class FakeBot:
    def __init__(self, error=None):
        self.error = error
        self.sent: list[dict] = []

    async def send_message(self, **kw):
        if self.error:
            raise self.error
        self.sent.append(kw)


class SearchStub:
    """Stands in for websearch.search_news."""

    def __init__(self):
        self.results: list[dict] = []
        self.calls: list[tuple] = []
        self.error: Exception | None = None

    async def __call__(self, q, region="ru-ru", n=6, timelimit=None):
        self.calls.append((q, timelimit))
        if self.error:
            raise self.error
        return list(self.results)


def story(n: int, now: float, hours_ago: float = 1.0, **over) -> dict:
    when = datetime.fromtimestamp(now - hours_ago * 3600, timezone.utc).isoformat()
    base = {"title": f"Новость {n}", "url": f"https://news.example/a{n}", "body": f"текст {n}", "source": "Example", "date": when}
    return {**base, **over}


class Keys(unittest.TestCase):
    def test_tracking_noise_and_www_do_not_make_a_new_link(self):
        a = livenews.url_key("https://www.News.example/a/1/?utm_source=x&fbclid=y")
        b = livenews.url_key("https://news.example/a/1")
        self.assertEqual(a, b)

    def test_a_real_query_still_tells_articles_apart(self):
        self.assertNotEqual(livenews.url_key("https://n.example/read?id=1"), livenews.url_key("https://n.example/read?id=2"))

    def test_same_headline_with_other_punctuation_is_the_same_title(self):
        self.assertEqual(livenews.title_key("OpenAI выпустила GPT-6!"), livenews.title_key("  openai выпустила gpt 6 "))
        self.assertEqual(livenews.title_key("!!!"), "")

    def test_dates(self):
        self.assertEqual(livenews.parse_date("2026-10-16T10:00:00Z").hour, 10)
        self.assertEqual(livenews.parse_date("2026-10-16T10:00:00").tzinfo, timezone.utc)
        self.assertIsNone(livenews.parse_date("вчера"))
        self.assertIsNone(livenews.parse_date(""))

    def test_quiet_hours(self):
        self.assertTrue(all(livenews.is_quiet(h) for h in (23, 0, 3, 7)))
        self.assertFalse(any(livenews.is_quiet(h) for h in (8, 12, 22)))


class PickNew(unittest.TestCase):
    NOW = datetime(2026, 10, 16, 12, 0, tzinfo=timezone.utc)

    def pick(self, results, seen=()):
        return livenews.pick_new(results, set(seen), self.NOW)

    def test_fresh_unseen_items_pass(self):
        got = self.pick([story(1, self.NOW.timestamp())])
        self.assertEqual([r["title"] for r in got], ["Новость 1"])
        self.assertEqual(len(got[0]["keys"]), 2)

    def test_old_undated_and_broken_items_are_dropped(self):
        t = self.NOW.timestamp()
        got = self.pick([
            story(1, t, hours_ago=livenews.FRESH_HOURS + 1),
            story(2, t, date=""),
            story(3, t, url="javascript:alert(1)"),
            story(4, t, title="  "),
        ])
        self.assertEqual(got, [])

    def test_seen_by_link_or_by_title_is_dropped(self):
        t = self.NOW.timestamp()
        one, two = story(1, t), story(2, t)
        self.assertEqual(self.pick([one], seen={livenews.url_key(one["url"])}), [])
        self.assertEqual(self.pick([two], seen={livenews.title_key(two["title"])}), [])

    def test_a_copy_inside_the_same_batch_is_dropped(self):
        t = self.NOW.timestamp()
        got = self.pick([story(1, t), story(1, t, url="https://other.example/copy")])
        self.assertEqual(len(got), 1)


class DbSide(Base):
    def test_limits(self):
        for i in range(MAX_LIVE):
            self.assertTrue(self.db.sub_add(2, f"тема {i}", mode="live"))
        self.assertFalse(self.db.sub_add(2, "ещё одна", mode="live"))
        self.assertTrue(self.db.sub_add(2, "тема 0", mode="live"))  # an existing one can still be touched
        for i in range(MAX_SUBS - MAX_LIVE):
            self.assertTrue(self.db.sub_add(2, f"дайджест {i}"))
        self.assertFalse(self.db.sub_add(2, "лишняя"))
        self.assertFalse(self.db.sub_add(2, "дайджест 0", mode="live"))  # would be a fourth "live"
        self.assertEqual(len(self.db.subs_for(2)), MAX_SUBS)
        self.assertEqual(self.db.subs_for(3), [])

    def test_mode_is_stored_and_switchable(self):
        self.db.sub_add(2, "футбол", 8)
        self.assertEqual(self.db.subs_for(2)[0].mode, "daily")
        self.db.sub_add(2, "футбол", 8, "live")
        sub = self.db.subs_for(2)[0]
        self.assertEqual((sub.mode, sub.last_check), ("live", 0.0))

    def test_database_made_before_live_news_is_upgraded(self):
        path = Path(self._td.name) / "old.db"
        con = sqlite3.connect(path)
        con.executescript(
            "CREATE TABLE subs (user_id INTEGER NOT NULL, topic TEXT NOT NULL, hour INTEGER NOT NULL DEFAULT 9,"
            " last_day TEXT NOT NULL DEFAULT '', PRIMARY KEY (user_id, topic));"
            "INSERT INTO subs(user_id, topic, hour) VALUES (2, 'футбол', 8);")
        con.commit()
        con.close()
        db = Database(path)
        try:
            sub = db.subs_for(2)[0]
            self.assertEqual((sub.topic, sub.hour, sub.mode, sub.last_check), ("футбол", 8, "daily", 0.0))
        finally:
            db.close()  # Windows cannot delete an open SQLite file
        Database(path).close()  # opening it again must not try to add the columns twice

    def test_seen_news_are_per_person_and_topic(self):
        self.db.news_mark(2, TOPIC, [("u:a", "Новость A"), ("t:a", "Новость A")])
        self.assertEqual(self.db.news_seen_keys(2, TOPIC), {"u:a", "t:a"})
        self.assertEqual(self.db.news_seen_keys(3, TOPIC), set())
        self.assertEqual(self.db.news_seen_keys(2, "другая тема"), set())
        self.db.news_mark(2, TOPIC, [("u:a", "переименовали")])  # a known key is left alone
        self.assertEqual(self.db.news_recent_titles(2, TOPIC), ["Новость A"])

    def test_recent_titles_newest_first_and_listed_once(self):
        for i in range(4):
            self.db.news_mark(2, TOPIC, [(f"u:{i}", f"Новость {i}"), (f"t:{i}", f"Новость {i}")])
        self.assertEqual(self.db.news_recent_titles(2, TOPIC, 3), ["Новость 3", "Новость 2", "Новость 1"])

    def test_old_memory_is_pruned(self):
        self.db.news_mark(2, TOPIC, [("u:a", "A")])
        self.db._db.execute("UPDATE news_seen SET ts=0")
        self.db.news_mark(2, TOPIC, [("u:b", "B")])
        self.assertEqual(self.db.news_prune(14), 1)
        self.assertEqual(self.db.news_seen_keys(2, TOPIC), {"u:b"})

    def test_forgetme_wipes_the_news_memory_of_that_person_only(self):
        self.db.sub_add(2, TOPIC, mode="live")
        self.db.news_mark(2, TOPIC, [("u:a", "A")])
        self.db.news_mark(3, TOPIC, [("u:a", "A")])
        self.db.erase_user_content(2)
        self.assertEqual(self.db.news_seen_keys(2, TOPIC), set())
        self.assertEqual(self.db.subs_for(2), [])
        self.assertEqual(self.db.news_seen_keys(3, TOPIC), {"u:a"})


class Judge(Base):
    ITEMS = [{"title": "Первая", "source": "A", "body": "b1"}, {"title": "Вторая", "source": "", "body": ""}]

    def judge(self, answer):
        a = self.make([answer])
        return self.run_async(a.news_judge(TOPIC, self.ITEMS, ["Старая новость"]))

    def test_valid_picks_are_kept_in_range_without_repeats(self):
        got = self.judge('{"items":[{"n":2},{"n":2},{"n":9},{"n":"x"},{"text":"без номера"},{"n":1}]}')
        self.assertEqual(got, [(1, "Вторая"), (0, "Первая")])

    def test_the_words_come_from_the_headline_never_from_the_model(self):
        # live check: the model paired n=1 with a retelling of story 2; that would put the wrong text over a link
        got = self.judge('{"items":[{"n":1,"text":"пересказ другой новости"}]}')
        self.assertEqual(got, [(0, "Первая")])

    def test_empty_list_means_nothing_is_important(self):
        self.assertEqual(self.judge('{"items":[]}'), [])

    def test_answer_in_the_wrong_shape_is_an_error_not_silence(self):
        for bad in ("не json", '{"result":"ok"}', '{"items":"all"}'):
            with self.assertRaises(BrainError, msg=bad):
                self.judge(bad)

    def test_the_model_sees_the_topic_the_known_titles_and_the_items(self):
        a = self.make(['{"items":[]}'])
        self.run_async(a.news_judge(TOPIC, self.ITEMS, ["Старая новость"]))
        prompt = a.brain.calls[0][0][1]["content"]
        self.assertIn(TOPIC, prompt)
        self.assertIn("- Старая новость", prompt)
        self.assertIn("1. Первая (A)", prompt)
        self.assertTrue(a.brain.calls[0][1])  # asked in JSON mode


class Flow(Base):
    def setUp(self):
        super().setUp()
        self.db.set_consent(2, 1.0)
        self.search = SearchStub()
        patcher = mock.patch.object(websearch, "search_news", new=self.search)
        patcher.start()
        self.addCleanup(patcher.stop)
        self.bot = FakeBot()
        self.t0 = self.at(12)

    def at(self, hour: int, day: int = 16) -> float:
        return datetime(2026, 10, day, hour, 0, tzinfo=self.cfg.tz).timestamp()

    def svc(self, answers) -> Svc:
        a = self.make(answers)
        return Svc(self.cfg, self.db, self.brain, self.comfy, self.guard, self.ulog, self.feed, a)

    def run_due(self, s, now, bot=None):
        return self.run_async(livenews.run_due(s, bot or self.bot, now))

    def prime(self, s, now=None, results=None):
        now = now or self.t0
        self.db.sub_add(2, TOPIC, mode="live")
        self.search.results = results if results is not None else [story(1, now), story(2, now)]
        self.assertEqual(self.run_due(s, now), 0)
        return now

    def test_first_look_only_remembers_what_is_already_out(self):
        s = self.svc([])  # the model must not even be asked
        self.prime(s)
        self.assertEqual(self.bot.sent, [])
        self.assertEqual(self.brain.calls, [])
        self.assertEqual(self.db.subs_for(2)[0].last_check, self.t0)
        self.assertEqual(len(self.db.news_seen_keys(2, TOPIC)), 4)
        self.assertEqual(self.search.calls, [(TOPIC, "d")])  # looks at the last day only

    def test_a_new_important_item_is_sent_with_the_link_from_the_search(self):
        s = self.svc(['{"items":[{"n":1,"text":"Вышла новая модель"}]}'])
        self.prime(s)
        later = self.t0 + livenews.EVERY_SEC + 10
        self.search.results = [story(1, self.t0), story(2, self.t0), story(3, later, hours_ago=0.2)]
        self.assertEqual(self.run_due(s, later), 1)
        sent = self.bot.sent[0]
        self.assertEqual(sent["chat_id"], 2)
        self.assertIn("🔔 нейросети", sent["text"])
        self.assertIn("Новость 3 (Example)", sent["text"])
        self.assertIn("https://news.example/a3", sent["text"])
        self.assertNotIn("a1", sent["text"])
        self.assertIs(sent["disable_notification"], False)
        self.assertEqual(len(self.brain.calls), 1)

    def test_the_same_item_is_never_judged_or_sent_twice(self):
        s = self.svc(['{"items":[{"n":1,"text":"Вышла новая модель"}]}'])
        self.prime(s)
        later = self.t0 + livenews.EVERY_SEC + 10
        self.search.results = [story(3, later, hours_ago=0.2)]
        self.run_due(s, later)
        again = later + livenews.EVERY_SEC
        self.assertEqual(self.run_due(s, again), 0)
        self.assertEqual(len(self.bot.sent), 1)
        self.assertEqual(len(self.brain.calls), 1)

    def test_unimportant_items_are_not_sent_but_not_judged_again(self):
        s = self.svc(['{"items":[]}'])
        self.prime(s)
        later = self.t0 + livenews.EVERY_SEC + 10
        self.search.results = [story(3, later, hours_ago=0.2)]
        self.assertEqual(self.run_due(s, later), 0)
        self.assertEqual(self.bot.sent, [])
        self.assertEqual(self.run_due(s, later + livenews.EVERY_SEC), 0)  # no second answer queued: asking again would fail
        self.assertEqual(len(self.brain.calls), 1)
        self.assertEqual(self.db.subs_for(2)[0].last_check, later + livenews.EVERY_SEC)

    def test_not_looked_at_before_its_time(self):
        s = self.svc([])
        self.prime(s)
        self.run_due(s, self.t0 + 60)
        self.assertEqual(len(self.search.calls), 1)

    def test_old_and_undated_items_never_reach_the_model(self):
        s = self.svc([])
        self.prime(s)
        later = self.t0 + livenews.EVERY_SEC + 10
        self.search.results = [story(5, later, hours_ago=livenews.FRESH_HOURS + 5), story(6, later, date="")]
        self.assertEqual(self.run_due(s, later), 0)
        self.assertEqual(self.brain.calls, [])

    def test_at_night_the_alert_arrives_silently(self):
        s = self.svc(['{"items":[{"n":1,"text":"Срочно"}]}'])
        self.prime(s, now=self.at(1))
        night = self.at(2)
        self.search.results = [story(3, night, hours_ago=0.1)]
        self.run_due(s, night)
        self.assertIs(self.bot.sent[0]["disable_notification"], True)

    def test_at_most_five_items_in_one_message(self):
        picks = ",".join(f'{{"n":{i},"text":"пункт {i}"}}' for i in range(1, 9))
        s = self.svc([f'{{"items":[{picks}]}}'])
        self.prime(s)
        later = self.t0 + livenews.EVERY_SEC + 10
        self.search.results = [story(10 + i, later, hours_ago=0.1) for i in range(8)]
        self.assertEqual(self.run_due(s, later), livenews.MAX_SEND)
        self.assertEqual(self.bot.sent[0]["text"].count("https://"), livenews.MAX_SEND)

    def test_model_down_sends_nothing_keeps_the_items_and_retries_soon(self):
        s = self.svc([])  # nothing queued: the model "fails"
        self.prime(s)
        later = self.t0 + livenews.EVERY_SEC + 10
        self.search.results = [story(3, later, hours_ago=0.2)]
        self.assertEqual(self.run_due(s, later), 0)
        self.assertEqual(self.bot.sent, [])
        self.assertNotIn(livenews.url_key("https://news.example/a3"), self.db.news_seen_keys(2, TOPIC))
        retry = later + livenews.RETRY_SEC
        self.assertEqual(self.db.subs_for(2)[0].last_check, later - livenews.EVERY_SEC + livenews.RETRY_SEC)
        self.brain.answers.append('{"items":[{"n":1,"text":"Дошло"}]}')
        self.assertEqual(self.run_due(s, retry), 1)
        self.assertIn("Новость 3", self.bot.sent[0]["text"])

    def test_search_down_retries_soon_and_a_new_subscription_stays_unprimed(self):
        s = self.svc([])
        self.db.sub_add(2, TOPIC, mode="live")
        self.search.error = websearch.SearchError("down")
        self.assertEqual(self.run_due(s, self.t0), 0)
        self.assertEqual(self.db.subs_for(2)[0].last_check, 0.0)  # still has to be primed, never sends the backlog
        self.search.error = None
        self.search.results = [story(1, self.t0)]
        self.run_due(s, self.t0 + 60)
        self.assertEqual(self.bot.sent, [])
        self.search.error = websearch.SearchError("down")
        later = self.t0 + livenews.EVERY_SEC + 60
        self.run_due(s, later)
        self.assertEqual(self.db.subs_for(2)[0].last_check, later - livenews.EVERY_SEC + livenews.RETRY_SEC)

    def test_person_who_blocked_the_bot_is_unsubscribed(self):
        s = self.svc(['{"items":[{"n":1,"text":"Новость"}]}'])
        self.prime(s)
        later = self.t0 + livenews.EVERY_SEC + 10
        self.search.results = [story(3, later, hours_ago=0.2)]
        self.run_due(s, later, bot=FakeBot(error=Forbidden("blocked")))
        self.assertEqual(self.db.subs_for(2), [])

    def test_failed_delivery_keeps_the_item_for_the_next_try(self):
        s = self.svc(['{"items":[{"n":1,"text":"Новость"}]}'])
        self.prime(s)
        later = self.t0 + livenews.EVERY_SEC + 10
        self.search.results = [story(3, later, hours_ago=0.2)]
        self.run_due(s, later, bot=FakeBot(error=TelegramError("network")))
        self.assertNotIn(livenews.url_key("https://news.example/a3"), self.db.news_seen_keys(2, TOPIC))
        self.assertEqual(len(self.db.subs_for(2)), 1)

    def test_daily_digests_banned_and_unconsented_people_are_not_touched(self):
        s = self.svc([])
        self.db.sub_add(2, "футбол", 8)
        self.assertEqual(self.run_due(s, self.t0), 0)
        self.assertEqual(self.search.calls, [])
        self.db.sub_add(2, TOPIC, mode="live")
        self.db.set_consent(2, None)
        self.assertEqual(self.run_due(s, self.t0), 0)
        self.assertEqual(self.search.calls, [])

    def test_an_error_in_one_topic_does_not_stop_the_others(self):
        s = self.svc([])
        self.db.sub_add(2, TOPIC, mode="live")
        self.db.sub_add(2, "футбол", mode="live")
        self.search.results = [story(1, self.t0)]
        with mock.patch.object(self.db, "news_seen_keys", side_effect=[RuntimeError("boom"), set()]):
            self.run_due(s, self.t0)
        self.assertEqual(len(self.search.calls), 2)
        self.assertGreater(max(x.last_check for x in self.db.subs_for(2)), 0)


class Messages(Base):
    def test_alert_text(self):
        t = 1_800_000_000.0
        text = livenews.format_alert(TOPIC, [(story(1, t), "Суть"), (story(2, t, source=""), "Ещё")])
        self.assertEqual(text.splitlines()[0], "🔔 нейросети")
        self.assertIn("• Суть (Example)\n  https://news.example/a1", text)
        self.assertIn("• Ещё\n  https://news.example/a2", text)

    def test_model_can_subscribe_as_live_and_hits_the_limit(self):
        a = self.make([])
        note = a.execute_actions(self.guest, split_actions('[[news_sub: {"topic":"нейросети","live":true}]]')[1])[0]
        self.assertIn("Слежу", note)
        self.assertEqual(self.db.subs_for(2)[0].mode, "live")
        for i in range(MAX_LIVE - 1):
            a.execute_actions(self.guest, split_actions(f'[[news_sub: {{"topic":"тема {i}","live":true}}]]')[1])
        note = a.execute_actions(self.guest, split_actions('[[news_sub: {"topic":"лишняя","live":true}]]')[1])[0]
        self.assertIn("максимум", note)

    def test_plain_news_sub_is_still_a_daily_digest(self):
        a = self.make([])
        note = a.execute_actions(self.guest, split_actions('[[news_sub: {"topic":"футбол","hour":8}]]')[1])[0]
        self.assertIn("каждый день в 08:00", note)
        self.assertEqual(self.db.subs_for(2)[0].mode, "daily")

    def test_subscribe_command_understands_at_once(self):
        cases = {
            "футбол в 8": ("футбол", "8", None),
            "нейросети сразу": ("нейросети", None, " сразу"),
            "война в мире live": ("война в мире", None, " live"),
            "курс доллара в 9 сразу": ("курс доллара", "9", " сразу"),
            "футбол": ("футбол", None, None),
        }
        for text, (topic, hour, live) in cases.items():
            m = SUB_RX.match(text)
            self.assertIsNotNone(m, text)
            self.assertEqual((m.group("topic"), m.group("h"), m.group("live")), (topic, hour, live), text)


if __name__ == "__main__":
    unittest.main()
