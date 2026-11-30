"""SQLite storage. Every row that holds user content is keyed by user_id: users never see each other's data."""

from __future__ import annotations

import json
import re
import sqlite3
import threading
import time
from dataclasses import dataclass
from pathlib import Path

# Never memorize secrets: a public bot must not become a password dump.
_SECRET_RX = re.compile(
    r"(парол|password|passwd|\bpwd\b|токен|token|api[_ -]?key|секрет|secret|"
    r"\bsk-[A-Za-z0-9]{10,}|\b\d{8,}:[A-Za-z0-9_\-]{20,}|резервн\w+ код|backup code|\bcvv\b|\bpin\b|"
    r"\b\d{4}[ -]?\d{4}[ -]?\d{4}[ -]?\d{4}\b)",
    re.IGNORECASE,
)


def looks_secret(text: str) -> bool:
    return bool(_SECRET_RX.search(text or ""))


@dataclass
class User:
    id: int
    username: str
    first_name: str
    tz: str
    consent_ts: float | None
    banned: bool
    ban_reason: str
    created_at: float
    last_seen: float
    lim_msgs: int | None = None
    lim_images: int | None = None

    @property
    def label(self) -> str:
        name = self.first_name or "—"
        return f"{name} (@{self.username})" if self.username else name


@dataclass
class Fact:
    id: int
    text: str
    created_at: float


@dataclass
class Reminder:
    id: int
    user_id: int
    text: str
    due_ts: float
    repeat: str  # none | daily | weekdays | weekly | monthly | every:<minutes>
    status: str  # pending | done | cancelled
    created_at: float


MAX_SUBS = 5   # news subscriptions per user
MAX_LIVE = 3   # of them "send as soon as it appears" ones (each costs a search every few minutes)


@dataclass
class Sub:
    user_id: int
    topic: str
    hour: int
    last_day: str
    mode: str = "daily"  # daily = a digest at `hour`; live = new and important items as soon as they appear
    last_check: float = 0.0


class Database:
    def __init__(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._db = sqlite3.connect(str(path), check_same_thread=False)
        self._db.row_factory = sqlite3.Row
        self._init()

    def _init(self) -> None:
        with self._lock:
            self._db.executescript(
                """
                CREATE TABLE IF NOT EXISTS kv (k TEXT PRIMARY KEY, v TEXT NOT NULL);
                CREATE TABLE IF NOT EXISTS users (
                    id INTEGER PRIMARY KEY,
                    username TEXT NOT NULL DEFAULT '',
                    first_name TEXT NOT NULL DEFAULT '',
                    tz TEXT NOT NULL DEFAULT '',
                    consent_ts REAL,
                    banned INTEGER NOT NULL DEFAULT 0,
                    ban_reason TEXT NOT NULL DEFAULT '',
                    created_at REAL NOT NULL,
                    last_seen REAL NOT NULL,
                    lim_msgs INTEGER,
                    lim_images INTEGER
                );
                CREATE TABLE IF NOT EXISTS facts (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    user_id INTEGER NOT NULL,
                    text TEXT NOT NULL,
                    created_at REAL NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_facts_user ON facts(user_id);
                CREATE TABLE IF NOT EXISTS messages (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    user_id INTEGER NOT NULL,
                    role TEXT NOT NULL,
                    content TEXT NOT NULL,
                    ts REAL NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_msgs_user ON messages(user_id, id);
                CREATE TABLE IF NOT EXISTS reminders (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    user_id INTEGER NOT NULL,
                    text TEXT NOT NULL,
                    due_ts REAL NOT NULL,
                    repeat TEXT NOT NULL DEFAULT 'none',
                    status TEXT NOT NULL DEFAULT 'pending',
                    created_at REAL NOT NULL,
                    fired_at REAL
                );
                CREATE INDEX IF NOT EXISTS idx_rem_due ON reminders(status, due_ts);
                CREATE TABLE IF NOT EXISTS usage (
                    user_id INTEGER NOT NULL,
                    day TEXT NOT NULL,
                    kind TEXT NOT NULL,
                    n INTEGER NOT NULL DEFAULT 0,
                    PRIMARY KEY (user_id, day, kind)
                );
                CREATE TABLE IF NOT EXISTS subs (
                    user_id INTEGER NOT NULL,
                    topic TEXT NOT NULL,
                    hour INTEGER NOT NULL DEFAULT 9,
                    last_day TEXT NOT NULL DEFAULT '',
                    mode TEXT NOT NULL DEFAULT 'daily',
                    last_check REAL NOT NULL DEFAULT 0,
                    PRIMARY KEY (user_id, topic)
                );
                CREATE TABLE IF NOT EXISTS news_seen (
                    user_id INTEGER NOT NULL,
                    topic TEXT NOT NULL,
                    key TEXT NOT NULL,
                    title TEXT NOT NULL DEFAULT '',
                    ts REAL NOT NULL,
                    PRIMARY KEY (user_id, topic, key)
                );
                """
            )
            have = {r["name"] for r in self._db.execute("PRAGMA table_info(subs)").fetchall()}
            if "mode" not in have:  # a database made before the live news existed
                self._db.execute("ALTER TABLE subs ADD COLUMN mode TEXT NOT NULL DEFAULT 'daily'")
            if "last_check" not in have:
                self._db.execute("ALTER TABLE subs ADD COLUMN last_check REAL NOT NULL DEFAULT 0")
            self._db.commit()

    def close(self) -> None:
        with self._lock:
            self._db.close()

    # ------------------------------------------------------------------ kv
    def kv_get(self, key: str, default: str | None = None) -> str | None:
        with self._lock:
            row = self._db.execute("SELECT v FROM kv WHERE k=?", (key,)).fetchone()
        return row["v"] if row else default

    def kv_set(self, key: str, value: str) -> None:
        with self._lock:
            self._db.execute(
                "INSERT INTO kv(k,v) VALUES(?,?) ON CONFLICT(k) DO UPDATE SET v=excluded.v", (key, value)
            )
            self._db.commit()

    # --------------------------------------------------------------- users
    @staticmethod
    def _user(r: sqlite3.Row) -> User:
        return User(
            id=int(r["id"]), username=r["username"], first_name=r["first_name"], tz=r["tz"],
            consent_ts=r["consent_ts"], banned=bool(r["banned"]), ban_reason=r["ban_reason"],
            created_at=float(r["created_at"]), last_seen=float(r["last_seen"]),
            lim_msgs=r["lim_msgs"], lim_images=r["lim_images"],
        )

    def touch_user(self, uid: int, username: str, first_name: str) -> User:
        """Create the user on first contact, refresh name/last_seen afterwards."""
        now = time.time()
        username = (username or "")[:64]
        first_name = (first_name or "")[:64]
        with self._lock:
            row = self._db.execute("SELECT * FROM users WHERE id=?", (uid,)).fetchone()
            if row is None:
                self._db.execute(
                    "INSERT INTO users(id, username, first_name, created_at, last_seen) VALUES(?,?,?,?,?)",
                    (uid, username, first_name, now, now),
                )
            else:
                self._db.execute(
                    "UPDATE users SET username=?, first_name=?, last_seen=? WHERE id=?",
                    (username, first_name, now, uid),
                )
            self._db.commit()
            row = self._db.execute("SELECT * FROM users WHERE id=?", (uid,)).fetchone()
        return self._user(row)

    def get_user(self, uid: int) -> User | None:
        with self._lock:
            row = self._db.execute("SELECT * FROM users WHERE id=?", (uid,)).fetchone()
        return self._user(row) if row else None

    def find_user(self, query: str) -> User | None:
        q = (query or "").strip().lstrip("@")
        if not q:
            return None
        with self._lock:
            if q.lstrip("-").isdigit():
                row = self._db.execute("SELECT * FROM users WHERE id=?", (int(q),)).fetchone()
            else:
                row = None
                for r in self._db.execute("SELECT * FROM users").fetchall():
                    if r["username"].casefold() == q.casefold() or r["first_name"].casefold() == q.casefold():
                        row = r
                        break
        return self._user(row) if row else None

    def list_users(self) -> list[User]:
        with self._lock:
            rows = self._db.execute("SELECT * FROM users ORDER BY last_seen DESC").fetchall()
        return [self._user(r) for r in rows]

    def set_consent(self, uid: int, ts: float | None) -> None:
        with self._lock:
            self._db.execute("UPDATE users SET consent_ts=? WHERE id=?", (ts, uid))
            self._db.commit()

    def set_tz(self, uid: int, tz: str) -> None:
        with self._lock:
            self._db.execute("UPDATE users SET tz=? WHERE id=?", (tz, uid))
            self._db.commit()

    def set_banned(self, uid: int, banned: bool, reason: str = "") -> bool:
        with self._lock:
            cur = self._db.execute(
                "UPDATE users SET banned=?, ban_reason=? WHERE id=?", (1 if banned else 0, reason[:200], uid)
            )
            self._db.commit()
            return cur.rowcount > 0

    def set_limits(self, uid: int, msgs: int | None, images: int | None) -> bool:
        with self._lock:
            cur = self._db.execute(
                "UPDATE users SET lim_msgs=?, lim_images=? WHERE id=?", (msgs, images, uid)
            )
            self._db.commit()
            return cur.rowcount > 0

    # --------------------------------------------------------------- facts
    def add_fact(self, uid: int, text: str) -> int | None:
        text = " ".join((text or "").split())[:400]
        if not text or looks_secret(text):
            return None
        key = text.casefold()
        with self._lock:
            for r in self._db.execute("SELECT id, text FROM facts WHERE user_id=?", (uid,)).fetchall():
                if r["text"].casefold() == key:
                    return int(r["id"])
            n = self._db.execute("SELECT COUNT(*) FROM facts WHERE user_id=?", (uid,)).fetchone()[0]
            if n >= 200:
                return None
            cur = self._db.execute(
                "INSERT INTO facts(user_id, text, created_at) VALUES(?,?,?)", (uid, text, time.time())
            )
            self._db.commit()
            return int(cur.lastrowid)

    def list_facts(self, uid: int, limit: int = 60) -> list[Fact]:
        with self._lock:
            rows = self._db.execute(
                "SELECT id, text, created_at FROM facts WHERE user_id=? ORDER BY id DESC LIMIT ?", (uid, limit)
            ).fetchall()
        return [Fact(int(r["id"]), r["text"], float(r["created_at"])) for r in reversed(rows)]

    def delete_fact(self, uid: int, fact_id: int | None = None, contains: str | None = None) -> int:
        with self._lock:
            if fact_id is not None:
                cur = self._db.execute("DELETE FROM facts WHERE id=? AND user_id=?", (fact_id, uid))
                self._db.commit()
                return max(cur.rowcount, 0)
            if contains:
                needle = contains.casefold()
                ids = [
                    (int(r["id"]),)
                    for r in self._db.execute("SELECT id, text FROM facts WHERE user_id=?", (uid,)).fetchall()
                    if needle in r["text"].casefold()
                ]
                self._db.executemany("DELETE FROM facts WHERE id=?", ids)
                self._db.commit()
                return len(ids)
        return 0

    def clear_facts(self, uid: int) -> int:
        with self._lock:
            cur = self._db.execute("DELETE FROM facts WHERE user_id=?", (uid,))
            self._db.commit()
            return max(cur.rowcount, 0)

    # ------------------------------------------------------------ messages
    def add_message(self, uid: int, role: str, content: str) -> None:
        with self._lock:
            self._db.execute(
                "INSERT INTO messages(user_id, role, content, ts) VALUES(?,?,?,?)",
                (uid, role, content[:6000], time.time()),
            )
            self._db.commit()

    def history(self, uid: int, limit: int) -> list[dict]:
        with self._lock:
            rows = self._db.execute(
                "SELECT role, content FROM messages WHERE user_id=? ORDER BY id DESC LIMIT ?", (uid, limit)
            ).fetchall()
        return [{"role": r["role"], "content": r["content"]} for r in reversed(rows)]

    def clear_history(self, uid: int) -> None:
        with self._lock:
            self._db.execute("DELETE FROM messages WHERE user_id=?", (uid,))
            self._db.commit()

    def prune_messages(self, keep: int = 60) -> None:
        with self._lock:
            for (uid,) in self._db.execute("SELECT DISTINCT user_id FROM messages").fetchall():
                self._db.execute(
                    "DELETE FROM messages WHERE user_id=? AND id NOT IN "
                    "(SELECT id FROM messages WHERE user_id=? ORDER BY id DESC LIMIT ?)",
                    (uid, uid, keep),
                )
            self._db.commit()

    # ----------------------------------------------------------- reminders
    def add_reminder(self, uid: int, text: str, due_ts: float, repeat: str = "none") -> int:
        with self._lock:
            n = self._db.execute(
                "SELECT COUNT(*) FROM reminders WHERE user_id=? AND status='pending'", (uid,)
            ).fetchone()[0]
            if n >= 50:
                return 0
            cur = self._db.execute(
                "INSERT INTO reminders(user_id,text,due_ts,repeat,status,created_at) VALUES(?,?,?,?,?,?)",
                (uid, text[:500], due_ts, repeat, "pending", time.time()),
            )
            self._db.commit()
            return int(cur.lastrowid)

    @staticmethod
    def _rem(r: sqlite3.Row) -> Reminder:
        return Reminder(
            id=int(r["id"]), user_id=int(r["user_id"]), text=r["text"], due_ts=float(r["due_ts"]),
            repeat=r["repeat"], status=r["status"], created_at=float(r["created_at"]),
        )

    def get_reminder(self, rid: int) -> Reminder | None:
        with self._lock:
            r = self._db.execute("SELECT * FROM reminders WHERE id=?", (rid,)).fetchone()
        return self._rem(r) if r else None

    def due_reminders(self, now_ts: float) -> list[Reminder]:
        with self._lock:
            rows = self._db.execute(
                "SELECT * FROM reminders WHERE status='pending' AND due_ts<=? ORDER BY due_ts LIMIT 50", (now_ts,)
            ).fetchall()
        return [self._rem(r) for r in rows]

    def pending_reminders(self, uid: int) -> list[Reminder]:
        with self._lock:
            rows = self._db.execute(
                "SELECT * FROM reminders WHERE user_id=? AND status='pending' ORDER BY due_ts", (uid,)
            ).fetchall()
        return [self._rem(r) for r in rows]

    def finish_reminder(self, rid: int, status: str = "done", uid: int | None = None) -> bool:
        with self._lock:
            sql = "UPDATE reminders SET status=?, fired_at=? WHERE id=? AND status='pending'"
            args: list = [status, time.time(), rid]
            if uid is not None:
                sql += " AND user_id=?"
                args.append(uid)
            cur = self._db.execute(sql, args)
            self._db.commit()
            return cur.rowcount > 0

    def reschedule_reminder(self, rid: int, due_ts: float) -> None:
        with self._lock:
            self._db.execute("UPDATE reminders SET due_ts=?, fired_at=? WHERE id=?", (due_ts, time.time(), rid))
            self._db.commit()

    # --------------------------------------------------------------- usage
    def usage_get(self, uid: int, day: str, kind: str) -> int:
        with self._lock:
            r = self._db.execute(
                "SELECT n FROM usage WHERE user_id=? AND day=? AND kind=?", (uid, day, kind)
            ).fetchone()
        return int(r["n"]) if r else 0

    def usage_incr(self, uid: int, day: str, kind: str, by: int = 1) -> int:
        with self._lock:
            self._db.execute(
                "INSERT INTO usage(user_id, day, kind, n) VALUES(?,?,?,?) "
                "ON CONFLICT(user_id, day, kind) DO UPDATE SET n=n+excluded.n",
                (uid, day, kind, by),
            )
            self._db.commit()
        return self.usage_get(uid, day, kind)

    def usage_total(self, day: str) -> dict[str, int]:
        with self._lock:
            rows = self._db.execute("SELECT kind, SUM(n) AS n FROM usage WHERE day=? GROUP BY kind", (day,)).fetchall()
        return {r["kind"]: int(r["n"]) for r in rows}

    # ---------------------------------------------------------------- subs
    def sub_add(self, uid: int, topic: str, hour: int = 9, mode: str = "daily") -> bool:
        topic = " ".join(topic.split())[:80]
        if not topic:
            return False
        mode = "live" if mode == "live" else "daily"
        with self._lock:
            rows = self._db.execute("SELECT topic, mode FROM subs WHERE user_id=?", (uid,)).fetchall()
            mine = next((r for r in rows if r["topic"] == topic), None)
            if mine is None and len(rows) >= MAX_SUBS:
                return False
            if mode == "live" and (mine is None or mine["mode"] != "live") and sum(r["mode"] == "live" for r in rows) >= MAX_LIVE:
                return False
            self._db.execute(
                "INSERT INTO subs(user_id, topic, hour, mode) VALUES(?,?,?,?) "
                "ON CONFLICT(user_id, topic) DO UPDATE SET hour=excluded.hour, mode=excluded.mode",
                (uid, topic, hour, mode),
            )
            self._db.commit()
        return True

    def sub_remove(self, uid: int, topic: str) -> int:
        needle = topic.casefold().strip()
        with self._lock:
            ids = [
                r["topic"]
                for r in self._db.execute("SELECT topic FROM subs WHERE user_id=?", (uid,)).fetchall()
                if needle and needle in r["topic"].casefold()
            ]
            for t in ids:
                self._db.execute("DELETE FROM subs WHERE user_id=? AND topic=?", (uid, t))
            self._db.commit()
        return len(ids)

    @staticmethod
    def _sub(r: sqlite3.Row) -> Sub:
        return Sub(int(r["user_id"]), r["topic"], int(r["hour"]), r["last_day"], r["mode"], float(r["last_check"]))

    def subs_for(self, uid: int) -> list[Sub]:
        with self._lock:
            rows = self._db.execute("SELECT * FROM subs WHERE user_id=?", (uid,)).fetchall()
        return [self._sub(r) for r in rows]

    def subs_all(self) -> list[Sub]:
        with self._lock:
            rows = self._db.execute("SELECT * FROM subs").fetchall()
        return [self._sub(r) for r in rows]

    def sub_mark(self, uid: int, topic: str, day: str) -> None:
        with self._lock:
            self._db.execute("UPDATE subs SET last_day=? WHERE user_id=? AND topic=?", (day, uid, topic))
            self._db.commit()

    def sub_checked(self, uid: int, topic: str, ts: float) -> None:
        with self._lock:
            self._db.execute("UPDATE subs SET last_check=? WHERE user_id=? AND topic=?", (ts, uid, topic))
            self._db.commit()

    # ------------------------------------------------------------ live news memory
    def news_seen_keys(self, uid: int, topic: str) -> set[str]:
        with self._lock:
            rows = self._db.execute("SELECT key FROM news_seen WHERE user_id=? AND topic=?", (uid, topic)).fetchall()
        return {r["key"] for r in rows}

    def news_mark(self, uid: int, topic: str, items: list[tuple[str, str]]) -> None:
        """items = (key, title); a key already stored is left alone."""
        now = time.time()
        with self._lock:
            self._db.executemany(
                "INSERT OR IGNORE INTO news_seen(user_id, topic, key, title, ts) VALUES(?,?,?,?,?)",
                [(uid, topic, k, t[:200], now) for k, t in items],
            )
            self._db.commit()

    def news_recent_titles(self, uid: int, topic: str, limit: int = 12) -> list[str]:
        """Newest first; the same title stored under several keys is listed once."""
        with self._lock:
            rows = self._db.execute(
                "SELECT title FROM news_seen WHERE user_id=? AND topic=? AND title<>'' ORDER BY ts DESC, rowid DESC LIMIT ?",
                (uid, topic, limit * 3),
            ).fetchall()
        out: list[str] = []
        for r in rows:
            if r["title"] not in out:
                out.append(r["title"])
        return out[:limit]

    def news_prune(self, max_age_days: int = 14) -> int:
        with self._lock:
            cur = self._db.execute("DELETE FROM news_seen WHERE ts<?", (time.time() - max_age_days * 86400,))
            self._db.commit()
            return max(cur.rowcount, 0)

    # ------------------------------------------------------------ how the person likes to talk
    def style_get(self, uid: int) -> dict:
        try:
            data = json.loads(self.kv_get(f"style:{uid}", "") or "{}")
        except json.JSONDecodeError:
            return {}
        return data if isinstance(data, dict) else {}

    def style_set(self, uid: int, data: dict) -> None:
        self.kv_set(f"style:{uid}", json.dumps(data, ensure_ascii=False))

    def style_clear(self, uid: int) -> None:
        with self._lock:
            self._db.execute("DELETE FROM kv WHERE k=?", (f"style:{uid}",))
            self._db.commit()

    # ------------------------------------------------------------ erasure
    def erase_user_content(self, uid: int) -> dict[str, int]:
        """/forgetme: delete everything the bot remembers about the user (the user row stays, consent is revoked)."""
        out = {}
        with self._lock:
            for table in ("facts", "messages", "reminders", "subs", "news_seen"):
                cur = self._db.execute(f"DELETE FROM {table} WHERE user_id=?", (uid,))
                out[table] = max(cur.rowcount, 0)
            self._db.execute("DELETE FROM kv WHERE k=?", (f"style:{uid}",))
            self._db.execute("UPDATE users SET consent_ts=NULL WHERE id=?", (uid,))
            self._db.commit()
        return out
