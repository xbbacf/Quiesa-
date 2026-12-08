"""SQLite 记忆存储层。

三张表：
- messages : 对话历史（每次 user/assistant 往返一条）
- facts    : 用户长期事实/偏好（自动抽取 + 手动写入）
- knowledge: 知识库片段（文档切块 + 来源）

全部按 user_id 隔离，支持多用户。SQLite 单文件，重启不丢。
"""
import json
import os
import sqlite3
import time
import threading
from pathlib import Path

_SCHEMA = """
CREATE TABLE IF NOT EXISTS messages (
    id        INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id   TEXT NOT NULL,
    role      TEXT NOT NULL,
    content   TEXT NOT NULL,
    ts        REAL NOT NULL,
    session   TEXT
);
CREATE INDEX IF NOT EXISTS idx_messages_user ON messages(user_id, ts);

CREATE TABLE IF NOT EXISTS facts (
    id        INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id   TEXT NOT NULL,
    key       TEXT,
    value     TEXT NOT NULL,
    source    TEXT,
    ts        REAL NOT NULL,
    hit       INTEGER DEFAULT 0
);
CREATE INDEX IF NOT EXISTS idx_facts_user ON facts(user_id, ts);

CREATE TABLE IF NOT EXISTS knowledge (
    id        INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id   TEXT NOT NULL,
    title     TEXT,
    chunk     TEXT NOT NULL,
    source    TEXT,
    ts        REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_knowledge_user ON knowledge(user_id, ts);
"""


class MemoryStore:
    def __init__(self, db_path):
        self.db_path = str(db_path)
        Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._init()

    def _conn(self):
        conn = sqlite3.connect(self.db_path, timeout=10)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL")
        return conn

    def _init(self):
        with self._lock, self._conn() as c:
            c.executescript(_SCHEMA)

    # ---------- 对话历史 ----------
    def add_message(self, user_id, role, content, session=None):
        if not content:
            return
        with self._lock, self._conn() as c:
            c.execute(
                "INSERT INTO messages(user_id, role, content, ts, session) VALUES(?,?,?,?,?)",
                (user_id, role, content, time.time(), session),
            )

    def recent_messages(self, user_id, limit=20):
        with self._lock, self._conn() as c:
            rows = c.execute(
                "SELECT role, content, ts FROM messages WHERE user_id=? ORDER BY id DESC LIMIT ?",
                (user_id, limit),
            ).fetchall()
        return list(reversed([dict(r) for r in rows]))

    def search_messages(self, user_id, keyword, limit=10):
        """关键词召回历史对话（LIKE 模糊匹配，作为语义检索之外的补充）。"""
        if not keyword:
            return []
        with self._lock, self._conn() as c:
            rows = c.execute(
                "SELECT role, content, ts FROM messages WHERE user_id=? AND content LIKE ? "
                "ORDER BY id DESC LIMIT ?",
                (user_id, f"%{keyword}%", limit),
            ).fetchall()
        return [dict(r) for r in rows]

    def count_messages(self, user_id):
        with self._lock, self._conn() as c:
            return c.execute(
                "SELECT COUNT(*) FROM messages WHERE user_id=?", (user_id,)
            ).fetchone()[0]

    # ---------- 用户事实 / 偏好 ----------
    def add_fact(self, user_id, value, key=None, source="auto"):
        if not value:
            return None
        with self._lock, self._conn() as c:
            cur = c.execute(
                "INSERT INTO facts(user_id, key, value, source, ts) VALUES(?,?,?,?,?)",
                (user_id, key, value, source, time.time()),
            )
            return cur.lastrowid

    def all_facts(self, user_id, limit=100):
        with self._lock, self._conn() as c:
            rows = c.execute(
                "SELECT id, key, value, source, ts, hit FROM facts "
                "WHERE user_id=? ORDER BY ts DESC LIMIT ?",
                (user_id, limit),
            ).fetchall()
        return [dict(r) for r in rows]

    def touch_fact(self, fact_id):
        with self._lock, self._conn() as c:
            c.execute("UPDATE facts SET hit=hit+1 WHERE id=?", (fact_id,))

    # ---------- 知识库 ----------
    def add_knowledge(self, user_id, chunk, title=None, source=None):
        if not chunk:
            return None
        with self._lock, self._conn() as c:
            cur = c.execute(
                "INSERT INTO knowledge(user_id, title, chunk, source, ts) VALUES(?,?,?,?,?)",
                (user_id, title, chunk, source, time.time()),
            )
            return cur.lastrowid

    def all_knowledge(self, user_id, limit=5000):
        with self._lock, self._conn() as c:
            rows = c.execute(
                "SELECT id, title, chunk, source, ts FROM knowledge "
                "WHERE user_id=? ORDER BY ts DESC LIMIT ?",
                (user_id, limit),
            ).fetchall()
        return [dict(r) for r in rows]

    def stats(self, user_id):
        with self._lock, self._conn() as c:
            m = c.execute("SELECT COUNT(*) FROM messages WHERE user_id=?", (user_id,)).fetchone()[0]
            f = c.execute("SELECT COUNT(*) FROM facts WHERE user_id=?", (user_id,)).fetchone()[0]
            k = c.execute("SELECT COUNT(*) FROM knowledge WHERE user_id=?", (user_id,)).fetchone()[0]
        return {"messages": m, "facts": f, "knowledge": k}
