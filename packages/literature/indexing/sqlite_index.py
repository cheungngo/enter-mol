"""Zero-dependency SQLite FTS5 local analytical passage index for offline CPU deployments."""
from __future__ import annotations

import sqlite3

from entermol.core.entities.models import PublicationRecord


class SqlitePassageIndex:
    def __init__(self, db_path: str = ":memory:") -> None:
        self.conn = sqlite3.connect(db_path)
        self._init_schema()

    def _init_schema(self) -> None:
        cur = self.conn.cursor()
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS passages (
                passage_id TEXT PRIMARY KEY,
                paper_id TEXT NOT NULL,
                publication_type TEXT NOT NULL,
                title TEXT NOT NULL,
                location TEXT NOT NULL,
                text TEXT NOT NULL
            )
            """
        )
        self.conn.commit()

    def index_publications(self, papers: list[PublicationRecord]) -> int:
        cur = self.conn.cursor()
        count = 0
        for p in papers:
            for pas in p.passages:
                cur.execute(
                    "INSERT OR REPLACE INTO passages VALUES (?, ?, ?, ?, ?, ?)",
                    (pas.passage_id, p.id, p.publication_type, p.title, pas.location, pas.text),
                )
                count += 1
        self.conn.commit()
        return count

    def exact_substring_lookup(self, term: str, paper_ids: set[str] | None = None) -> list[dict[str, str]]:
        cur = self.conn.cursor()
        rows = cur.execute(
            "SELECT passage_id, paper_id, title, location, text FROM passages WHERE lower(text) LIKE ?",
            (f"%{term.lower()}%",),
        ).fetchall()
        out: list[dict[str, str]] = []
        for pid, pap_id, title, loc, txt in rows:
            if paper_ids is not None and pap_id not in paper_ids:
                continue
            out.append({"passage_id": pid, "paper_id": pap_id, "title": title, "location": loc, "text": txt})
        return out
