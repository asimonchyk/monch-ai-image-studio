"""SQLite persistence for the image library and job records."""

from __future__ import annotations

import json
import sqlite3
import threading
import time
from pathlib import Path
from typing import Any, Iterable

SCHEMA = """
CREATE TABLE IF NOT EXISTS images (
    id TEXT PRIMARY KEY,
    kind TEXT NOT NULL,
    path TEXT NOT NULL,
    thumb_path TEXT,
    width INTEGER NOT NULL,
    height INTEGER NOT NULL,
    file_size INTEGER NOT NULL DEFAULT 0,
    parent_id TEXT,
    job_id TEXT,
    prompt TEXT,
    negative_prompt TEXT,
    model TEXT,
    seed INTEGER,
    params TEXT,
    original_name TEXT,
    favorite INTEGER NOT NULL DEFAULT 0,
    created_at REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_images_created ON images(created_at DESC);
CREATE INDEX IF NOT EXISTS idx_images_parent ON images(parent_id);
CREATE INDEX IF NOT EXISTS idx_images_kind ON images(kind);

CREATE TABLE IF NOT EXISTS jobs (
    id TEXT PRIMARY KEY,
    type TEXT NOT NULL,
    status TEXT NOT NULL,
    params TEXT,
    result TEXT,
    error TEXT,
    created_at REAL NOT NULL,
    started_at REAL,
    finished_at REAL
);
CREATE INDEX IF NOT EXISTS idx_jobs_created ON jobs(created_at DESC);
"""

IMAGE_COLUMNS = (
    "id kind path thumb_path width height file_size parent_id job_id prompt "
    "negative_prompt model seed params original_name favorite created_at"
).split()


class Database:
    def __init__(self, path: Path):
        self.path = path
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(str(path), check_same_thread=False, isolation_level=None)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute("PRAGMA foreign_keys=ON")
        self._conn.executescript(SCHEMA)

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def execute(self, sql: str, args: Iterable[Any] = ()) -> sqlite3.Cursor:
        with self._lock:
            return self._conn.execute(sql, tuple(args))

    def query(self, sql: str, args: Iterable[Any] = ()) -> list[dict[str, Any]]:
        with self._lock:
            return [dict(r) for r in self._conn.execute(sql, tuple(args)).fetchall()]

    # ---- images ----------------------------------------------------------
    def insert_image(self, rec: dict[str, Any]) -> dict[str, Any]:
        rec = {k: rec.get(k) for k in IMAGE_COLUMNS}
        rec["created_at"] = rec["created_at"] or time.time()
        rec["favorite"] = int(rec["favorite"] or 0)
        rec["file_size"] = rec["file_size"] or 0
        if isinstance(rec["params"], (dict, list)):
            rec["params"] = json.dumps(rec["params"])
        cols = ",".join(IMAGE_COLUMNS)
        marks = ",".join("?" for _ in IMAGE_COLUMNS)
        self.execute(f"INSERT INTO images ({cols}) VALUES ({marks})", [rec[c] for c in IMAGE_COLUMNS])
        return self.get_image(rec["id"])  # type: ignore[return-value]

    def get_image(self, image_id: str) -> dict[str, Any] | None:
        rows = self.query("SELECT * FROM images WHERE id = ?", [image_id])
        return _decode_image(rows[0]) if rows else None

    def list_images(
        self,
        *,
        q: str | None = None,
        kinds: list[str] | None = None,
        favorite: bool | None = None,
        model: str | None = None,
        parent_id: str | None = None,
        sort: str = "newest",
        limit: int = 60,
        offset: int = 0,
    ) -> tuple[list[dict[str, Any]], int]:
        where, args = [], []
        if q:
            where.append("(prompt LIKE ? OR negative_prompt LIKE ? OR original_name LIKE ? OR model LIKE ?)")
            like = f"%{q}%"
            args += [like, like, like, like]
        if kinds:
            where.append(f"kind IN ({','.join('?' for _ in kinds)})")
            args += kinds
        if favorite is not None:
            where.append("favorite = ?")
            args.append(int(favorite))
        if model:
            where.append("model = ?")
            args.append(model)
        if parent_id:
            where.append("parent_id = ?")
            args.append(parent_id)
        clause = f"WHERE {' AND '.join(where)}" if where else ""
        order = {
            "newest": "created_at DESC",
            "oldest": "created_at ASC",
            "largest": "width * height DESC, created_at DESC",
        }.get(sort, "created_at DESC")
        total = self.query(f"SELECT COUNT(*) AS n FROM images {clause}", args)[0]["n"]
        rows = self.query(
            f"SELECT * FROM images {clause} ORDER BY {order} LIMIT ? OFFSET ?", [*args, limit, offset]
        )
        return [_decode_image(r) for r in rows], total

    def update_image(self, image_id: str, **fields: Any) -> dict[str, Any] | None:
        allowed = {k: v for k, v in fields.items() if k in ("favorite", "prompt")}
        if allowed:
            sets = ",".join(f"{k} = ?" for k in allowed)
            self.execute(f"UPDATE images SET {sets} WHERE id = ?", [*allowed.values(), image_id])
        return self.get_image(image_id)

    def delete_image(self, image_id: str) -> None:
        # Children keep existing; their parent link is cleared.
        self.execute("UPDATE images SET parent_id = NULL WHERE parent_id = ?", [image_id])
        self.execute("DELETE FROM images WHERE id = ?", [image_id])

    def distinct_models(self) -> list[str]:
        return [r["model"] for r in self.query("SELECT DISTINCT model FROM images WHERE model IS NOT NULL ORDER BY model")]

    def stats(self) -> dict[str, Any]:
        rows = self.query("SELECT kind, COUNT(*) AS n, COALESCE(SUM(file_size),0) AS bytes FROM images GROUP BY kind")
        return {
            "by_kind": {r["kind"]: r["n"] for r in rows},
            "total": sum(r["n"] for r in rows),
            "bytes": sum(r["bytes"] for r in rows),
            "favorites": self.query("SELECT COUNT(*) AS n FROM images WHERE favorite = 1")[0]["n"],
        }

    # ---- jobs ------------------------------------------------------------
    def upsert_job(self, job: dict[str, Any]) -> None:
        self.execute(
            """INSERT INTO jobs (id, type, status, params, result, error, created_at, started_at, finished_at)
               VALUES (?,?,?,?,?,?,?,?,?)
               ON CONFLICT(id) DO UPDATE SET status=excluded.status, result=excluded.result,
               error=excluded.error, started_at=excluded.started_at, finished_at=excluded.finished_at""",
            [
                job["id"],
                job["type"],
                job["status"],
                json.dumps(job.get("params")),
                json.dumps(job.get("result")),
                job.get("error"),
                job["created_at"],
                job.get("started_at"),
                job.get("finished_at"),
            ],
        )

    def get_job(self, job_id: str) -> dict[str, Any] | None:
        rows = self.query("SELECT * FROM jobs WHERE id = ?", [job_id])
        if not rows:
            return None
        r = rows[0]
        r["params"] = json.loads(r["params"]) if r["params"] else None
        r["result"] = json.loads(r["result"]) if r["result"] else None
        return r

    def mark_interrupted_jobs(self) -> int:
        cur = self.execute(
            "UPDATE jobs SET status='failed', error='Interrupted: the server stopped before this job finished.', "
            "finished_at=? WHERE status IN ('queued','running')",
            [time.time()],
        )
        return cur.rowcount


def _decode_image(row: dict[str, Any]) -> dict[str, Any]:
    if row.get("params"):
        try:
            row["params"] = json.loads(row["params"])
        except (TypeError, json.JSONDecodeError):
            row["params"] = None
    row["favorite"] = bool(row.get("favorite"))
    return row
