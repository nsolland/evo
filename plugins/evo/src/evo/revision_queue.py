"""Persistent queue for completed-task revision. Run in a separate worker.

No production deployment, agent calls, or live side effects occur in this
module. The supplied replay adapter must provide isolated bounded execution.
"""
from __future__ import annotations

import json
import sqlite3
from contextlib import closing
from dataclasses import asdict
from pathlib import Path
from typing import Callable

from .revision import CompletedTask, Revision


class RevisionQueue:
    """Single-consumer queue with durable reports and explicit crash recovery.

    A running task is never automatically reclaimed: replay might still be
    running. Recover it only after confirming that the old worker stopped.
    """

    def __init__(self, path: str | Path):
        self.path = str(path)
        with closing(self._connect()) as db, db:
            db.execute("""CREATE TABLE IF NOT EXISTS revision_jobs (
                task_id TEXT PRIMARY KEY, snapshot TEXT NOT NULL,
                status TEXT NOT NULL DEFAULT 'pending',
                report TEXT, error TEXT
            )""")

    def _connect(self):
        return sqlite3.connect(self.path, timeout=10)

    def submit(self, task: CompletedTask) -> bool:
        snapshot = json.dumps(asdict(task), sort_keys=True, allow_nan=False)
        with closing(self._connect()) as db, db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute("SELECT snapshot FROM revision_jobs WHERE task_id=?",
                             (task.task_id,)).fetchone()
            if row is not None:
                if row[0] != snapshot:
                    raise ValueError("task ID already identifies different evidence")
                return False
            db.execute("INSERT INTO revision_jobs (task_id, snapshot) VALUES (?, ?)",
                       (task.task_id, snapshot))
            return True

    def run_once(self, runner: Callable[[CompletedTask], Revision]) -> str | None:
        with closing(self._connect()) as db, db:
            db.execute("BEGIN IMMEDIATE")
            if db.execute("SELECT 1 FROM revision_jobs WHERE status='running'").fetchone():
                return None
            row = db.execute("SELECT task_id, snapshot FROM revision_jobs "
                             "WHERE status='pending' ORDER BY rowid LIMIT 1").fetchone()
            if row is None:
                return None
            task_id, snapshot = row
            db.execute("UPDATE revision_jobs SET status='running' WHERE task_id=?", (task_id,))
        try:
            data = json.loads(snapshot)
            data["cases"] = tuple(data["cases"])
            task = CompletedTask(**data)
            revision = runner(task)
            if not isinstance(revision, Revision) or revision.task != task:
                raise ValueError("revision does not match submitted task")
            report = json.dumps(revision.evidence(), allow_nan=False)
            status, error = "completed", None
        except Exception as exc:
            status, report, error = "failed", None, type(exc).__name__
        with closing(self._connect()) as db, db:
            db.execute("UPDATE revision_jobs SET status=?, report=?, error=? "
                       "WHERE task_id=? AND status='running'",
                       (status, report, error, task_id))
        return task_id

    def get(self, task_id: str) -> dict | None:
        with closing(self._connect()) as db:
            row = db.execute("SELECT status, report, error FROM revision_jobs WHERE task_id=?",
                             (task_id,)).fetchone()
        if row is None:
            return None
        return {"status": row[0], "report": json.loads(row[1]) if row[1] else None,
                "error": row[2]}

    def retry_failed(self, task_id: str) -> bool:
        with closing(self._connect()) as db, db:
            return db.execute("UPDATE revision_jobs SET status='pending', error=NULL "
                              "WHERE task_id=? AND status='failed'", (task_id,)).rowcount == 1

    def recover_stopped_worker(self, task_id: str) -> bool:
        """Operator confirms old worker is no longer able to write results."""
        with closing(self._connect()) as db, db:
            return db.execute("UPDATE revision_jobs SET status='pending' "
                              "WHERE task_id=? AND status='running'", (task_id,)).rowcount == 1
