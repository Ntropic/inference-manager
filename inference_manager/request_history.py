"""Bounded, private diagnostic history. Never stores HTTP credentials."""
from __future__ import annotations

import json
import logging
import os
from pathlib import Path
import sqlite3
import threading
import time


class RequestHistory:
    # audit: purpose=state.write; effects=filesystem,state; role=shared-helper
    def __init__(self, directory, *, limit=2000, max_bytes=2 * 1024**3):
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True, mode=0o700)
        if directory.is_symlink() or directory.stat().st_uid != os.getuid():
            raise ValueError("request history must be an owned, non-symlink directory")
        directory.chmod(0o700)
        path = directory / "history.sqlite3"
        fd = os.open(path, os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
        os.fchmod(fd, 0o600)
        os.close(fd)
        self.lock = threading.Lock()
        self.db = sqlite3.connect(path, check_same_thread=False)
        self.db.execute(f"PRAGMA max_page_count={max(32, max_bytes // 3 // 4096)}")
        self.db.execute("PRAGMA foreign_keys=ON")
        self.db.executescript('''
            CREATE TABLE IF NOT EXISTS requests (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                started REAL, finished REAL, metadata TEXT, request BLOB,
                status INTEGER, error TEXT);
            CREATE TABLE IF NOT EXISTS chunks (
                id INTEGER PRIMARY KEY, request_id INTEGER REFERENCES requests(id)
                ON DELETE CASCADE, received REAL, data BLOB);
            CREATE INDEX IF NOT EXISTS chunks_request ON chunks(request_id);
            CREATE TABLE IF NOT EXISTS state (key TEXT PRIMARY KEY, value TEXT);
        ''')
        self.limit = limit
        # Leave space for transaction journals and metadata within the disk budget.
        self.budget = max_bytes // 3
        self.disabled = False
        self.db.commit()
        if self.db.execute("SELECT 1 FROM requests WHERE finished IS NULL").fetchone():
            self.freeze("unfinished request at manager startup")

    # audit: purpose=state.write; effects=state; role=shared-helper
    def freeze(self, reason):
        self.db.execute("INSERT OR REPLACE INTO state VALUES ('frozen', ?)", (reason,))
        self.db.commit()

    # audit: purpose=state.write; effects=filesystem,state; role=internal
    def _room(self, size, *, new=False):
        if self.db.execute("SELECT 1 FROM state WHERE key='frozen'").fetchone():
            return False
        while True:
            count, used = self.db.execute(
                "SELECT count(*), coalesce(sum(length(request)+length(metadata)+1024),0) FROM requests"
            ).fetchone()
            used += self.db.execute("SELECT coalesce(sum(length(data)+64),0) FROM chunks").fetchone()[0]
            if used + size <= self.budget and count + int(new) <= self.limit:
                return True
            oldest = self.db.execute(
                "SELECT id FROM requests WHERE finished IS NOT NULL ORDER BY id LIMIT 1"
            ).fetchone()
            if not oldest:
                self.freeze("capacity exhausted by active or oversized requests; capture incomplete")
                return False
            self.db.execute("DELETE FROM requests WHERE id=?", oldest)

    # audit: purpose=state.write; effects=filesystem,state; role=shared-helper
    def call(self, operation, *args):
        """Disk failures must not interrupt inference; stop capturing and warn."""
        with self.lock:
            if self.disabled:
                return None
            try:
                result = getattr(self, operation)(*args)
                self.db.commit()
                return result
            except (OSError, sqlite3.Error):
                self.db.rollback()
                self.disabled = True
                logging.exception("Request recording stopped; inference continues")
                return None

    # audit: purpose=state.write; effects=filesystem,state; role=shared-helper
    def begin(self, body, metadata):
        metadata = json.dumps(metadata)
        if not self._room(len(body) + len(metadata) + 1024, new=True):
            return None
        return self.db.execute(
            "INSERT INTO requests(started,metadata,request) VALUES (?,?,?)",
            (time.time(), metadata, body),
        ).lastrowid

    # audit: purpose=state.write; effects=filesystem,state; role=shared-helper
    def chunk(self, request_id, data):
        if request_id is not None and self._room(len(data) + 64):
            self.db.execute("INSERT INTO chunks(request_id,received,data) VALUES (?,?,?)",
                            (request_id, time.time(), data))

    # audit: purpose=state.write; effects=filesystem,state; role=shared-helper
    def finish(self, request_id, status, error):
        if request_id is None:
            return
        self.db.execute("UPDATE requests SET finished=?,status=?,error=? WHERE id=?",
                        (time.time(), status, error, request_id))
        if error or (status is not None and status >= 500):
            self.freeze(error or f"backend HTTP {status}")
