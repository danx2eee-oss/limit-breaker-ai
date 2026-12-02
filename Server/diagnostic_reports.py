"""Anonymous opt-in log intake; administrator-only retrieval. No email or client secret."""
from contextlib import closing
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import sqlite3
import tempfile
import threading
import time
from urllib.parse import parse_qs
import online_songs

MAX_LOG_BYTES = 512 * 1024
MAX_REQUEST_BYTES = 2 * 1024 * 1024
MAX_STORAGE_BYTES = 64 * 1024 * 1024
RETENTION_SECONDS = 30 * 86400
REPORT_ID = re.compile(r"[0-9a-f]{32}\Z")
LOCK = threading.Lock()
RECENT = []
SWEEPER_STARTED = False
SWEEPER_STOP = threading.Event()


def database():
    path = Path(os.environ.get("BEATLIMIT_REPORT_DB", str(Path(tempfile.gettempdir()) / "beatlimit-reports.sqlite3")))
    path.parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(str(path), timeout=5)
    db.row_factory = sqlite3.Row
    db.execute("PRAGMA secure_delete=ON")
    db.execute("""CREATE TABLE IF NOT EXISTS reports(
        seq INTEGER PRIMARY KEY AUTOINCREMENT, id TEXT NOT NULL UNIQUE,
        created REAL NOT NULL, version TEXT NOT NULL, platform TEXT NOT NULL,
        device TEXT NOT NULL, log TEXT NOT NULL, bytes INTEGER NOT NULL)""")
    return db


def start_sweeper():
    global SWEEPER_STARTED
    with LOCK:
        if SWEEPER_STARTED:
            return
        SWEEPER_STARTED = True

    def prune():
        while True:
            try:
                with closing(database()) as db:
                    db.execute("DELETE FROM reports WHERE created<?", (time.time() - RETENTION_SECONDS,))
                    db.commit()
            except (sqlite3.Error, OSError):
                pass
            if SWEEPER_STOP.wait(3600):
                return
    threading.Thread(target=prune, name="report-retention", daemon=True).start()


def redact(text):
    text = re.sub(r"(?i)(bearer\s+)[^\s\"',}]+", r"\1[REDACTED]", text)
    text = re.sub(r"(?i)(bearer\s+|(?:access[_-]?token|refresh[_-]?token|api[_-]?key|authorization)\s*[:=]\s*[\"']?)[^\s\"',}]+",
                  r"\1[REDACTED]", text)
    return re.sub(r"AIza[A-Za-z0-9_-]{20,}", "[REDACTED_API_KEY]", text)


def summary(row):
    return {"id": row["id"], "seq": row["seq"],
            "created": datetime.fromtimestamp(row["created"], timezone.utc).isoformat(),
            "version": row["version"], "platform": row["platform"], "device": row["device"], "bytes": row["bytes"]}


def submit(environ):
    if environ.get("CONTENT_TYPE", "").split(";")[0].lower() != "application/json":
        return 415, {"error": "JSON 형식으로 전송해 주세요."}
    try:
        size = int(environ.get("CONTENT_LENGTH") or 0)
        if not 0 < size <= MAX_REQUEST_BYTES:
            return 413, {"error": "로그 파일이 너무 큽니다."}
        raw = environ["wsgi.input"].read(size)
        if len(raw) != size:
            raise ValueError()
        data = json.loads(raw.decode("utf-8"))
        if not isinstance(data, dict):
            raise ValueError()
        identifier = data.get("requestId")
        log = data.get("log")
        if not isinstance(identifier, str) or not REPORT_ID.fullmatch(identifier):
            raise ValueError()
        if not isinstance(log, str) or not log.strip() or len(log.encode("utf-8")) > MAX_LOG_BYTES:
            raise ValueError()
        metadata = []
        for name, maximum in (("version", 64), ("platform", 32), ("device", 128)):
            value = data.get(name, "")
            if not isinstance(value, str) or len(value) > maximum or any(ord(c) < 32 for c in value):
                raise ValueError()
            metadata.append(value)
        log = redact(log)
        log_size = len(log.encode("utf-8"))
        if log_size > MAX_LOG_BYTES:
            return 413, {"error": "정리된 로그가 너무 큽니다. 더 최근 로그로 다시 보내 주세요."}
    except (ValueError, TypeError, UnicodeError):
        return 400, {"error": "로그 전송 내용을 확인해 주세요."}

    with LOCK, closing(database()) as db:
        # A lost upload response can safely be retried with the same id.
        existing = db.execute("SELECT id FROM reports WHERE id=?", (identifier,)).fetchone()
        if existing:
            return 200, {"id": identifier, "accepted": True}
        now = time.time()
        RECENT[:] = [when for when in RECENT if now - when < 60]
        if len(RECENT) >= 30:
            return 429, {"error": "현재 로그 접수가 많아요. 1분 후 다시 보내 주세요."}
        db.execute("BEGIN IMMEDIATE")
        db.execute("DELETE FROM reports WHERE created<?", (now - RETENTION_SECONDS,))
        count, used = db.execute("SELECT COUNT(*),COALESCE(SUM(bytes),0) FROM reports").fetchone()
        if count >= 2000 or used + log_size > MAX_STORAGE_BYTES:
            db.commit()
            return 503, {"error": "서버 로그 보관함이 가득 찼어요. 나중에 다시 보내 주세요."}
        db.execute("INSERT INTO reports(id,created,version,platform,device,log,bytes) VALUES(?,?,?,?,?,?,?)",
                   (identifier, now, *metadata, log, log_size))
        db.commit()
        RECENT.append(now)
    return 200, {"id": identifier, "accepted": True}


def application(environ, reply):
    start_sweeper()
    path, method = environ.get("PATH_INFO", ""), environ.get("REQUEST_METHOD", "")
    try:
        if path == "/reports":
            return reply(*(submit(environ) if method == "POST" else (405, {"error": "POST required"})))
        error = online_songs.admin_error(environ)
        if error:
            return reply(*error)
        if method != "GET":
            return reply(405, {"error": "GET required"})
        with closing(database()) as db:
            cutoff = time.time() - RETENTION_SECONDS
            if path == "/admin/reports":
                try:
                    before = int(parse_qs(environ.get("QUERY_STRING", "")).get("before", ["0"])[0])
                    if before < 0:
                        raise ValueError()
                except ValueError:
                    return reply(400, {"error": "잘못된 목록 페이지입니다."})
                rows = db.execute("SELECT seq,id,created,version,platform,device,bytes FROM reports WHERE created>=? AND (?=0 OR seq<?) ORDER BY seq DESC LIMIT 51",
                                  (cutoff, before, before)).fetchall()
                has_more = len(rows) > 50
                page = rows[:50]
                return reply(200, {"reports": [summary(row) for row in page],
                                   "nextBefore": page[-1]["seq"] if has_more else 0,
                                   "storageConfigured": bool(os.environ.get("BEATLIMIT_REPORT_DB"))})
            identifier = path.removeprefix("/admin/reports/")
            if not REPORT_ID.fullmatch(identifier):
                return reply(404, {"error": "접수 로그를 찾을 수 없어요."})
            row = db.execute("SELECT * FROM reports WHERE id=? AND created>=?", (identifier, cutoff)).fetchone()
            if row is None:
                return reply(404, {"error": "접수 로그가 없거나 보관 기간이 지났어요."})
            data = summary(row)
            data["log"] = row["log"]
            return reply(200, data)
    except (sqlite3.Error, OSError):
        return reply(503, {"error": "로그 보관함을 사용할 수 없어요. 잠시 후 다시 시도해 주세요."})
