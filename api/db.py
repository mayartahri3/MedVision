"""SQLite storage for cases, AI drafts and radiologist reviews (human-in-the-loop record)."""
from __future__ import annotations

import json
import sqlite3
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

SCHEMA = """
CREATE TABLE IF NOT EXISTS cases (
    id TEXT PRIMARY KEY,
    created_at TEXT NOT NULL,
    filename TEXT,
    mode TEXT,
    model TEXT,
    findings_json TEXT,
    case_json TEXT,
    heatmaps_json TEXT,
    timing_json TEXT,
    report_status TEXT DEFAULT 'pending',     -- pending | ready | failed
    report_json TEXT,
    report_md TEXT
);
CREATE TABLE IF NOT EXISTS reviews (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    case_id TEXT NOT NULL REFERENCES cases(id),
    created_at TEXT NOT NULL,
    decision TEXT NOT NULL,                   -- approved | edited | rejected
    reviewer TEXT,
    comment TEXT,
    ai_report_md TEXT,
    final_report_md TEXT,
    edit_ratio REAL                           -- 0 = unchanged, 1 = fully rewritten
);
CREATE TABLE IF NOT EXISTS questions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    case_id TEXT,
    created_at TEXT NOT NULL,
    question TEXT,
    answer_json TEXT
);
"""


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class DB:
    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(path, check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self.lock = threading.Lock()
        with self.lock:
            self.conn.executescript(SCHEMA)

    def _exec(self, sql: str, params: tuple = ()) -> sqlite3.Cursor:
        with self.lock:
            cur = self.conn.execute(sql, params)
            self.conn.commit()
            return cur

    def _all(self, sql: str, params: tuple = ()) -> list[dict[str, Any]]:
        with self.lock:
            return [dict(r) for r in self.conn.execute(sql, params).fetchall()]

    # ---- cases
    def insert_case(self, c: dict[str, Any]) -> None:
        self._exec("INSERT INTO cases (id, created_at, filename, mode, model, findings_json, case_json, heatmaps_json,"
                   " timing_json) VALUES (?,?,?,?,?,?,?,?,?)",
                   (c["id"], now(), c["filename"], c["mode"], c["model"], json.dumps(c["findings"]),
                    json.dumps(c["case"]), json.dumps(c["heatmaps"]), json.dumps(c["timing"])))

    def set_report(self, case_id: str, status: str, report: dict[str, Any] | None, md: str | None) -> None:
        self._exec("UPDATE cases SET report_status=?, report_json=?, report_md=? WHERE id=?",
                   (status, json.dumps(report) if report is not None else None, md, case_id))

    def get_case(self, case_id: str) -> dict[str, Any] | None:
        rows = self._all("SELECT * FROM cases WHERE id=?", (case_id,))
        if not rows:
            return None
        r = rows[0]
        for k in ("findings_json", "case_json", "heatmaps_json", "timing_json", "report_json"):
            r[k.replace("_json", "")] = json.loads(r.pop(k)) if r.get(k) else None
        r["reviews"] = self._all("SELECT * FROM reviews WHERE case_id=? ORDER BY id", (case_id,))
        r["questions"] = [{**q, "answer": json.loads(q.pop("answer_json"))}
                          for q in self._all("SELECT * FROM questions WHERE case_id=? ORDER BY id", (case_id,))]
        return r

    def list_cases(self, limit: int = 100) -> list[dict[str, Any]]:
        rows = self._all("SELECT c.id, c.created_at, c.filename, c.mode, c.model, c.findings_json, c.report_status,"
                         " (SELECT decision FROM reviews r WHERE r.case_id=c.id ORDER BY r.id DESC LIMIT 1) AS decision"
                         " FROM cases c ORDER BY c.created_at DESC LIMIT ?", (limit,))
        for r in rows:
            f = json.loads(r.pop("findings_json") or "[]")
            r["positive"] = [x["label"] for x in f if x["status"] == "positive"]
            r["uncertain"] = [x["label"] for x in f if x["status"] == "uncertain"]
        return rows

    # ---- reviews / questions
    def add_review(self, case_id: str, decision: str, reviewer: str | None, comment: str | None,
                   ai_md: str | None, final_md: str | None, edit_ratio: float | None) -> None:
        self._exec("INSERT INTO reviews (case_id, created_at, decision, reviewer, comment, ai_report_md,"
                   " final_report_md, edit_ratio) VALUES (?,?,?,?,?,?,?,?)",
                   (case_id, now(), decision, reviewer, comment, ai_md, final_md, edit_ratio))

    def add_question(self, case_id: str | None, question: str, answer: dict[str, Any]) -> None:
        self._exec("INSERT INTO questions (case_id, created_at, question, answer_json) VALUES (?,?,?,?)",
                   (case_id, now(), question, json.dumps(answer, default=str)))

    def stats(self) -> dict[str, Any]:
        n_cases = self._all("SELECT COUNT(*) AS n FROM cases")[0]["n"]
        latest = self._all("SELECT r.decision, r.edit_ratio FROM reviews r WHERE r.id IN "
                           "(SELECT MAX(id) FROM reviews GROUP BY case_id)")
        by = {d: sum(1 for r in latest if r["decision"] == d) for d in ("approved", "edited", "rejected")}
        edits = [r["edit_ratio"] for r in latest if r["edit_ratio"] is not None]
        return {"cases": n_cases, "reviewed": len(latest), "decisions": by,
                "approval_rate": by["approved"] / len(latest) if latest else None,
                "mean_edit_ratio": sum(edits) / len(edits) if edits else None,
                "questions": self._all("SELECT COUNT(*) AS n FROM questions")[0]["n"]}

    def monitoring_rows(self, limit: int = 2000) -> dict[str, list[dict[str, Any]]]:
        """Light rows for the monitoring page (newest first)."""
        cases = self._all("SELECT id, created_at, mode, findings_json, timing_json, report_status, report_json"
                          " FROM cases ORDER BY created_at DESC LIMIT ?", (limit,))
        for r in cases:
            r["findings"] = json.loads(r.pop("findings_json") or "[]")
            r["timing"] = json.loads(r.pop("timing_json") or "{}")
            rep = json.loads(r.pop("report_json") or "null") or {}
            r["report"] = {k: rep.get(k) for k in ("source", "latency_s", "attempts", "violations_first")}
        reviews = self._all("SELECT r.case_id, r.created_at, r.decision, r.edit_ratio FROM reviews r WHERE r.id IN "
                            "(SELECT MAX(id) FROM reviews GROUP BY case_id)")
        questions = [{"created_at": q["created_at"], **{k: a.get(k) for k in ("refused", "latency_s")}}
                     for q in self._all("SELECT created_at, answer_json FROM questions ORDER BY id DESC LIMIT ?",
                                        (limit,)) for a in [json.loads(q["answer_json"] or "{}")]]
        return {"cases": cases, "reviews": reviews, "questions": questions}

    def export_reviews(self) -> list[dict[str, Any]]:
        return self._all("SELECT r.*, c.filename, c.mode, c.model FROM reviews r JOIN cases c ON c.id=r.case_id ORDER BY r.id")
