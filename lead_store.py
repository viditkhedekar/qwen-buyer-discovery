"""Keep discovered projects across runs and export a refreshable lead list."""
import csv
import datetime as dt
import hashlib
import json
import os
from pathlib import Path
import re
import sqlite3
import tempfile


class LeadStore:
    def __init__(self, path):
        self.db = sqlite3.connect(Path(path).expanduser())
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.execute("""
            CREATE TABLE IF NOT EXISTS leads (
                scope TEXT NOT NULL, project TEXT NOT NULL, source TEXT NOT NULL,
                first_seen TEXT NOT NULL, record TEXT NOT NULL, PRIMARY KEY (scope, project),
                UNIQUE (scope, source)
            )
        """)

    @staticmethod
    def scope(niche, region, seller, pattern):
        return hashlib.sha256(json.dumps([niche, region, seller, pattern]).encode()).hexdigest()[:20]

    def known_sources(self, scope):
        return {source for (source,) in self.db.execute("SELECT source FROM leads WHERE scope = ?", (scope,))}

    def save(self, scope, leads):
        first_seen = dt.datetime.now(dt.timezone.utc).isoformat()
        with self.db:
            count = 0
            for lead in leads:
                project = lead.get("project_id") or " / ".join(
                    re.sub(r"[^\w]+", " ", lead[field].casefold()).strip()
                    for field in ("buyer", "country", "site", "project")
                )
                count += self.db.execute(
                    "INSERT OR IGNORE INTO leads VALUES (?, ?, ?, ?, ?)",
                    (scope, project, lead["source_url"], first_seen, json.dumps(lead, ensure_ascii=False)),
                ).rowcount
        return count

    def export_csv(self, path, scopes):
        target = Path(path).expanduser()
        fields = ["niche", "buyer", "country", "site", "project", "status", "signal_date",
                  "deadline", "scope_evidence", "reason", "next_check", "source_url", "first_seen"]
        selected = set(scopes)
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", newline="", dir=target.parent,
                                         delete=False) as stream:
            temporary = Path(stream.name)
            try:
                writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
                writer.writeheader()
                entries = self.db.execute("SELECT scope, first_seen, record FROM leads ORDER BY first_seen DESC")
                for scope, first_seen, record in entries:
                    if scope not in selected:
                        continue
                    lead = json.loads(record)
                    lead["first_seen"] = first_seen
                    if lead["status"] == "Open bid" and lead.get("deadline"):
                        if dt.datetime.fromisoformat(lead["deadline"]) <= dt.datetime.now(dt.timezone.utc):
                            lead["status"] = "Deadline passed"
                    # Prevent spreadsheet software interpreting scraped strings as formulas.
                    writer.writerow({key: "'" + value if str(value).lstrip().startswith(("=", "+", "-", "@")) else value
                                     for key, value in lead.items()})
                stream.flush()
                os.replace(temporary, target)
            finally:
                temporary.unlink(missing_ok=True)

    def close(self):
        self.db.close()
