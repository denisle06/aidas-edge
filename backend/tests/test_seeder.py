from __future__ import annotations

import sys
from datetime import datetime, timedelta, timezone

from app.config import PROJECT_ROOT
from app.scripts import seed_history
from app.storage.database import Database
from app.storage.repository import Repository


def test_history_seeder_is_deterministic_and_idempotent(monkeypatch, tmp_path, capsys):
    through_date = (datetime.now(timezone.utc).date() - timedelta(days=1)).isoformat()
    monkeypatch.setenv("AIDAS_DATA_DIR", str(tmp_path))
    monkeypatch.setattr(sys, "argv", [
        "seed_history", "--days", "1", "--trips-per-day", "1", "--seed", "42",
        "--through-date", through_date,
    ])
    assert seed_history.main() == 0
    first_output = capsys.readouterr().out
    assert "Inserted trips: 1" in first_output

    assert seed_history.main() == 0
    second_output = capsys.readouterr().out
    assert "skipped trips: 1" in second_output

    database = Database(tmp_path / "edge.db", PROJECT_ROOT / "backend/app/storage/schema.sql")
    with database.connection() as connection:
        assert connection.execute("SELECT COUNT(*) FROM trips").fetchone()[0] == 1
        assert connection.execute("SELECT COUNT(*) FROM gps_samples").fetchone()[0] >= 901
        assert connection.execute("SELECT COUNT(*) FROM video_segments").fetchone()[0] == 0
