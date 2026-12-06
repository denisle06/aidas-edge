"""Durable immediate DMS updates, independent of periodic video/telemetry sync."""
import asyncio
import json
import os
import time

import httpx


class LiveSync:
    def __init__(self, settings, repository):
        self.settings, self.repository = settings, repository
        self.task = None
        self.api_error = None
        self.next_attempt = 0

    def client(self):
        return httpx.AsyncClient(
            base_url=self.settings.platform_base_url or "http://localhost",
            headers={"X-API-Key":os.getenv(self.settings.api_key_env, "")},timeout=5,
        )

    async def run(self):
        # Pending snapshots from older builds may already have reached the server.
        # Give the event-only payload a new revision before retrying it.
        with self.repository.database.transaction() as conn:
            conn.execute("""UPDATE live_dms_outbox
                SET payload=json_remove(payload, '$.state', '$.history', '$.fatigue_risk_score', '$.scored_at'),
                    revision=revision+1
                WHERE revision>acknowledged_revision AND json_type(payload,'$.state') IS NOT NULL""")
        while True:
            if self.settings.platform_base_url and time.monotonic()>=self.next_attempt:
                with self.repository.database.connection() as conn:
                    pending = [dict(row) for row in conn.execute(
                        "SELECT * FROM live_dms_outbox WHERE revision > acknowledged_revision ORDER BY updated_at LIMIT 10",
                    )]
                async with self.client() as client:
                    for row in pending:
                        try:
                            body = json.loads(row["payload"])
                            body["revision"] = row["revision"]
                            response = await client.post("/acquisition/ingest/dms",json=body)
                            response.raise_for_status()
                            ack = response.json()
                            if ack.get("trip_uuid") != row["trip_uuid"] or ack.get("revision") != row["revision"] or ack.get("acknowledged") is not True:
                                raise ValueError("Live DMS acknowledgement mismatch")
                            self.api_error = None
                            with self.repository.database.transaction() as conn:
                                conn.execute(
                                    "UPDATE live_dms_outbox SET acknowledged_revision=MAX(acknowledged_revision,?),last_error=NULL WHERE trip_uuid=?",
                                    (row["revision"],row["trip_uuid"]),
                                )
                        except (httpx.HTTPError, ValueError) as error:
                            if isinstance(error,httpx.HTTPStatusError) and error.response.status_code==404:
                                self.next_attempt = time.monotonic()+30
                            with self.repository.database.transaction() as conn:
                                conn.execute("UPDATE live_dms_outbox SET last_error=? WHERE trip_uuid=?",(str(error)[:300],row["trip_uuid"]))
            await asyncio.sleep(0.5)

    def status(self):
        with self.repository.database.connection() as conn:
            rows = conn.execute("SELECT COUNT(*) AS pending,MAX(last_error) AS last_error FROM live_dms_outbox WHERE revision>acknowledged_revision").fetchone()
        return {"pending_trips":rows["pending"],"last_error":self.api_error or rows["last_error"]}
