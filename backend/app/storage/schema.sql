CREATE TABLE IF NOT EXISTS trips (
    trip_uuid TEXT PRIMARY KEY,
    driver_id TEXT NOT NULL,
    device_id TEXT NOT NULL,
    source TEXT NOT NULL,
    origin TEXT NOT NULL CHECK (origin IN ('live', 'seeded_history')),
    start_time TEXT NOT NULL,
    end_time TEXT,
    duration_seconds REAL NOT NULL DEFAULT 0,
    distance_km REAL NOT NULL DEFAULT 0,
    status TEXT NOT NULL CHECK (status IN ('active', 'finalizing', 'interrupted', 'completed')),
    revision INTEGER NOT NULL DEFAULT 1,
    updated_at TEXT NOT NULL,
    start_request_id TEXT UNIQUE,
    end_request_id TEXT UNIQUE,
    seed_signature TEXT,
    acked_revision INTEGER NOT NULL DEFAULT 0
);
CREATE UNIQUE INDEX IF NOT EXISTS one_open_trip ON trips((1))
    WHERE status IN ('active', 'finalizing', 'interrupted');
CREATE INDEX IF NOT EXISTS trips_start_idx ON trips(start_time DESC, trip_uuid DESC);

CREATE TABLE IF NOT EXISTS gps_samples (
    sample_id TEXT PRIMARY KEY,
    trip_uuid TEXT NOT NULL REFERENCES trips(trip_uuid),
    ts TEXT NOT NULL,
    lat REAL NOT NULL,
    lon REAL NOT NULL,
    speed_kmh REAL,
    heading REAL,
    accel_g REAL,
    source TEXT NOT NULL,
    acked_at TEXT
);
CREATE INDEX IF NOT EXISTS gps_trip_ts_idx ON gps_samples(trip_uuid, ts, sample_id);
CREATE INDEX IF NOT EXISTS gps_unsynced_idx ON gps_samples(acked_at, ts);

CREATE TABLE IF NOT EXISTS events (
    event_id TEXT PRIMARY KEY,
    trip_uuid TEXT NOT NULL REFERENCES trips(trip_uuid),
    ts TEXT NOT NULL,
    end_time TEXT,
    param TEXT NOT NULL,
    subparam TEXT NOT NULL,
    detail TEXT,
    severity INTEGER NOT NULL,
    duration_seconds REAL NOT NULL,
    confidence REAL,
    lat REAL,
    lon REAL,
    model_name TEXT,
    model_version TEXT,
    class_name TEXT,
    source TEXT NOT NULL,
    truncated INTEGER NOT NULL DEFAULT 0,
    acked_at TEXT
);
CREATE INDEX IF NOT EXISTS events_trip_ts_idx ON events(trip_uuid, ts, event_id);
CREATE INDEX IF NOT EXISTS events_unsynced_idx ON events(acked_at, ts);

CREATE TABLE IF NOT EXISTS video_segments (
    segment_id TEXT PRIMARY KEY,
    trip_uuid TEXT NOT NULL REFERENCES trips(trip_uuid),
    start_time TEXT NOT NULL,
    end_time TEXT,
    file_path TEXT NOT NULL,
    size_bytes INTEGER NOT NULL DEFAULT 0,
    sha256 TEXT,
    mime_type TEXT NOT NULL DEFAULT 'video/mp4',
    source TEXT NOT NULL,
    recording_state TEXT NOT NULL,
    object_key TEXT,
    acked_at TEXT,
    local_deleted_at TEXT
);
CREATE INDEX IF NOT EXISTS videos_trip_time_idx ON video_segments(trip_uuid, start_time, segment_id);
CREATE INDEX IF NOT EXISTS videos_recording_state_idx ON video_segments(recording_state, start_time);

CREATE TABLE IF NOT EXISTS ai_logs (
    log_id TEXT PRIMARY KEY,
    ts TEXT NOT NULL,
    level TEXT NOT NULL,
    message TEXT NOT NULL,
    trip_uuid TEXT,
    event_id TEXT,
    source TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS ai_logs_ts_idx ON ai_logs(ts DESC, log_id DESC);

CREATE TABLE IF NOT EXISTS sync_batches (
    batch_id TEXT PRIMARY KEY,
    window_start TEXT NOT NULL,
    window_end TEXT NOT NULL,
    created_at TEXT NOT NULL,
    status TEXT NOT NULL,
    total_bytes INTEGER NOT NULL DEFAULT 0,
    acknowledged_bytes INTEGER NOT NULL DEFAULT 0,
    retry_count INTEGER NOT NULL DEFAULT 0,
    next_attempt_at TEXT,
    last_error TEXT,
    completed_at TEXT
);
CREATE TABLE IF NOT EXISTS sync_items (
    item_id TEXT PRIMARY KEY,
    batch_id TEXT NOT NULL REFERENCES sync_batches(batch_id),
    record_type TEXT NOT NULL,
    record_id TEXT NOT NULL,
    record_revision INTEGER NOT NULL DEFAULT 0,
    payload_snapshot TEXT,
    size_bytes INTEGER NOT NULL DEFAULT 0,
    status TEXT NOT NULL,
    acked_at TEXT,
    UNIQUE(record_type, record_id, record_revision)
);
CREATE INDEX IF NOT EXISTS sync_items_status_idx ON sync_items(status, batch_id);
CREATE INDEX IF NOT EXISTS sync_items_manifest_idx ON sync_items(batch_id, record_type, status, record_id, record_revision);
CREATE TABLE IF NOT EXISTS sync_state (
    singleton INTEGER PRIMARY KEY CHECK(singleton = 1),
    last_successful_sync_at TEXT,
    last_completed_window_end TEXT,
    next_scheduled_at TEXT
);
CREATE INDEX IF NOT EXISTS sync_batches_status_idx ON sync_batches(status, created_at, batch_id);
INSERT OR IGNORE INTO sync_state(singleton) VALUES (1);

CREATE TABLE IF NOT EXISTS schema_meta (
    version INTEGER PRIMARY KEY,
    applied_at TEXT NOT NULL
);
INSERT OR IGNORE INTO schema_meta(version, applied_at) VALUES (1, strftime('%Y-%m-%dT%H:%M:%fZ','now'));

-- Edge live driver state, retained across offline trips/restarts.
CREATE TABLE IF NOT EXISTS driver_monitor_state (
    short_id TEXT PRIMARY KEY, source TEXT, state TEXT, score REAL,
    state_since TEXT, updated_at TEXT
);
CREATE TABLE IF NOT EXISTS driver_fatigue_score_history (
    id INTEGER PRIMARY KEY AUTOINCREMENT, short_id TEXT, score REAL,
    state TEXT, source TEXT, recorded_at TEXT
);
CREATE TABLE IF NOT EXISTS live_dms_outbox (
    trip_uuid TEXT PRIMARY KEY REFERENCES trips(trip_uuid), revision INTEGER NOT NULL,
    payload TEXT NOT NULL, acknowledged_revision INTEGER NOT NULL DEFAULT 0,
    last_error TEXT, updated_at TEXT NOT NULL
);
