# BE-3 / FE-1 Shared Sync API Contract

This contract is shared by backend BE-3 and frontend FE-1. The backend spec remains authoritative for semantics; this file freezes the wire shape and UI consumption boundary. Same-origin REST uses `/api`; live updates use the single `/ws/live` socket. JSON unavailable values are `null`; timestamps are UTC ISO 8601 with `Z`; byte counts are bytes; transfer rates are bits/second; percentages are 0–100. IDs and cursors are opaque strings. Errors use `{ "error": { "code": "...", "message": "...", "details": ... } }`.

## GET /api/sync/status

Returns an object with: `status` (string state; e.g. idle, pending, uploading, retry_waiting, offline, failed), `active_batch_id` (string|null), `total_bytes` (integer), `acknowledged_bytes` (integer), `transferring_bytes` (integer), `upload_bps` (number|null), `pending_count` (integer), `last_successful_sync_at` (UTC string|null), `next_scheduled_at` (UTC string|null), `platform_reachable` (boolean), and optional `last_error` (string|null). Progress is based on durable acknowledgements; 100% success is not shown until server ACK completion. With no configured receiver, report not-configured/unavailable honestly and preserve pending data.

## GET /api/sync/batches?limit=&cursor=

Returns `{ "items": [...], "next_cursor": string|null }`, newest first, bounded pagination (default 50, maximum 200). Each item contains `batch_id`, `window_start`, `window_end` (UTC strings), `total_bytes`, `acknowledged_bytes`, `status`, `retry_count`, and optional `last_error`. A window is display metadata and may exceed 30 minutes after backlog recovery; batches can include records across trips. Never imply a strict contiguous data interval.

## GET /api/system/health

Returns `cpu_percent`, `gpu_percent`, `ram_percent`, `disk_percent`, `temperature_c`, `network_status`, `platform_reachable`, `camera_status`, `gps_status`, `telemetry_source`, and `updated_at`. Unsupported numeric metrics are null, not fabricated. Network connectivity and receiver reachability are distinct. GPS simulated mode is labeled `simulated`, not a physical fix.

## WS /ws/live

One app-wide WebSocket. Every envelope includes `type`, `boot_id`, monotonically increasing `seq`, UTC `ts`, and `data`. Sync updates use `type: "sync.update"` with the REST sync-status fields; health updates use `type: "health.update"` with the REST health fields. Heartbeat and other application event types may share this socket. Coalesce snapshots under backpressure; do not send per-record video payloads. On reconnect, the UI refetches REST snapshots and history to repair gaps, and uses `boot_id`/`seq` to reject stale updates. REST is the initial snapshot and fallback authority.

## Ownership and behavior

BE-3 owns these backend routes, persistence, scheduling, transfer and WebSocket publication. FE-1 consumes the contracts and renders honest loading, empty, offline, retrying, stale, unavailable and error states. Upload scheduling is backend-only; no Sync Now, pause, or per-trip upload controls. The production cadence is 1800 seconds. No mock fixtures silently replace API failure in the runtime UI.
