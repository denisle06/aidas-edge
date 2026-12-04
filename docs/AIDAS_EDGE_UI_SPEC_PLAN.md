# AiDAS Edge — UI Specification & Implementation Plan

**Version:** 0.2 (Alpha design baseline)
**Date:** 2026-12-05
**Companion:** `AIDAS_EDGE_BACKEND_SPEC_PLAN.md`  
**Status:** The four React/MUI pages and shared REST/WebSocket client are integrated. All 6 frontend API tests, TypeScript typecheck and production build (929 modules) pass. The final Docker-served browser matrix verified Dashboard, AI Monitor, Trips and Sync at 800×450, 1024×576 and 1280×720 (12/12) with no document/page overflow. AI Monitor used live local CPU pipeline status, showed no-face/Unknown with confidence and classifier FPS unavailable, and had a scrollable log panel. A separate synthetic null-face response verified the explicit “Waiting for a current face result” UI instead of placeholder metrics. Final screenshots are retained locally in `~/.hermes/cache/scratch/aidas-ai1-verify-iWPAZ0/ui-screenshots-final-20261205/`. Manual Start/End Trip exercised the real local API. Physical-screen readability, real-camera/accuracy/safety, Jetson/TensorRT and deployed Platform/S3 remain unverified.

## 1. Product scope and fixed decisions

AiDAS Edge is an in-vehicle application for a small physical landscape screen. Alpha runs on a laptop/edge device and communicates with the existing AiDAS Platform on another computer; the Platform moves to cloud later. Local monitoring continues without Platform connectivity or an open browser.

- Exactly four top-level pages: Dashboard, AI, Trips, Sync.
- Landscape 16:9 reference viewport; permanent navigation on the left, fixed header, no page-level scrolling. Only designated list panels may scroll independently.
- Dashboard: speed, trip duration, distance and **driver status**, not system health. No camera, logs, analytics, or system-health cards here.
- AI: live camera on left, status/metrics under camera, AI logs on right; YOLO26n; independently scrolling log panel.
- Trips: selected-trip details on left, trip history on right; manual Start/End Trip.
- Sync: overall sync card, time-window upload queue on right, system health cards. Automatically upload every 30 minutes while connected, including unsynced data across trips. No manual Sync Now/Pause or per-trip upload controls.
- No standalone Settings or Events page. Trip events live in Trips; AI logs live in AI.
- UX priority: quick glance, touch targets, low distraction. Detailed video/log review and trip controls intended for use when parked. Do not assume reliable vehicle-motion detection from missing/stale GPS; Alpha is a prototype, not a certified driving safety system.

## 2. Design system

### 2.1 Alpha visual direction

The Alpha style uses a light grey background, dark red toolbar `#A02121`, and indigo sidebar. No current screenshot or exact source reproduction has been verified. The permanent sidebar and reduced information density are design adaptations.

### 2.2 Alpha design tokens (proposed)

| Token | Value |
|---|---|
| Brand/header | `#A02121` |
| Sidebar | `#303F87` (proposed indigo adaptation) |
| App background / surface | `#F5F5F5` / `#FFFFFF` |
| Text / muted text | `#212121` / `#757575` (validate contrast; darken where needed) |
| Success / warning / danger | `#43A047` / `#FB8C00` / `#E53935` |
| Unknown / inactive | Neutral gray |
| Font | Roboto, locally bundled |
| Reference CSS viewport | 1024 × 576; test also 1280 × 720 and 800 × 450 |
| Header | 48 px reference |
| Sidebar | 112–128 px reference, icon-led |
| Card radius / spacing | 8 px / 12 px reference |
| Touch target | ≥44 × 44 CSS px, verify physical readability |

Use color **and** text/icon to convey status. Semantic text colors may need darker variants for AA contrast; decorative colors need not be used for text. Avoid heavy gradients, unnecessary animation, dense charts, tiny controls and decorative visuals. Font assets, icons, application bundle must work offline. At smaller viewports reduce whitespace/secondary labels before shrinking primary driving metrics. Physical dimensions, DPI and OS scaling are not confirmed; validate before release.

### 2.3 App shell and layout

```
+-------------------------------------------------------------------+
| AiDAS Edge   | Page title                     Driver ID     Clock |
+-------------+-----------------------------------------------------+
| Dashboard   |                                                     |
| AI          |             Fixed page content                     |
| Trips       |                                                     |
| Sync        |                                                     |
+-------------+-----------------------------------------------------+
```

Use grid/flex with `min-height: 0`, `min-width: 0`, viewport-bound shell, `overflow: hidden` at page level, `overflow-y: auto` on designated list bodies. Keep panel titles visible. Support keyboard/touch navigation, visible focus, labels and logical focus order. No horizontal scroll. Do not use browser scrolling as a workaround. Global driver warning is prominent across pages when appropriate; it does not block driving metrics or require an acknowledgement while moving. Sound alerts are produced by the backend, not dependent on browser autoplay.

## 3. Page specs and wireframes

### 3.1 Dashboard — `/`

```
+-------------------------+-------------------------+
| Speed                   | Driver Status           |
|        48 km/h          |       ATTENTIVE         |
+-------------------------+-------------------------+
| Trip Duration           | Distance                |
|       01:24:36          |       36.8 km           |
+-------------------------+-------------------------+
```

Speed and driver state dominate; duration is elapsed trip time, not time of day. Header may display clock and driver identity. No system status, recording controls, camera, graphs, trip-event counter or sync progress on Dashboard. Start/end controls belong to Trips. Speed is GPS-derived and not a certified speedometer. Missing/stale telemetry is `—`, not zero; zero is shown only for a valid zero reading. Driver state becomes Unknown if camera/model results are missing or stale; never show stale green status as current. Idle trip duration/distance may show zero with an idle label. Active-trip duration derives from authoritative backend snapshot and a local monotonic timer between updates. On reconnect, resync rather than extrapolate indefinitely.

Components: `MetricCard`, `SpeedCard`, `DriverStatusCard`, `DurationCard`, `DistanceCard`.

### 3.2 AI — `/ai`

```
+-----------------------------------+---------------------+
| Live Camera                       | AI Logs             |
|                                   | 09:42  Attentive    |
|      video + detection boxes      | 09:41  Warning      |
|                                   | 09:38  Drowsiness   |
+-----------------------------------+ 09:30  Model ready  |
| Driver status       Confidence    | ...                 |
+-----------------+-----------------+                     |
| Inference FPS   | Latency         | independent scroll  |
+-----------------+-----------------+---------------------+
```

- Roughly 70:30 content split, adjusted for readability; preserve horizontal layout. Camera fits available area (contain, no distortion). Model name YOLO26n in header.
- Bounding boxes/labels rendered by backend on matching preview frame. No fabricated detection boxes if data unavailable. Driver state, confidence, inference FPS and latency below camera; distinguish inference FPS from capture/preview FPS.
- Confidence represents confidence of relevant detection, not a validated probability that a driver is safe. If no applicable detection, show `—`. Actual classes come from trained weights; UI only consumes normalized driver status.
- Logs newest first, show timestamp, severity and human-readable message. Detection/state changes, warnings and errors only; no per-frame logging. Fixed panel header; independent scroll; cursor load older; preserve user's scroll anchor while reviewing old logs.
- No model switching, threshold editing, AI Start/Stop or camera settings in primary UI. No full-page scroll. Camera offline, model unavailable or no face: clear placeholder/status, no stale preview as live.

Components: `LiveCamera`, `AIStatusCard`, `InferenceMetrics`, `AILogPanel`, `AILogItem`, `ModelBadge`.

### 3.3 Trips — `/trips`

```
+-----------------------------------+---------------------+
| Trip #008    In progress [End]     | Trip History        |
| Duration | Distance | Avg | Events| Trip #008  active   |
+-----------------------------------+ Trip #007  24 km    |
| Route    Events    Video          | Trip #006  18 km    |
+-----------------------------------+ ...                 |
| Selected route / list / player    | independent scroll  |
|                                   |                     |
+-----------------------------------+---------------------+
```

- Manual Start Trip when idle, End Trip when active, control global to active session (not the historical trip currently selected). Start creates one UUID and shows current trip by default. End dialog confirms; disable repeated submissions while pending, refresh from server if outcome uncertain. Allow viewing history while active only when appropriate; do not end wrong trip.
- History right, newest first, current trip marked active, stable selection, independently scrolling and paginated. Item shows trip/date, duration/distance, state.
- Summary left: duration, distance, average speed, event count, trip status. Average speed = distance / elapsed trip time (incl. stops); unavailable when insufficient data.
- Route tab: GPS polyline, start/end markers, event markers if valid coordinates; zoom/pan. No internet map tiles: neutral background with local GPS route still visible, no fake street map. Empty route: empty state. Fit bounds on selection, not every update.
- Events tab: independently scrolling event list, timestamp, type, severity, duration; select event to seek video if retained. If video missing/unavailable, show reason.
- Video tab: native HTML5 video with HTTP Range, select segments by time and use event-to-segment lookup; seek within segment. No requirement for seamless concatenation or editing for Alpha. Display recording/unavailable/expired state; cannot play open partial segment. Keep video interaction stationary-only by usage guidance and available motion guard; no claim of hard automotive interlock without validated input.
- Page itself remains fixed; scroll only history and event list when selected. No fleet analytics or safety scoring on Edge.

Components: `TripControl`, `EndTripDialog`, `TripSummary`, `TripHistoryPanel`, `TripHistoryItem`, `TripDetailTabs`, `TripRouteMap`, `TripEventList`, `TripVideoPlayer`, `VideoTimeline`.

### 3.4 Sync — `/sync`

```
+-----------------------------------+---------------------+
| Overall Synchronization     76%   | Upload Queue        |
| [==========------] 760 MB / 1 GB  | 09:00–09:30  76%    |
| Upload rate | Last OK | Next sync | 08:30–09:00  Done   |
+-----------------------------------+ 08:00–08:30  Done   |
| SYSTEM HEALTH                     | ...                 |
| CPU       GPU       RAM     Disk  | independent scroll  |
| Temp      Network   Camera  GPS   |                     |
+-----------------------------------+---------------------+
```

- Overall card: active batch acknowledged/uploaded byte progress, total bytes, upload speed, last successful sync, next scheduled attempt, pending/error/offline status. Show Up to date when there is no outstanding eligible data; Waiting for next sync if unsent data exists but not due. Offline/retry state is explicit. Never show 100% successful until confirmed by Platform.
- Upload queue on right: batch time window, batch ID, size and state (pending/uploading/retry waiting/completed/failed), most recent first; independent scrolling. Show last error in compact form without leaking credentials. Windows may exceed 30 minutes after offline backlog. No per-trip queue or per-data-type progress cards.
- System health grid: CPU utilization, GPU utilization, RAM usage, disk usage, temperature, network reachability, camera status, GPS fix. Unavailable hardware metrics show N/A; do not invent sensor readings. Distinguish network available from Platform reachable and GPS connected from valid fix.
- All synchronization is automatic. No manual sync/pause buttons or Settings page. UI observes, does not schedule uploads.

Components: `OverallSyncCard`, `UploadQueuePanel`, `UploadBatchItem`, `SystemHealthGrid`, `ResourceUsageCard`, `ServiceStatusCard`.

## 4. Frontend architecture

React + TypeScript + Vite; Material UI (MUI) and Material Icons to resemble original Vuetify design; React Router; React Leaflet for route; TanStack Query for REST and mutations; native WebSocket, `img` for MJPEG, HTML5 video. No Redux, Tailwind, Next.js/SSR or chart library required. Exact dependency versions are chosen and locked after compatibility verification. Build static assets served by FastAPI in release, with same-origin API/WebSocket. Dev proxy permitted. No external CDN/font dependency.

Release boundary: the multi-stage Docker build compiles `frontend/` into `frontend/dist`; FastAPI serves `/` and client-side page paths from `index.html`, serves built assets from that directory, and keeps `/api/*` on the API routes. Unknown API paths and missing asset files return 404. WebSocket updates remain at `/ws/live`. The initial checked-in React source is only a rendering shell; the Dashboard, AI, Trips, and Sync page implementations are still future UI work.

```
frontend/
  src/
    app/{App.tsx,router.tsx,theme.ts}
    layouts/AppShell.tsx
    components/shared/
    features/{dashboard,ai,trips,sync}/
    api/{client.ts,contracts.ts}
    realtime/RealtimeProvider.tsx
    main.tsx
  public/fonts/
  package.json
  vite.config.ts
```

Shared primitives: `MetricCard`, `StatusChip`, `ScrollablePanel`, `PanelHeader`, `EmptyState`, `ConnectionError`, `DriverAlert`. Keep feature-specific code in feature directories; extract shared code only after genuine reuse. Do not introduce a design-system package/monorepo solely for Alpha.

## 5. API and data contract (backend spec is authoritative)

Same-origin REST under `/api`, WebSocket `/ws/live`. JSON timestamps ISO 8601 UTC (`Z`); durations seconds; speed km/h; distance km; size bytes; throughput bits/s; percentages 0–100; confidence 0–1; unavailable values `null`. Format dates locally in UI. IDs are opaque strings, cursor tokens opaque. Errors have `error.code`, `error.message`, optional `error.details`; no secrets. API responses/TS types must match backend spec §7.

| Feature | Read endpoints | Mutations/live |
|---|---|---|
| Dashboard | GET `/api/dashboard` | WS `dashboard.update` |
| AI | GET `/api/ai/status`, `/api/ai/logs?limit=&cursor=`, `/api/camera/stream` | WS `ai.status`, `ai.log` |
| Trips | GET `/api/trips/current`, `/api/trips?limit=&cursor=`, `/api/trips/{id}`, `/api/trips/{id}/route`, `/api/trips/{id}/events?limit=&cursor=`, `/api/trips/{id}/videos`, `/api/videos/{id}` | POST `/api/trips/start`, `/api/trips/end`; WS `trip.changed` |
| Sync | GET `/api/sync/status`, `/api/sync/batches?limit=&cursor=`, `/api/system/health` | WS `sync.update`, `health.update` |

BE-2 backend response details: AI status distinguishes unavailable model/camera from available inference and reports the timestamp/frame sequence for current detections. A stale or unavailable result means Unknown; the UI must not retain a previous attentive state. MJPEG overlays are drawn only on the matching inference frame; raw newer frames carry no stale boxes. `ai.event` carries persisted event details, while `driver.alert` carries `action=update|clear` and the current state. System-health AI/recording status accompanies camera and GPS status, and unsupported numeric metrics are `null` and render as N/A. These messages share the existing `/ws/live` connection; there is no per-module socket.

Use REST for initial snapshot and paginated history; one app-wide WebSocket for realtime data. Reconnect with bounded exponential backoff, then refetch snapshots and affected histories to repair gaps; prevent concurrent stale snapshots overwriting fresher live updates (use envelope revision/time). Invalidate trip lists on `trip.changed`. On duplicate log message dedup by `log_id`. Client handles offline *Platform* differently from unavailable *local Edge API*. No polling of remote Platform directly from browser.

States to implement for every data panel: loading, empty, valid, stale/unavailable, error, reconnecting; recover without full page refresh. Do not expose simulation as live sensor data; show a Simulation/Replay indicator when applicable. API should never be accessed from frontend via direct SQLite or direct S3 credentials.

## 6. UI implementation plan (large batches)

Implement in existing agreed Edge project directory; coordinate with backend plan. Do not modify the Platform Vue UI for this work. No new duplicate clones/worktrees, no production deploy/push. Use same local checkout and commit only if authorized. Contract fixtures may be used in development/tests, but not silently enabled in production. Backend integration is mandatory before calling Alpha complete.

| Batch | Deliverables | Exit gate |
|---|---|---|
| UI-1 — Shell & screens | Vite/React/TS setup; MUI theme; AppShell; all 4 layouts; shared cards/lists; local fixture data; route/events/video tab shells; offline assets | All 4 pages visually match wireframes/constraints at reference viewport and no page overflow; basic accessibility and fixture state review |
| UI-2 — Integration | REST client/types; query caching; shared WS; live MJPEG; manual trip controls; route, event list, video segment player; actual logs, queue and metrics; stale/disconnect states | End-to-end with real local backend, no hidden fixture fallback, correct control and reconnection behavior |
| UI-3 — Release validation | Alert overlay, motion-use guidance/guard where feasible; test small viewports/touch; offline assets and neutral route fallback; build served by FastAPI; browser smoke test | Production build/typecheck/test pass, physical-screen check if hardware available; report any deferred hardware checks |

UI-1 may begin after contract is fixed, in parallel with backend foundation if work coordination permits; UI-2 follows backend endpoints, UI-3 follows Platform sync integration. Prefer verification once per substantial batch and final integrated test, not after every trivial change.

## 7. Acceptance criteria / test matrix

- Dashboard contains exactly four primary metrics and no system-health card. Missing/stale data never displayed as valid zero or attentive. Trip duration resumes correctly after reconnect.
- AI camera left, status/metrics below, log panel right. Scroll log and verify camera/header stay fixed; log updates preserve scroll position and dedup. Model/camera unavailable state clear.
- Trips history right, details left. Manual start/end idempotence via backend; one active trip; selecting historical trip cannot end it accidentally. Route/event/video show selected trip. Video seeking and unavailable-segment case tested.
- Sync overall + queue + system health only; no per-trip progress. Batch crosses trips, labels reflect actual time range, failed/retry/offline/up-to-date states correct. Last successful sync only advances after backend completion.
- At 1024×576 and 1280×720 no document vertical/horizontal overflow. At 800×450 inspect readability and adjust without adding global scroll. Test long logs/history/queue, long IDs and messages, no data and errors. Exact physical-screen verification pending hardware.
- Disconnect internet with local backend alive: shell, trip data, AI preview and local video continue. Map fallback retains route. Disconnect backend: stale/unavailable indicators, no false healthy state; reconnect automatically.
- No runtime Node process required for production static build. No cloud credentials in browser bundle, logs, or local storage. Confirm UI not the owner of capture/recording/sync lifecycle.
- Suggested tests: Vitest + React Testing Library for state/controls and contract parsing; browser end-to-end runner (e.g. Playwright) for overflow and integrated flows if available. Avoid adding redundant testing frameworks.

## 8. Definition of done

All four pages integrated with backend, mock-only values removed from default runtime, tests/build successful, screenshots at reference viewport saved for review, README startup steps verified, local repository clean apart from intended changes, no accidental duplicate workspace or test data. Report test results and limitations. Do not mark hardware performance, road safety, or production readiness as verified based only on laptop demo.

## 9. Open decisions and dependencies

- Actual touchscreen resolution, pixel density, OS scaling and physical readability.
- Supplied YOLO26n class order and local checksums are verified for x86 inference; owner-approved accuracy data, calibrated confidence/temporal thresholds and safety validation remain open. Model outputs are not safety determinations.
- Driver identity provisioning (Alpha config default), privacy and retention duration, deployment network/TLS.
- Exact package versions and GPU/Jetson compatibility after environment inspection. No package version or physical screen measurement is implied by this specification.

## 10. AI-1 browser verification record

- On 2026-12-05, Dashboard, AI Monitor, Trips and Sync were loaded in the final x86 Docker image at 800×450, 1024×576 and 1280×720. All 12 route/viewport combinations had matching CSS viewport dimensions and no document or page-layout overflow.
- AI Monitor rendered the local CPU-backed YOLO26n and YuNet/EfficientNet-B0 pipeline states. On the synthetic black replay, YOLO26n reported 4.999 FPS and 55.534 ms, with zero detections; YuNet found no face, so driver state remained `Unknown`, confidence and EfficientNet classifier FPS were unavailable, and the UI correctly displayed “No face detected · cannot assess.”
- The AI log list used `overflow-y:auto` and was genuinely scrollable at all three sizes with 50 synthetic fixture rows. The camera preview loaded the looped 640×480 replay. This does not verify a physical camera or model accuracy.
- A synthetic stale `/api/ai/status` response with outdated behavior, drowsiness, and camera diagnostics was exercised against the final production bundle at 800×450. The UI suppressed cached reasons/metrics, showed waiting text, driver `Unknown`, confidence `—`, and a stale-camera notice; screenshot is `ui-screenshots-final-20261205/AI1-final-ai-stale-800x450.png`.
- Trips and Sync showed empty local history/queue; Sync receiver was `not_configured`. No deployed Platform/S3, real driver, Jetson/TensorRT, road-safety or physical-display verification is implied. Screenshots were captured as verification evidence; no report artifact was added to the repository.
