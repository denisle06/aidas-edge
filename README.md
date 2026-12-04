# AiDAS Edge

Standalone, simulation-first AiDAS Edge runtime. BE-1 trip capture and telemetry
remain available alongside the BE-2 camera, optional YOLO26n inference, event,
and video pipeline. BE-3 Platform synchronization and the four-page MUI UI are
implemented against the documented local contracts. A deployed receiver and
S3-compatible endpoint are still required for two-machine/media acceptance.

## Stack

- Frontend: React, TypeScript, Vite, Material UI
- Backend: Python, FastAPI, Uvicorn, SQLite
- Camera and video: OpenCV and FFmpeg
- AI: Ultralytics YOLO26n with owner-supplied local weights and class mapping

## Structure

- `frontend/` — React and Vite client
- `backend/` — Python service and tests
- `models/` — local AI model weights (ignored)
- `data/videos/` — recorded videos (ignored)
- `docs/` — project specifications and implementation plan

## Run the local backend

```bash
cd ~/projects/aidas-edge
python3 -m venv backend/.venv
backend/.venv/bin/pip install -r backend/requirements.txt
cp .env.example .env
cd backend
.venv/bin/python -m app
```

The API listens on `127.0.0.1:8000`. Trip controls are `POST /api/trips/start`
and `POST /api/trips/end`; the default simulator writes one GPS sample per second
to `data/runtime/edge.db`. The synthetic route is explicitly labeled and is not
a verified road route. Use `/docs` for the local API schema.

## Configure camera, AI and recording

Set `camera.source` in the root `config.yaml` to a webcam index or local video
path. Video files loop only when `camera.loop_file: true`. Camera capture has one
owner; inference receives the latest frames and recording uses a bounded queue.
During an active trip, FFmpeg writes H.264 MP4 segments to `data/videos/` (60
seconds by default). Segments are finalized on trip end or graceful shutdown and
are listed at `GET /api/trips/{id}/videos`; `GET /api/videos/{id}` supports HTTP
Range playback. Recordings are not deleted automatically.

The local model package is kept in ignored `models/` and is mounted read-only by
`scripts/start.sh`; ONNX weights are not copied into the image or committed.
The behavior pipeline uses `models/B_best.onnx` (YOLO26n; phone, cigarette,
drinking, eating, seatbelt). The drowsiness pipeline uses YuNet plus
`drowsiness_efficientnet_b0.onnx` (eyes_open, eyes_closed, yawn). Missing model,
missing face, camera loss, stale output, or no configured event policy keeps
driver status Unknown. `ai.class_map` is empty by default: raw detections remain
visible on AI Monitor but do not change driver status or persist trip events.
Enable mappings only after owner-approved confidence/temporal validation; no
`eyes_open`-to-Attentive rule is enabled. A detected seatbelt may be shown, but
its absence is never inferred. Model outputs are prototypes, not a safety rating.

Provider defaults to CPU (`ai.provider: cpu`). `AIDAS_AI_PROVIDER` accepts
`cpu`, `auto`, `cuda`, or `tensorrt`. An explicitly selected provider must be the
session's primary provider; explicit CUDA/TensorRT disables whole-session
automatic failover, while the lower-priority CPU provider remains for operators
unsupported by the accelerator. An unavailable or unselected explicit provider
is reported rather than silently substituted. TensorRT engine cache, when that
provider is available, stays under the configured data directory on the device.
For Jetson Orin Nano / JetPack 6.2, use a matching NVIDIA-managed Jetson Zoo
ONNX Runtime package that advertises TensorRT and CUDA providers, set
`AIDAS_AI_PROVIDER=tensorrt`, and mount `/models` read-only plus `/data` writable.
The first session builds/caches TensorRT engines under
`<AIDAS_DATA_DIR>/onnxruntime-cache` (for the documented Docker launcher:
`/data/onnxruntime-cache`, backed by host `data/runtime/onnxruntime-cache`);
these are not stored beside model files. **Jetson gate:** `backend/requirements.txt`
pins `onnxruntime==1.32.0`; the checked-in `Dockerfile.jetson` has not been built
or run on target, and its ONNX Runtime provider support is unverified. Confirm or
replace that package with a target-compatible NVIDIA build before Jetson use; no
Jetson package, engine, or hardware inference was verified here.

AI status/logs are available at `/api/ai/status` and `/api/ai/logs`. Live
preview uses `/api/camera/stream`; all live updates share `/ws/live`. Configuration
is in `config.yaml`; relative paths resolve from the repository root. The native
backend binds to loopback by default. Docker listens on its internal interface
for port forwarding, while `scripts/start.sh` binds the host port to `127.0.0.1`;
if bypassing that launcher, publish the host port on loopback explicitly. Do not
expose the service on wildcard interfaces without approved authentication and
network controls.

The ignored model handoff states non-commercial research-only drowsiness weights
(YawDD-derived) and AGPL-3.0 Ultralytics model code; the behavior dataset license
was uploader-declared and not independently verified. Use these artifacts only
within those stated terms. Do not redistribute them, include them in container
images, or commit them. The model outputs and temporal event defaults are not
safety-validated; no inference accuracy claim is made.

## Configure Platform sync

Set `sync.platform_base_url` (or `AIDAS_PLATFORM_BASE_URL`) and provide the
device-bound API key through the configured `sync.api_key_env` (default
`AIDAS_DEVICE_API_KEY`). The worker snapshots unacknowledged records every 30
minutes, resumes durable batches after restart, and uploads finalized video
segments directly to receiver-issued presigned object-storage URLs. Without a
Platform URL, `/api/sync/status` reports `not_configured` and retains queued
data. The in-project receiver fixture verifies the wire contract; a real
Platform and S3-compatible endpoint are still required for two-machine/media
integration acceptance.

## Seed historical trips

Run only while the backend is stopped; the shared data-directory lock prevents
seeding while the runtime owns SQLite.

```bash
cd ~/projects/aidas-edge/backend
.venv/bin/python -m app.scripts.seed_history --days 7 --trips-per-day 2 --seed 42
```

The seeder writes deterministic, simulated trips to the same configured database.
It does not create video. Synthetic fatigue/distraction events are opt-in with
`--with-events` and are labeled `simulator`.

## Run in Docker

Docker must already be installed and available to the current user. The scripts do
not install or change host packages, drivers, CUDA, or JetPack.

```bash
scripts/setup.sh
scripts/start.sh
```

Follow container logs with `scripts/logs.sh`. Stop or rebuild and restart with
`scripts/stop.sh` and `scripts/update.sh`.

The x86 image is CPU-only. It builds the Vite frontend in a Node stage and serves
the assets from FastAPI in the same container. Open `http://127.0.0.1:8000/`;
REST remains under `/api` and live updates use `/ws/live`. The host port is bound
to loopback only; set `AIDAS_PORT` in the calling shell to choose another host
port. `scripts/start.sh` passes through detected `/dev/video*` devices when
present.

SQLite persists at `data/runtime/edge.db`, videos at `data/videos/`, and model
weights are mounted read-only from `models/`. Simulation is enabled by default;
startup succeeds without camera hardware or model weights. To replay a video,
set `AIDAS_CAMERA_SOURCE` to its in-container path and
`AIDAS_CAMERA_LOOP_FILE=true`.

The Jetson Dockerfile targets Orin on L4T 36.4.3/36.4.4 (JetPack 6.2.x) using
NVIDIA's 25.06 iGPU PyTorch image. `setup.sh` checks architecture and L4T
compatibility before building. Jetson compatibility is **unverified on hardware**.
JetPack 6.2 is listed for NVIDIA PyTorch container 25.06 in the [official
compatibility table](https://docs.nvidia.com/deeplearning/frameworks/install-pytorch-jetson-platform-release-notes/pytorch-jetson-rel.html);
JetPack 6.2.1 identifies L4T 36.4.4 in the [official release notes](https://docs.nvidia.com/jetson/jetpack/release-notes/index.html).

## Run backend verification

```bash
cd backend
.venv/bin/pip install -r requirements-dev.txt
.venv/bin/pytest tests -q
```

The tests use temporary databases and directories. The AI-1 x86 Docker verification, recorded in the backend implementation plan, loaded the local ONNX weights from a read-only model mount and exercised inference on synthetic replay input. It does not establish model accuracy, real-driver behavior, road safety, physical-camera performance, or Jetson/TensorRT compatibility; those remain unverified and require approved validation data and target hardware.

BE-2 checkpoint: **47 backend tests passed**; the `linux/amd64` image built and ran
healthy. The replay trip produced three playable segments that remained available
after container recreation. A no-camera/no-model restart correctly reported the
camera and weights unavailable, driver status Unknown, and no detections.
