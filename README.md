# AiDAS Edge

Standalone, simulation-first AiDAS Edge runtime. The BE-1 backend implements local
trip capture, telemetry, REST, and WebSocket updates. Camera inference, video
recording, and Platform upload remain unavailable until their dependencies and
integration inputs are supplied.

## Stack

- Frontend: React, TypeScript, Vite, Material UI
- Backend: Python, FastAPI, Uvicorn, SQLite
- Future AI integration: Ultralytics YOLO26n

## Structure

- `frontend/` — React and Vite client
- `backend/` — Python service and tests
- `models/` — local AI model weights (ignored)
- `data/videos/` — recorded videos (ignored)
- `docs/` — project specifications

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

Configuration is in the root `config.yaml`; paths resolve from the repository
root. `.env` values can override device, driver, data directory, telemetry mode,
Platform URL, and bind address. The backend defaults to loopback. Do not expose
it on a network without adding the approved authentication and network controls.

AI status currently reports `unknown` and camera unavailable. Platform sync reports
`not_configured` until a compatible receiver endpoint and device credentials are
provided. Real YOLO26n weights/class mapping, camera/FFmpeg support, video retention
policy, and Platform/MinIO integration are not included in this local foundation.

## Run in Docker

Docker must already be installed and available to the current user. The scripts do
not install or change host packages, drivers, CUDA, or JetPack.

```bash
scripts/setup.sh
scripts/start.sh
```

Follow container logs with:

```bash
scripts/logs.sh
```

Stop or rebuild and restart with:

```bash
scripts/stop.sh
scripts/update.sh
```

The x86 image is CPU-only. It builds the Vite frontend in a Node stage and serves
the assets from FastAPI in the same container. Open `http://127.0.0.1:8000/`;
REST remains under `/api` and live updates use `/ws/live`. The host port is bound
to loopback only; set `AIDAS_PORT` in the calling shell to choose another host
port.

SQLite persists at `data/runtime/edge.db`, videos at `data/videos/`, and model
weights are mounted read-only from `models/`. Simulation is enabled by default
and starts without a camera or model file. Until capture/inference is implemented,
the API reports camera unavailable and driver status unknown. The image defaults
to looking for `/models/driver-dms.pt`; set `AIDAS_MODEL_PATH` in `.env` to a
different path inside the mounted `models/` directory. Missing weights are
reported as missing, and no detections are fabricated.

The Jetson Dockerfile targets Orin on L4T 36.4.3/36.4.4 (JetPack 6.2.x) using
NVIDIA's 25.06 iGPU PyTorch image. `setup.sh` checks the architecture and L4T
release before building. Jetson compatibility is **unverified on hardware**.
JetPack 6.2 is listed for NVIDIA PyTorch container 25.06 in the [official
compatibility table](https://docs.nvidia.com/deeplearning/frameworks/install-pytorch-jetson-platform-release-notes/pytorch-jetson-rel.html);
JetPack 6.2.1 identifies L4T 36.4.4 in the [official release notes](https://docs.nvidia.com/jetson/jetpack/release-notes/index.html).

## Run backend verification

```bash
cd backend
.venv/bin/pip install -r requirements-dev.txt
.venv/bin/pytest tests -q
```

The tests use temporary databases and directories. The Docker lifecycle
verification is recorded in the backend implementation plan.

Task 1 verification on x86_64: **14 backend tests passed**; the multi-stage image
built as `linux/amd64`; the container reached `healthy`; manual trip start/end,
simulated route samples, REST and WebSocket updates worked; camera and model
absence were reported as unavailable/missing; and two completed trips remained
after container recreation with the same SQLite bind mount. The temporary test
container and bind data were removed. No Jetson hardware was available, so Jetson
compatibility remains unverified.

