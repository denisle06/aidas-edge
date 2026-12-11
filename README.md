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
- `scripts/eyestate/` — eye-state model training scripts (see the training tutorial below)
- `data/videos/` — recorded videos (ignored)
- `docs/` — project specifications and implementation plan

## Quick start

Docker Compose is the simplest way to run the complete app. From the project
root in PowerShell, Command Prompt, WSL or a Unix shell:

```sh
docker compose up --build -d
docker compose logs -f aidas-edge
```

Open [http://localhost:8000](http://localhost:8000). The app includes the React
interface and local API. The API schema is at
[http://localhost:8000/docs](http://localhost:8000/docs).
Stop the service with `docker compose down`.

Simulation is enabled by default. Start a trip from **Trips** to open **AI
Monitor**, begin recording, and generate simulated GPS and driving incidents.
With a simulated camera, Edge also creates labeled sample video. To run that
camera mode in Compose, start the optional simulation configuration:

```sh
docker compose -f compose.yaml -f compose.simulation.yaml up --build -d
```

The simulator and its route are test data, not measured driving or verified road
conditions.

## Configuration

Copy `.env.example` to `.env` to override defaults. Keep API keys and other
credentials in the local `.env` file, not in source control. Main settings are
in `config.yaml` and may be overridden with environment variables. For example,
set `AIDAS_CAMERA_SOURCE=simulator` for labeled test video, or set
`AIDAS_PLATFORM_BASE_URL` and `AIDAS_DEVICE_API_KEY` to configure Platform
sync. With no Platform URL, data remains in the local SQLite database.

Data is stored in `data/runtime/edge.db`; video recordings are stored in
`data/videos/`. Local model weights belong in the ignored `models/` folder.
Startup and simulated trips work without model weights. A real camera and
inference require the camera hardware and the three model files described below.

## Run the frontend during development

Start the backend as described under [Run without Docker](#run-without-docker).
In a second terminal, from the project root, use Node.js 22:

```sh
cd frontend
npm ci
npm run dev
```

Vite serves the development UI at [http://localhost:5173](http://localhost:5173)
and proxies API and WebSocket requests to Edge on port 8000.

## Run without Docker

Python 3.11 is recommended. Create a virtual environment from the project root:

```sh
python -m venv .venv
```

Activate it in PowerShell with `\.venv\Scripts\Activate.ps1`, in Command
Prompt with `\.venv\Scripts\activate.bat`, or in a Unix shell with
`source .venv/bin/activate`. Then install backend dependencies:

```sh
cd backend
python -m pip install -r requirements.txt
python -m app
```

The API binds to `127.0.0.1:8000`. For camera recording, install FFmpeg on the host and make
the `ffmpeg` executable available on `PATH`.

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
`drowsiness_efficientnet_b0.onnx` (eyes_open, eyes_closed, yawn). When
`models/eye_state/eye_state_mobilenetv3s.onnx` is present, eye state comes from
the eye-crop classifier instead (see the training tutorial below). These three
weights are installed from the supplied model ZIP in the ignored `models/`
directory. The unreliable night model is not enabled. Missing models or missing
faces do not create fatigue events. Driver status becomes Unknown on stale
inference, while the last stored risk score remains available.

AI Monitor implements the agreed event and fatigue rules directly in Edge's
`services/live_monitor.py` and `services/fatigue_score.py`. Closed eyes need confidence >= 0.65, yawns
>= 0.60, and supported behaviour detections >= 0.40. A qualifying abnormal
frame immediately writes an event. Consecutive frames extend one episode;
they do not create one event per frame. Two matching drowsiness observations
within three seconds confirm an awake/fatigued state change. As in the server,
fatigued transitions add 12 risk points, awake periods recover 5 points every
30 seconds, and risk stays within 0-100. `ai.class_map` is retained only for the
legacy EventProcessor; it no longer gates AI Monitor events. The server's
current behaviour policy includes positive seatbelt detections as behaviour
events; absence of a seatbelt is never inferred.

### Laptop or Rapoo camera and driver monitoring

Start a trip from Trips after choosing its driver. The app redirects to AI
Monitor, which requests browser camera access. You can also choose a driver and
start/end a trip directly in AI Monitor. The selected driver is locked during
the trip so observations cannot be assigned to a different driver by mistake.

On Windows Docker Desktop, browser capture is used for the laptop/Rapoo camera:
open `http://localhost:8000`, allow camera access, and choose the camera in AI
Monitor. Continuous browser video is displayed locally; compressed frames are
sent to Edge for the same ONNX pipelines, recorded with the current trip, and
drawn with detection boxes. Camera access requires localhost or HTTPS. Physical
device and replay-file capture code remains available for Jetson/Linux use.

Browser frames now target 20 FPS with one upload in flight; AI overlays refresh
up to 10 times per second. Actual ONNX throughput depends on CPU/GPU capacity.
Two CPU inference threads are configured after comparing 1/2/4 threads on this
laptop; run `scripts/benchmark_ai.py` in the container to compare another device.
Browser overlays draw in SVG without re-encoding an annotated JPEG for each
inference frame. Camera preview stays local and smooth independently of model
speed. Driver/camera selectors support typing to filter options, and choosing a
camera switches the active feed automatically.

The **AI logs** panel shows the active driver's fatigue/behaviour events, using
the same labels as the server's Drowsiness & Behaviour Detection event list.
Diagnostic startup/model/camera logs remain at `/api/ai/logs`; event logs are
at `/api/ai/events`. Edge keeps the live fatigue score, state and score history
locally. During an active trip, a score above 40 opens a popup on the Edge UI.
Acknowledge dismisses it for the current high-risk episode. A later rise above
40 opens it again. The live outbox sends trip metadata and camera events to
`POST /acquisition/ingest/dms`. The regular sync also delivers finalized
events, GPS, trip metadata and video. Ending a trip makes the next sync due.

### Start Edge and understand server compatibility

Edge contains its own monitor and scoring code. It does not bundle the server,
a server installer, or imported server service files. Start/rebuild Edge with:

```powershell
cd "C:\Users\Quoc Truomg\Desktop\aidas-edge"
docker compose -f compose.yaml up -d --build --force-recreate
```

Keep `AIDAS_PLATFORM_BASE_URL` set to the server's reachable address in the Edge
`.env`. Telemetry uses `/acquisition/ingest/batch`; live DMS uses
`/acquisition/ingest/dms`; video uses `/acquisition/videos/prepare`, direct S3
PUT, and `/acquisition/videos/complete`. The server supplies driver IDs at
`/acquisition/drivers`. Failed live event uploads remain queued for retry.

### Understand the metrics

`GET /api/trips/<trip_uuid>/metrics` provides all eight driving event counts,
their rates per 100 km, the server-equivalent weighted safety score/category,
live driver Fatigue Risk Score, trip fatigue summary, yawns, distractions,
eye-closure seconds, and PERCLOS. Trip fatigue summary is a separate server
formula: `12*fatigue episodes + 6*yawns + 6*distractions + 40*PERCLOS`, clipped
to 0-100. It does not include awake recovery. A safety score of 100 means the
recorded driving events incur no penalties under that formula; it does not
prove all hazards were measured. Very short trips can have high event rates.
The supplied driver-facing models do not detect lane discipline, tailgating,
or road collisions. Those event types come from the labeled simulator until
corresponding real vehicle/road detectors are connected.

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

## Eye-state model (eye-crop classifier): training tutorial

### Why the model changed

The original drowsiness classifier (`drowsiness_efficientnet_b0.onnx`) looks at
the whole face. On faces it had not seen it learned head pose rather than eye
state: on the Closed Eyes in the Wild (CEW) test faces it called **0.8%** of
closed-eye faces closed. Edge now crops each eye using the YuNet eye landmarks
and classifies the crops with a small MobileNetV3-Small model. The face
classifier still decides yawns, and it decides eye state whenever the eye model
is missing or fails.

The code is in `scripts/eyestate/`. The datasets and the trained weights are
**not** in this repository; see [Why the weights are not published](#why-the-weights-are-not-published).

### Requirements

- Python 3.11 or newer, and Bash (Git Bash on Windows) for `run_all.sh`
- An NVIDIA GPU is optional. Training took about 17 minutes on an RTX 5060 Ti and is much slower on a CPU.
- About 10 GB of free disk (the downloads were 4.2 GB, plus the crops).
- The YuNet face detector at `models/face_detector/face_detection_yunet_2023mar.onnx`
  (part of the model package). The old face classifier at
  `models/drowsiness_2stage/drowsiness_efficientnet_b0.onnx` is needed only for the
  old-versus-new comparison in `evaluate.py`.

```sh
python -m venv .venv-eyestate
. .venv-eyestate/bin/activate          # Windows: .venv-eyestate\Scripts\activate
# GPU (CUDA 12.8) builds of torch first; skip this line for CPU
pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu128
pip install -r scripts/eyestate/requirements.txt
```

### Datasets

The datasets are **not redistributed in this repository**. `download.py` fetches
each one from its official source, and you must accept its terms yourself.

| Dataset | Official source | Licence / terms |
|---|---|---|
| MRL Eye Dataset | <http://mrl.cs.vsb.cz/eyedataset> | No licence stated. Cite Fusek, R. "Pupil localization using geodesic distance", ISVC 2018. |
| RT-BENE | Zenodo record [3685316](https://zenodo.org/records/3685316) | CC BY-NC-SA 4.0 (non-commercial, share-alike). Cite Cortacero et al., ICCVW 2019. |
| CEW (Closed Eyes in the Wild) | [NUAA download page](https://parnec.nuaa.edu.cn/_upload/tpl/02/db/731/template731/pages/xtan/ClosedEyeDatabases.html) | Research use only; no redistribution. Cite Song et al., Pattern Recognition 2014. |

How `download.py` gets them: MRL is one ZIP from the MRL server; RT-BENE files
are listed through the Zenodo API and each file's size is checked; CEW's Google
Drive links are read from the NUAA page and fetched with `gdown`. Downloads
resume, and failed files are retried. A log is written to
`<data_dir>/download_log_*.json`.

### Step by step

The scripts take positional arguments. Run them from the repository root. Each
writes into the folders you give it; `scripts/eyestate/data/` and
`scripts/eyestate/out/` are ignored by git.

```sh
DATA=scripts/eyestate/data
OUT=scripts/eyestate/out
YUNET=models/face_detector/face_detection_yunet_2023mar.onnx
OLD=models/drowsiness_2stage/drowsiness_efficientnet_b0.onnx

# 1. Download (all three, or name some: mrl rtbene cew)
python -I scripts/eyestate/download.py $DATA

# 2. Prep: 64x64 grayscale eye crops + splits.csv
python -I scripts/eyestate/prep.py $DATA $OUT $YUNET

# 3. Train MobileNetV3-Small (ImageNet weights, 2 classes: 0 = open, 1 = closed)
python -I scripts/eyestate/train.py $OUT 25          # 25 = epochs (default)

# 4. Export to ONNX and check it against PyTorch
python -I scripts/eyestate/export.py $OUT

# 5. Pick the threshold on the validation split only
python -I scripts/eyestate/sweep_val.py $OUT $OLD $YUNET

# 6. Score the test split (default threshold 0.5) and compare with the old model
python -I scripts/eyestate/evaluate.py $OUT $OLD $YUNET

# 7. Score the test split once at the threshold you chose
python -I scripts/eyestate/eval_threshold.py $OUT $OLD $YUNET 0.70
```

What each step does:

- **prep** runs YuNet on the CEW faces, crops each eye from its landmarks and
  resizes it to 64x64 grayscale. MRL and RT-BENE images are already eye crops.
  Splits keep people apart: MRL holds out 6 subjects for validation and 5 for
  test, and RT-BENE uses its own held-out fold 3 as test plus 20% of the other
  subjects for validation. CEW has no subject IDs, so faces are split 70/10/20
  at random. CEW faces are also put into pitch bins (up, level, down).
- **train** uses a batch of 128 and seed 0. It reads `splits.csv` and writes
  `eye_state_mobilenetv3s.pt` and `train_log.json`.
- **export** writes `eye_state_mobilenetv3s.onnx` with opset 17. Input `input`
  is `[N,3,64,64]` float32: the gray crop repeated on 3 channels, scaled to 0-1
  and normalised with ImageNet mean and std. Output `logits` is `[N,2]`; Edge
  applies softmax and uses index 1 as p(closed).
- **sweep_val** tries thresholds from 0.50 to 0.95 on validation only and writes
  `threshold_sweep_val.md`. Its rule picks the lowest threshold with every
  dataset's false-closed rate at or below 5% (0.87 on our run). We chose 0.70
  instead, because 0.87 lost too much closed-eye recall on RT-BENE (78%), and the
  app's rule of two readings within three seconds absorbs single false alarms.
- **evaluate** and **eval_threshold** score the test split. Score the test split
  once; do not tune on it.

Or run everything in one go (uses the same defaults; override with `PY`, `DATA`,
`OUT`, `YUNET`, `OLD`, `EPOCHS`, `THRESHOLD`):

```sh
bash scripts/eyestate/run_all.sh
PY=.venv-eyestate/Scripts/python THRESHOLD=0.70 bash scripts/eyestate/run_all.sh
```

### Deploy the model

1. Copy `scripts/eyestate/out/eye_state_mobilenetv3s.onnx` to
   `models/eye_state/eye_state_mobilenetv3s.onnx`, or point
   `ai.eye_state_model_path` in `config.yaml` (or `AIDAS_EYE_STATE_MODEL_PATH`)
   at your file.
2. Set the decision threshold with `ai.eye_closed_threshold` or
   `AIDAS_EYE_CLOSED_THRESHOLD` (default `0.70`). Eyes are closed when the mean
   p(closed) of both eyes is at or above it.
3. Restart Edge. `/api/ai/status` reports `eye_state_model_status`. If the file is
   missing or fails its input/output check, Edge logs why and falls back to the
   face classifier, so nothing else breaks.

AI Monitor draws one box per eye, labelled open or closed, in both the MJPEG
stream and the browser camera overlay.

### Results at threshold 0.70

Test splits, scored once. CEW is decided per face (mean of both eyes); MRL and
RT-BENE per eye. "False-closed" is the share of open eyes called closed.

| Model | Dataset | Slice | Closed recall | n closed | False-closed | n open |
|---|---|---|---|---|---|---|
| new | MRL | all | 99.1% | 4330 | 1.8% | 4889 |
| new | RT-BENE | all | 93.5% | 3388 | **5.4%** | 60694 |
| new | CEW | all | 97.2% | 253 | 1.7% | 239 |
| new | CEW | pitch up | 99.0% | 99 | 0.0% | 65 |
| new | CEW | pitch level | 96.4% | 84 | 2.5% | 80 |
| new | CEW | pitch down | 95.7% | 70 | 2.1% | 94 |
| old (face classifier) | CEW | all | 0.8% | 253 | 0.0% | 239 |

| Check | Value | Pass |
|---|---|---|
| Worst dataset closed recall >= 85% | 93.5% | Pass |
| CEW worst pitch bin closed recall >= 85% | 95.7% | Pass |
| Gap between pitch down and level <= 10 points | 0.7 points | Pass |
| False-closed <= 5% on every dataset | 5.4% (RT-BENE) | **Fail** |
| Share of model attention on the central eye region >= 60% | 78.9% | Pass |

Known gap: on RT-BENE, 5.4% of open eyes are called closed, above the 5% target.
RT-BENE is low-resolution webcam footage with many half-closed and glancing-down
frames. In the app, a fatigue change needs two matching readings within three
seconds, which should absorb most single false alarms, but this has not been
measured on real driving video.

### Why the weights are not published

The model is trained on MRL (no licence stated), RT-BENE (CC BY-NC-SA 4.0,
non-commercial) and CEW (research use only, no redistribution). Weights trained
on them cannot be safely redistributed, so no `.onnx` or `.pt` file is attached
to this repository or its releases. Reproduce the model with the scripts above.
`.gitignore` blocks weights, archives and dataset folders so they are not
committed by accident.

## Configure Platform sync

### Test driving events and video for the AiDAS server

Start the optional simulation configuration from the repository root:

```bash
docker compose -f compose.yaml -f compose.simulation.yaml up -d --build
```

This generates a moving, timestamped video labeled **SIMULATED VIDEO - NO REAL
CAMERA** and uses the existing FFmpeg recording and direct S3 upload path. It
does not show a real driver or prove AI detection accuracy. Video files are
finalized every 15 seconds and on trip end. The server must have working S3
settings, and its presigned upload endpoint must be reachable from Edge.

Start a trip and leave it running for at least 46 seconds at the default
one-second sampling interval. Between seconds 5 and 40 the moving simulator
records one incident of each of the eight driving types, five seconds apart.
Ending earlier includes only the incidents observed so far. Subsequent driving
incidents follow trip-specific rates per 100 km. The server divides each count
by the actual trip distance and applies its weighted thresholds. On a short
demo drive, one incident of every type can saturate all penalties and yield 0.

With the simulated camera, scripted yawns at seconds 9, 21, 33 and 45 raise
the local demo risk to 48 and trigger the popup. Subsequent minutes include
a yawn at 45 seconds and a distraction at 50 seconds, with awake recovery
between yawns. The simulated score lasts for the trip and is isolated from
the driver's measured history. All scripted incidents carry
`source=simulator` and can be disabled with `AIDAS_SIMULATION_EVENTS=false`.

The Edge API `GET /api/trips/<trip_uuid>/events` exposes these persisted events;
`GET /api/trips/<trip_uuid>/videos` lists recorded segments. The sync worker
sends those same event records, trip distance, GPS samples, and finalized
videos to AiDAS. It does not transmit precomputed safety scores. On the server:

| Server endpoint | Input from Edge used for its calculation |
| --- | --- |
| `/trips/<trip_uuid>` | Eight driving event types counted per trip; counts divided by distance in km and multiplied by 100 |
| `/trip-safety/D001` | Per-trip event rates and the server's safety calculation |
| `/average_score/D001` | The server's daily metric scores calculated from stored records |

A safety score of 100 for an earlier trip with no driving events can be a
calculated result. New simulation incidents will affect new trips after sync
and server analytics processing. Radar dates, category/cluster displays, and
aggregation behavior are server features; there is no cluster value in Edge's
event-upload contract.

For a physical camera, start the regular Compose configuration again with
`--force-recreate` and configure `AIDAS_CAMERA_SOURCE` for the actual capture
device or replay file. AI Monitor also supports browser capture for Windows
Docker; no physical USB passthrough is required for that browser path.
Physical camera access must also be provided to the container. No camera frames
means no video recordings; starting a trip alone cannot produce camera footage.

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

On JetPack 5 (L4T r35), `setup.sh` builds `Dockerfile.arm64-cpu` instead: a plain ARM64 image with CPU ONNX Runtime, no NVIDIA runtime needed.

The Jetson Dockerfile targets Orin on L4T 36.4.3/36.4.4 (JetPack 6.2.x) using
NVIDIA's 25.06 iGPU PyTorch image. `setup.sh` checks architecture and L4T
compatibility before building. Jetson compatibility is **unverified on hardware**.
JetPack 6.2 is listed for NVIDIA PyTorch container 25.06 in the [official
compatibility table](https://docs.nvidia.com/deeplearning/frameworks/install-pytorch-jetson-platform-release-notes/pytorch-jetson-rel.html);
JetPack 6.2.1 identifies L4T 36.4.4 in the [official release notes](https://docs.nvidia.com/jetson/jetpack/release-notes/index.html).

## Tests

The frontend test uses Node.js 22. From the project root:

```sh
cd frontend
npm ci
npm test
npm run build
```

The backend suite tests the API, simulation, storage, events, and recording.
It uses OpenCV, FFmpeg, and other platform dependencies from the x86 Docker
image. Build the image first, then run pytest against the checkout:

```sh
docker compose build aidas-edge
docker run --rm --entrypoint sh -v "$PWD:/workspace" -w /workspace \
  -e AIDAS_CONFIG=/workspace/config.yaml \
  -e AIDAS_DATA_DIR=/tmp/aidas-edge-test-data \
  aidas-edge:local -c "python -m pip install -r backend/requirements-dev.txt && python -m pytest -q backend/tests"
```

In PowerShell, replace the volume argument with
`-v "$((Get-Location).Path):/workspace"`.
Tests use temporary databases. They do not establish model accuracy,
real-driver behavior, road safety, physical-camera performance, or
Jetson/TensorRT compatibility.

BE-2 checkpoint: **47 backend tests passed**; the `linux/amd64` image built and ran
healthy. The replay trip produced three playable segments that remained available
after container recreation. A no-camera/no-model restart correctly reported the
camera and weights unavailable, driver status Unknown, and no detections.
