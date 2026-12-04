# AiDAS Edge

Standalone edge application scaffold for local AI-assisted video workflows.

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

## Initialize locally

```bash
cd ~/projects/aidas-edge
source backend/.venv/bin/activate
pip install -r backend/requirements.txt
cd frontend && npm install && npm run build
```

