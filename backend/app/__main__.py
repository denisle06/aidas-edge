from __future__ import annotations

from dotenv import load_dotenv
import uvicorn

from .config import PROJECT_ROOT, load_settings


load_dotenv(PROJECT_ROOT / ".env")
settings = load_settings()
uvicorn.run(
    "app.main:app",
    app_dir=str(PROJECT_ROOT / "backend"),
    host=settings.server_host,
    port=settings.server_port,
)
