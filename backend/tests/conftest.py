from __future__ import annotations

import sys
from pathlib import Path

import pytest


BACKEND_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BACKEND_ROOT))


@pytest.fixture
def route_file() -> Path:
    return BACKEND_ROOT / "app" / "fixtures" / "routes" / "default.json"
