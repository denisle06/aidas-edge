from __future__ import annotations

import subprocess
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]


def detect_target(tmp_path, architecture, release=None):
    tmp_path.mkdir(parents=True, exist_ok=True)
    release_file = tmp_path / "nv_tegra_release"
    if release is not None:
        release_file.write_text(release)
    return subprocess.run(
        ["bash", "-c", "source scripts/lib.sh; aidas_select_target \"$1\" \"$2\" && printf '%s %s' \"$AIDAS_DOCKERFILE\" \"$AIDAS_DOCKER_RUNTIME\"", "detect", architecture, str(release_file)],
        cwd=PROJECT_ROOT, capture_output=True, text=True,
    )


def test_docker_architecture_and_jetson_l4t_selection(tmp_path):
    x86 = detect_target(tmp_path / "x86", "x86_64")
    assert x86.returncode == 0
    assert x86.stdout == "Dockerfile.x86 "

    supported = detect_target(tmp_path / "jp62", "aarch64", "# R36 (release), REVISION: 4.4, GCID: 123\n")
    assert supported.returncode == 0
    assert supported.stdout == "Dockerfile.jetson nvidia"

    unsupported = detect_target(tmp_path / "old", "aarch64", "# R36 (release), REVISION: 3.0\n")
    assert unsupported.returncode != 0
    assert "Unsupported Jetson L4T release '36.3.0'" in unsupported.stderr
