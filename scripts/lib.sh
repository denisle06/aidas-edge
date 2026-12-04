#!/usr/bin/env bash
set -euo pipefail

AIDAS_ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
AIDAS_IMAGE="aidas-edge:local"
AIDAS_CONTAINER_NAME="aidas-edge"

aidas_select_target() {
  local arch="$1" l4t_file="$2" l4t_release
  case "$arch" in
    x86_64)
      AIDAS_DOCKERFILE="Dockerfile.x86"
      AIDAS_DOCKER_RUNTIME=""
      ;;
    aarch64|arm64)
      if [[ ! -r "$l4t_file" ]]; then
        echo "ARM64 detected but $l4t_file is missing; a supported Jetson L4T release is required." >&2
        return 1
      fi
      l4t_release="$(sed -nE 's/^# R([0-9]+).*REVISION: ([0-9]+\.[0-9]+).*/\1.\2/p' "$l4t_file")"
      case "$l4t_release" in
        36.4.3|36.4.4)
          AIDAS_DOCKERFILE="Dockerfile.jetson"
          AIDAS_DOCKER_RUNTIME="nvidia"
          ;;
        *)
          echo "Unsupported Jetson L4T release '${l4t_release:-unknown}'. This image targets L4T 36.4.3/36.4.4 (JetPack 6.2.x)." >&2
          return 1
          ;;
      esac
      ;;
    *)
      echo "Unsupported CPU architecture '$arch'; expected x86_64 or Jetson aarch64." >&2
      return 1
      ;;
  esac
}

aidas_detect_target() {
  aidas_select_target "$(uname -m)" /etc/nv_tegra_release
}

aidas_require_docker() {
  if ! command -v docker >/dev/null 2>&1; then
    echo "Docker CLI is required. Install and configure Docker using your system's approved process." >&2
    return 1
  fi
  if ! docker info >/dev/null 2>&1; then
    echo "Docker daemon is unavailable or permission was denied; no host packages or drivers were changed." >&2
    return 1
  fi
}

aidas_build_image() {
  aidas_require_docker
  aidas_detect_target
  docker build -f "$AIDAS_ROOT_DIR/$AIDAS_DOCKERFILE" -t "$AIDAS_IMAGE" "$AIDAS_ROOT_DIR"
}
