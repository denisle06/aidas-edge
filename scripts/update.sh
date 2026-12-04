#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/lib.sh"
aidas_build_image
if docker container inspect "$AIDAS_CONTAINER_NAME" >/dev/null 2>&1; then
  docker stop --time 20 "$AIDAS_CONTAINER_NAME" >/dev/null || true
  docker rm "$AIDAS_CONTAINER_NAME"
fi
"$AIDAS_ROOT_DIR/scripts/start.sh"
