#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/lib.sh"
aidas_require_docker
if docker container inspect "$AIDAS_CONTAINER_NAME" >/dev/null 2>&1; then
  docker stop --time 20 "$AIDAS_CONTAINER_NAME"
else
  echo "Container '$AIDAS_CONTAINER_NAME' is not present."
fi
