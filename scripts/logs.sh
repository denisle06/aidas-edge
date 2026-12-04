#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/lib.sh"
aidas_require_docker
exec docker logs --tail "${AIDAS_LOG_TAIL:-100}" --follow "$AIDAS_CONTAINER_NAME"
