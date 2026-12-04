#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/lib.sh"
aidas_require_docker
aidas_detect_target
mkdir -p "$AIDAS_ROOT_DIR/data/runtime" "$AIDAS_ROOT_DIR/data/videos" "$AIDAS_ROOT_DIR/models"
if docker container inspect "$AIDAS_CONTAINER_NAME" >/dev/null 2>&1; then
  docker start "$AIDAS_CONTAINER_NAME"
  exit
fi
if ! docker image inspect "$AIDAS_IMAGE" >/dev/null 2>&1; then
  "$AIDAS_ROOT_DIR/scripts/setup.sh"
fi
runtime_args=()
if [[ -n "$AIDAS_DOCKER_RUNTIME" ]]; then
  runtime_args+=(--runtime "$AIDAS_DOCKER_RUNTIME")
fi
env_file_args=()
if [[ -f "$AIDAS_ROOT_DIR/.env" ]]; then
  env_file_args+=(--env-file "$AIDAS_ROOT_DIR/.env")
fi
camera_device_args=()
for camera_device in /dev/video*; do
  if [[ -e "$camera_device" ]]; then
    camera_device_args+=(--device "$camera_device:$camera_device")
  fi
done
docker run -d \
  --name "$AIDAS_CONTAINER_NAME" \
  --restart unless-stopped \
  "${runtime_args[@]}" \
  "${env_file_args[@]}" \
  "${camera_device_args[@]}" \
  -p "127.0.0.1:${AIDAS_PORT:-8000}:8000" \
  --mount "type=bind,src=$AIDAS_ROOT_DIR/data/runtime,dst=/data" \
  --mount "type=bind,src=$AIDAS_ROOT_DIR/data/videos,dst=/data/videos" \
  --mount "type=bind,src=$AIDAS_ROOT_DIR/models,dst=/models,readonly" \
  -e AIDAS_CONTAINER=1 -e AIDAS_HOST=0.0.0.0 -e AIDAS_DATA_DIR=/data \
  "$AIDAS_IMAGE"
