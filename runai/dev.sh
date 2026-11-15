#!/usr/bin/env bash
# (Re)start the interactive dev pod.
#
#   runai/dev.sh            start the dev pod (fails if it is already running)
#   runai/dev.sh --restart  delete the running pod and start a fresh one
#   runai/dev.sh --rebuild  build and push the image from ./Dockerfile, then restart
#
# Restarting kills whatever runs in the pod, tmux dataset jobs included.
#
# Settings come from .env at the repo root (see .env.example).
set -euo pipefail
REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
if [[ -f "${REPO_ROOT}/.env" ]]; then
    . "${REPO_ROOT}/.env"
fi
: "${RCP_REGISTRY_NAMESPACE:?set RCP_REGISTRY_NAMESPACE or create .env}"
: "${RCP_USER:?set RCP_USER or create .env}"
: "${RCP_PROJECT:?set RCP_PROJECT or create .env}"
: "${RCP_PVC:?set RCP_PVC or create .env}"

IMAGE="registry.rcp.epfl.ch/${RCP_REGISTRY_NAMESPACE}/${RCP_USER}/dev:latest"
JOB_NAME="${RCP_USER}-dev"

case "${1:-}" in
    --rebuild)
        : "${RCP_UID:?set RCP_UID or create .env}"
        : "${RCP_GID:?set RCP_GID or create .env}"
        docker build --platform linux/amd64 \
            --build-arg USER_NAME="${RCP_USER}" \
            --build-arg USER_ID="${RCP_UID}" \
            --build-arg GROUP_ID="${RCP_GID}" \
            -t "${IMAGE}" "${REPO_ROOT}"
        docker push "${IMAGE}"
        runai delete job "${JOB_NAME}" -p "${RCP_PROJECT}" || true ;;
    --restart)
        runai delete job "${JOB_NAME}" -p "${RCP_PROJECT}" || true ;;
    "") ;;
    *) echo "usage: $0 [--restart | --rebuild]" >&2; exit 1 ;;
esac

runai submit --name "${JOB_NAME}" -p "${RCP_PROJECT}" --interactive -i "${IMAGE}" \
    --pvc "${RCP_PVC}:/mnt/nfs" --working-dir "/mnt/nfs/home/${RCP_USER}"
