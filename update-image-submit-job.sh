. "$(dirname "$0")/.env"
IMAGE="registry.rcp.epfl.ch/${RCP_REGISTRY_NAMESPACE}/${RCP_USER}/dev:latest"

docker build --platform linux/amd64 \
    --build-arg USER_NAME="${RCP_USER}" \
    --build-arg USER_ID="${RCP_UID}" \
    --build-arg GROUP_ID="${RCP_GID}" \
    -t "${IMAGE}" "$(dirname "$0")"
docker push "${IMAGE}"
runai delete job "${RCP_USER}-dev" -p "${RCP_PROJECT}"
runai submit --name "${RCP_USER}-dev" -p "${RCP_PROJECT}" --interactive -i "${IMAGE}" --pvc "${RCP_PVC}:/mnt/nfs" --working-dir "/mnt/nfs/home/${RCP_USER}"
