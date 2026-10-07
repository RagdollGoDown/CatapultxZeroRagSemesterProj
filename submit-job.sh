. "$(dirname "$0")/.env"
IMAGE="registry.rcp.epfl.ch/${RCP_REGISTRY_NAMESPACE}/${RCP_USER}/dev:latest"

runai submit --name "${RCP_USER}-dev" -p "${RCP_PROJECT}" --interactive -i "${IMAGE}" --pvc "${RCP_PVC}:/mnt/nfs" --working-dir "/mnt/nfs/home/${RCP_USER}"
