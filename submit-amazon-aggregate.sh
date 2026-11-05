#!/usr/bin/env bash
# Submit one Amazon aggregate-peer ZeroRAG simulation.
#
#   ./submit-amazon-aggregate.sh <setup> [random_seed] [max_events]
#
# setup: 1_baseline | 2_local_catapult | 3_bucket_routing | 4_start_keys
#        | 5_baseline_vamana
# random_seed defaults to 42; max_events defaults to 0 (all events).
#
# The 1000-peer artifacts must first be generated with:
#   python src/third_party/ZeroRAG-System-Simulation-Andre/precompute_amazon.py \
#     --category electronics --aggregate-peers 1000
#
# Overridable: AGGREGATE_PEERS, CPU, CPU_LIMIT, MEMORY, MEMORY_LIMIT, DRY_RUN.
set -euo pipefail
if [[ -f "$(dirname "$0")/.env" ]]; then
    . "$(dirname "$0")/.env"
fi

: "${RCP_REGISTRY_NAMESPACE:?set RCP_REGISTRY_NAMESPACE or create .env}"
: "${RCP_USER:?set RCP_USER or create .env}"
: "${RCP_PROJECT:?set RCP_PROJECT or create .env}"
: "${RCP_PVC:?set RCP_PVC or create .env}"

SETUP="${1:?usage: $0 <setup> [random_seed] [max_events]}"
RANDOM_SEED="${2:-42}"
MAX_EVENTS="${3:-0}"
AGGREGATE_PEERS="${AGGREGATE_PEERS:-1000}"

IMAGE="registry.rcp.epfl.ch/${RCP_REGISTRY_NAMESPACE}/${RCP_USER}/dev:latest"
NFS_HOME="/mnt/nfs/home/${RCP_USER}"
REPO_DIR="${REPO_DIR:-${NFS_HOME}/CatapultxZeroRagSemesterProj}"
ZERORAG_DIR="${REPO_DIR}/src/third_party/ZeroRAG-System-Simulation-Andre"
DATA_DIR="${NFS_HOME}/ZeroRAG-data/data/amazon/electronics/aggregate_${AGGREGATE_PEERS}"
EMBEDDING_DIR="${NFS_HOME}/ZeroRAG-data/data/amazon/electronics/embeddings"
PYTHON="${NFS_HOME}/miniforge3/envs/catazero/bin/python"

case "${SETUP}" in
    1_baseline)
        SETUP_ARGUMENTS=(--document-index linear --routed-query-memory linear) ;;
    2_local_catapult)
        SETUP_ARGUMENTS=(--document-index vamana --routed-query-memory linear) ;;
    3_bucket_routing)
        SETUP_ARGUMENTS=(
            --document-index linear --routed-query-memory catapult_buckets
            --catapult-num-hash 8 --catapult-bucket-capacity 40 --catapult-lsh-seed 42
        ) ;;
    4_start_keys)
        SETUP_ARGUMENTS=(
            --document-index vamana --routed-query-memory linear
            --start-key-cache catapult_buckets
        ) ;;
    5_baseline_vamana)
        SETUP_ARGUMENTS=(--document-index vamana --routed-query-memory linear) ;;
    *)
        echo "unknown setup '${SETUP}'" >&2
        exit 1 ;;
esac

JOB_NAME="${RCP_USER}-amazon-${SETUP//_/-}-agg${AGGREGATE_PEERS}-seed${RANDOM_SEED}"
JOB_NAME="${JOB_NAME,,}"
OUTPUT_DIR="${DATA_DIR}/results/${SETUP}/seed${RANDOM_SEED}"

COMMAND=(
    runai submit --name "${JOB_NAME}" -p "${RCP_PROJECT}"
    -i "${IMAGE}" --pvc "${RCP_PVC}:/mnt/nfs"
    --cpu "${CPU:-1}" --cpu-limit "${CPU_LIMIT:-2}"
    --memory "${MEMORY:-8G}" --memory-limit "${MEMORY_LIMIT:-16G}"
    --working-dir "${ZERORAG_DIR}" --backoff-limit 0
    -- env
    "LOW_COORD_DHT_DATA_ROOT=${NFS_HOME}/ZeroRAG-data/data"
    "LOW_COORD_DHT_AMAZON_CATEGORY=electronics"
    "${PYTHON}" experiments/run_simulation.py
    --dataset amazon --amazon-category electronics
    --scenario seeded_randomized_timeline
    --metadata "${DATA_DIR}/metadata_seeded_randomized.csv.gz"
    --embedding-manifest "${EMBEDDING_DIR}/manifest.json"
    --seeded-peer-docs "${DATA_DIR}/peer_future_doc_ids.json.gz"
    --relevant-docs-by-qid "${DATA_DIR}/relevant_doc_ids_by_qid.json.gz"
    --output-dir "${OUTPUT_DIR}" --max-events "${MAX_EVENTS}"
    --random-seed "${RANDOM_SEED}"
    --retrieval-mode multi_relevant --local-hit-mode search
    --local-search-k 10 --graph-beam-width 8 --experiments-registry=
    "${SETUP_ARGUMENTS[@]}"
)

if [ "${DRY_RUN:-0}" = 1 ]; then
    printf '%q ' "${COMMAND[@]}"
    echo
else
    "${COMMAND[@]}"
fi
