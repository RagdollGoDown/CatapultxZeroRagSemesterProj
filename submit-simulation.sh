#!/usr/bin/env bash
# Submit one ZeroRAG simulation on synthetic_large as a non-interactive Run:ai job.
#
#   ./submit-simulation.sh <setup> [random_seed]
#
# setup: 1_baseline | 2_local_catapult | 3_bucket_routing | 4_start_keys | 5_baseline_vamana
# random_seed defaults to 42.
#
# The arguments match the "Simulations: the 5 setups" cells in src/lab.ipynb, and
# results land in the same folder (results/<sample>/<setup>/seed<N>). Every run reads
# the full shuffled trace (metadata_shuffled_all_seed<TRACE_SEED>.csv.gz), which must
# already exist on the PVC, and keeps its first MAX_EVENTS events.
#
# Overridable from the environment: MAX_EVENTS (default 1000, 0 = all events),
# TRACE_SEED (0), REPO_DIR, CPU (1), CPU_LIMIT (2), MEMORY (4G), MEMORY_LIMIT (8G).
# DRY_RUN=1 prints the runai command instead of submitting it.
set -euo pipefail
. "$(dirname "$0")/.env"

SETUP="${1:?usage: $0 <setup> [random_seed]}"
RANDOM_SEED="${2:-42}"
MAX_EVENTS="${MAX_EVENTS:-1000}"
TRACE_SEED="${TRACE_SEED:-0}"

IMAGE="registry.rcp.epfl.ch/${RCP_REGISTRY_NAMESPACE}/${RCP_USER}/dev:latest"
NFS_HOME="/mnt/nfs/home/${RCP_USER}"
# The env's own interpreter: a non-interactive command does not read .bashrc,
# so nothing activates catazero.
PYTHON="${NFS_HOME}/miniforge3/envs/catazero/bin/python"
REPO_DIR="${REPO_DIR:-${NFS_HOME}/CatapultxZeroRagSemesterProj}"
ZERORAG_DIR="${REPO_DIR}/src/third_party/ZeroRAG-System-Simulation-Andre"
DATA_DIR="${ZERORAG_DIR}/data/synthetic_large"
# --max-events reads the first N rows, so a sample is a prefix of the full shuffle.
# Results of a full run go to "all", as in the notebook.
if [ "${MAX_EVENTS}" = 0 ]; then
    SAMPLE_NAME="all_seed${TRACE_SEED}"
else
    SAMPLE_NAME="${MAX_EVENTS}_seed${TRACE_SEED}"
fi

case "${SETUP}" in
    1_baseline)
        SETUP_ARGUMENTS=(--document-index linear --routed-query-memory linear) ;;
    2_local_catapult)
        SETUP_ARGUMENTS=(--document-index vamana_catapults --routed-query-memory linear) ;;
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
        echo "unknown setup '${SETUP}' (expected 1_baseline, 2_local_catapult, 3_bucket_routing, 4_start_keys or 5_baseline_vamana)" >&2
        exit 1 ;;
esac

# Job names allow only lowercase letters, digits and '-'.
JOB_NAME="${RCP_USER}-sim-${SETUP//_/-}-seed${RANDOM_SEED}"
JOB_NAME="${JOB_NAME,,}"

COMMAND=(
    runai submit --name "${JOB_NAME}" -p "${RCP_PROJECT}"
    -i "${IMAGE}" --pvc "${RCP_PVC}:/mnt/nfs"
    --cpu "${CPU:-1}" --cpu-limit "${CPU_LIMIT:-2}"
    --memory "${MEMORY:-4G}" --memory-limit "${MEMORY_LIMIT:-8G}"
    --working-dir "${ZERORAG_DIR}"
    # A crash would repeat on every retry and could overwrite a run's results.
    --backoff-limit 0
    -- "${PYTHON}" experiments/run_simulation.py
    --dataset synthetic
    --scenario seeded_randomized_timeline
    --metadata "${DATA_DIR}/metadata_shuffled_all_seed${TRACE_SEED}.csv.gz"
    --searchable-queries "${DATA_DIR}/seeded_searchable_queries.csv.gz"
    --seeded-peer-docs "${DATA_DIR}/peer_future_doc_ids.json.gz"
    --embedding-manifest "${DATA_DIR}/embeddings/manifest.json"
    --output-dir "${DATA_DIR}/results/${SAMPLE_NAME}/${SETUP}/seed${RANDOM_SEED}"
    --max-events "${MAX_EVENTS}"
    --random-seed "${RANDOM_SEED}"
    --experiments-registry=
    --retrieval-mode multi_relevant
    --relevant-docs-by-qid "${DATA_DIR}/relevant_doc_ids_by_qid.json.gz"
    --local-hit-mode search
    --local-search-k 10
    --max-cycles 50
    --graph-beam-width 8
    --metrics-window 500
    "${SETUP_ARGUMENTS[@]}"
)

if [ "${DRY_RUN:-0}" = 1 ]; then
    printf '%q ' "${COMMAND[@]}"
    echo
else
    "${COMMAND[@]}"
fi
