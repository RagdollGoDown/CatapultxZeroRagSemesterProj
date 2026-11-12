#!/usr/bin/env bash
# Submit ZeroRAG simulations on TripClick as non-interactive Run:ai jobs, one job
# per setup.
#
#   ./submit-tripclick.sh <exp1|exp2> [setup|all] [random_seed]
#
# Without a setup (or with "all") every setup of the experiment is submitted:
# exp1 gives 2 jobs, exp2 gives 3.
#
# exp1, routed-query memory (tripclick_2m_exp1, ~50 docs per peer, exact-scan index):
#   linear_memory   linear memory, 100 entries        (was 1_baseline)
#   bucket_memory   LSH bucket memory, 16 x 6 = 96    (was 3_bucket_routing)
# exp2, document index (tripclick_2m_exp2, ~2,000 docs per peer, linear memory 1000):
#   vamana            Vamana graph, no catapults      (was 5_baseline_vamana)
#   local_catapults   Vamana with local catapults     (was 2_local_catapult)
#   start_keys        Vamana with querier start keys  (was 4_start_keys)
# random_seed defaults to 42. How the datasets were built: tripclick_datasets.md.
#
# Only peers that query in the first MAX_EVENTS events join the network, so use
# MAX_EVENTS=0 (all) or a prefix in which every peer queries (exp2: 50000).
#
# Overridable from the environment: MAX_EVENTS (0), REPO_DIR, CPU (2),
# CPU_LIMIT (4), MEMORY (16G), MEMORY_LIMIT (32G; an estimate, check a timing run).
# DRY_RUN=1 prints the runai command instead of submitting it.
set -euo pipefail
. "$(dirname "$0")/.env"

EXPERIMENT="${1:?usage: $0 <exp1|exp2> [setup|all] [random_seed]}"
REQUESTED_SETUP="${2:-all}"
RANDOM_SEED="${3:-42}"
MAX_EVENTS="${MAX_EVENTS:-0}"
CPU_LIMIT="${CPU_LIMIT:-4}"

IMAGE="registry.rcp.epfl.ch/${RCP_REGISTRY_NAMESPACE}/${RCP_USER}/dev:latest"
NFS_HOME="/mnt/nfs/home/${RCP_USER}"
PYTHON="${NFS_HOME}/miniforge3/envs/catazero/bin/python"
REPO_DIR="${REPO_DIR:-${NFS_HOME}/CatapultxZeroRagSemesterProj}"
ZERORAG_DIR="${REPO_DIR}/src/third_party/ZeroRAG-System-Simulation-Andre"

usage_error() { echo "unknown $1 (exp1: linear_memory | bucket_memory; exp2: vamana | local_catapults | start_keys)" >&2; exit 1; }
case "${EXPERIMENT}" in
    exp1) SETUPS=(linear_memory bucket_memory) ;;
    exp2) SETUPS=(vamana local_catapults start_keys) ;;
    *) usage_error "experiment '${EXPERIMENT}'" ;;
esac
if [ "${REQUESTED_SETUP}" != all ]; then
    [[ " ${SETUPS[*]} " == *" ${REQUESTED_SETUP} "* ]] || usage_error "setup '${REQUESTED_SETUP}' for ${EXPERIMENT}"
    SETUPS=("${REQUESTED_SETUP}")
fi
case "${EXPERIMENT}" in
    # exp1 peers hold ~50 docs: below the graph size, so an exact scan in every setup.
    exp1) EXPERIMENT_ARGUMENTS=(--document-index linear) ;;
    # exp2 compares document indexes with the default linear routed-query memory.
    exp2) EXPERIMENT_ARGUMENTS=(--routed-query-memory linear --max-routed-queries 1000) ;;
esac
DATA_DIR="${NFS_HOME}/ZeroRAG-data/data/tripclick_2m_${EXPERIMENT}"
# Checked only where the NFS share is mounted; a submit machine without it relies
# on the job itself failing if the precompute is missing.
if [ -d "${NFS_HOME}" ] && [ ! -f "${DATA_DIR}/tripclick_precompute_summary.json" ]; then
    echo "no TripClick precompute in ${DATA_DIR} (see tripclick_datasets.md)" >&2
    exit 1
fi

if [ "${MAX_EVENTS}" = 0 ]; then SAMPLE_NAME="all"; else SAMPLE_NAME="${MAX_EVENTS}"; fi

for SETUP in "${SETUPS[@]}"; do
    case "${SETUP}" in
        linear_memory) SETUP_ARGUMENTS=(--routed-query-memory linear --max-routed-queries 100) ;;
        bucket_memory)
            SETUP_ARGUMENTS=(--routed-query-memory catapult_buckets --catapult-num-hash 4 --catapult-bucket-capacity 6) ;;
        vamana) SETUP_ARGUMENTS=(--document-index vamana) ;;
        local_catapults) SETUP_ARGUMENTS=(--document-index vamana_catapults) ;;
        start_keys) SETUP_ARGUMENTS=(--document-index vamana --start-key-cache catapult_buckets) ;;
    esac
    # Job names allow only lowercase letters, digits and '-'.
    JOB_NAME="${RCP_USER}-tc-${EXPERIMENT}-${SETUP//_/-}-seed${RANDOM_SEED}"
    JOB_NAME="${JOB_NAME,,}"

    COMMAND=(
        runai submit --name "${JOB_NAME}" -p "${RCP_PROJECT}"
        -i "${IMAGE}" --pvc "${RCP_PVC}:/mnt/nfs"
        --cpu "${CPU:-2}" --cpu-limit "${CPU_LIMIT}"
        --memory "${MEMORY:-16G}" --memory-limit "${MEMORY_LIMIT:-32G}"
        # BLAS threads beyond the CPU limit compete for the same cores.
        -e "OMP_NUM_THREADS=${CPU_LIMIT}" -e "OPENBLAS_NUM_THREADS=${CPU_LIMIT}"
        -e "MKL_NUM_THREADS=${CPU_LIMIT}"
        --working-dir "${ZERORAG_DIR}"
        # A crash would repeat on every retry and could overwrite a run's results.
        --backoff-limit 0
        -- "${PYTHON}" experiments/run_simulation.py
        --dataset tripclick
        --tripclick-dir "${DATA_DIR}"
        --scenario seeded_randomized_timeline
        --output-dir "${DATA_DIR}/results/${SAMPLE_NAME}/${SETUP}/seed${RANDOM_SEED}"
        --max-events "${MAX_EVENTS}"
        --random-seed "${RANDOM_SEED}"
        --experiments-registry=
        --query-log-mode window
        --retrieval-mode multi_relevant
        --local-hit-mode search
        --local-search-k 10
        --max-cycles 50
        --graph-beam-width 8
        --metrics-window 500
        --advertisement-size 32
        --catapult-lsh-seed 42
        "${EXPERIMENT_ARGUMENTS[@]}"
        "${SETUP_ARGUMENTS[@]}"
    )

    if [ "${DRY_RUN:-0}" = 1 ]; then
        printf '%q ' "${COMMAND[@]}"
        echo
    else
        "${COMMAND[@]}"
    fi
done
