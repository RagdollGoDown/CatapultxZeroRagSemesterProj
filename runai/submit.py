#!/usr/bin/env python3
"""Submit ZeroRAG simulations as non-interactive Run:ai jobs.

One job per (setup, seed). Every dataset shares the image, PVC, Python env and
simulation flags defined here; a dataset only adds its paths, extra flags and
its table of setups.

    runai/submit.py --list
    runai/submit.py synthetic 1_baseline
    runai/submit.py synthetic all --seeds 42 43 44 --max-events 1000
    runai/submit.py amazon 2_local_catapult --dry-run
    runai/submit.py tripclick-exp2 all --memory 24G

From a notebook:

    sys.path.insert(0, str(repo_root / "runai"))
    import submit
    submit.submit("synthetic", ["1_baseline"], seeds=[42], max_events=100)

Settings come from .env at the repo root (see .env.example); variables already
set in the environment take precedence. Stdlib only, so it runs wherever the
runai CLI does.
"""

from __future__ import annotations

import argparse
import os
import shlex
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

REPO_ROOT = Path(__file__).resolve().parents[1]
REQUIRED_SETTINGS = ("RCP_REGISTRY_NAMESPACE", "RCP_USER", "RCP_PROJECT", "RCP_PVC")

# Flags every simulation gets, so only the component under test differs.
COMMON_SIMULATION_ARGUMENTS = [
    "--scenario", "seeded_randomized_timeline",
    "--experiments-registry=",
    "--retrieval-mode", "multi_relevant",
    "--local-hit-mode", "search",
    "--local-search-k", "10",
    "--max-cycles", "50",
    "--graph-beam-width", "8",
]


# --------------------------------------------------------------------------- #
# Settings and paths
# --------------------------------------------------------------------------- #

def load_settings(env_file: Path = REPO_ROOT / ".env") -> dict[str, str]:
    """Read KEY=VALUE lines from .env; the process environment wins."""

    settings: dict[str, str] = {}
    if env_file.exists():
        for line in env_file.read_text().splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            key = key.strip().removeprefix("export ").strip()
            settings[key] = value.strip().strip("'\"")
    settings.update({key: os.environ[key] for key in settings.keys() | set(REQUIRED_SETTINGS) if key in os.environ})
    missing = [key for key in REQUIRED_SETTINGS if not settings.get(key)]
    if missing:
        raise SystemExit(f"set {', '.join(missing)} in the environment or in {env_file} (see .env.example)")
    return settings


@dataclass
class Paths:
    """Locations as seen from inside the job, on the NFS volume."""

    user: str
    nfs_home: str
    repo_dir: str
    zerorag_dir: str
    data_root: str  # $ZERORAG_SCRATCH_ROOT/data
    python: str  # the env's own interpreter: a job does not read .bashrc

    @classmethod
    def for_user(cls, user: str, repo_dir: str | None = None) -> "Paths":
        nfs_home = f"/mnt/nfs/home/{user}"
        repo_dir = repo_dir or f"{nfs_home}/CatapultxZeroRagSemesterProj"
        return cls(
            user=user,
            nfs_home=nfs_home,
            repo_dir=repo_dir,
            zerorag_dir=f"{repo_dir}/src/third_party/ZeroRAG-System-Simulation-Andre",
            data_root=f"{nfs_home}/ZeroRAG-data/data",
            python=f"{nfs_home}/miniforge3/envs/catazero/bin/python",
        )


# --------------------------------------------------------------------------- #
# Datasets
# --------------------------------------------------------------------------- #

@dataclass
class Options:
    """Per-submission knobs shared by every dataset."""

    max_events: int | None = None  # None = the dataset's default
    trace_seed: int = 0
    aggregate_peers: int = 1000


@dataclass
class Dataset:
    name: str
    description: str
    job_tag: str  # goes into the job name
    data_dir: str
    arguments: list[str]  # dataset flags, before the setup's own
    setups: dict[str, list[str]]
    sample_name: str  # results/<sample_name>/<setup>/seed<N>, or "" for results/<setup>/seed<N>
    max_events: int
    cpu: str
    cpu_limit: str
    memory: str
    memory_limit: str
    environment: dict[str, str] = field(default_factory=dict)
    required_file: str | None = None  # checked before submitting, when NFS is mounted

    metrics_window: int = 1000  # set from the CLI / submit(), same for every dataset

    def output_dir(self, setup: str, seed: int) -> str:
        sample = f"{self.sample_name}/" if self.sample_name else ""
        return f"{self.data_dir}/results/{sample}{setup}/seed{seed}"


def synthetic(paths: Paths, options: Options) -> Dataset:
    data_dir = f"{paths.zerorag_dir}/data/synthetic_large"
    max_events = 1000 if options.max_events is None else options.max_events
    trace = f"{data_dir}/metadata_shuffled_all_seed{options.trace_seed}.csv.gz"
    return Dataset(
        name="synthetic",
        description="synthetic_large; matches the 'Simulations: the 5 setups' cells in src/lab.ipynb",
        job_tag="sim",
        data_dir=data_dir,
        arguments=[
            "--dataset", "synthetic",
            # The full shuffled trace; --max-events keeps a prefix of it.
            "--metadata", trace,
            "--searchable-queries", f"{data_dir}/seeded_searchable_queries.csv.gz",
            "--seeded-peer-docs", f"{data_dir}/peer_future_doc_ids.json.gz",
            "--embedding-manifest", f"{data_dir}/embeddings/manifest.json",
            "--relevant-docs-by-qid", f"{data_dir}/relevant_doc_ids_by_qid.json.gz",
        ],
        setups={
            "1_baseline": ["--document-index", "linear", "--routed-query-memory", "linear"],
            "2_local_catapult": ["--document-index", "vamana_catapults", "--routed-query-memory", "linear"],
            "3_bucket_routing": [
                "--document-index", "linear", "--routed-query-memory", "catapult_buckets",
                "--catapult-num-hash", "8", "--catapult-bucket-capacity", "40", "--catapult-lsh-seed", "42",
            ],
            "4_start_keys": [
                "--document-index", "vamana", "--routed-query-memory", "linear",
                "--start-key-cache", "catapult_buckets",
            ],
            "5_baseline_vamana": ["--document-index", "vamana", "--routed-query-memory", "linear"],
        },
        sample_name=f"{max_events or 'all'}_seed{options.trace_seed}",
        max_events=max_events,
        cpu="1", cpu_limit="2", memory="4G", memory_limit="8G",
        required_file=trace,
    )


def amazon(paths: Paths, options: Options) -> Dataset:
    peers = options.aggregate_peers
    category_dir = f"{paths.data_root}/amazon/electronics"
    data_dir = f"{category_dir}/aggregate_{peers}"
    synthetic_setups = synthetic(paths, options).setups
    return Dataset(
        name="amazon",
        description=(
            f"Amazon electronics, {peers} aggregate peers. Generate first with: python "
            f"precompute_amazon.py --category electronics --aggregate-peers {peers}"
        ),
        job_tag=f"amazon-{{setup}}-agg{peers}",
        data_dir=data_dir,
        arguments=[
            "--dataset", "amazon", "--amazon-category", "electronics",
            "--metadata", f"{data_dir}/metadata_seeded_randomized.csv.gz",
            "--embedding-manifest", f"{category_dir}/embeddings/manifest.json",
            "--seeded-peer-docs", f"{data_dir}/peer_future_doc_ids.json.gz",
            "--relevant-docs-by-qid", f"{data_dir}/relevant_doc_ids_by_qid.json.gz",
        ],
        setups=synthetic_setups,
        sample_name="",
        max_events=0 if options.max_events is None else options.max_events,
        cpu="1", cpu_limit="2", memory="8G", memory_limit="16G",
        environment={
            "LOW_COORD_DHT_DATA_ROOT": paths.data_root,
            "LOW_COORD_DHT_AMAZON_CATEGORY": "electronics",
        },
        required_file=f"{data_dir}/metadata_seeded_randomized.csv.gz",
    )


def tripclick(experiment: str) -> Callable[[Paths, Options], Dataset]:
    """exp1 compares routed-query memories, exp2 document indexes (tripclick_plan.md)."""

    def build(paths: Paths, options: Options) -> Dataset:
        data_dir = f"{paths.data_root}/tripclick_2m_{experiment}"
        if experiment == "exp1":
            # ~50 docs per peer: below the graph size, so an exact scan in every setup.
            description = "TripClick exp1: routed-query memory, ~50 docs per peer"
            extra = ["--document-index", "linear"]
            setups = {
                "linear_memory": ["--routed-query-memory", "linear", "--max-routed-queries", "100"],
                "bucket_memory": [
                    "--routed-query-memory", "catapult_buckets",
                    "--catapult-num-hash", "4", "--catapult-bucket-capacity", "6",
                ],
            }
        else:
            description = "TripClick exp2: document index, ~2,000 docs per peer, linear memory 1000"
            extra = ["--routed-query-memory", "linear", "--max-routed-queries", "1000"]
            setups = {
                "vamana": ["--document-index", "vamana"],
                "local_catapults": ["--document-index", "vamana_catapults"],
                "start_keys": ["--document-index", "vamana", "--start-key-cache", "catapult_buckets"],
            }
        max_events = 0 if options.max_events is None else options.max_events
        return Dataset(
            name=f"tripclick-{experiment}",
            description=(
                f"{description}. Only peers that query within --max-events join, "
                "so use 0 (all) or a prefix where every peer queries (exp2: 50000)"
            ),
            job_tag=f"tc-{experiment}",
            data_dir=data_dir,
            arguments=[
                "--dataset", "tripclick", "--tripclick-dir", data_dir,
                "--query-log-mode", "window",
                    "--advertisement-size", "32",
                "--catapult-lsh-seed", "42",
                *extra,
            ],
            setups=setups,
            sample_name=str(max_events or "all"),
            max_events=max_events,
            cpu="2", cpu_limit="4", memory="16G", memory_limit="32G",
            required_file=f"{data_dir}/tripclick_precompute_summary.json",
        )

    return build


DATASETS: dict[str, Callable[[Paths, Options], Dataset]] = {
    "synthetic": synthetic,
    "amazon": amazon,
    "tripclick-exp1": tripclick("exp1"),
    "tripclick-exp2": tripclick("exp2"),
}


# --------------------------------------------------------------------------- #
# Building and submitting
# --------------------------------------------------------------------------- #

@dataclass
class Resources:
    cpu: str | None = None
    cpu_limit: str | None = None
    memory: str | None = None
    memory_limit: str | None = None


def job_name(user: str, dataset: Dataset, setup: str, seed: int) -> str:
    setup_tag = setup.replace("_", "-")
    tag = dataset.job_tag.format(setup=setup_tag)
    name = f"{user}-{tag}-seed{seed}" if "{setup}" in dataset.job_tag else f"{user}-{tag}-{setup_tag}-seed{seed}"
    # Job names allow only lowercase letters, digits and '-'.
    return name.lower()


def build_command(
    settings: dict[str, str], paths: Paths, dataset: Dataset, setup: str, seed: int, resources: Resources
) -> list[str]:
    user = settings["RCP_USER"]
    image = f"registry.rcp.epfl.ch/{settings['RCP_REGISTRY_NAMESPACE']}/{user}/dev:latest"
    cpu_limit = resources.cpu_limit or dataset.cpu_limit
    environment = {
        **dataset.environment,
        # BLAS threads beyond the CPU limit compete for the same cores.
        "OMP_NUM_THREADS": cpu_limit,
        "OPENBLAS_NUM_THREADS": cpu_limit,
        "MKL_NUM_THREADS": cpu_limit,
    }
    command = [
        "runai", "submit", "--name", job_name(user, dataset, setup, seed), "-p", settings["RCP_PROJECT"],
        "-i", image, "--pvc", f"{settings['RCP_PVC']}:/mnt/nfs",
        "--cpu", resources.cpu or dataset.cpu, "--cpu-limit", cpu_limit,
        "--memory", resources.memory or dataset.memory,
        "--memory-limit", resources.memory_limit or dataset.memory_limit,
    ]
    for key, value in environment.items():
        command += ["-e", f"{key}={value}"]
    command += [
        "--working-dir", paths.zerorag_dir,
        # A crash would repeat on every retry and could overwrite a run's results.
        "--backoff-limit", "0",
        "--", paths.python, "experiments/run_simulation.py",
        *dataset.arguments,
        *COMMON_SIMULATION_ARGUMENTS,
        "--output-dir", dataset.output_dir(setup, seed),
        "--max-events", str(dataset.max_events),
        "--metrics-window", str(dataset.metrics_window),
        "--random-seed", str(seed),
        *dataset.setups[setup],
    ]
    return command


def submit(
    dataset_name: str,
    setups: list[str] | None = None,
    seeds: list[int] = (42,),
    *,
    max_events: int | None = None,
    trace_seed: int = 0,
    aggregate_peers: int = 1000,
    metrics_window: int = 1000,
    resources: Resources | None = None,
    repo_dir: str | None = None,
    dry_run: bool = False,
) -> list[list[str]]:
    """Submit one job per setup and seed; returns the commands. ``setups=None`` means all."""

    if dataset_name not in DATASETS:
        raise SystemExit(f"unknown dataset '{dataset_name}' (expected {', '.join(DATASETS)})")
    settings = load_settings()
    paths = Paths.for_user(settings["RCP_USER"], repo_dir or settings.get("REPO_DIR"))
    options = Options(max_events=max_events, trace_seed=trace_seed, aggregate_peers=aggregate_peers)
    dataset = DATASETS[dataset_name](paths, options)
    dataset.metrics_window = metrics_window

    if not setups or setups == ["all"]:
        setups = list(dataset.setups)
    unknown = [setup for setup in setups if setup not in dataset.setups]
    if unknown:
        raise SystemExit(f"unknown setup {', '.join(unknown)} for {dataset_name} (expected {', '.join(dataset.setups)})")
    # Checked only where the NFS share is mounted; elsewhere the job itself fails.
    if not dry_run and dataset.required_file and Path(paths.nfs_home).is_dir() and not Path(dataset.required_file).exists():
        raise SystemExit(f"missing {dataset.required_file}: generate {dataset_name} first ({dataset.description})")

    commands = []
    for setup in setups:
        for seed in seeds:
            command = build_command(settings, paths, dataset, setup, seed, resources or Resources())
            commands.append(command)
            if dry_run:
                print(shlex.join(command))
            else:
                print(f"submitting {command[3]}", flush=True)
                # Captured and reprinted so the output also shows in a notebook cell.
                result = subprocess.run(command, capture_output=True, text=True)
                print(result.stdout + result.stderr, end="", flush=True)
                if result.returncode:
                    raise RuntimeError(f"runai submit failed for {command[3]} (exit code {result.returncode})")
    return commands


def list_datasets() -> None:
    paths = Paths.for_user("<user>")
    for name, build in DATASETS.items():
        dataset = build(paths, Options())
        print(f"{name}\n  {dataset.description}\n  max-events default: {dataset.max_events or 'all'}; "
              f"resources: cpu {dataset.cpu}/{dataset.cpu_limit}, memory {dataset.memory}/{dataset.memory_limit}")
        for setup, arguments in dataset.setups.items():
            print(f"    {setup:<18} {' '.join(arguments)}")
        print()


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("dataset", nargs="?", choices=list(DATASETS))
    parser.add_argument("setups", nargs="*", help="setup names, or 'all' (default)")
    parser.add_argument("--list", action="store_true", help="show datasets and their setups")
    parser.add_argument("--seeds", type=int, nargs="+", default=[42], help="simulation seeds (default 42)")
    parser.add_argument("--max-events", type=int, help="0 = all events; default depends on the dataset")
    parser.add_argument("--metrics-window", type=int, default=1000,
                        help="events per rolling-metrics window (default 1000)")
    parser.add_argument("--trace-seed", type=int, default=0, help="synthetic: shuffled-trace seed (default 0)")
    parser.add_argument("--aggregate-peers", type=int, default=1000, help="amazon: peer count (default 1000)")
    parser.add_argument("--cpu")
    parser.add_argument("--cpu-limit")
    parser.add_argument("--memory")
    parser.add_argument("--memory-limit")
    parser.add_argument("--repo-dir", help="repo checkout on NFS (default ~/CatapultxZeroRagSemesterProj)")
    parser.add_argument("-n", "--dry-run", action="store_true", help="print the runai commands only")
    args = parser.parse_args(argv)

    if args.list:
        list_datasets()
        return
    if not args.dataset:
        parser.error("give a dataset, or --list")
    submit(
        args.dataset,
        args.setups,
        args.seeds,
        max_events=args.max_events,
        trace_seed=args.trace_seed,
        aggregate_peers=args.aggregate_peers,
        metrics_window=args.metrics_window,
        resources=Resources(args.cpu, args.cpu_limit, args.memory, args.memory_limit),
        repo_dir=args.repo_dir,
        dry_run=args.dry_run,
    )


if __name__ == "__main__":
    main()
