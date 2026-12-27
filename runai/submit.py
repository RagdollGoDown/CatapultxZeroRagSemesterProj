#!/usr/bin/env python3
"""Submit ZeroRAG simulations as non-interactive Run:ai jobs.

One job per (setup, seed). Every dataset shares the image, PVC, Python env and
simulation flags defined here; a dataset only adds its paths, extra flags and
its table of setups.

Results go to ZeroRAG-data/results/<run name>/seed<N>/, where the run name is
<dataset>_<setup>[_e<max events>][_<tag>], e.g. tripclick_exp2_vamana. Existing
results are never replaced unless --overwrite is given. src/results.ipynb reads
them back by run name.

    runai/submit.py --list
    runai/submit.py synthetic 1_baseline
    runai/submit.py synthetic all --seeds 42 43 44 --max-events 1000
    runai/submit.py amazon 2_local_catapult --dry-run
    runai/submit.py tripclick-exp2 all --memory 24G
    runai/submit.py tripclick-exp2 vamana --tag beam16   # -> tripclick_exp2_vamana_beam16
    runai/submit.py tripclick-exp1 linear_mem --advertisement-size 0   # -> tripclick_exp1_linear_mem_adv0
    runai/submit.py uniform-exp1 all                    # -> uniform_exp1_linear_mem, ...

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
import base64
import hashlib
import json
import os
import re
import shlex
import subprocess
from dataclasses import dataclass, field
from datetime import datetime, timezone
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
    results_root: str  # $ZERORAG_SCRATCH_ROOT/results/<run name>/seed<N>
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
            results_root=f"{nfs_home}/ZeroRAG-data/results",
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
    advertisement_size: int | None = None  # None = the dataset's default; 0 = no advertisements


@dataclass
class Dataset:
    name: str
    description: str
    name_prefix: str  # run names are <name_prefix>_<setup>[_e<events>]<name_suffix>[_<tag>]
    data_dir: str
    arguments: list[str]  # dataset flags, before the setup's own
    setups: dict[str, list[str]]
    max_events: int
    cpu: str
    cpu_limit: str
    memory: str
    memory_limit: str
    environment: dict[str, str] = field(default_factory=dict)
    required_file: str | None = None  # checked before submitting, when NFS is mounted
    name_suffix: str = ""  # dataset options that change the data, e.g. a trace seed
    # Docs each peer advertises to its neighbors; 0 = none, neighbors score every owned doc.
    advertisement_size: int = 0

    metrics_window: int = 1000  # set from the CLI / submit(), same for every dataset

    def run_name(self, setup: str, tag: str | None = None) -> str:
        """The folder under results/, e.g. tripclick_exp2_vamana or synthetic_1_baseline_e1000."""
        events = f"_e{self.max_events}" if self.max_events else ""
        return f"{self.name_prefix}_{setup}{events}{self.name_suffix}" + (f"_{tag}" if tag else "")


def synthetic(paths: Paths, options: Options) -> Dataset:
    data_dir = f"{paths.zerorag_dir}/data/synthetic_large"
    max_events = 1000 if options.max_events is None else options.max_events
    trace = f"{data_dir}/metadata_shuffled_all_seed{options.trace_seed}.csv.gz"
    return Dataset(
        name="synthetic",
        description="synthetic_large; matches the 'Simulations: the 5 setups' cells in src/lab.ipynb",
        name_prefix="synthetic",
        name_suffix=f"_t{options.trace_seed}" if options.trace_seed else "",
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
                "--catapult-num-hash", "8", "--catapult-bucket-capacity", "40",
            ],
            "4_start_keys": [
                "--document-index", "vamana", "--routed-query-memory", "linear",
                "--start-key-cache", "catapult_buckets",
            ],
            "5_baseline_vamana": ["--document-index", "vamana", "--routed-query-memory", "linear"],
        },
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
        name_prefix="amazon" + (f"_agg{peers}" if peers != 1000 else ""),
        data_dir=data_dir,
        arguments=[
            "--dataset", "amazon", "--amazon-category", "electronics",
            "--metadata", f"{data_dir}/metadata_seeded_randomized.csv.gz",
            "--embedding-manifest", f"{category_dir}/embeddings/manifest.json",
            "--seeded-peer-docs", f"{data_dir}/peer_future_doc_ids.json.gz",
            "--relevant-docs-by-qid", f"{data_dir}/relevant_doc_ids_by_qid.json.gz",
        ],
        setups=synthetic_setups,
        max_events=0 if options.max_events is None else options.max_events,
        cpu="1", cpu_limit="2", memory="8G", memory_limit="16G",
        environment={
            "LOW_COORD_DHT_DATA_ROOT": paths.data_root,
            "LOW_COORD_DHT_AMAZON_CATEGORY": "electronics",
        },
        required_file=f"{data_dir}/metadata_seeded_randomized.csv.gz",
    )


# exp1 compares routed-query memories with ~50 docs per peer: below the graph
# size, so an exact scan in every setup. Shared by every dataset that runs exp1.
EXP1_ARGUMENTS = ["--document-index", "linear"]
EXP1_SETUPS: dict[str, list[str]] = {
    "linear_mem": ["--routed-query-memory", "linear", "--max-routed-queries", "100"],
    "bucket_mem": [
        "--routed-query-memory", "catapult_buckets",
        "--catapult-num-hash", "4", "--catapult-bucket-capacity", "6",
    ],
    "bucket_mem_xl": [
        "--routed-query-memory", "catapult_buckets",
        "--catapult-num-hash", "4", "--catapult-bucket-capacity", "100",
    ],
}


# TripClick's advertisement size; the uniform datasets use it too, so only the data differs.
TRIPCLICK_ADVERTISEMENT_SIZE = 32

def exp1_setups() -> dict[str, list[str]]:
    return {setup: list(arguments) for setup, arguments in EXP1_SETUPS.items()}

def tripclick(experiment: str, variant: str = "", hot: bool = False) -> Callable[[Paths, Options], Dataset]:
    """exp1 compares routed-query memories, exp2 document indexes (tripclick_plan.md).

    ``variant`` picks a rebuilt dataset (install_datasets.py tripclick-variant),
    e.g. "50k_k30" -> data tripclick_2m_exp1_50k_k30, runs tripclick_exp1_50k_k30_<setup>.
    ``hot`` marks a variant built with --hot-topic: those runs keep the full per-query
    log and the topic labels, so recall can be split into hot and other queries per phase.
    """

    suffix = f"_{variant}" if variant else ""

    def build(paths: Paths, options: Options) -> Dataset:
        data_dir = f"{paths.data_root}/tripclick_2m_{experiment}{suffix}"
        if experiment == "exp1":
            description = "TripClick exp1: routed-query memory, ~50 docs per peer"
            extra = EXP1_ARGUMENTS
            setups = exp1_setups()
        else:
            description = "TripClick exp2: document index, ~2,000 docs per peer, linear memory 1000"
            extra = ["--routed-query-memory", "linear", "--max-routed-queries", "1000"]
            setups = {
                "vamana": ["--document-index", "vamana"],
                "local_catapults": ["--document-index", "vamana_catapults"],
                "start_keys": ["--document-index", "vamana", "--start-key-cache", "catapult_buckets"],
                "skc_ppeer": ["--document-index", "vamana", "--start-key-cache", "per_peer"],
                "skc_ppeer_near": [
                    "--document-index", "vamana", "--start-key-cache", "per_peer_nearest",
                ],
            }
        max_events = 0 if options.max_events is None else options.max_events
        if variant:
            description += f" (variant {variant}, data tripclick_2m_{experiment}{suffix})"
        query_log = ["--query-log-mode", "window"]
        if hot:
            description += (
                ". Hot-topic burst at 40-60% of the trace: keep --max-events 0. Build it with the "
                "'TripClick hot topic' cell of src/install_datasets.ipynb. Writes query_log.jsonl "
                "(about 1.5 KB per query) instead of metrics_windows.jsonl"
            )
            # Every query's result plus its phase / hot label (query_topics.csv.gz), and
            # topic_metrics.json with hot vs other totals.
            query_log = ["--query-log-mode", "full", "--topic-metadata", f"{data_dir}/query_topics.csv.gz"]
        return Dataset(
            name=f"tripclick-{experiment}{suffix.replace('_', '-')}",
            description=(
                f"{description}. Only peers that query within --max-events join, "
                "so use 0 (all) or a prefix where every peer queries (exp2: 50000)"
            ),
            name_prefix=f"tripclick_{experiment}{suffix}",
            data_dir=data_dir,
            arguments=[
                "--dataset", "tripclick", "--tripclick-dir", data_dir,
                *query_log,
                *extra,
            ],
            setups=setups,
            max_events=max_events,
            advertisement_size=TRIPCLICK_ADVERTISEMENT_SIZE,
            cpu="2", cpu_limit="4", memory="16G", memory_limit="32G",
            required_file=f"{data_dir}/tripclick_precompute_summary.json",
        )

    return build


def uniform_exp1(paths: Paths, options: Options) -> Dataset:
    """exp1's setups on uniformly random data: no locality to exploit."""

    data_dir = f"{paths.data_root}/uniform_exp1"
    return Dataset(
        name="uniform-exp1",
        description=(
            "Uniform random exp1: tripclick-exp1's setups on random [-1, 1]^768 documents and queries, "
            "one owner per document, no repeated queries. Generate first with: python "
            "install_datasets.py uniform --like tripclick_2m_exp1 --name uniform_exp1"
        ),
        name_prefix="uniform_exp1",
        data_dir=data_dir,
        arguments=[
            "--dataset", "uniform", "--uniform-dir", data_dir,
            "--query-log-mode", "window",
            *EXP1_ARGUMENTS,
        ],
        setups=exp1_setups(),
        max_events=0 if options.max_events is None else options.max_events,
        advertisement_size=TRIPCLICK_ADVERTISEMENT_SIZE,
        cpu="2", cpu_limit="4", memory="16G", memory_limit="32G",
        required_file=f"{data_dir}/uniform_precompute_summary.json",
    )


# R, the peers holding the hot topic's documents, of each hot-topic dataset
# tripclick_2m_exp1_hot_r<R> (src/install_datasets.ipynb, "TripClick hot topic").
HOT_TOPIC_HOLDERS = (1, 5, 10, 25, 50)

DATASETS: dict[str, Callable[[Paths, Options], Dataset]] = {
    "synthetic": synthetic,
    "amazon": amazon,
    "tripclick-exp1": tripclick("exp1"),
    "tripclick-exp1-k30": tripclick("exp1", "k30"),  # original 10k-peer exp1 with relevant_k = 30
    "tripclick-exp1-50k-k30": tripclick("exp1", "50k_k30"),
    "tripclick-exp1-c5": tripclick("exp1", "c5"),  # topic concentration T*alpha = 5
    "tripclick-exp1-c10": tripclick("exp1", "c10"),  # topic concentration T*alpha = 10
    "tripclick-exp1-c20": tripclick("exp1", "c20"),  # topic concentration T*alpha = 20
    **{f"tripclick-exp1-hot-r{holders}": tripclick("exp1", f"hot_r{holders}", hot=True) for holders in HOT_TOPIC_HOLDERS},
    "tripclick-exp2": tripclick("exp2"),
    "uniform-exp1": uniform_exp1,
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


TAG_PATTERN = re.compile(r"[a-z0-9][a-z0-9_-]*")

# Runs inside the job before the simulation: refuses to replace finished results
# (also when submitting from a machine without the NFS share), then records what
# was submitted in run.json next to the simulation's own metrics.json. run.json
# arrives base64-encoded: runai CLI v1 splits job arguments on commas, which
# broke the raw JSON into several arguments.
GUARD_SCRIPT = (
    'out=$1; overwrite=$2; info=$3; shift 3; '
    'if [ "$overwrite" != 1 ] && [ -e "$out/metrics.json" ]; then '
    'echo "results already exist in $out; resubmit with --overwrite to replace them" >&2; exit 1; fi; '
    'mkdir -p "$out" && printf "%s" "$info" | base64 -d > "$out/run.json" && exec "$@"'
)


def job_name(user: str, run_name: str, seed: int) -> str:
    # Job names allow only lowercase letters, digits and '-', at most 63 characters.
    name = re.sub(r"[^a-z0-9-]", "-", f"{user}-{run_name}-s{seed}".lower())
    if len(name) > 63:
        name = f"{name[:54].rstrip('-')}-{hashlib.sha1(name.encode()).hexdigest()[:8]}"
    return name


def output_dir(paths: Paths, run_name: str, seed: int) -> str:
    return f"{paths.results_root}/{run_name}/seed{seed}"


def build_command(
    settings: dict[str, str], paths: Paths, dataset: Dataset, setup: str, seed: int, resources: Resources,
    tag: str | None = None, overwrite: bool = False,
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
    run_name = dataset.run_name(setup, tag)
    out = output_dir(paths, run_name, seed)
    info = {
        "name": run_name, "dataset": dataset.name, "setup": setup, "tag": tag, "seed": seed,
        "max_events": dataset.max_events, "metrics_window": dataset.metrics_window,
        "advertisement_size": dataset.advertisement_size,
        "submitted_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    command = [
        "runai", "submit", "--name", job_name(user, run_name, seed), "-p", settings["RCP_PROJECT"],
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
        "--", "bash", "-c", GUARD_SCRIPT, "guard", out, "1" if overwrite else "0",
        base64.b64encode((json.dumps(info) + "\n").encode()).decode(),
        paths.python, "experiments/run_simulation.py",
        *dataset.arguments,
        *COMMON_SIMULATION_ARGUMENTS,
        "--output-dir", out,
        "--max-events", str(dataset.max_events),
        "--metrics-window", str(dataset.metrics_window),
        "--advertisement-size", str(dataset.advertisement_size),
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
    advertisement_size: int | None = None,
    tag: str | None = None,
    overwrite: bool = False,
    resources: Resources | None = None,
    repo_dir: str | None = None,
    dry_run: bool = False,
) -> list[list[str]]:
    """Submit one job per setup and seed; returns the commands. ``setups=None`` means all.

    Results go to ZeroRAG-data/results/<run name>/seed<N>/; ``tag`` is appended to
    the run name to tell variants apart. An ``advertisement_size`` other than the
    dataset's default adds ``_adv<N>`` to the run name. Existing results are never
    replaced unless ``overwrite`` is set.
    """

    if dataset_name not in DATASETS:
        raise SystemExit(f"unknown dataset '{dataset_name}' (expected {', '.join(DATASETS)})")
    if tag is not None and not TAG_PATTERN.fullmatch(tag):
        raise SystemExit(f"tag '{tag}' may only hold lowercase letters, digits, '_' and '-'")
    if advertisement_size is not None and advertisement_size < 0:
        raise SystemExit("advertisement size must be >= 0 (0 = no advertisements)")
    settings = load_settings()
    paths = Paths.for_user(settings["RCP_USER"], repo_dir or settings.get("REPO_DIR"))
    options = Options(
        max_events=max_events, trace_seed=trace_seed, aggregate_peers=aggregate_peers,
        advertisement_size=advertisement_size,
    )
    dataset = DATASETS[dataset_name](paths, options)
    dataset.metrics_window = metrics_window
    # Changes the results, so it goes in the run name, unlike the dataset's default.
    if advertisement_size is not None and advertisement_size != dataset.advertisement_size:
        dataset.advertisement_size = advertisement_size
        dataset.name_suffix += f"_adv{advertisement_size}"

    if not setups or setups == ["all"]:
        setups = list(dataset.setups)
    unknown = [setup for setup in setups if setup not in dataset.setups]
    if unknown:
        raise SystemExit(f"unknown setup {', '.join(unknown)} for {dataset_name} (expected {', '.join(dataset.setups)})")
    # Checked only where the NFS share is mounted; elsewhere the job itself fails.
    if not dry_run and dataset.required_file and Path(paths.nfs_home).is_dir() and not Path(dataset.required_file).exists():
        raise SystemExit(f"missing {dataset.required_file}: generate {dataset_name} first ({dataset.description})")
    # The job checks again; checking here first avoids submitting half a batch.
    if not dry_run and not overwrite and Path(paths.nfs_home).is_dir():
        existing = [
            directory for setup in setups for seed in seeds
            if (directory := Path(output_dir(paths, dataset.run_name(setup, tag), seed))).joinpath("metrics.json").exists()
        ]
        if existing:
            raise SystemExit(
                "results already exist (pass --overwrite to replace them, or --tag for a variant):\n  "
                + "\n  ".join(map(str, existing))
            )

    commands = []
    for setup in setups:
        for seed in seeds:
            command = build_command(
                settings, paths, dataset, setup, seed, resources or Resources(), tag=tag, overwrite=overwrite
            )
            commands.append(command)
            if dry_run:
                print(shlex.join(command))
            else:
                print(f"submitting {command[3]}", flush=True)
                # Captured and reprinted so the output also shows in a notebook cell.
                result = subprocess.run(
                    command, capture_output=True, text=True,
                    env={**os.environ, "SUPPRESS_DEPRECATION_MESSAGE": "true"},
                )
                output = (result.stdout + result.stderr).strip()
                if result.returncode:
                    raise RuntimeError(
                        f"runai submit failed for {command[3]} (exit code {result.returncode}):\n{output}"
                    )
                print(output, flush=True)
    return commands


def list_datasets() -> None:
    paths = Paths.for_user("<user>")
    for name, build in DATASETS.items():
        dataset = build(paths, Options())
        print(f"{name}\n  {dataset.description}\n  max-events default: {dataset.max_events or 'all'}; "
              f"advertisement size: {dataset.advertisement_size or 'none'}; resources: cpu {dataset.cpu}/{dataset.cpu_limit}, memory {dataset.memory}/{dataset.memory_limit}")
        for setup, arguments in dataset.setups.items():
            print(f"    {dataset.run_name(setup):<32} {' '.join(arguments)}")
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
    parser.add_argument("--advertisement-size", type=int,
                        help="docs each peer advertises to its neighbors; 0 = no advertisements "
                             "(default: the dataset's, see --list); other values add _adv<N> to the run name")
    parser.add_argument("--tag", help="suffix for the run name, e.g. beam16 -> tripclick_exp2_vamana_beam16")
    parser.add_argument("--overwrite", action="store_true", help="replace existing results of the same run and seed")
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
        advertisement_size=args.advertisement_size,
        tag=args.tag,
        overwrite=args.overwrite,
        resources=Resources(args.cpu, args.cpu_limit, args.memory, args.memory_limit),
        repo_dir=args.repo_dir,
        dry_run=args.dry_run,
    )


if __name__ == "__main__":
    main()
