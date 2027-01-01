"""Find, inspect, and compare simulation runs (used by results.ipynb).

Every run lives in ``ZeroRAG-data/results/<run name>/seed<N>/``, named by
``runai/submit.py`` as ``<dataset>_<setup>[_e<max events>][_<tag>]``, e.g.
``tripclick_exp2_vamana``. A run folder holds the simulation's ``metrics.json``
and ``run_manifest.json`` plus ``run.json`` (what was submitted).

    import runs
    runs.catalog()                               # every run name and its seeds
    picked = runs.select("tripclick_exp2_*")     # names or wildcards
    runs.summary(picked)                         # one row per run and seed
    runs.summary(picked, "cost")                 # a column preset, or a list of labels
    runs.summary(picked, mean_seeds=True)         # one mean row per run
    runs.summary(picked, "buckets")              # one row per run, seed, and bucketed structure
    arrays = runs.summary_arrays(picked, ["recall@10", "cycles"])
    runs.differences(picked)                     # settings that differ between them
    windows = runs.window_metrics(picked)        # one row per run, seed, and window
    series = runs.window_arrays(picked, "event_end", "retrieval_recall")
    runs.plot_windows(windows, "event_end", "retrieval_recall", mean_seeds=True)
    runs.topic_summary(hot_runs, "non_focus_topic")
    other_queries = runs.topic_window_metrics(hot_runs, "non_focus_topic")
"""

from __future__ import annotations

import csv
import difflib
import gzip
import json
import os
from dataclasses import dataclass
from fnmatch import fnmatchcase
from functools import cached_property
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

if TYPE_CHECKING:
    from matplotlib.axes import Axes


def default_results_root() -> Path:
    if os.environ.get("ZERORAG_RESULTS_ROOT"):
        return Path(os.environ["ZERORAG_RESULTS_ROOT"])
    if os.environ.get("ZERORAG_SCRATCH_ROOT"):  # set in the dev image
        return Path(os.environ["ZERORAG_SCRATCH_ROOT"]) / "results"
    # <home>/CatapultxZeroRagSemesterProj/src/runs.py -> <home>/ZeroRAG-data/results
    return Path(__file__).resolve().parents[2] / "ZeroRAG-data" / "results"


RESULTS_ROOT = default_results_root()


# --- Runs --------------------------------------------------------------------------
def _read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


@dataclass(frozen=True)
class Run:
    name: str
    seed: int
    path: Path

    @cached_property
    def metrics(self) -> dict:
        return _read_json(self.path / "metrics.json")

    @cached_property
    def manifest(self) -> dict:
        return _read_json(self.path / "run_manifest.json")

    @cached_property
    def info(self) -> dict:
        return _read_json(self.path / "run.json")

    @property
    def finished(self) -> bool:
        return (self.path / "metrics.json").exists()

    def __repr__(self) -> str:
        return f"{self.name}/seed{self.seed}" + ("" if self.finished else " (no metrics yet)")


def all_runs(root: Path | None = None) -> list[Run]:
    root = Path(root or RESULTS_ROOT)
    if not root.is_dir():
        raise FileNotFoundError(f"no results folder at {root} (set ZERORAG_RESULTS_ROOT to another one)")
    found = []
    for seed_dir in root.glob("*/seed*"):
        seed = seed_dir.name.removeprefix("seed")
        if seed.isdigit() and seed_dir.is_dir():
            found.append(Run(seed_dir.parent.name, int(seed), seed_dir))
    return sorted(found, key=lambda run: (run.name, run.seed))


def select(*patterns: str, seeds=None, root: Path | None = None) -> list[Run]:
    """Runs whose name matches any pattern (exact names or ``*``/``?`` wildcards).

    ``seeds`` keeps only those seeds. A pattern that matches nothing is an error,
    with the closest names as hints, so a typo does not silently drop a run.
    """
    if not patterns:
        raise ValueError('give at least one run name or pattern, e.g. select("tripclick_exp2_*")')
    available = all_runs(root)
    names = sorted({run.name for run in available})
    picked, missing = [], []
    for pattern in patterns:
        matches = [run for run in available if fnmatchcase(run.name, pattern)]
        if seeds is not None:
            matches = [run for run in matches if run.seed in set(seeds)]
        if not matches:
            missing.append(pattern)
        picked += [run for run in matches if run not in picked]
    if missing:
        hints = {p: difflib.get_close_matches(p.replace("*", ""), names, n=3, cutoff=0.4) for p in missing}
        raise LookupError("no runs match " + "; ".join(
            f"{p!r}" + (f" (did you mean {', '.join(h)}?)" if h else "") for p, h in hints.items()
        ))
    return picked


def _as_runs(runs) -> list[Run]:
    if isinstance(runs, str):
        return select(runs)
    return list(runs)


def catalog(pattern: str = "*", root: Path | None = None) -> pd.DataFrame:
    """One row per run name: what it is, its seeds, and whether they finished."""
    rows = {}
    for run in all_runs(root):
        if not fnmatchcase(run.name, pattern):
            continue
        row = rows.setdefault(run.name, {
            "dataset": run.info.get("dataset", ""), "setup": run.info.get("setup", ""),
            "tag": run.info.get("tag") or "", "max events": "", "seeds": [], "finished": 0, "last finished": "",
        })
        row["seeds"].append(run.seed)
        if run.finished:
            row["finished"] += 1
            row["max events"] = str(run.manifest.get("max_events") or "all")
            row["last finished"] = max(row["last finished"], str(run.manifest.get("finished_at", ""))[:16])
    table = pd.DataFrame.from_dict(rows, orient="index")
    if table.empty:
        return table
    table["finished"] = [f"{done}/{len(seeds)}" for done, seeds in zip(table["finished"], table["seeds"])]
    table["seeds"] = table["seeds"].map(lambda seeds: ", ".join(map(str, seeds)))
    table.index.name = "run"
    return table


# --- Summary table -----------------------------------------------------------------
# label -> (metrics.json key, decimals). The start-key, graph and catapult labels only
# exist in runs made before the remote-catapult code was removed; newer runs show blanks.
COLUMNS = {
    "executed": ("executed_queries", 0),
    "recall@1": ("overall_recall", 6),
    "recall@k": ("overall_retrieval_recall", 4),
    "any hit": ("overall_recall", 3),
    "cycles": ("overall_avg_cycles", 2),
    "req. to 1st": ("overall_avg_requests_until_first_relevant", 2),
    "req. to k/2": ("overall_avg_requests_until_half_relevant", 2),
    "req. to k": ("overall_avg_requests_until_all_relevant", 2),
    "reached k": ("all_relevant_found_count", 0),
    "local cmp": ("overall_avg_local_doc_vector_comparisons", 4),
    "neighbor cmp": ("overall_avg_neighbor_doc_vector_comparisons", 0),
    "memory cmp": ("overall_avg_routed_query_memory_comparisons", 0),
    "total cmp": ("overall_avg_total_vector_comparisons", 0),
    "memory hash": ("overall_avg_routed_query_memory_hash_dot_products", 0),
    "start-key hash": ("overall_avg_start_key_cache_hash_dot_products", 0),
    "graph hash": ("overall_avg_document_index_hash_dot_products", 0),
    "total hash": ("overall_avg_total_hash_dot_products", 0),
    "graph update cmp": ("overall_avg_graph_update_comparisons", 0),
    "catapult use": ("overall_local_catapult_usage_rate", 3),
    "start-key hit": ("overall_start_key_hit_rate", 3),
    "start-key in results": ("overall_start_key_result_rate", 3),
    "start-key lookups": ("overall_avg_start_key_lookups", 1),
}
PRESETS = {
    "default": ["recall@1", "recall@k", "any hit", "cycles", "req. to 1st", "req. to k", "total cmp", "total hash"],
    "retrieval": ["recall@1", "recall@k", "any hit", "cycles", "req. to 1st", "req. to k/2", "req. to k", "reached k"],
    "cost": ["local cmp", "neighbor cmp", "memory cmp", "total cmp",
             "memory hash", "start-key hash", "graph hash", "total hash", "graph update cmp"],
    "catapult": ["recall@k", "catapult use", "start-key hit", "start-key in results", "start-key lookups"],
    "buckets": [],
    "all": list(COLUMNS),
}
# Per-query operation counts, shown with a k/M/B suffix unless raw=True.
COUNT_COLUMNS = set(PRESETS["cost"])


def format_count(value) -> str:
    if pd.isna(value):
        return ""
    for scale, suffix, digits in ((1e9, "B", 2), (1e6, "M", 2), (1e3, "k", 3)):
        if abs(value) >= scale:
            return f"{value / scale:.{digits}f}".rstrip("0").rstrip(".") + suffix
    return f"{value:.0f}"


def summary(
    runs, columns="default", *, raw: bool = False, mean_seeds: bool = False
) -> pd.DataFrame:
    """Summarize metrics, normally one row per (run, seed).

    ``runs``: from ``select()``, or a single name/pattern. ``columns``: a preset
    (``default``, ``retrieval``, ``cost``, ``catapult``, ``buckets``, ``all``)
    or a list of labels from ``COLUMNS``. ``buckets`` returns one row per
    (run, seed, bucketed structure) from ``run_manifest.json``. With
    ``mean_seeds=True``, metrics are averaged across finished seeds, returning
    one row per run (or per run and structure for buckets). ``raw=True`` keeps
    plain numbers (sortable) instead of k/M/B strings. Runs without metrics.json
    yet are listed and left out for metric presets.
    """
    if columns == "buckets":
        table = bucket_summary(runs)
        if mean_seeds and not table.empty:
            table = table.groupby(level=["run", "structure"], sort=False).mean()
        return table
    if isinstance(columns, str) and columns not in PRESETS:
        raise KeyError(f"unknown preset {columns!r}; presets: {list(PRESETS)}")
    labels = PRESETS[columns] if isinstance(columns, str) else list(columns)
    unknown = [label for label in labels if label not in COLUMNS]
    if unknown:
        raise KeyError(f"unknown column {unknown}; presets: {list(PRESETS)}; labels: {list(COLUMNS)}")
    rows, unfinished = {}, []
    for run in _as_runs(runs):
        if not run.finished:
            unfinished.append(repr(run))
            continue
        rows[(run.name, run.seed)] = {label: run.metrics.get(COLUMNS[label][0]) for label in labels}
    if unfinished:
        print("no metrics.json yet (running or failed):", ", ".join(unfinished))
    table = pd.DataFrame.from_dict(rows, orient="index", columns=labels, dtype=float)
    if table.empty:
        return table
    table.index = pd.MultiIndex.from_tuples(table.index, names=["run", "seed"])
    if mean_seeds:
        table = table.groupby(level="run", sort=False).mean()
    decimals = {
        label: max(COLUMNS[label][1], 2) if mean_seeds else COLUMNS[label][1]
        for label in labels
    }
    table = table.round(decimals)
    for label in labels:
        if label in COUNT_COLUMNS and not raw:
            table[label] = table[label].map(format_count)
        elif COLUMNS[label][1] == 0 and not mean_seeds:
            table[label] = table[label].astype("Int64")
    return table


def bucket_summary(runs) -> pd.DataFrame:
    """Summarize bucket traffic from each run manifest, one row per structure.

    The index is ``(run, seed, structure)``. Shares range from 0 to 1;
    effective buckets describes the traffic spread as an equivalent number of
    equally used buckets.
    """
    columns = [
        "num buckets",
        "lookup total",
        "lookup buckets used",
        "lookup top share",
        "lookup effective buckets",
        "insert total",
        "insert buckets used",
        "insert top share",
        "insert effective buckets",
        "final size total",
        "final size buckets used",
        "final size top share",
        "final size effective buckets",
        "peers with lookups",
        "per-peer mean top share",
        "per-peer mean effective buckets",
        "per-peer mean buckets used",
    ]
    rows = []
    for run in _as_runs(runs):
        usage = run.manifest.get("bucket_usage") or {}
        if not isinstance(usage, dict):
            raise ValueError(f"expected bucket_usage object in {run.path / 'run_manifest.json'}")
        for structure, data in usage.items():
            if not isinstance(data, dict):
                raise ValueError(
                    f"expected bucket usage object for {structure!r} in "
                    f"{run.path / 'run_manifest.json'}"
                )
            row = {
                "run": run.name,
                "seed": run.seed,
                "structure": structure,
                "num buckets": data.get("num_buckets"),
            }
            for block_name, prefix in (
                ("lookups", "lookup"),
                ("inserts", "insert"),
                ("final_sizes", "final size"),
            ):
                block = data.get(block_name) or {}
                if not isinstance(block, dict):
                    raise ValueError(
                        f"expected {block_name} bucket summary for {structure!r} in "
                        f"{run.path / 'run_manifest.json'}"
                    )
                for source_key, label_suffix in (
                    ("total", "total"),
                    ("buckets_used", "buckets used"),
                    ("top_share", "top share"),
                    ("effective_buckets", "effective buckets"),
                ):
                    row[f"{prefix} {label_suffix}"] = block.get(source_key)
            per_peer = data.get("per_peer_lookups") or {}
            if not isinstance(per_peer, dict):
                raise ValueError(
                    f"expected per_peer_lookups bucket summary for {structure!r} in "
                    f"{run.path / 'run_manifest.json'}"
                )
            row.update({
                "peers with lookups": per_peer.get("peers"),
                "per-peer mean top share": (per_peer.get("top_share") or {}).get("mean"),
                "per-peer mean effective buckets": (
                    per_peer.get("effective_buckets") or {}
                ).get("mean"),
                "per-peer mean buckets used": (per_peer.get("buckets_used") or {}).get("mean"),
            })
            rows.append(row)
    if not rows:
        return pd.DataFrame(columns=columns, index=pd.MultiIndex.from_arrays(
            [[], [], []], names=["run", "seed", "structure"]
        ))
    table = pd.DataFrame(rows).set_index(["run", "seed", "structure"])
    return table[columns]


def summary_arrays(
    runs, columns="default", *, mean_seeds: bool = False
) -> dict[str, np.ndarray]:
    """Return one NumPy array per summary metric, in ``summary`` row order.

    By default, arrays include one value per finished (run, seed). With
    ``mean_seeds=True``, they include one value per run. Missing metric values
    are represented by ``numpy.nan``. ``columns`` accepts the same presets and
    labels as ``summary``.
    """
    table = summary(runs, columns, raw=True, mean_seeds=mean_seeds)
    return {
        label: table[label].to_numpy(dtype=float, na_value=np.nan)
        for label in table.columns
    }


# Manifest entries that differ for every run and say nothing about its settings.
_NOT_SETTINGS = {
    "run_id", "started_at", "finished_at", "output_dir", "query_log_path", "window_log_path",
    "experiments_registry_path", "summary", "seeded_stats", "cleanup_after_startup",
    "routed_query_memory_fill", "bucket_usage", "random_seed",
}


def differences(runs) -> pd.DataFrame:
    """Settings (from run_manifest.json) that are not the same for all the given runs."""
    settings = {}
    for run in _as_runs(runs):
        if run.manifest:
            settings[(run.name, run.seed)] = {
                key: json.dumps(value, sort_keys=True) if isinstance(value, (dict, list)) else value
                for key, value in run.manifest.items() if key not in _NOT_SETTINGS
            }
    table = pd.DataFrame.from_dict(settings, orient="index")
    if table.empty:
        return table
    table.index = pd.MultiIndex.from_tuples(table.index, names=["run", "seed"])
    varying = [col for col in table if table[col].astype(str).nunique(dropna=False) > 1]
    return table[varying]


# --- Window metrics ----------------------------------------------------------------
def window_metrics(runs) -> pd.DataFrame:
    """Load per-window metrics for each selected run and seed.

    Reads ``metrics_windows.jsonl`` when available, otherwise uses the
    ``windows`` array in ``metrics.json``. Prints available metric columns.
    """
    rows = []
    for run in _as_runs(runs):
        path = run.path / "metrics_windows.jsonl"
        if not path.is_file():
            metrics_path = run.path / "metrics.json"
            windows = run.metrics.get("windows")
            if not isinstance(windows, list):
                raise FileNotFoundError(
                    f"no window metrics for {run!r}: expected {path} or a "
                    f"'windows' array in {metrics_path}"
                )
            for index, record in enumerate(windows, start=1):
                if not isinstance(record, dict):
                    raise ValueError(
                        f"expected a JSON object at {metrics_path}:windows[{index - 1}]"
                    )
                rows.append({**record, "run": run.name, "seed": run.seed})
            continue
        with path.open(encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, start=1):
                if not line.strip():
                    continue
                try:
                    record = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(f"invalid JSON at {path}:{line_number}") from exc
                if not isinstance(record, dict):
                    raise ValueError(f"expected a JSON object at {path}:{line_number}")
                rows.append({**record, "run": run.name, "seed": run.seed})
    windows = pd.DataFrame(rows)
    if not windows.empty:
        axes = [column for column in windows.columns if column not in {"run", "seed", "skipped_by_reason"}]
        print("Available window axes:", ", ".join(axes))
    return windows


def topic_summary(runs, group: str = "non_focus_topic") -> pd.DataFrame:
    """Load the recorded aggregate summary for a hot-topic query group."""
    if group not in {"focus_topic", "non_focus_topic"}:
        raise ValueError(f"group must be 'focus_topic' or 'non_focus_topic', got {group!r}")

    rows = []
    for run in _as_runs(runs):
        path = run.path / "topic_metrics.json"
        payload = _read_json(path)
        metrics = payload.get(group)
        if not isinstance(metrics, dict):
            raise FileNotFoundError(f"no {group!r} topic metrics in {path}")
        rows.append({"run": run.name, "seed": run.seed, **metrics})
    if not rows:
        return pd.DataFrame()
    return pd.DataFrame(rows).set_index(["run", "seed"])


def topic_window_metrics(runs, group: str = "non_focus_topic") -> pd.DataFrame:
    """Recompute query-level window metrics for a topic-metadata group.

    Requires a full ``query_log.jsonl`` and topic metadata from the run
    manifest. Window rows contain only windows with executed queries.
    """
    group_flags = {
        "focus_topic": True,
        "non_focus_topic": False,
    }
    if group not in group_flags:
        raise ValueError(f"group must be one of {list(group_flags)}, got {group!r}")

    metric_fields = {
        "avg_cycles": "cycles_used",
        "avg_routed_query_memory_comparisons": "routed_query_memory_comparisons",
        "avg_routed_query_memory_hash_dot_products": "routed_query_memory_hash_dot_products",
        "avg_total_vector_comparisons": "total_vector_comparisons",
    }
    rows = []

    for run in _as_runs(runs):
        topic_metrics_path = run.path / "topic_metrics.json"
        topic_metrics = _read_json(topic_metrics_path)
        if group not in topic_metrics:
            raise FileNotFoundError(
                f"no {group!r} topic metrics in {topic_metrics_path}"
            )

        query_log_path = Path(run.metrics.get("query_log_path") or run.path / "query_log.jsonl")
        if not query_log_path.is_file():
            query_log_path = run.path / "query_log.jsonl"
        if run.metrics.get("query_log_mode") != "full" or not query_log_path.is_file():
            raise FileNotFoundError(
                f"{run!r} needs query_log_mode='full' and query_log.jsonl to plot "
                f"{group} windows"
            )

        metadata_value = run.manifest.get("topic_metadata")
        if not metadata_value:
            raise FileNotFoundError(f"no topic_metadata in {run.path / 'run_manifest.json'}")
        metadata_path = Path(metadata_value)
        if not metadata_path.is_file():
            raise FileNotFoundError(f"topic metadata file not found: {metadata_path}")

        topic_id = run.manifest.get("topic_metrics_topic_id")
        open_metadata = gzip.open if metadata_path.suffix == ".gz" else open
        with open_metadata(metadata_path, "rt", newline="", encoding="utf-8") as handle:
            reader = csv.DictReader(handle)
            fields = set(reader.fieldnames or [])
            if "qid" not in fields:
                raise ValueError(f"{metadata_path} must contain a qid column")
            if topic_id is None and "is_drift_topic" not in fields:
                raise ValueError(
                    f"{metadata_path} must contain 'is_drift_topic' when no topic id is set"
                )
            if topic_id is not None and "generated_topic" not in fields:
                raise ValueError(
                    f"{metadata_path} must contain generated_topic when a topic id is set"
                )
            query_flags = {}
            for record in reader:
                query_id = int(record["qid"])
                if topic_id is not None:
                    query_flags[query_id] = int(record["generated_topic"]) == int(topic_id)
                else:
                    value = record["is_drift_topic"].strip().casefold()
                    if value not in {"true", "false", "1", "0", "yes", "no"}:
                        raise ValueError(
                            f"invalid is_drift_topic value {record['is_drift_topic']!r} "
                            f"for qid {query_id} in {metadata_path}"
                        )
                    query_flags[query_id] = value in {"true", "1", "yes"}

        window_size = run.info.get("metrics_window") or run.manifest.get("metrics_window")
        if not isinstance(window_size, int) or window_size <= 0:
            raise ValueError(f"invalid metrics_window for {run!r}: {window_size!r}")

        windows = {}
        with query_log_path.open(encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, start=1):
                if not line.strip():
                    continue
                try:
                    query = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(f"invalid JSON at {query_log_path}:{line_number}") from exc
                if not isinstance(query, dict):
                    raise ValueError(f"expected a JSON object at {query_log_path}:{line_number}")
                query_id = int(query["query_id"])
                if query_id not in query_flags:
                    raise ValueError(
                        f"query id {query_id} is missing from {metadata_path}"
                    )
                if query_flags[query_id] != group_flags[group]:
                    continue

                event_index = int(query["event_index"])
                window_index = event_index // window_size
                window = windows.setdefault(window_index, {
                    "window_index": window_index,
                    "executed_queries": 0,
                    "successes": 0,
                    "available_relevant_doc_count": 0,
                    "retrieved_relevant_doc_count": 0,
                    **{field: 0 for field in metric_fields.values()},
                })
                window["executed_queries"] += 1
                window["successes"] += int(query.get("result") == "+")
                window["available_relevant_doc_count"] += query.get(
                    "available_relevant_doc_count", 0
                )
                window["retrieved_relevant_doc_count"] += query.get(
                    "retrieved_relevant_doc_count", 0
                )
                for field in metric_fields.values():
                    window[field] += query.get(field, 0)

        for window in windows.values():
            executed = window["executed_queries"]
            result = {
                "run": run.name,
                "seed": run.seed,
                "window_index": window["window_index"],
                "executed_queries": executed,
                "recall": window["successes"] / executed,
                "retrieval_recall": (
                    window["retrieved_relevant_doc_count"]
                    / window["available_relevant_doc_count"]
                    if window["available_relevant_doc_count"]
                    else 0.0
                ),
            }
            result.update({
                label: window[field] / executed
                for label, field in metric_fields.items()
            })
            rows.append(result)

    windows = pd.DataFrame(rows)
    if not windows.empty:
        windows = windows.sort_values(["run", "seed", "window_index"], kind="stable").reset_index(drop=True)
    return windows


def window_arrays(
    runs, x: str, y: str
) -> dict[tuple[str, int], tuple[np.ndarray, np.ndarray]]:
    """Return aligned x/y NumPy arrays for each selected run and seed.

    Scalar metrics produce 1-D arrays; array-valued metrics add their per-window
    value shape after the window dimension (for example, ``(windows, ranks)``).
    """
    windows = window_metrics(runs)
    if windows.empty:
        raise ValueError("no window metrics to extract")
    missing = [column for column in (x, y) if column not in windows.columns]
    if missing:
        raise KeyError(f"unknown window metric {missing}; available columns: {list(windows.columns)}")

    arrays = {}
    for (run_name, seed), series in windows.groupby(["run", "seed"], sort=False):
        try:
            x_values = np.asarray(series[x].tolist(), dtype=float)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"window metric {x!r} for {run_name}/seed{seed} must contain "
                "numeric values with consistent shapes"
            ) from exc
        if x_values.ndim == 1:
            series = series.sort_values(x, kind="stable")
        elif "window_index" in series.columns:
            series = series.sort_values("window_index", kind="stable")

        def metric_values(metric: str) -> np.ndarray:
            try:
                return np.asarray(series[metric].tolist(), dtype=float)
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    f"window metric {metric!r} for {run_name}/seed{seed} must "
                    "contain numeric values with consistent shapes"
                ) from exc

        arrays[(run_name, seed)] = (
            metric_values(x),
            metric_values(y),
        )
    return arrays


def plot_windows(
    windows: pd.DataFrame,
    x: str,
    y: str,
    *,
    mean_seeds: bool = False,
    x_label: str | None = None,
    y_label: str | None = None,
    x_range: tuple[float | None, float | None] | None = None,
    y_range: tuple[float | None, float | None] | None = None,
    ax: Axes | None = None,
) -> Axes:
    """Plot window metrics, optionally averaging across seeds for each run.

    With ``mean_seeds=True``, plots one mean curve per run and shades one
    standard deviation across seeds at each x value.
    """
    if windows.empty:
        raise ValueError("no window metrics to plot")
    missing = [column for column in (x, y) if column not in windows.columns]
    if missing:
        raise KeyError(f"unknown window metric {missing}; available columns: {list(windows.columns)}")

    import matplotlib.pyplot as plt

    if ax is None:
        _, ax = plt.subplots()
    if mean_seeds:
        by_seed = windows.groupby(["run", "seed", x], as_index=False, sort=False)[y].mean()
        for run_name, series in by_seed.groupby("run", sort=False):
            stats = series.groupby(x, sort=True)[y].agg(["mean", "std"])
            line, = ax.plot(stats.index, stats["mean"], label=f"{run_name} / mean")
            has_variance = stats["std"].notna()
            if has_variance.any():
                ax.fill_between(
                    stats.index[has_variance],
                    (stats["mean"] - stats["std"])[has_variance],
                    (stats["mean"] + stats["std"])[has_variance],
                    color=line.get_color(),
                    alpha=0.2,
                )
    else:
        for (run_name, seed), series in windows.groupby(["run", "seed"], sort=False):
            series = series.sort_values(x)
            ax.plot(series[x], series[y], label=f"{run_name} / seed {seed}")

    if x_label is not None:
        ax.set_xlabel(x_label)
    else:
        ax.set_xlabel(x.replace("_", " "))
    if y_label is not None:
        ax.set_ylabel(y_label)
    else:
        ax.set_ylabel(y.replace("_", " "))

    if x_range is not None:
        ax.set_xlim(x_range)
    if y_range is not None:
        ax.set_ylim(y_range)
    ax.legend()
    return ax
