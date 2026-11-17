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
    runs.differences(picked)                     # settings that differ between them
    windows = runs.window_metrics(picked)        # one row per run, seed, and window
    runs.plot_windows(windows, "event_end", "retrieval_recall")
"""

from __future__ import annotations

import difflib
import json
import os
from dataclasses import dataclass
from fnmatch import fnmatchcase
from functools import cached_property
from pathlib import Path
from typing import TYPE_CHECKING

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
# label -> (metrics.json key, decimals)
COLUMNS = {
    "executed": ("executed_queries", 0),
    "recall@1": ("overall_recall", 6),
    "recall@10": ("overall_retrieval_recall", 4),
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
    "default": ["executed", "recall@1", "recall@10", "any hit", "cycles", "req. to 1st", "req. to k", "total cmp", "total hash"],
    "retrieval": ["executed", "recall@1", "recall@10", "any hit", "cycles", "req. to 1st", "req. to k/2", "req. to k", "reached k"],
    "cost": ["local cmp", "neighbor cmp", "memory cmp", "total cmp",
             "memory hash", "start-key hash", "graph hash", "total hash", "graph update cmp"],
    "catapult": ["recall@10", "catapult use", "start-key hit", "start-key in results", "start-key lookups"],
    "buckets": [""],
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


def summary(runs, columns="default", *, raw: bool = False) -> pd.DataFrame:
    """One row per (run, seed) from each run's metrics.json.

    ``runs``: from ``select()``, or a single name/pattern. ``columns``: a preset
    (``default``, ``retrieval``, ``cost``, ``catapult``, ``all``) or a list of
    labels from ``COLUMNS``. ``raw=True`` keeps plain numbers (sortable) instead
    of k/M/B strings. Runs without metrics.json yet are listed and left out.
    """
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
    table = table.round({label: COLUMNS[label][1] for label in labels})
    for label in labels:
        if label in COUNT_COLUMNS and not raw:
            table[label] = table[label].map(format_count)
        elif COLUMNS[label][1] == 0:
            table[label] = table[label].astype("Int64")
    return table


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

    Prints the available metric columns for plotting. Requires each run to have
    ``metrics_windows.jsonl`` in its result directory.
    """
    rows = []
    for run in _as_runs(runs):
        path = run.path / "metrics_windows.jsonl"
        if not path.is_file():
            raise FileNotFoundError(f"no window metrics for {run!r} at {path}")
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


def plot_windows(
    windows: pd.DataFrame,
    x: str,
    y: str,
    *,
    x_range: tuple[float | None, float | None] | None = None,
    y_range: tuple[float | None, float | None] | None = None,
    ax: Axes | None = None,
) -> Axes:
    """Plot a window metric against another, optionally limiting either axis."""
    if windows.empty:
        raise ValueError("no window metrics to plot")
    missing = [column for column in (x, y) if column not in windows.columns]
    if missing:
        raise KeyError(f"unknown window metric {missing}; available columns: {list(windows.columns)}")

    import matplotlib.pyplot as plt

    if ax is None:
        _, ax = plt.subplots()
    for (run_name, seed), series in windows.groupby(["run", "seed"], sort=False):
        series = series.sort_values(x)
        ax.plot(series[x], series[y], label=f"{run_name} / seed {seed}")
    ax.set_xlabel(x.replace("_", " "))
    ax.set_ylabel(y.replace("_", " "))
    if x_range is not None:
        ax.set_xlim(x_range)
    if y_range is not None:
        ax.set_ylim(y_range)
    ax.legend()
    return ax
