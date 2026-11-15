"""Shared loading and plotting helpers for the TripClick results notebooks.

``results_exp1.ipynb`` (routed-query memory) and ``results_exp2.ipynb`` (document
index) both import from here, so a new metric is added once.

Layout of a run: ``<data>/tripclick_2m_<exp>/results/<max_events>/<setup>/seed<N>/``
holding ``metrics.json`` (aggregates + per-window metrics) and ``run_manifest.json``
(config plus end-of-run details: ``routed_query_memory_fill``, ``bucket_usage``).
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from IPython.display import display

DATA_ROOT = Path(__file__).resolve().parents[2] / "ZeroRAG-data" / "data"

# --- Window-metric plot specs: (column, title, ylabel) -----------------------------
VECTOR_SPECS = (
    ("avg_total_vector_comparisons", "Total vector comparisons", "Comparisons/query"),
    ("avg_local_doc_vector_comparisons", "Local document comparisons", "Comparisons/query"),
    ("avg_neighbor_doc_vector_comparisons", "Neighbor document comparisons", "Comparisons/query"),
    ("avg_routed_query_memory_comparisons", "Routed-query memory comparisons", "Comparisons/query"),
)
SEARCH_NETWORK_SPECS = (
    ("avg_cycles", "Search cycles", "Cycles/query"),
    ("avg_requests_until_first_relevant", "Requests until first relevant", "Requests/query"),
    ("avg_requests_until_half_relevant", "Requests until k/2 relevant", "Requests/query"),
    ("avg_requests_until_all_relevant", "Requests until all k relevant", "Requests/query"),
    ("skip_rate", "Skipped-query rate", "Rate"),
)
RECALL_PERFORMANCE_SPECS = (
    ("recall", "Per-query recall", "Recall"),
    ("retrieval_recall", "Document retrieval recall", "Recall@10"),
    ("avg_retrieved_relevant_doc_count", "Retrieved relevant documents", "Documents/query"),
)
HASH_UPDATE_SPECS = (
    ("avg_total_hash_dot_products", "Total hash dot products", "Dot products/query"),
    ("avg_routed_query_memory_hash_dot_products", "Routed-query memory hashing", "Dot products/query"),
    ("avg_start_key_cache_hash_dot_products", "Start-key cache hashing", "Dot products/query"),
    ("avg_document_index_hash_dot_products", "Document index hashing", "Dot products/query"),
    ("avg_graph_update_comparisons", "Graph update comparisons", "Comparisons/query"),
)
USAGE_SPECS = (
    ("local_catapult_usage_rate", "Local catapult usage rate", "Rate"),
    ("start_key_hit_rate", "Start-key hit rate", "Rate"),
    ("start_key_result_rate", "Start keys found in results", "Rate"),
    ("avg_start_key_lookups", "Start-key lookups", "Lookups/query"),
    ("avg_local_graph_searches_used_catapults", "Local searches using catapults", "Searches/query"),
)
# Query-memory cost: comparisons are the linear scan, hash dot products the bucket lookup.
MEMORY_COST_SPECS = (
    ("avg_routed_query_memory_comparisons", "Memory comparisons", "Comparisons/query"),
    ("avg_routed_query_memory_hash_dot_products", "Memory hash dot products", "Dot products/query"),
)

# --- Overall-comparison table columns: label -> (metrics.json key, decimals) ------
COLUMNS = {
    "executed": ("executed_queries", 0),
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
# Counts that get a k/M/B suffix; LSH hashing stays apart from the comparisons.
COUNT_COLUMNS = (
    "local cmp", "neighbor cmp", "memory cmp", "total cmp",
    "memory hash", "start-key hash", "graph hash", "total hash", "graph update cmp",
)


# --- Locating and loading runs ----------------------------------------------------
def results_dir(experiment: str, max_events: str | None = None) -> Path:
    """``experiment`` is "exp1" or "exp2"; ``max_events`` None picks the largest prefix."""
    root = DATA_ROOT / f"tripclick_2m_{experiment}" / "results"
    prefixes = sorted((d.name for d in root.glob("*") if d.is_dir() and d.name.isdigit()), key=int)
    chosen = max_events or (prefixes[-1] if prefixes else None)
    if chosen is None or chosen not in prefixes:
        raise FileNotFoundError(f"No TripClick {experiment} results for {chosen!r}; found {prefixes}")
    return root / chosen


def _read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def load_metrics(directory: Path, setup: str, seed: int) -> dict:
    return _read_json(directory / setup / f"seed{seed}" / "metrics.json")


def load_manifest(directory: Path, setup: str, seed: int) -> dict:
    return _read_json(directory / setup / f"seed{seed}" / "run_manifest.json")


def load_windows(directory: Path, setups, seed: int) -> dict[str, pd.DataFrame]:
    """Per-window metrics of every setup that has some, keyed by setup."""
    loaded = {}
    for setup in setups:
        windows = pd.DataFrame(load_metrics(directory, setup, seed).get("windows", []))
        if windows.empty:
            print(f"Skipping {setup}: no windows under {directory / setup / f'seed{seed}'}")
            continue
        windows["event_midpoint"] = (windows["event_start"] + windows["event_end"]) / 2
        loaded[setup] = windows
    return loaded


# --- Window plots -----------------------------------------------------------------
def plot_metrics(window_data, specs, *, directory: Path, filename: str, title: str, figsize=None):
    """One panel per spec, one line per setup. Setups lacking a column are skipped."""
    if not window_data:
        raise ValueError(f"No loaded setups available for {title!r}")
    figsize = figsize or (5.2 * len(specs), 5)
    fig, axes = plt.subplots(1, len(specs), figsize=figsize, sharex=True, squeeze=False)
    fig.suptitle(title, fontsize=15)
    for axis, (column, panel_title, ylabel) in zip(axes[0], specs):
        for setup, windows in window_data.items():
            if column in windows:  # absent in runs without that mechanism
                axis.plot(windows["event_end"], windows[column], marker="o", label=setup)
        axis.set_title(panel_title)
        axis.set_xlabel("Event index (window end)")
        axis.set_ylabel(ylabel)
        axis.grid(True, alpha=0.3)
        if axis.has_data():
            axis.legend(fontsize="small")
    fig.tight_layout()
    output_path = directory / filename
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    display(fig)
    plt.close(fig)
    print(f"Saved plot to {output_path}")


# --- Overall comparison table -----------------------------------------------------
def format_count(value) -> str:
    if pd.isna(value):
        return "NaN"
    for scale, suffix, digits in ((1e9, "B", 2), (1e6, "M", 2), (1e3, "k", 3)):
        if abs(value) >= scale:
            return f"{value / scale:.{digits}f}".rstrip("0").rstrip(".") + suffix
    return f"{value:.0f}"


def comparison_table(directory: Path, setups, seed: int, columns=None) -> pd.DataFrame:
    """Aggregate values from each setup's metrics.json. ``columns`` filters COLUMNS labels."""
    columns = {label: COLUMNS[label] for label in (columns or COLUMNS)}
    rows = {}
    for setup in setups:
        metrics = load_metrics(directory, setup, seed)
        rows[setup] = {label: metrics.get(key) for label, (key, _) in columns.items()}
    table = pd.DataFrame.from_dict(rows, orient="index", columns=list(columns), dtype=float)
    table = table.round({label: decimals for label, (_, decimals) in columns.items()})
    for label in columns:
        if label in COUNT_COLUMNS:
            table[label] = table[label].map(format_count)
    return table


# --- End-of-run details (run_manifest.json) ---------------------------------------
def memory_fill_table(directory: Path, setups, seed: int) -> pd.DataFrame:
    """Routed-query memory size and insertions at the end of the run, one row per setup.

    ``removed`` is ``inserts - entries``: evictions for the linear memory; for the
    bucket memory also repeats of a pair already cached (kept once).
    """
    rows = {}
    for setup in setups:
        fill = load_manifest(directory, setup, seed).get("routed_query_memory_fill")
        if not fill:
            continue
        rows[setup] = {
            "kind": fill["kind"],
            "peers": fill["peers"],
            "capacity/peer": fill["capacity_per_peer"],
            "entries (total)": fill["entries"]["total"],
            "entries/peer (mean)": fill["entries"]["mean"],
            "entries/peer (min-max)": f"{fill['entries']['min']}-{fill['entries']['max']}",
            "full peers": fill["full_peer_share"],
            "inserts (total)": fill["inserts"]["total"],
            "removed (total)": fill["removed"]["total"],
            "removed/insert": fill["removed"]["total"] / fill["inserts"]["total"],
        }
    table = pd.DataFrame.from_dict(rows, orient="index")
    for column in ("entries (total)", "inserts (total)", "removed (total)"):
        if column in table:
            table[column] = table[column].map(format_count)
    return table.round({"entries/peer (mean)": 1, "full peers": 3, "removed/insert": 3})


def bucket_usage_table(directory: Path, setups, seed: int) -> pd.DataFrame:
    """Network-wide LSH bucket traffic, one row per (setup, structure) that has any."""
    rows = {}
    for setup in setups:
        for kind, stats in load_manifest(directory, setup, seed).get("bucket_usage", {}).items():
            rows[(setup, kind)] = {
                "buckets": stats["num_buckets"],
                "lookups": stats["lookups"]["total"],
                "inserts": stats["inserts"]["total"],
                "final entries": stats["final_sizes"]["total"],
                "top bucket share (lookups)": stats["lookups"]["top_share"],
                "effective buckets (lookups)": stats["lookups"]["effective_buckets"],
                "effective buckets (final sizes)": stats["final_sizes"]["effective_buckets"],
                "buckets used/peer (mean)": stats["per_peer_lookups"]["buckets_used"]["mean"],
            }
    table = pd.DataFrame.from_dict(rows, orient="index")
    if table.empty:
        return table
    table.index = pd.MultiIndex.from_tuples(table.index, names=["setup", "structure"])
    for column in ("lookups", "inserts", "final entries"):
        table[column] = table[column].map(format_count)
    return table.round(3)


def plot_bucket_usage(directory: Path, setups, seed: int, *, kind: str, filename: str, title: str):
    """Per-bucket traffic and how its spread evolved, for one bucketed structure.

    Left: lookups and final entries per bucket (bucket i is the same region of query
    space on every peer). Middle/right: share of the busiest bucket and effective
    number of buckets per metrics window, 1/top_share <= effective <= buckets.
    """
    usage = {}
    for setup in setups:
        stats = load_manifest(directory, setup, seed).get("bucket_usage", {}).get(kind)
        if stats:
            usage[setup] = stats
    if not usage:
        print(f"No bucket usage for {kind!r} in any of {list(setups)}")
        return
    fig, axes = plt.subplots(1, 4, figsize=(24, 5))
    fig.suptitle(title, fontsize=15)
    for setup, stats in usage.items():
        buckets = np.arange(stats["num_buckets"])
        for axis, block, label in (
            (axes[0], "lookups", "Lookups per bucket"),
            (axes[1], "final_sizes", "Final entries per bucket"),
        ):
            axis.plot(buckets, stats[block]["per_bucket"], marker="o", label=setup)
            axis.set_title(label)
            axis.set_xlabel("LSH bucket")
            axis.set_ylabel("Count (summed over peers)")
        windows = pd.DataFrame(stats["windows"])
        if not windows.empty:
            axes[2].plot(windows["events_seen"], windows["top_share"], marker="o", label=setup)
            axes[3].plot(windows["events_seen"], windows["effective_buckets"], marker="o", label=setup)
    axes[2].set_title("Busiest bucket's share of window lookups")
    axes[3].set_title("Effective buckets per window")
    for axis in axes[2:]:
        axis.set_xlabel("Event index")
    for axis in axes:
        axis.grid(True, alpha=0.3)
        axis.legend(fontsize="small")
    fig.tight_layout()
    output_path = directory / filename
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    display(fig)
    plt.close(fig)
    print(f"Saved plot to {output_path}")
