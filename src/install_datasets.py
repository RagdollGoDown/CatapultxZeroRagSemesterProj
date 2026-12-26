"""Install the datasets used by the ZeroRAG paper benchmarks.

Each step is one ZeroRAG command run through ``ZeroRagAdapter``.  Steps write
under ``$ZERORAG_SCRATCH_ROOT/data``, the same place ZeroRAG's own data-root
resolver looks.  Run steps from a terminal::

    python install_datasets.py amazon-download amazon-precompute amazon-embed
    python install_datasets.py tripclick-variant --source tripclick_2m_exp1_50k \
        --name tripclick_2m_exp1_50k_k30 --relevant-k 30
    python install_datasets.py tripclick-variant --source tripclick_2m_exp1 \
        --name tripclick_2m_exp1_hot_r10 --hot-topic random --hot-holders 10
    python install_datasets.py uniform --like tripclick_2m_exp1 --name uniform_exp1

or from ``install_datasets.ipynb``, which runs each step detached in tmux.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
from pathlib import Path
from typing import Callable

from zerorag_adapter import ZeroRagAdapter, ZeroRagAdapterError


ZERORAG_ROOT = Path(__file__).resolve().parent / "third_party" / "ZeroRAG-System-Simulation-Andre"
AMAZON_CATEGORY = "electronics"
PUBMEDQA_CONFIGS = ("pqa_labeled", "pqa_unlabeled", "pqa_artificial")
# Paper setup (Section 4.1.1): 50k peers, 30 queries per peer, Dirichlet alpha 7e-5
PUBMEDQA_PEERS = 50_000
PUBMEDQA_QUERIES_PER_PEER = 30
PUBMEDQA_ALPHA = 0.00007
# tripclick-variant rebuilds an existing TripClick dataset with some parameters changed.
# Each entry: precompute_tripclick.py option, and its key in tripclick_precompute_summary.json
TRIPCLICK_VARIANT_STEP = "tripclick-variant"
TRIPCLICK_PARAMETERS: tuple[tuple[str, str, type], ...] = (
    ("num-queries", "num_queries", int),
    ("gt-k", "gt_k", int),
    ("relevant-k", "relevant_k", int),
    ("num-topics", "num_topics_requested", int),
    ("kmeans-iters", "kmeans_iters", int),
    ("num-peers", "num_peers", int),
    ("queries-per-peer", "queries_per_peer", int),
    ("concentration", "concentration_T_alpha", float),
    ("topic-choice", "topic_choice", str),
    ("inventory-mode", "inventory_mode", str),
    ("distractors-per-peer", "distractors_per_peer", int),
    ("distractor-rank-start", "distractor_rank_start", int),
    ("distractor-rank-end", "distractor_rank_end", int),
    ("seed", "seed", int),
)
# precompute_tripclick.py defaults, for keys a summary may not record: older summaries
# predate inventory_mode, and each mode records only its own inventory parameters
TRIPCLICK_FALLBACKS: dict[str, object] = {
    "inventory_mode": "targets",
    "distractors_per_peer": 500,
    "distractor_rank_start": 11,
    "distractor_rank_end": 100,
}
# Hot-topic burst (precompute_tripclick.py --hot-topic): off unless --hot-topic is given
# or the source has one, so a variant of a hot dataset keeps its burst; --hot-topic none
# drops it. The source summary records these only when its burst was on.
TRIPCLICK_HOT_PARAMETERS: tuple[tuple[str, str, type], ...] = (
    ("hot-topic", "hot_topic", str),
    ("hot-start-fraction", "hot_start_fraction", float),
    ("hot-end-fraction", "hot_end_fraction", float),
    ("hot-query-fraction", "hot_query_fraction", float),
    ("hot-holders", "hot_holders", int),
    ("hot-max-docs", "hot_max_docs", int),
)
GROUND_TRUTH_FILES = ("gt_meta.json", "gt_ids.npy", "gt_scores.npy")
# uniform builds a uniformly random dataset (precompute_uniform.py) sized like a
# TripClick one. Each entry: precompute_uniform.py option, and how to read it
# from that dataset's tripclick_precompute_summary.json
UNIFORM_STEP = "uniform"
UNIFORM_SIZES: tuple[tuple[str, Callable[[dict], int]], ...] = (
    ("num-peers", lambda summary: summary["parameters"]["num_peers"]),
    ("queries-per-peer", lambda summary: summary["parameters"]["queries_per_peer"]),
    ("docs-per-peer", lambda summary: round(summary["docs_per_peer"]["mean"])),
    ("gt-k", lambda summary: summary["parameters"]["gt_k"]),
    ("relevant-k", lambda summary: summary["parameters"]["relevant_k"]),
    ("seed", lambda summary: summary["parameters"]["seed"]),
)
UNIFORM_REQUIRED_WITHOUT_LIKE = ("num-peers", "queries-per-peer", "docs-per-peer")


def data_root() -> Path:
    scratch_root = os.environ.get("ZERORAG_SCRATCH_ROOT")
    if not scratch_root:
        raise ZeroRagAdapterError(
            "ZERORAG_SCRATCH_ROOT is not set; point it at the persistent data volume"
        )
    return Path(scratch_root) / "data"


def amazon_dir() -> Path:
    return data_root() / "amazon" / AMAZON_CATEGORY


def pubmedqa_hf_root() -> Path:
    return data_root() / "pubmedqa_rag" / "hf"


def pubmedqa_full_dir() -> Path:
    return data_root() / "pubmedqa_rag" / "full_retrieval"


def pubmedqa_dataset_dir() -> Path:
    # Same naming scheme as ZeroRAG's pubmedqa_expanded_all_mesh_alpha0p00007_q30
    return data_root() / "pubmedqa_original_all_mesh_alpha0p00007_q30" / "pubmedqa"


def aol_dir() -> Path:
    return data_root() / "aol"


def amazon_download(zerorag: ZeroRagAdapter) -> None:
    zerorag.download_amazon(category=AMAZON_CATEGORY, output_dir=amazon_dir())


def amazon_precompute(zerorag: ZeroRagAdapter) -> None:
    zerorag.precompute_amazon(category=AMAZON_CATEGORY, data_dir=amazon_dir())


def amazon_embed(zerorag: ZeroRagAdapter) -> None:
    # Amazon embeds every product in doc_metadata.csv.gz, so no searchable filter
    zerorag.compute_embeddings(
        dataset="amazon",
        amazon_category=AMAZON_CATEGORY,
        searchable_only=False,
        batch_size=256,
    )


def pubmedqa_download(zerorag: ZeroRagAdapter) -> None:
    # No ZeroRAG script downloads PubMedQA; its scripts expect save_to_disk output
    from datasets import load_dataset

    for config in PUBMEDQA_CONFIGS:
        target = pubmedqa_hf_root() / config
        if target.is_dir():
            print(f"Using cached {target}", flush=True)
            continue
        dataset = load_dataset("qiaojin/PubMedQA", config, split="train")
        dataset.save_to_disk(str(target))
        print(f"Saved {len(dataset):,} rows to {target}", flush=True)


def pubmedqa_embed(zerorag: ZeroRagAdapter) -> None:
    zerorag.pubmedqa_full_retrieval(hf_root=pubmedqa_hf_root(), output_dir=pubmedqa_full_dir())


def pubmedqa_precompute(zerorag: ZeroRagAdapter) -> None:
    zerorag.precompute_pubmedqa_original_all_mesh(
        hf_root=pubmedqa_hf_root(),
        source_full_dir=pubmedqa_full_dir(),
        output_dir=pubmedqa_dataset_dir(),
        peers=PUBMEDQA_PEERS,
        queries_per_peer=PUBMEDQA_QUERIES_PER_PEER,
        alpha=PUBMEDQA_ALPHA,
    )


def aol_download(zerorag: ZeroRagAdapter) -> None:
    zerorag.download_aol(output_dir=aol_dir())


def aol_searchable(zerorag: ZeroRagAdapter) -> None:
    zerorag.precompute_aol(
        data_dir=aol_dir(),
        json_summary_path=aol_dir() / "chronological_searchable_queries_summary.json",
    )


def tripclick_variant(zerorag: ZeroRagAdapter, options: argparse.Namespace) -> None:
    """Rerun precompute_tripclick.py with the source's recorded parameters, minus the overrides."""

    if not options.source or not options.name:
        raise ZeroRagAdapterError(f"{TRIPCLICK_VARIANT_STEP} needs --source and --name")
    if options.name == options.source:
        raise ZeroRagAdapterError("--name must differ from --source, or the source would be overwritten")
    source_dir, output_dir = data_root() / options.source, data_root() / options.name
    summary_path = source_dir / "tripclick_precompute_summary.json"
    if not summary_path.is_file():
        raise ZeroRagAdapterError(f"{summary_path} not found; is {options.source} a TripClick dataset?")
    source = json.loads(summary_path.read_text(encoding="utf-8"))["parameters"]
    if "distractors_per_peer" not in source and "docs_per_peer" in source:
        source = {**source, "distractors_per_peer": source["docs_per_peer"]}

    original = {
        flag: source[key] if key in source else TRIPCLICK_FALLBACKS[key] for flag, key, _ in TRIPCLICK_PARAMETERS
    }
    values = dict(original)
    for flag in original:
        override = getattr(options, flag.replace("-", "_"))
        if override is not None:
            values[flag] = override
    # Distractors must rank below the relevant docs; unless set, start just past relevant_k
    if options.distractor_rank_start is None:
        values["distractor-rank-start"] = max(values["distractor-rank-start"], values["relevant-k"] + 1)
    hot_original = {flag: source[key] for flag, key, _ in TRIPCLICK_HOT_PARAMETERS if key in source}
    hot_values = dict(hot_original)
    for flag, _, _ in TRIPCLICK_HOT_PARAMETERS:
        override = getattr(options, flag.replace("-", "_"))
        if override is not None:
            hot_values[flag] = override
    if str(hot_values.get("hot-topic", "none")).lower() == "none":
        given = [flag for flag, _, _ in TRIPCLICK_HOT_PARAMETERS[1:] if getattr(options, flag.replace("-", "_")) is not None]
        if given:
            raise ZeroRagAdapterError(f"--{', --'.join(given)} need --hot-topic random (or a topic id)")
        hot_values = {}
    changed = {flag: value for flag, value in values.items() if value != original[flag]}
    changed.update({flag: value for flag, value in hot_values.items() if hot_original.get(flag) != value})
    changed.update({flag: "off" for flag in hot_original.keys() - hot_values.keys()})
    print(f"{options.source} -> {options.name}, changed: {changed or 'nothing'}", flush=True)

    # The ground-truth cache key is the query/doc sources, num_queries and gt_k, so
    # when those match, the source's exact top-gt_k is reused instead of recomputed
    same_ground_truth = values["gt-k"] == original["gt-k"] and values["num-queries"] == original["num-queries"]
    source_gt, target_gt = source_dir / "ground_truth", output_dir / "ground_truth"
    if (
        same_ground_truth
        and not (target_gt / "gt_meta.json").is_file()
        and all((source_gt / name).is_file() for name in GROUND_TRUTH_FILES)
    ):
        target_gt.mkdir(parents=True, exist_ok=True)
        for name in GROUND_TRUTH_FILES:
            print(f"Copying {source_gt / name}", flush=True)
            shutil.copy2(source_gt / name, target_gt / name)

    arguments = [
        "--query-source", source["query_source"]["path"],
        "--doc-source", source["doc_source"]["path"],
        "--doc-limit", str(source["doc_count"]),
        "--output-dir", str(output_dir),
    ]
    for flag, value in {**values, **hot_values}.items():
        arguments += [f"--{flag}", str(value)]
    zerorag.run_script("precompute_tripclick.py", arguments)


def uniform(zerorag: ZeroRagAdapter, options: argparse.Namespace) -> None:
    """Run precompute_uniform.py with --like's sizes, minus the overrides."""

    if not options.name:
        raise ZeroRagAdapterError(f"{UNIFORM_STEP} needs --name")
    output_dir = data_root() / options.name
    values: dict[str, int] = {}
    if options.like:
        summary_path = data_root() / options.like / "tripclick_precompute_summary.json"
        if not summary_path.is_file():
            raise ZeroRagAdapterError(f"{summary_path} not found; is {options.like} a TripClick dataset?")
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        values = {flag: read(summary) for flag, read in UNIFORM_SIZES}
    for flag in (*(flag for flag, _ in UNIFORM_SIZES), "dim"):
        override = getattr(options, flag.replace("-", "_"))
        if override is not None:
            values[flag] = override
    missing = [flag for flag in UNIFORM_REQUIRED_WITHOUT_LIKE if flag not in values]
    if missing:
        raise ZeroRagAdapterError(
            f"{UNIFORM_STEP} needs --like, or {', '.join('--' + flag for flag in missing)}"
        )

    dim = values.get("dim", 768)
    peers = values["num-peers"]
    docs, queries = peers * values["docs-per-peer"], peers * values["queries-per-peer"]
    print(
        f"{options.like or 'given sizes'} -> {options.name}: {docs:,} documents and {queries:,} queries "
        f"({peers:,} peers), dim {dim}, about {(docs + queries) * dim * 4 / 1e9:.1f} GB of vectors in memory",
        flush=True,
    )
    arguments = ["--output-dir", str(output_dir)]
    for flag, value in values.items():
        arguments += [f"--{flag}", str(value)]
    zerorag.run_script("precompute_uniform.py", arguments)


# Steps that take options besides the step name
OPTION_STEPS: dict[str, Callable[[ZeroRagAdapter, argparse.Namespace], None]] = {
    TRIPCLICK_VARIANT_STEP: tripclick_variant,
    UNIFORM_STEP: uniform,
}


STEPS: dict[str, Callable[[ZeroRagAdapter], None]] = {
    "amazon-download": amazon_download,
    "amazon-precompute": amazon_precompute,
    "amazon-embed": amazon_embed,
    "pubmedqa-download": pubmedqa_download,
    "pubmedqa-embed": pubmedqa_embed,
    "pubmedqa-precompute": pubmedqa_precompute,
    "aol-download": aol_download,
    "aol-searchable": aol_searchable,
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("steps", nargs="+", choices=[*sorted(STEPS), *OPTION_STEPS])
    variant = parser.add_argument_group(
        TRIPCLICK_VARIANT_STEP, "rebuild a TripClick dataset; unset options keep the source's value"
    )
    variant.add_argument("--source", help="existing dataset folder under the data root, e.g. tripclick_2m_exp1_50k")
    variant.add_argument("--name", help="new dataset folder under the data root")
    for flag, _, kind in TRIPCLICK_PARAMETERS:
        variant.add_argument(f"--{flag}", type=kind)
    hot = parser.add_argument_group(
        "hot topic",
        "tripclick-variant only: a flash-crowd burst of one topic's queries (see precompute_tripclick.py "
        "--help). --hot-topic random picks a small topic, the same one for a given seed; none drops a "
        "source's burst",
    )
    for flag, _, kind in TRIPCLICK_HOT_PARAMETERS:
        hot.add_argument(f"--{flag}", type=kind)
    uniform_options = parser.add_argument_group(
        UNIFORM_STEP,
        "build a uniformly random dataset into --name; also takes --num-peers, --queries-per-peer, "
        "--gt-k, --relevant-k and --seed, which override the --like dataset's",
    )
    uniform_options.add_argument("--like", help="TripClick dataset folder to copy the sizes from, e.g. tripclick_2m_exp1")
    uniform_options.add_argument("--docs-per-peer", type=int, help="default: --like's mean docs per peer, rounded")
    uniform_options.add_argument("--dim", type=int, help="embedding dimension (default 768, as MedCPT)")
    args = parser.parse_args()
    if len([step for step in args.steps if step in OPTION_STEPS]) > 1:
        parser.error(f"run {' and '.join(OPTION_STEPS)} in separate calls: they share --name and the size options")

    zerorag = ZeroRagAdapter(zerorag_root=ZERORAG_ROOT)
    for step in args.steps:
        print(f"=== {step} -> {data_root()}", flush=True)
        if step in OPTION_STEPS:
            OPTION_STEPS[step](zerorag, args)
        else:
            STEPS[step](zerorag)


if __name__ == "__main__":
    main()
