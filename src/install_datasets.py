"""Install the datasets used by the ZeroRAG paper benchmarks.

Each step is one ZeroRAG command run through ``ZeroRagAdapter``.  Steps write
under ``$ZERORAG_SCRATCH_ROOT/data``, the same place ZeroRAG's own data-root
resolver looks.  Run steps from a terminal::

    python install_datasets.py amazon-download amazon-precompute amazon-embed

or from ``install_datasets.ipynb``, which runs each step detached in tmux.
"""

from __future__ import annotations

import argparse
import os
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
    parser.add_argument("steps", nargs="+", choices=sorted(STEPS))
    args = parser.parse_args()

    zerorag = ZeroRagAdapter(zerorag_root=ZERORAG_ROOT)
    for step in args.steps:
        print(f"=== {step} -> {data_root()}", flush=True)
        STEPS[step](zerorag)


if __name__ == "__main__":
    main()
