#!/usr/bin/env python3
"""Move results from the old per-dataset folders into ZeroRAG-data/results/<run name>/.

Old layouts it recognises (every folder holding a seed<N>/ run):

    <ZeroRAG>/data/synthetic_*/results/<events>_seed<trace>/<setup>/seed<N>
    ZeroRAG-data/data/amazon/<category>/aggregate_<peers>/results/<setup>/seed<N>
    ZeroRAG-data/data/tripclick_2m_<exp>/results/<events>/<setup>/seed<N>

Each run gets the name runai/submit.py would give it today, e.g.
tripclick_2m_exp2/results/all/vamana/seed42 -> results/tripclick_exp2_vamana/seed42.

    runai/migrate_results.py            # show what would move; changes nothing
    runai/migrate_results.py --apply    # move, leaving a link at the old path

Run it where the NFS share is mounted (the dev pod). A run whose new folder
already exists, or that two old folders would both land in, is left alone and
reported. Re-running is safe: moved runs are links and are skipped.
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
from dataclasses import dataclass
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SEED_DIR = re.compile(r"seed(\d+)")
RUN_FILES = ("metrics.json", "run_manifest.json")


@dataclass
class Move:
    source: Path
    name: str
    dataset: str
    setup: str
    seed: int
    target: Path
    status: str = "move"


def clean(name: str) -> str:
    return re.sub(r"[^a-z0-9_-]", "_", name.lower())


def name_for(run_dir: Path, results_dir: Path) -> tuple[str, str, str] | None:
    """(run name, dataset label, setup) for an old run folder, or None if unrecognised."""

    parts = run_dir.relative_to(results_dir).parts[:-1]  # without seed<N>
    dataset_dir = results_dir.parent
    events = trace = None
    if len(parts) == 2:
        sample, setup = parts
        match = re.fullmatch(r"(\d+|all)(?:_seed(\d+))?", sample)
        if not match:
            return None
        events, trace = match.group(1), match.group(2)
    elif len(parts) == 1:
        (setup,) = parts
    else:
        return None

    # dataset: the same labels as runai/submit.py ("synthetic", "amazon", "tripclick-exp2")
    folder = dataset_dir.name
    if folder == "synthetic_large":
        prefix = dataset = "synthetic"
    elif folder.startswith("tripclick_2m_"):
        experiment = folder.removeprefix("tripclick_2m_")
        prefix, dataset = f"tripclick_{experiment}", f"tripclick-{experiment}"
    elif folder.startswith("aggregate_") and dataset_dir.parent.parent.name == "amazon":
        category, peers = dataset_dir.parent.name, folder.removeprefix("aggregate_")
        dataset = "amazon"
        prefix = "amazon" + (f"_{category}" if category != "electronics" else "") + (f"_agg{peers}" if peers != "1000" else "")
        manifest = run_dir / "run_manifest.json"
        if manifest.exists():
            events = str(json.loads(manifest.read_text(encoding="utf-8")).get("max_events") or "all")
    else:
        prefix = dataset = folder  # e.g. synthetic_big

    name = f"{prefix}_{setup}"
    if events and events not in ("all", "0"):
        name += f"_e{events}"
    if trace and trace != "0":
        name += f"_t{trace}"
    return clean(name), dataset, setup


def find_moves(search_roots: list[Path], results_root: Path) -> tuple[list[Move], list[Path]]:
    moves, unrecognised = [], []
    for root in search_roots:
        if not root.is_dir():
            continue
        for run_dir in sorted(root.rglob("seed*")):
            if not SEED_DIR.fullmatch(run_dir.name) or not any((run_dir / f).is_file() for f in RUN_FILES):
                continue
            # Already moved (links) or already in the new layout.
            if run_dir.is_symlink() or any(p.is_symlink() for p in run_dir.parents) or results_root in run_dir.parents:
                continue
            results_dir = next((p for p in run_dir.parents if p.name == "results"), None)
            named = name_for(run_dir, results_dir) if results_dir else None
            if named is None:
                unrecognised.append(run_dir)
                continue
            name, dataset, setup = named
            seed = int(SEED_DIR.fullmatch(run_dir.name).group(1))
            moves.append(Move(run_dir, name, dataset, setup, seed, results_root / name / f"seed{seed}"))

    targets: dict[Path, list[Move]] = {}
    for move in moves:
        targets.setdefault(move.target, []).append(move)
    for move in moves:
        if len(targets[move.target]) > 1:
            move.status = "conflict"
        elif move.target.exists():
            move.status = "exists"
    return moves, unrecognised


def apply(move: Move) -> None:
    move.target.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(str(move.source), str(move.target))
    move.source.symlink_to(move.target, target_is_directory=True)
    info = move.target / "run.json"
    if not info.exists():
        info.write_text(json.dumps({
            "name": move.name, "dataset": move.dataset, "setup": move.setup, "tag": None,
            "seed": move.seed, "migrated_from": str(move.source),
        }, indent=2) + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> None:
    home = REPO_ROOT.parent
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--apply", action="store_true", help="move the runs (default: only show the plan)")
    parser.add_argument("--scratch-root", type=Path, default=home / "ZeroRAG-data",
                        help="holds data/ and the new results/ (default: %(default)s)")
    parser.add_argument("--zerorag-dir", type=Path,
                        default=REPO_ROOT / "src" / "third_party" / "ZeroRAG-System-Simulation-Andre")
    args = parser.parse_args(argv)

    results_root = args.scratch_root / "results"
    moves, unrecognised = find_moves([args.zerorag_dir / "data", args.scratch_root / "data"], results_root)
    if not moves and not unrecognised:
        print("nothing to migrate")
        return

    width = max((len(str(m.source)) for m in moves), default=0)
    for move in moves:
        mark = {"move": "->", "exists": "!! exists:", "conflict": "!! conflict:"}[move.status]
        print(f"{str(move.source):<{width}}  {mark} {move.name}/seed{move.seed}")
    for run_dir in unrecognised:
        print(f"{run_dir}  ?? layout not recognised, left in place")

    todo = [m for m in moves if m.status == "move"]
    skipped = len(moves) - len(todo)
    print(f"\n{len(todo)} to move into {results_root}, {skipped} skipped, {len(unrecognised)} unrecognised")
    if not args.apply:
        print("dry run: nothing changed; rerun with --apply to move")
        return
    for move in todo:
        apply(move)
    print(f"moved {len(todo)} runs; the old paths are now links to the new folders")


if __name__ == "__main__":
    main()
