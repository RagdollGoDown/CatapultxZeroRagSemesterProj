# Reminders

- [ ] **`src/lab.ipynb`: the AOL precompute cell passes `random_seed`, which `precompute_aol` doesn't accept.**
  The cell calls `zerorag.precompute_aol(..., random_seed=42, ...)`, but
  `ZeroRagAdapter.precompute_aol` in `src/zerorag_adapter.py` only takes `data_dir` and
  `json_summary_path`. Running the cell raises
  `TypeError: precompute_aol() got an unexpected keyword argument 'random_seed'`.
  The script it wraps, `precompute_searchable.py`, has no seed option either, so the fix is
  to remove `random_seed=42` from the cell.

- [ ] **Sync the submodules with the recorded commits, then rebuild `catapultpy`.**
  The superproject records newer submodule commits than the ones checked out:
  - ZeroRAG `2a42b5f`: the `DocumentIndex` interface and Vamana as the per-peer document DB.
  - Catapult `21136f3`: Vamana graph construction, editable adjacency graphs, DiskANN, and
    Vamana bindings.

  The checkout is still at `2d2eb8d` / `2a90df2` (`git submodule status` shows `+`).
  Wait until no dataset job is running in tmux, then run:
  ```bash
  git submodule update --recursive
  source /mnt/nfs/home/awcadet/miniforge3/bin/activate catazero && ./build-bindings.sh
  ```
  Then rerun `tests/test_routing.py` and `tests/test_catapult_routing_memory.py` in the
  ZeroRAG submodule.
