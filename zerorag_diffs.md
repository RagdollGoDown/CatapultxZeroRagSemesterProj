# Local changes to ZeroRAG

`src/third_party/ZeroRAG-System-Simulation-F8B8` is a gitignored local copy, so
edits to it are not tracked by this repository. Every local change is recorded
here so it can be re-applied to a fresh copy or upstreamed. These edits also
change `ZeroRagAdapter.source_fingerprint()`.

## 1. Windows: synthetic precompute fails while deleting its temp files

- **File:** `precompute_synthetic.py`, in `precompute_synthetic_artifacts`
- **Date:** 2026-10-14
- **Symptom:** On Windows, `precompute_synthetic.py` writes every artifact and
  then exits with `PermissionError: [WinError 32]` while unlinking
  `.synthetic_tmp/target_doc_indices.npy`. 9 of the 11 tests in
  `tests/test_synthetic_preprocessing.py` fail or error for the same reason.
- **Cause:** `np.asarray(memmap, dtype=np.int32)` on an int32 memmap returns a
  view, not a copy. The view keeps the memory map open after
  `del target_doc_indices`. Windows refuses to delete a mapped file; Linux allows
  it, which is why this never showed up on the cluster.
- **Fix:** copy instead of viewing. Results are identical.

```diff
--- a/precompute_synthetic.py
+++ b/precompute_synthetic.py
@@ -933,7 +933,7 @@
                 flush=True,
             )
 
-    target_index_arr = np.asarray(target_doc_indices, dtype=np.int32)
+    target_index_arr = np.array(target_doc_indices, dtype=np.int32)
     valid_target_mask = target_index_arr >= 0
     target_counts = np.bincount(
         target_index_arr[valid_target_mask],
```

- **Verified:** `tests/test_synthetic_preprocessing.py` goes from 2 passed to
  11 passed on Windows.
