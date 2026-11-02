# ZeroRAG + Catapult plan

Last updated 2026-11-02.

## Goal

Measure whether Catapult cuts the search work of a decentralized retrieval
network (ZeroRAG) without losing retrieval success. ZeroRAG peers each own a
set of documents and route queries to each other with best-first referrals.
Catapult is a Rust ANN engine over proximity graphs whose LSH buckets
("catapults") remember good starting nodes for similar past queries.

The main result is the number of vector comparisons per query (local search,
neighbor lookups, routed-query memory), set against success/recall and hops,
across the variants below.

Repositories (submodules under `src/third_party/`):

- `ZeroRAG-System-Simulation-Andre`: the simulator. Entry point
  `experiments/run_simulation.py`; core in `src/network.py`, `src/peer.py`,
  `src/routing.py`.
- `catapult` (branch `semesterprojandre`): the Rust library and its PyO3
  bindings (`bindings/`, module `catapultpy`).

Runs are driven from `src/lab.ipynb` through `src/zerorag_adapter.py`.
[StatsCollected.md](StatsCollected.md) and
[CatapultStatsCollected.md](CatapultStatsCollected.md) describe what each side
measures.

## Variants

| # | Variant | How to run it | Status |
|---|---|---|---|
| 1 | Baseline ZeroRAG | `--routed-query-memory linear --document-index linear` | done |
| 2 | Local Catapult: each peer's docs in a Vamana graph | `--document-index vamana` (no catapults) or `vamana_catapults` | done |
| 3 | Bucket routing: Catapult LSH buckets replace the routed-query memory | `--routed-query-memory catapult_buckets` | done |
| 4 | Sender-side starting points: the querying peer sends start keys with each query | not wired yet | in progress |

Variants combine: 4 needs a graph document index (2), and can run with either
routed-query memory (1 or 3).

## Done

**Catapult (Rust + bindings)**

- Editable graphs (`FlatEditableSet`, `NeighborSet`), Vamana insert/build with
  DiskANN's RobustPrune, deletion with tombstones and consolidation (DiskANN
  port, MIT, attributed).
- `VamanaIndex` bindings keyed by string ids: upsert/build/remove/consolidate/
  search, squared-L2 distances, per-search `dists_computed`, separate
  `search_stats` and `update_stats`.
- `AdjacencyGraph::beam_search_from` and `VamanaIndex.search(start_keys=...)`:
  the search can start from given nodes; keys that no longer exist are skipped.
- `PairEngineStarter`: LSH buckets of `(usize, usize)` pairs with per-bucket
  LRU eviction (used by variant 3).

**ZeroRAG**

- `DocumentIndex` interface for a peer's owned docs, with `DocumentCatalog`
  (exact scan) and `CatapultGraphDocumentIndex` (exact scan below 64 docs, then
  Vamana; consolidates when pending deletes exceed 20% of live docs).
- `best_referral(start_keys=...)` and `top_k(query, k, start_keys)` on both
  indexes; comparisons are counted in `VectorComparisonCounts`.
- `CatapultBucketRoutedQueryMemory` (variant 3).

## Current work: variant 4

### Idea

When peer A queries peer B, A also sends B some of B's doc ids as starting
points, so B's graph search starts near the answer.

A learns them from B's past answers. Each peer keeps its own start-key cache, a
`PairEngineStarter`:

- **Recording:** when B answers A's query `q` with its top-k doc ids, A hashes
  `q` (not the docs) to a bucket and stores one `(B, doc)` pair per returned doc.
- **Lookup:** for a new query `q'` to B, A reads the bucket of `q'` and sends the
  docs paired with B as `start_keys`.

No embeddings are stored or sent, and a lookup costs no vector comparisons. Doc
ids are strings, so they are mapped to integers through a table that is bounded
by the dataset size. One pair per doc lets the Rust LRU handle eviction, with no
Python-side lists to keep in sync. Only the originating peer records and sends
start keys.

This needs hops to run a real local search. Today a hop's "local hit" is an
exact id check (`target_doc_id in owned_docs`) and no search happens.

### Steps (one per commit)

1. **Hop response searches.** `compute_query_response` / `respond_to_query`
   take `local_search_k` and `start_keys`, and `PeerResponse` gains
   `searched_doc_ids`.
   - `local_search_k=None` keeps the id check.
   - Otherwise only docs returned by the search count as hits (`found`,
     `found_relevant_doc_ids`), and the search counts its own comparisons
     instead of the flat `owned_doc_catalog.size`.

   *Written 2026-11-02, uncommitted.*
2. **Network wiring.** Config `local_hit_mode {id, search}` and
   `local_search_k` (default 10). `_query_peer` gets two hooks, both `None` by
   default:
   - `start_key_provider(origin, peer, query)` supplies the start keys.
   - `on_search_response(origin, peer, query, searched_doc_ids)` receives the
     results.

   Search mode runs sequentially only, matching `vamana_catapults`. It must
   reject id-only random-walk probes (`add_owned_doc_id`), which have no
   vectors to search.
3. **Start-key cache class.** One instance per originating peer, wrapping
   `PairEngineStarter`, with `record(query, peer_id, doc_ids)`,
   `start_keys(query, peer_id)` and the doc-id-to-int table. It records the
   final top-k of each remote search; the number recorded is its own parameter
   (default `local_search_k`) so top-1 or top-3 can be tested.
4. **CLI and run manifest.** `--local-hit-mode`, `--local-search-k`, and cache
   on/off, `num_hash`, `bucket_capacity` and record count, all written to
   `run_manifest.json`.
5. **Experiments** (below).

### Possible later extension

The same cache could also suggest which peer to query first (it knows who
answered similar queries). That would mix a routing effect into variant 4, so
it stays separate until the start-key effect alone is measured.

## Experiments

- **Fair comparison:** with `local_hit_mode=search` a hit means "the search
  found it", not "the peer owns it", so every variant compared with variant 4
  must also run in search mode.
- **Grid:** document index {linear, vamana, vamana_catapults} × start-key cache
  {off, on} × beam width {32, 16, 8, 4}, with routed-query memory linear and
  catapult_buckets.
- **Beam width:** start keys can only save work if the beam is small. At
  beam width 32 a perfect start key saved almost nothing (33 vs 32 nodes
  visited, 1057 vs 1026 distances on 2000 docs).
- **Overlap with local catapults:** with `vamana_catapults`, B's own catapults
  already see every query B serves, which is more than A sees. Sender start keys
  should mostly help when B's catapults are cold, evicted or off. Comparing
  `vamana` + cache against `vamana_catapults` without it isolates this.
- **Metrics:**
  - `local_doc_vector_comparisons` per query
  - success/recall, hops and contacted peers
  - start-key hit rate (how often the cache had keys for the queried peer) and
    how often a start key ends up in the results
  - cache memory (`num_peers × 2^num_hash × bucket_capacity` pairs)
- **Runs:** repeated seeds over the same event stream; report median and spread.

## Known issues and limits

- **Seen neighbours are re-scored:** Catapult's `beam_search_collecting`
  recomputes distances to neighbours it has already seen (DiskANN keeps a seen
  set), so `dists_computed` is about 750–1200 per search whatever the graph
  size. The graph only beats brute force above about 1000 docs per peer. Not
  fixed.
- **Build cost is not counted:** graph build and update comparisons
  (`update_stats`) are not added to the run's counts yet; only search
  `dists_computed` is. This must be counted before the final comparison.
- **Sequential only:** `vamana_catapults` cannot use the epoch-parallel path,
  because forked workers lose catapult updates. A fix (workers return catapult
  deltas) was built and reverted as too big.
- **Upstream truncation left as is:** `distances.shrink_to(k)` is kept, so
  every catapult is kept.
- **Test failures not caused by this work:** two tie-randomization errors
  (`rng` kwarg), two routed-memory failures in `test_replica_optimizations`,
  and the two pubmedqa test modules need the `datasets` package, which
  `catazero` lacks.

## Later, from the original roadmap

- Freeze a small MIND slice (event cap, peer cap, embedding model, seeds) and a
  parameter manifest for the final runs.
- Separate cold-start, steady-state and churn regimes in the results.
- Optional: a real multi-process/network deployment, as an external-validity
  check only.

## Questions to keep asking

- Does a gain come from better local search, better routing, or just more
  work moved elsewhere (e.g. untracked build cost)?
- Does every variant get the same information, warm-up, ownership, event order
  and memory budget?
- What counts as a hit when a query has several relevant docs, or when the
  target is owned but the search misses it?
- How are stale start keys, bucket collisions and churn counted?
