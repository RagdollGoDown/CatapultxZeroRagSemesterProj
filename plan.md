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
| 5 | Baseline with local Vamana document index and linear routed-query memory | `--document-index vamana --routed-query-memory linear` | ready |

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

- **Recording:** when A's search for `q` is over, A hashes `q` (not the docs)
  to a bucket and stores one `(B, doc)` pair for each doc of the query's final
  top-k, B being the peer whose local search returned it. (Until 2026-11-04 A
  recorded every peer's top-k after each hop; see step 4c.)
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
   `local_search_k` (default 10). A `StartKeyCache` Protocol in `peer.py`
   (`start_keys(query, peer_id)`, `record(query, peer_id, doc_ids)`) and a
   `Peer.start_key_cache` field, `None` by default, following the
   `routed_query_memory` pattern. In search mode `_query_peer` asks the
   originating peer's cache for start keys and records the results in it.
   Neither happens when the origin queries itself.

   Search mode runs sequentially only, matching `vamana_catapults`. It must
   reject id-only random-walk probes (`add_owned_doc_id`), which have no
   vectors to search.

   *Written 2026-11-02, uncommitted.*
3. **Start-key cache class.** Implements `StartKeyCache` by wrapping
   `PairEngineStarter`, with the doc-id-to-int table; built per peer by a
   `_new_start_key_cache()` factory in `network.py`. It records the
   final top-k of each remote search; the number recorded is its own parameter
   (default `local_search_k`) so top-1 or top-3 can be tested.

   *Written 2026-11-02, uncommitted.* `src/catapult_start_key_cache.py`
   (`CatapultStartKeyCache`); config `start_key_cache {none, catapult_buckets}`,
   `start_key_num_hash=8`, `start_key_bucket_capacity=100`,
   `start_key_record_k=None`; LSH seed shared with `catapult_lsh_seed`. Doc ids
   map to rows of the shared doc lookup (`EmbeddingLookup.index_of`/`key_at`),
   so there is no per-peer id table. Every start key in the bucket for the
   queried peer is sent, with no cap; each costs the receiver one distance.
4. **CLI and run manifest.** `--local-hit-mode`, `--local-search-k`, and cache
   on/off, `num_hash`, `bucket_capacity` and record count, all written to
   `run_manifest.json`.

   *Written 2026-11-02, uncommitted.* Flags `--local-hit-mode`,
   `--local-search-k`, `--start-key-cache`, `--start-key-num-hash`,
   `--start-key-bucket-capacity`, `--start-key-record-k`. The lab adapter
   passes them through as plain arguments. `synthetic_tiny` cannot show any
   difference (at most 10 docs per peer, all below the 64-doc graph threshold);
   use `synthetic_medium` (130+ docs per peer) or larger.
4b. **Cap on start keys, and the graph beam width as a flag.**
   `--start-key-max-keys` (default: the record count, i.e. one query's
   results since 4c) sends only the most recently recorded keys. `--graph-beam-width`
   (default 8: in Catapult's own tests, a larger beam stops improving results
   at about 8. It was a hardcoded 32 before, so earlier vamana runs used 32) sets `CatapultGraphDocumentIndex.search_beam_width`. The
   class's own default stays 32 for direct use and its tests. Top-k hop searches use
   `max(beam_width, local_search_k)`, so a beam below `local_search_k` only
   affects neighbor lookups. *Written 2026-11-02, uncommitted.*

   First `synthetic_medium` runs (vamana, beam 32, 44,474 queries, all
   successful, 2.216 cycles in each): local comparisons per query were 137.0
   (id), 1349.8 (search) and 1349.1 (search + cache).
4c. **Record only the final results.** Recording every hop's top-10 put about
   190 pairs per query into the query's bucket (capacity 100), so each query
   evicted the older queries in that bucket and filled it with docs from peers
   that returned nothing relevant. Now a hop's response also carries
   `searched_doc_similarities`, aligned with `searched_doc_ids` (a real
   response would carry the scores too, so the querier can merge answers). The routing
   loops, which see every response, merge them into
   `SearchResult.ranked_results` (`rank_search_hits`: closest first, a doc
   returned by several peers keeps its closest copy), so every search returns
   an explicit final ranking. After the search `process_event` calls
   `record(query, search_result.ranked_results)` once; the cache keeps the
   first `record_k`. `StartKeyCache.record` changed accordingly.
   *Written 2026-11-04, uncommitted.* On 300 and 3,000 events (`vamana`, beam
   8) it gives the same recall and comparisons as per-hop recording (3,000
   events: 7,786 vs. 7,789 local comparisons per query).
5. **Experiments** (below).

### Possible later extension

The same cache could also suggest which peer to query first (it knows who
answered similar queries). That would mix a routing effect into variant 4, so
it stays separate until the start-key effect alone is measured.

## Experiments

- **Dataset: `synthetic_large`** (generated 2026-11-03): 10 topics × 4,000
  docs (28,262 retained), 100 peers × 1,500 queries (142,751 events, 141,786
  searchable), dim 128, σ = 0.25 (sweep), seed 42. Every peer holds 1,070–1,287
  docs (median 1,138), so the graph is on everywhere and near the size where it
  beats a scan. `relevant_doc_ids_by_qid.json.gz` holds each query's exact
  top-10 among docs owned by a peer other than the querier (new
  `--relevant-top-k` in `precompute_synthetic.py`, from the written float16
  embeddings); the target is rank 1 for 99.93% of searchable queries.
- **Recall:** report both *network recall@k* (search results vs. that
  ground truth) and *local recall@k* per hop (graph top-k vs. an exact scan of
  the peer's docs, not counted as cost), so ANN error is separated from
  routing.
  - Network recall@10: *written 2026-11-03, uncommitted.* Runs use
    `--retrieval-mode multi_relevant --relevant-docs-by-qid
    <synthetic_large>/relevant_doc_ids_by_qid.json.gz`, which
    `run_simulation.py` now accepts for synthetic seeded runs (was
    Amazon-only; `MULTI_RELEVANT_DATASETS`). A doc counts once some hop's
    local top-10 returns it; `overall_retrieval_recall` = retrieved /
    available. This equals |final top-10 ∩ ground truth|: a ground-truth doc
    beats every non-ground-truth doc, so if any hop returns it, it stays in
    the querier's best 10. 300-event smoke run, exact local search: recall@10
    0.984, 22.2 peers contacted per query.
  - Local recall@k per hop: not wired yet.
- **Stop rule: full budget.** Searches use the whole contact budget instead of
  stopping when the target is found, as in the paper's Algorithm 1 (`while F ≠
  ∅ and |Q| < C`, cost quoted as 50 messages per query). The stop-on-found
  rule is a simulator choice (upstream README) that the paper does not
  justify. Multi-relevant searches never stop early, so the recall runs
  already use the full budget. For single-target runs: *written 2026-11-03,
  uncommitted,* `--search-budget {until_found, full}` (config
  `search_budget`, default `until_found`, in the manifest) for best-first,
  fanout, random walk and the epoch-parallel path. With `full` a found search
  ends `exhausted`/`cap` with result `+`, and the first peer that held the
  target is still the one connected to. `requests_until_first_relevant` is now
  logged for single-target searches too.
- **Trace order:** the synthetic generator writes the trace ordered by user
  (without drift, `global_order` is the identity), so a prefix covers only a
  few peers and caches see one peer's queries back to back. The lab shuffles
  it into `metadata_shuffled_<n>_seed<s>.csv.gz`; fixing the generator is
  still open.
- **Overlay update in multi-relevant mode:** the querier connects to the peer
  that returned the most relevant docs, not to the peer holding the
  best-scoring doc of the final top-k as in Algorithm 1. Left as is for now.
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

- **Seen neighbours were re-scored:** Catapult's `beam_search_collecting`
  recomputed distances to neighbours it had already seen (DiskANN keeps a seen
  set). *Fixed 2026-11-03, uncommitted* (catapult `semesterprojandre`): each
  node is scored at most once per search, with unchanged results. On
  `synthetic_large` peers this cuts distances per search by 22–24% at beam
  8–10, 44% at beam 32, and 39% per doc at build; numbers and the upstream
  QPS trade-off are in `reminders.md` for the paper.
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
