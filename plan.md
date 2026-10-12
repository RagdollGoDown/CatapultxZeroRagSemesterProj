# ZeroRAG + Catapult benchmark roadmap

## Scope

Build a reproducible benchmark harness for a small, fixed MIND subset first.
Treat multi-machine deployment as an optional extension after the single-process
simulation is validated. The four required configurations are the primary
experimental factors:

1. **Baseline ZeroRAG**: existing semantic query-memory routing and local
   peer graph.
2. **ZeroRAG + local Catapult**: each peer's local ANN index uses Catapult
   history edges/catapults; ZeroRAG routing remains otherwise unchanged.
3. **Bucket routing replacement**: replace ZeroRAG's routed-query cache with a
   Catapult-compatible bucket map used for routing.
4. **Bucket routing + starting points**: buckets both identify candidate peers
   and provide ANN starting nodes for those peers.

The benchmark must keep dataset, embeddings, event order, peer ownership,
random seeds, query limits, ANN parameters, and output schema controlled across
variants.

## Short descriptions

**ZeroRAG (58 words):** A simulator for decentralized retrieval over a
time-ordered peer graph. Each peer owns documents, keeps bounded neighbors and
optionally remembers prior routed queries. Best-first referral walks seek a
clicked/relevant document without a global index; successful searches can change
topology and document ownership. It logs retrieval success, routing effort,
vector work, and evolving performance windows.

**Catapult (54 words):** A Rust approximate-nearest-neighbor engine over flat
proximity graphs. Beam search explores graph neighbors, while LSH-keyed
“catapult” history edges cache useful starting nodes for similar future
queries. It exposes a basic PyO3 module for loading an index and running single
or batch searches, and has internal counters for nodes, distances, and
catapult-assisted searches.

## Current evidence and implications

- ZeroRAG's main entry point is `experiments/run_simulation.py`; its core is
  `src/network.py`, `src/peer.py`, and `src/routing.py`.
- ZeroRAG is currently a single-process discrete-event simulation. It models
  peer IDs, ownership, graph evolution, churn, routing cycles, and optional
  epoch-parallel execution, but not real network sockets, process isolation,
  wall-clock network latency, packet loss, or bandwidth.
- ZeroRAG already writes `metrics.json`, optional per-query
  `query_log.jsonl`, window logs, `run_manifest.json`, search profiling data,
  and an optional experiment registry. It measures success/recall, cycles,
  skips, vector-comparison categories, retrieved relevant documents, and
  time spent in the search path when profiling is enabled.
- Catapult's Rust CLI supports graph/query/payload files, `k`, beam width,
  catapult enablement, and threads. Its internal `Stats` tracks beam calls,
  nodes visited, distance computations, and catapult-assisted searches.
- The current Python binding exposes `AdjacencyGraph.load`, `search`,
  `batch_search`, and `len`, but does not expose per-search or aggregate Stats,
  index construction, bucket inspection, starting-node control, or a
  zero-copy NumPy-oriented vector interface. The binding is also marked
  unsendable.
- Simulation duration is data- and configuration-dependent rather than fixed.
  Use a pilot on a fixed MIND slice to measure preprocessing, index build,
  warm-up, and steady-state query throughput separately; do not report one
  duration for the full datasets before measuring it.

## Roadmap

### Phase 0 — Freeze the experimental contract

- Select and version a small MIND train/dev slice with a deterministic event
  cap, peer cap, embedding model/version, and preprocessing command.
- Define the unit of comparison: query event, successful distributed retrieval,
  and (for multi-relevant retrieval) relevant-document set.
- Define fixed seeds and a parameter manifest covering topology, routing,
  ANN `k`, beam width, hash parameters, bucket capacity, cache capacity,
  peer count, and maximum cycles.
- Decide whether “local ANN” means one Catapult graph per peer or a shared
  graph with per-peer ownership filters. The former is more faithful but
  heavier; the latter is a useful early prototype.

### Phase 1 — Establish a runnable MIND pilot

- Run the existing MIND download/precompute pipeline on the selected subset.
- Verify event ordering, positive-click extraction, document ownership, query
  and document embedding dimensions, and reproducibility from a clean output
  directory.
- Add a small smoke command that runs all four configurations on the same
  tiny fixture and fails on missing/invalid artifacts.
- Record wall-clock preprocessing and simulation timings in the run manifest.

### Phase 2 — Normalize experiment outputs

- Define a common result schema with configuration ID, commit/source version,
  dataset fingerprint, seed, parameter manifest, event counts, skipped-event
  reasons, wall-clock timings, CPU/memory measurements, and algorithm
  counters.
- Preserve existing ZeroRAG files and add an adapter rather than silently
  changing their meaning.
- Add paired per-query fields for contacted peers, cycles/rounds, candidate
  counts, first-relevant request, vector comparisons, and result correctness.
- Add a summary/plot script that compares the four variants with confidence
  intervals across repeated seeds.

### Phase 3 — Integrate Catapult safely

- Build `catapultpy` against the ZeroRAG environment and add a narrow Python
  adapter with explicit dtype, dimensionality, ownership, and lifetime
  validation.
- Extend Rust/PyO3 APIs to expose batch search, search statistics, reset or
  snapshot semantics for mutable catapult state, and (if needed) explicit
  starting-node/candidate APIs.
- Prefer returning structured result/stat objects over parsing CLI output.
- Add Rust unit tests, Python binding tests, and a cross-language smoke test
  on the Catapult test index.

### Phase 4 — Implement the four variants incrementally

- **V1:** wrap existing ZeroRAG with the common output schema; this is the
  correctness and measurement baseline.
- **V2:** replace each peer's local document ANN operation with Catapult,
  preserving ZeroRAG routing and ownership semantics. Validate exact ownership
  and distributed-success rules against V1 on a tiny fixture.
- **V3:** implement a bucket abstraction and use it instead of
  `routed_queries` for peer routing. Keep bucket routing and local ANN
  starting points disabled so its effect is isolated.
- **V4:** extend V3 so a bucket hit returns both peer candidates and ANN
  starting nodes; measure routing benefit and ANN benefit separately.
- Add feature/configuration flags rather than four divergent drivers.

### Phase 5 — Measurement and experiment design

- Use a warm-up run, then repeated runs over identical event streams and
  seeds; report median and dispersion, not only one run.
- Primary metrics: retrieval success/recall, recall@k or relevant-set recall,
  cycles/rounds, contacted peers, first-relevant requests, and end-to-end
  latency.
- ANN metrics: distance computations, nodes visited, beam calls, catapult-hit
  rate, bucket-hit rate, starting-point quality, and index memory.
- System metrics: preprocessing/build time, query throughput, peak RSS,
  serialized artifact size, output size, CPU utilization, and optional
  network bytes/latency.
- Separate cold-start, steady-state, and churn regimes. Report skipped
  queries and their reasons instead of folding them into failures.
- Use a small factorial sensitivity study for beam width, bucket count/cap,
  cache capacity, peer count, fanout, and maximum cycles.

### Phase 6 — Optional distributed extension

- First create a deterministic transport interface in ZeroRAG with simulated
  delay, loss, and bandwidth; validate it against the current zero-latency
  implementation.
- Then run peer workers as separate processes/containers using RPC or a
  message layer. Keep the event driver and metric collector explicit.
- Calibrate simulated latency against measured loopback/LAN/WAN behavior.
  Multi-machine deployment should be an external-validity experiment, not a
  prerequisite for proving the four algorithmic differences.

## Questions to keep asking

- Are improvements from Catapult due to better local ANN search, better peer
  routing, more replicas, or simply more work?
- Is every variant given the same information, warm-up period, ownership,
  event order, and compute/memory budget?
- What is the definition of a “hit” when a query has multiple relevant
  documents and when the target is locally held?
- Are bucket collisions, stale entries, eviction, and churn modeled fairly?
- Does a bucket provide a peer route, an ANN node, or both—and can those
  benefits be disentangled?
- What is the baseline against which latency is compared: simulated cycles,
  wall-clock time, or both?
- Which result is practically useful: maximum recall, minimum work for a
  target recall, tail latency, memory per peer, or robustness under churn?
- Can every reported number be regenerated from a manifest and immutable
  artifacts?
- How will failures, unavailable documents, duplicate results, and partial
  peer failure be counted?

## Sub-agent recommendation

No sub-agent is necessary for this planning pass; the repositories are small
enough to trace directly. Later, one narrowly scoped implementation/review
agent could independently validate the PyO3 API and another could review the
benchmark schema, but parallel agents should not be used to split one
continuous correctness trace.
