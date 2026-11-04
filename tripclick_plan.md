# TripClick Integration Plan

## Objective

Prepare TripClick for use in the ZeroRAG and Catapult experiments without
rewriting the simulator. The integration should support a small smoke-test
dataset first, then scale to the full TripClick collection after the
conversion, embedding, and simulation paths have been validated.

## Scope

### Initial scope

- TripClick benchmark documents, queries, and click-derived relevance data.
- TripClick raw query logs where access is available.
- Chronological query events compatible with the existing ZeroRAG event model.
- Document and query embeddings compatible with the existing Catapult-enabled
  document indexes.
- Baseline, Vamana, and Vamana-with-catapult simulations.

### Deferred scope

- Deep-learning training pairs and score-documents.
- Reproducing every official TripClick IR benchmark split.
- Integrating TripClick-specific ranking metrics into the first simulator run.
- Using all raw logs before a smaller representative subset has passed
  validation.

## External prerequisite

Request the TripClick files from the official access process:

- `benchmark.tar.gz` for documents, queries, and qrels.
- `logs.tar.gz` for raw query logs.
- `dlfiles.tar.gz` and `dlfiles_runs_test.tar.gz` only if later experiments
  require training pairs or score-documents.

Record the received archive names, checksums, source request date, and any
license or citation requirements in the experiment metadata. Do not commit the
archives or extracted data to Git.

## Target data layout

Store generated artifacts below the configured persistent data root:

```text
$ZERORAG_SCRATCH_ROOT/data/tripclick/
├── raw/
│   ├── benchmark/
│   └── logs/
├── documents/
│   └── doc_metadata.csv.gz
├── events.csv.gz
├── metadata_seeded_randomized.csv.gz
├── chronological_searchable_queries.csv.gz
├── relevant_doc_ids_by_qid.json.gz
├── peer_id_map.json.gz
├── query_id_map.json.gz
├── embeddings/
│   ├── query_embeddings.npy
│   ├── query_texts.npy
│   ├── doc_embeddings.npy
│   ├── doc_ids.npy
│   └── manifest.json
└── tripclick_precompute_summary.json
```

The exact filenames may follow the existing dataset conventions if the
implementation shows that a different layout is cleaner.

## Existing project surfaces

The implementation should follow the existing patterns in:

- `src/install_datasets.py` for user-facing installation steps.
- `src/zerorag_adapter.py` for invoking preprocessing and embedding commands.
- `src/third_party/ZeroRAG-System-Simulation-Andre/src/data_root.py` for
  dataset path resolution.
- `src/third_party/ZeroRAG-System-Simulation-Andre/src/dataset.py` for the
  common `QueryEvent` representation.
- `src/third_party/ZeroRAG-System-Simulation-Andre/compute_embeddings.py` for
  embedding manifests.
- `src/third_party/ZeroRAG-System-Simulation-Andre/experiments/run_simulation.py`
  for simulator dataset registration and runtime defaults.

## Implementation phases

### Phase 0: obtain and inspect the source data

1. Request the required TripClick packages.
2. Verify archive checksums and licensing/citation instructions.
3. Extract the archives under the persistent data root.
4. Inspect:
   - document fields and document count;
   - query identifiers and query text;
   - qrels labels;
   - raw log fields, timestamps, sessions, displayed documents, and clicks;
   - duplicate and missing document/query references.
5. Write a small schema report before implementing the converter.

**Exit criteria**

- Source archives are available and verified.
- The actual file formats and field names are recorded.
- At least one complete example of a document, query, qrel, and raw log entry
  is available for tests.

### Phase 1: add dataset path and command plumbing

1. Add `tripclick` to the dataset path resolver.
2. Add TripClick marker files and default artifact paths.
3. Add adapter methods for:
   - source preparation;
   - TripClick preprocessing;
   - TripClick embedding.
4. Add installation steps to `src/install_datasets.py`:

   ```text
   tripclick-prepare
   tripclick-precompute
   tripclick-embed
   ```

5. Add clear errors for missing source archives and missing required
   environment variables.

**Exit criteria**

- The new commands are discoverable from the existing installer.
- Missing input files fail with actionable messages.
- Existing Amazon, PubMedQA, AOL, and MIND commands are unchanged.

### Phase 2: implement the TripClick converter

Create a dedicated preprocessing module or script rather than embedding
TripClick-specific parsing throughout the simulator.

The converter should:

1. Read the TripClick document collection and write normalized document
   metadata.
2. Read query logs and retain the fields needed by ZeroRAG:
   - timestamp;
   - session/user identifier;
   - query text;
   - clicked document;
   - displayed candidate documents.
3. Convert each usable click into a `QueryEvent`-compatible row.
4. Map session identifiers to stable integer peer IDs.
5. Preserve source document IDs as stable string document IDs.
6. Map query IDs to stable integer IDs where the simulator requires integers.
7. Sort events chronologically and detect timestamp regressions.
8. Produce searchable-query annotations and relevant-document sidecars.
9. Write a manifest containing:
   - source archive checksums;
   - filtering parameters;
   - row counts;
   - document/query/session counts;
   - missing-reference counts;
   - random seed;
   - code/version information.

For the first implementation, use:

```text
TripClick SessionId -> ZeroRAG peer/user ID
Clicked DocumentId -> target_doc_id
Displayed documents -> candidate_doc_ids
Query text -> query
Raw log timestamp -> timestamp
```

Document this session-to-peer mapping as an explicit modeling decision.

**Exit criteria**

- The converter produces a valid small fixture from test data.
- Every emitted target document exists in the normalized document metadata.
- Every emitted event has a valid timestamp, peer ID, query text, and target.
- Candidate lists contain only known document IDs or are explicitly filtered.
- Re-running with the same inputs and seed produces identical artifacts.

### Phase 3: register TripClick with ZeroRAG

1. Add `tripclick` to `run_simulation.py` dataset choices.
2. Add TripClick event, searchable-query, embedding, seeded-peer, and
   relevant-document path resolution.
3. Define supported scenarios initially:
   - chronological empty-start;
   - seeded fixed inventory, if the generated peer inventory is valid;
   - seeded randomized timeline, if required for fair comparisons.
4. Decide whether TripClick should support adaptive topology and static
   topology in the first experiment set.
5. Update dataset help text and run manifests.
6. Add a TripClick section to the ZeroRAG dataset documentation.

Do not silently treat TripClick as AOL. Dataset-specific paths and behavior
must remain explicit.

**Exit criteria**

- `run_simulation.py --dataset tripclick --help` exposes the dataset.
- A small event file loads through the common dataset loader.
- A baseline linear-index simulation completes successfully.
- The run manifest identifies TripClick and all filtering parameters.

### Phase 4: add embedding support

1. Extend `compute_embeddings.py` with a TripClick document loader.
2. Define document text composition consistently, initially:

   ```text
   title + URL + document text
   ```

3. Define the query text normalization policy and keep it consistent between
   preprocessing and embedding.
4. Embed a small subset first.
5. Write and validate the standard embedding manifest.
6. Confirm document IDs and embedding row positions are aligned.
7. Use the existing model initially:
   `sentence-transformers/all-mpnet-base-v2`.
8. Record model name, model revision if available, device, batch size, and
   embedding dimension in the manifest.

**Exit criteria**

- Query and document embedding arrays load successfully.
- Every embedding row has a corresponding stable ID.
- The manifest passes the simulator's existing embedding validation.
- A small linear-index run can use the generated embeddings.

### Phase 5: validate Catapult indexes

Run the same fixed TripClick subset and seed with:

1. `--document-index linear`
2. `--document-index vamana`
3. `--document-index vamana_catapults`

Compare:

- retrieval success/recall;
- vector comparisons;
- hops and contacted peers;
- runtime;
- graph build time and memory;
- failures caused by missing or malformed vectors.

Use the smallest subset that still gives multiple documents per peer. Avoid
interpreting performance results until the baseline and graph variants use the
same events, seed, and filtering rules.

**Exit criteria**

- All three variants complete on the smoke-test subset.
- Any recall difference is explained by index behavior rather than data
  conversion errors.
- Catapult bindings and graph construction work with real TripClick vectors.

### Phase 6: scale the dataset

Scale in stages:

1. 10,000 documents / 10,000 events.
2. 100,000 documents / 100,000 events.
3. A representative time-window sample.
4. The full selected document collection.
5. The full selected event stream.

At each stage, measure:

- disk usage;
- embedding throughput;
- preprocessing throughput;
- graph build time;
- peak memory;
- NFS versus local scratch performance;
- simulation runtime.

Do not retain avoidable intermediate copies. Keep raw archives and generated
artifacts separately so failed preprocessing can be resumed without repeated
downloads.

## Validation and tests

### Unit tests

Add focused tests for:

- TripClick document parsing.
- Query and qrel parsing.
- Raw-log normalization.
- Timestamp parsing and chronological sorting.
- Session-to-peer mapping.
- Duplicate and missing-reference handling.
- Candidate-document normalization.
- Deterministic output and manifest generation.

### Integration tests

Use a tiny checked-in synthetic fixture, not the licensed TripClick data, to
test:

- `tripclick-precompute`;
- embedding manifest generation;
- dataset path resolution;
- event loading;
- a short baseline simulation;
- a short Vamana simulation.

Do not commit TripClick source data, extracted documents, embeddings, or
licensed derived artifacts.

### Data-quality checks

Before any full run, report:

- total documents;
- total raw log records;
- total emitted events;
- unique peers;
- unique queries;
- unique clicked documents;
- percentage of missing document references;
- percentage of events without candidates;
- duplicate event rate;
- timestamp range;
- events retained after every filter.

Fail explicitly when required fields are missing or when reference integrity
falls below the configured threshold. Do not silently drop large portions of
the dataset.

## Recommended initial filtering

For the first smoke test:

- retain only clicked interactions;
- retain a bounded time window or first fixed number of chronologically
  ordered events;
- retain documents referenced by the selected events plus a configurable
  document sample;
- use a deterministic seed;
- use a single embedding model and batch size;
- run linear search before graph construction.

The final filtering policy should be selected only after inspecting the source
distribution. It must be recorded in every manifest and experiment result.

## Resource estimate

Plan for at least 15–40 GB of working storage for a full initial integration,
with additional temporary space during extraction, embedding, and graph
construction. The current persistent dataset volume is already several GB, so
check available capacity before downloading the archives.

Full-scale processing may take hours to days depending on GPU availability,
embedding throughput, graph-build settings, and NFS performance. Local scratch
storage is preferred for temporary embedding and graph-build files when
available.

## Risks and mitigations

| Risk | Mitigation |
|---|---|
| Dataset access is delayed | Build and test the converter against a synthetic fixture first |
| Archive format differs from expectations | Complete Phase 0 schema inspection before coding |
| Raw logs contain duplicate or malformed records | Validate and report each filter/drop reason |
| Session IDs are unsuitable as long-lived peers | Record the assumption and test alternative mappings later |
| Too many documents for immediate embedding | Start with event-referenced documents and scale progressively |
| NFS becomes a bottleneck | Use local scratch for temporary arrays and graph construction |
| Candidate lists do not match simulator semantics | Start with clicked-target events and add candidates only after validation |
| Full simulation is too expensive | Benchmark fixed subsets and use staged scaling |
| Licensed data is accidentally committed | Keep raw and generated data outside Git and add ignore rules if needed |

## Deliverables

1. TripClick source-data schema report.
2. TripClick preprocessing script/module.
3. Dataset path and installer integration.
4. TripClick embedding support.
5. Unit and integration tests using synthetic fixtures.
6. Smoke-test artifacts and run manifest.
7. Baseline, Vamana, and Catapult comparison results.
8. Documentation of licensing, citation, filtering, and session-to-peer
   modeling decisions.

## Suggested execution order

1. Request and verify the TripClick packages.
2. Build the synthetic fixture and parser tests in parallel with the access
   request.
3. Add path and installer plumbing.
4. Implement conversion and validate reference integrity.
5. Register TripClick in the simulator.
6. Generate a small embedding set.
7. Run the linear baseline.
8. Run Vamana and Vamana-with-catapult on the same subset.
9. Measure resource usage.
10. Scale only after all smoke-test exit criteria pass.
