# tests — the deterministic suite

## Purpose

The full pytest suite (967 tests collected at `381e460`, counted on
2026-11-03 for TAC2-1179; 975 with `test_store_backend.py`, OO·V2·M1)
guarding `metacog`'s invariants and behavior.
Deterministic and offline. Beyond `pip install -e .`, counting the suite
needs `pip install -e '.[bench]' networkx`: `test_answer_cluster.py` uses
`sentence-transformers` (+ `torch`, and the `all-MiniLM-L6-v2` model in the
HF cache), `test_llm_keywords.py` patches `anthropic`, `test_communities.py`
imports `networkx` (in no extra). Without them 18 of the 967 fail or error
on a missing module.

## Ownership

Owns all unit/integration tests and shared fixtures (`conftest.py`).

## Local Contracts

- **No network, no live LLM.** Tests use scripted fake LLMs/extractors and
  `SimpleEncoder`. A test that needs `ANTHROPIC_API_KEY` is wrong.
- **Determinism.** No randomness without a fixed seed; no wall-clock dependence.
- `test_no_laundering.py` enforces Cor. 5 — a manual GENERATOR `Observation` must
  still raise `LaunderingError`. Never weaken it.
- Extractor tests assert "never cache an empty result".
- Persistence tests assert registries/bags are rebuilt on `load()` (the pickle
  whitelist is points + observators + conversation_log + clocks + decay_exponent
  + `_forget_log`; the SQL journal is a separate file, re-attached on construct).
  `test_store_concurrency.py` guards the store write path: stale instances and
  20 concurrent processes/threads lose no fact, a SIGKILL mid-dump leaves a
  loadable store, a corrupt store raises `CorruptStoreError` and is untouched.
  `test_store_backend.py` (OO·V2·M1, TAC2-1153) pins the store interface:
  `save()` reaches the backend as point writes — an ingest upserts its new
  points, a point moved by `apply_pull` is upserted too, a forget is a
  `forget` write, a dropped point a `discard`, a save with no change only a
  `commit`, merged points are never written back — and the pickle written is
  `pickle.dumps(snapshot)`; an unknown `METACOG_STORE` refuses to construct.
  The persistence tests above run UNMODIFIED against `PickleBackend`.
  `Neo4jBackend` (OO·V2·M3, TAC2-1157): `test_store_concurrency.py` has the
  twin of each case C1–C8 (`TestNeo4jStore`) and every test of
  `test_context_isolation.py` runs on both backends (`gate` is parametrized),
  plus two Neo4j-only cases: the same omni id in two contexts is two nodes
  (P31), and a positive witness that a broken context mapping is SEEN. They
  are marked `neo4j` and need a live TEST API + its Neo4j (`neo4j_live.py`:
  `OMNI_TEST_API_URL`, `OMNI_TEST_TOKEN_FILE`, `OMNI_TEST_NEO4J_HTTP`,
  `NEO4J_PASSWORD`); without `OMNI_TEST_API_URL` they are skipped with their
  reason (`-rs`), once it is set an unreachable API fails. Each test writes in
  its own namespace `oo2t.r<hex>` (contexts created through the API); no test
  deletes (zero deletion) — the cleanup is the operator's, by that prefix.
  `test_migrate_pickle_to_neo4j.py` (OO·V2·M4, TAC2-1160) pins the operation
  migration `scripts/migrate_pickle_to_neo4j.py` against a loopback FAKE of the
  batch route (its `_same`, lock and archive rules): dry-run posts nothing, a
  second `--apply` plans and posts 0, the pickle and its journal keep their
  sha256/mtime and no `.lock` appears, a run cut after one chunk resumes with
  each point written once, a Neo4j clock ahead of the pickle is refused, one
  tampered field makes `--verify` DIFFÉRENT, a point only in Neo4j is refused
  (archived on `--discard-missing` only), a narrow account's store needs that
  account's token, a journal forget the pickle lost replays alike on both sides.
  `test_tachikoma_gate.py` pins ONE `Memory` per context at a concurrent first
  access (20 threads → 1 instance; 20 concurrent `remember` → exactly +20),
  and (TAC-353) that a member's write → forget → recall under the context's
  account no longer serves the mirror, on disk too; and (TAC2-1232) that its
  `main()` refuses `METACOG_STORE=pickle`, an unset one and an unknown one
  before uvicorn is reached, starts on `neo4j`, while `open_backend` keeps the
  pickle as the library default.
  `test_forget_durable.py` (TAC-323) guards that a forget survives a restart:
  MCP `forget` → a new instance does not serve the id; a pickle that lost a
  forget (pending or merged event) is replayed INVALID at `load`; a reverted
  or already-pickled forget is not replayed; a stale writer keeps the forget.
- `test_llm_errors.py` (TAC-209) pins that `ClaudeLLM.generate` never fails
  silently: a client failure (incl. a missing `anthropic` package) answers
  `""`, increments `llm_errors` and warns once. `test_llm_prompt_budget.py`
  (TAC-405) pins that no prompt over the context window is sent: an
  over-limit `extract_common` / `resolve_collision` input is chunked so every
  recorded prompt stays under `prompt_budget`, and `generate` refuses (never
  sends) an over-budget prompt. `test_d3_wiki_bench.py`
  pins the D3 harness guards: no write under a live root, LLM cap (failed
  calls back off and do not spend it), `llm_unavailable` stop, build cap, and
  a summary written with RC 0 on every stop (TAC-401).
- `test_canonical_tools.py` asserts the tool-tier manifest partitions the live
  `@app.tool()` set EXACTLY — a new tool must be classified or it fails. The
  mnema-layer tests (`test_feedback_loop`, `test_recency_ranking`,
  `test_spreading_activation`, `test_forget`, `test_forget_node`,
  `test_abstention`, `test_tool_lifecycle`) all assert the OFF/opt-in default is
  behaviour-neutral. `test_wiki` covers the OKF layer: feed/render/parse, refs in
  frontmatter+inline+DB, `reconcile_wiki` rewriting refs on merge, wiki->RAG
  ingest, and the EAV field index (query by any field, schema recovered, no
  migrations).
- `test_recall_vectorised.py` keeps the pre-vectorisation recall code verbatim
  as reference and asserts the numpy/memoised path returns the same pools. Its
  real-store case runs only with `METACOG_STORE_COPY=<copy of a store>` (needs
  fastembed) — point it at a COPY, never at a live store.
- `test_context_isolation.py` (C1, TAC-934) proves per-context isolation on
  the FOUR lanes — recall, capture, wiki, index — through the real gated app
  over MCP streamable HTTP, measured in the journals and stores of ALL eight
  contexts of the storage root. Every negative assertion is doubled by its
  positive (the fact IS in c; the scan DID cover eight journals), and a
  missing context header is a 400 that writes nothing. It is the `Done`
  condition of the roadmap's A/B/D tickets: never skip, xfail or weaken it.
  It runs in CI on every push and PR (`.github/workflows/context-isolation.yml`).
- `test_member_reads_notes.py` (TAC-345) pins decision A of TAC-344: a lobby
  member's recall reads its account + the notes of every stage of its chain
  (ctx → ancestors → `global`, over HTTP as `recall_inherited` asks it),
  never another account's mirror nor the manager's facts, and a write dressed
  as a note (tags, `src:notes:…`, a note-shaped or borrowed id) never passes.

- `test_d3_wiki_bench.py` (D3, Linear TAC-939) pins the D3 bench's scoring
  and Proxy's decision rule at its boundaries (noise 5 %, p95 2 s, 10-point
  gap), checks that the frozen `questions.yaml` is consistent with its pins,
  and runs one offline end-to-end pass that must leave the source store
  byte-identical.

## Work Guidance

- A behavior change in `metacog` requires updating or adding a test here in the
  same pass.
- New extractors get a `Fake<Thing>Extractor` (source=GENERATOR) mirroring the
  existing ones.

## Verification

`python -m pytest tests/ -q` must be green before any commit. Targeted runs by
module during development.

## Child DOX Index

No children.

## Dual-Engine Live Graph Harness (FK·V1·M5, TAC-3699)

- `tests/neo4j_live.py` reads the graph through `metacog.store.graph_port.GraphReadPort`
  and runs the live suite against Neo4j (`OMNI_TEST_NEO4J_HTTP`, `METACOG_STORE=neo4j`)
  or FalkorDB (`OMNI_TEST_GRAPH_ENGINE=falkordb`, `OMNI_TEST_FALKORDB_URL`,
  `METACOG_STORE=falkordb`).
- `tests/test_graph_port.py` covers `GraphReadPort`, `FalkorDBBackend`, `GraphBackend`,
  gate store/state-mode acceptance, and `benchmarks.storage_baseline.graph` offline.
