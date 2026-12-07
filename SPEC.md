# RelFence v0.1 — Specification & Input Contract

Executable alpha for pinned local CSV and Parquet inputs. The gate checks the source records and versions the extractor actually read, not the complete set that it could have read.

## Executable contracts

Generate the canonical JSON Schemas directly from the installed package:

```sh
relfence schema --kind manifest
relfence schema --kind report
```

Input row and lineage types are in [schema.py](./src/relfence/schema.py); output types and exit codes are in [report_schema.py](./src/relfence/report_schema.py). The [seed manifest](./examples/seed/clean.manifest.json), [input rows](./examples/seed/inputs/clean.jsonl), [lineage](./examples/seed/inputs/clean.lineage.jsonl) and [actual L2 report](./examples/seed/l2.witness.json) are executable examples, not hand-written copies of the schema.

## Domain semantics

- `available_at_col` means when information became knowable, including ingestion delay. Availability must be before cutoff by default; explicit inclusive policy permits equality. Naive timestamps are UTC.
- Supply each extracted item and its actual path from the prediction entity. Distinct paths need distinct item IDs, even when the same terminal row is read. If the explicit terminal fields are absent, the final primary key must equal the item ID. On an ambiguous foreign-key connection, identify the actual column and direction: forward follows the FK to the referenced primary key, reverse follows the primary key to the referencing FK.
- Context labels are mature once the outcome window ends; equality with cutoff is allowed. Availability remains a separate check.
- For mutable tables, identify the actual version selected if multiple versions exist for the key. The visible interval at cutoff is `valid_from < cutoff <= valid_to` (open end permitted). A future version is leakage; expired, overlapping, or unresolved versions mean insufficient evidence. Version start is exclusive even under inclusive record-availability policy.
- Parquet identifiers and hop keys/selectors are strings; the path is a list of structs. Cutoff and optional version pointer accept timestamps, dates or timestamp strings. Files must be pinned and resolved relative to the manifest.

## Verdict and replay

The CLI exits 0 (`PASS`), 1 (`FAIL_LEAKAGE`) or 2 (`INSUFFICIENT_EVIDENCE`). Missing/ambiguous evidence dominates proven leakage; empty extraction is not a pass.

A leakage report contains one deterministic SQL witness per detected class: L1 direct availability, L2 multi-hop availability, L3 immature context label, L4 future selected version. For L3/L4, `delta_seconds` is measured to label maturity/version start respectively, not row availability. Replay the SQL from the directory containing the manifest.

## Proof limits

Only submitted inputs and lineage are audited; rows omitted from both are outside scope. Opaque feature dumps and unavailable version histories cannot establish a pass. Statistical correlation alone does not prove a contemporaneous proxy is leaky. Checksums pin inputs and artifacts, not universal bit-identical training across hardware and software.

## Validation

[Tests](./tests) cover clean, leaky and incomplete inputs, including cutoff boundaries, version selection and replay. [Scale benchmark](./benchmarks/million_edges/README.md) measures runtime and memory; [research report](./REPORT.md) preserves measured evidence and inferential limits.
