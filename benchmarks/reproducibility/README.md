# Reproducibility receipts

This supplement preserves compact, checkable evidence from the local research runs. It does not introduce a new benchmark or claim a new model result. The reference checkout is [9173ece](https://github.com/Guoquan01/relfence/tree/9173ecedeb0637ad1cd6216464d151dc708803b0).

## Million-edge audit

[Five full-size run receipts](million_edges/runs.json) cover four archived runs and a fresh replay on December 8, 2026, on the same recorded machine. Each uses 500,000 paths and 1,000,000 distinct edges per case. All five clean runs report zero violations; all five seeded runs report 246 violations (L2 and L4). The clean and seeded manifests and reports are byte-identical across all five runs. The generator independently replays both seeded SQL witnesses.

| Case | Observed wall-time range (s) | Peak RSS range (MiB) |
| --- | ---: | ---: |
| Clean | 1.833�C2.301 | 436.625�C437.629 |
| Seeded | 1.927�C2.452 | 436.551�C438.379 |

These are observed local timings (not a statistical interval, an independent hardware replication, or a guarantee). They include CLI process startup, checksums, auditing and report writing; fixture generation and witness replay are outside the timed process. The original result remains in the [scoreboard](../../SCOREBOARD.md).

Run from the repository root:

```sh
python -m pip install . duckdb==1.5.6
python benchmarks/million_edges/run_benchmark.py --output-dir ./million-edge-replay
```

Compare the generated [clean manifest](million_edges/clean.manifest.json), [clean report](million_edges/clean.report.json), [seeded manifest](million_edges/seeded.manifest.json) and [seeded report](million_edges/seeded.report.json). The manifests reference generated fixtures, not files stored in this supplement.

## Economic vintage audit

The [gate receipt](realtime_output/gate-report.json) preserves the actual version-selection verdicts and the independently replayed SQL output. It binds the bundled forecast results and source extract by SHA-256. All seven archived gate JSON files were reproduced byte-for-byte on December 8 using the reference checkout, DuckDB 1.5.6 and NumPy 2.5.4.

| Control | Verdict | Violations |
| --- | --- | ---: |
| Fixed later snapshot | FAIL_LEAKAGE (L4) | 278 |
| Point-in-time version | PASS | 0 |
| Missing version pointer | INSUFFICIENT_EVIDENCE | Not assessed |

The missing-evidence case is deliberately not a pass. See the [later-snapshot witness](realtime_output/latest.witnesses.json), [historical control](realtime_output/point_in_time.witnesses.json) and [missing-version control](realtime_output/missing_version.witnesses.json). The corresponding manifests are recorded beside the reports. Regenerate their referenced data and lineage in a new directory:

```sh
python -m pip install . numpy duckdb==1.5.6
python -m benchmarks.realtime_output.gate --out-dir ./vintage-gate-replay
```

The [forecast protocol](../realtime_output/README.md) documents the conservative quarterly availability bounds and the distinct forecast evaluation; the gate does not claim a forecast accuracy benefit.

## Already published model evidence

[Artifact reconciliation](artifact-checks.json) records SHA-256 digests and comparison methods for 17 archived local copies against the tracked artifacts at the reference checkout, including the ten-epoch checkpoint, paired predictions, historical-feature repair, held-out ranking and forecast outputs. Compressed receipts were compared after decompression; one ranking receipt matched by JSON value. This is artifact reconciliation, not a fresh training run.

The [recorded GraphSAGE package inventory](graphsage-environment.txt) is the archived environment freeze with the machine-specific Torch wheel path replaced by its version. It is diagnostic metadata, not a portable lockfile or an instruction to install every package. Use the supported [graph replay recipe](../rel_stack_post_votes/README.md) for installation and pinned upstream inputs.

Raw upstream datasets, generated feature caches, third-party distributions, redundant checkpoints and transient development logs are deliberately not included.
