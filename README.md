# RelFence

RelFence audits the source version used for a prediction. In the Philadelphia Fed's real-output archive, a period-only check clears all 278 inputs to 139 quarterly nowcasts even when they come from a later snapshot. Checking the selected vintage identifies all 278 late reads and passes all 278 historical selections. The checkout includes the source cells and regenerates the forecasts and SQL witness offline. [Run the offline example](./benchmarks/realtime_output/README.md#replay-the-experiment) �� [Forecast results and uncertainty](./REPORT.md#can-the-same-check-audit-economic-releases)

**A 2022 title reached a 2020 prediction.** On 156,230 RelBench validation questions, a seed-only check finds 4,879 with an overwritten title or tag. Tracing sampled neighbors raises that count to 33,445. Restoring historical encodings changes 103 clamped GraphSAGE predictions. The largest shift is 0.246 votes, while the interval for the overall MAE change spans zero. [Read the research report](./REPORT.md) �� [Replay the evidence](#verify-the-research-result)

**Historical retraining on a second task.** We ranked related posts for 258 held-out queries. At fixed historical inputs, retraining recovered 0.004139 MAP@100. The full historical pipeline scored 0.061384, versus 0.068992 with the raw snapshot; the paired interval for that difference spans zero. [Results, baseline and all four paired conditions](./REPORT.md#does-historical-retraining-change-a-held-out-ranking)

[![DuckDB oracle](https://github.com/Guoquan01/relfence/actions/workflows/core.yml/badge.svg?branch=main)](https://github.com/Guoquan01/relfence/actions/workflows/core.yml) [![Cross-engine Cypher audit](https://github.com/Guoquan01/relfence/actions/workflows/cypher.yml/badge.svg?branch=main)](https://github.com/Guoquan01/relfence/actions/workflows/cypher.yml)

RelFence checks whether the records used to make a prediction were available at the time. On a leak it returns the offending row, the foreign-key path that brought it into the input, and SQL that reproduces the result from the raw tables.

**One vote demonstrates the bug.** On June 1, user `u001` already owned post `p001`. Vote `v002` arrived on June 2. A graph query that filters the post date but skips the vote date lets that vote into the June 1 prediction. DuckDB joins the original rows and reports a difference of exactly **86,400 seconds**. [Read the witness](./examples/seed/l2.witness.json) �� [Read the Cypher query](./examples/cypher/query.cypher)

## Verify the research result

[Archived run receipts and reproducibility checks](./benchmarks/reproducibility/README.md).

From a checkout, verify the published paired predictions and rebuild the historical-feature repair table. This reads the committed arrays and needs no model training or data download.

```sh
python -m pip install duckdb==1.5.6 numpy
python benchmarks/rel_stack_post_votes/verify_version_repair.py --rows-only --markdown \
  --receipt benchmarks/rel_stack_post_votes/final/version_repair.json.gz
```

To reconstruct the original title and a genuine vote/comment path from the pinned public Parquet, run `python benchmarks/replay_findings.py`. A cold source replay downloads about 1.15 GB. The full model replay uses the distributed epoch-10 weights. [Source and model replay instructions](./benchmarks/rel_stack_post_votes/README.md#replay-the-historical-title-and-tags-repair) �� [Frozen checkpoint](./benchmarks/rel_stack_post_votes/final/best-validation.pt)

## Reproduce the two-hop CI check

The [demo pull request](https://github.com/Guoquan01/relfence/pull/1/files) removes the vote cutoff from the query. The CLI verdict, exact SQL and witness JSON are visible without signing in. [Read the bot's evidence](https://github.com/Guoquan01/relfence/pull/1#issuecomment-7030535539)

Requires Python 3.11+ and a checkout of this repository. Run from its root.

```sh
python -m pip install .
cd examples/seed
relfence check --manifest clean.manifest.json --out report.json  # exit 0
relfence check --manifest l2.manifest.json --out report.json     # exit 1
python -c "import duckdb,json; q=json.load(open('report.json'))['witnesses'][0]['repro_duckdb_sql']; duckdb.sql(q).show()"
relfence check --manifest missing.manifest.json --out report.json  # exit 2
```

The three exit codes distinguish a clean extraction, a proven leak, and a case where the evidence is incomplete. For example, removing the lineage entry for the late vote yields exit 2 even though the raw vote is still present.

| Pinned input | Expected result |
| --- | --- |
| [Clean two-hop path](./examples/seed/clean.manifest.json) | Pass |
| [Future post](./examples/seed/l1.manifest.json) | L1 �� direct future record |
| [Future vote](./examples/seed/l2.manifest.json) | L2 �� future record on a two-hop path |
| [Immature historical label](./examples/seed/l3.manifest.json) | L3 �� label window still open |
| [Missing vote lineage](./examples/seed/missing.manifest.json) | Insufficient evidence |

## Use the GitHub Action

Add these steps to a job on a GitHub-hosted Ubuntu runner. Set `manifest` to the pinned manifest in your checkout.

```yaml
steps:
  - uses: actions/checkout@v6
  - uses: Guoquan01/relfence@main
    with:
      manifest: examples/seed/clean.manifest.json
```

The action uploads the report and includes witness SQL in the job summary. Its `exit-code` output distinguishes a pass (0), proven leakage (1), and insufficient evidence (2). [Action definition](./action.yml) �� [CI example](./.github/workflows/core.yml)

## What the alpha covers

The seed contains 200 synthetic rows in four inspectable CSVs. Its DuckDB checker verifies file digests, joins row keys against declared foreign keys and audits UTC availability and label maturity. A separate [stock Memgraph demo](./examples/cypher/README.md) runs the checked-in query and two reference controls against the same graph. CI audits their actual outputs and replays the leaky control's SQL in a fresh DuckDB connection. Core tests run without Docker.

The oracle reads pinned CSV and Parquet tables directly in DuckDB and audits inputs sharing a foreign-key path in one batch. On versioned tables it checks the row version the extractor actually used. Reading a version that starts at or after the prediction cutoff yields an L4 witness. Missing or ambiguous version lineage yields exit 2. A regression test exercises 10,000 two-hop inputs and replays the resulting SQL. [Input contract](./SPEC.md) �� [Batch and version tests](./tests/test_parquet_batch.py)

The [research report](./REPORT.md) covers the measured public benchmark. The [scoreboard](./SCOREBOARD.md) records the synthetic control, Parquet scale benchmark and public split replay.
