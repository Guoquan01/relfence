# Validation cutoff and post history

## Label replay

DuckDB 1.5.6 reproduced [the validation report](./validation.json) byte for byte (SHA-256 `42977d31b8caac91c8c699d008dd17ba707029436bcaddddf6363ac5cb889bf0`). All 156,230 labels matched, including 148,806 with zero upvotes. The executable label window is `(2020-10-01T00:00:00Z, 2020-12-31T00:00:00Z]`. [Pinned task definition](https://huggingface.co/datasets/stanford-star/relbench-v1/blob/21d7284df2a9621c71f21bc4a1a30b7e8effb8dd/rel-stack/tasks/post-votes/manifest.yaml)

## CPU temporal sampler

The microtest passed one synthetic post with an explicit seed time `t` to the pinned heterogeneous PyG `NeighborLoader`. Each of its three vote neighbors had one incoming edge to the post. The loader used the captured batch's directional sampling, uniform strategy and two-hop fanout `[128, 64]`. The edges from votes timed `t−1s` and `t` were sampled. The edge from the vote timed `t+1s` was excluded. The resulting audit policy sets `strict_inequality` to `false` for UTC integer graph seconds. RelBench floors nanosecond timestamps when converting them to graph seconds, so an event strictly after a raw cutoff can share its graph second. [Measured audit policy](./audit_policy.json) · [RelBench time conversion](https://github.com/stanford-star/relbench/blob/25cca45dd7a7cd2e17e116bd44a7951ebbdc06d0/relbench/modeling/utils.py)

## Post history in the pinned data

Each rate uses all 156,230 distinct published validation posts at `2020-10-01T00:00:00Z` as the denominator. A post counts once per category when a linked `postHistory` row has a raw `CreationDate` strictly after its validation timestamp. The database graph horizon is inclusive through `2021-01-01T00:00:00Z`. The full pinned history reaches `2023-09-03T04:51:32.863Z`. [Pinned database manifest](https://huggingface.co/datasets/stanford-star/relbench-v1/blob/21d7284df2a9621c71f21bc4a1a30b7e8effb8dd/rel-stack/manifest.yaml) · [Measured counts](./post_history_exposure.json)

| History category | Full pinned history | Through graph horizon |
| --- | ---: | ---: |
| Any event | 12,535 (8.023427%) | 3,233 (2.069385%) |
| Title, body, or tags edit (types 4–6) | 6,346 (4.061960%) | 906 (0.579914%) |
| Title, body, or tags rollback (types 7–9) | 27 (0.017282%) | 3 (0.001920%) |

The categories can overlap. The counts characterize recorded events for validation posts. The subsequent [version and tensor audit](../../REPORT.md) compares titles and tags with their latest recorded values at the cutoff and traces one changed title into the model encoder. Other mutable fields need their own version evidence. The topology replay used constant node features. [Stack Exchange history schema](https://meta.stackexchange.com/questions/2677/database-schema-documentation-for-the-public-data-dump-and-sede) · [Captured GraphSAGE input](./model_batch.json)

## Reproduce the measurements

Run from the repository root with the pinned CPU graph runtime described in the [benchmark README](./README.md). The history measurement also runs with DuckDB 1.5.6 alone.

```sh
python benchmarks/rel_stack_post_votes/verify_temporal_boundary.py --out ./audit-policy.json
python benchmarks/rel_stack_post_votes/measure_post_history.py --source-dir ./data/rel-stack --out ./post-history-exposure.json
cmp ./audit-policy.json benchmarks/rel_stack_post_votes/audit_policy.json
cmp ./post-history-exposure.json benchmarks/rel_stack_post_votes/post_history_exposure.json
```
