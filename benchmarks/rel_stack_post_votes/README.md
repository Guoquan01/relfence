# Reproduce the post-votes validation labels

[Research findings and single-command SQL replay](../../REPORT.md) · [Frozen GraphSAGE event-swap protocol](./graphsage_interventions.md) · [Closest prior work](./related_work.md)

### Reproduce the mutable-feature measurements

From the repository root, using the pinned data, GloVe files, example sources and local training cache described below:

```sh
python benchmarks/rel_stack_post_votes/measure_post_snapshots.py \
  --source-dir ./data/rel-stack --out ./post-snapshot-exposure.json
for field in Title Tags; do
  python benchmarks/rel_stack_post_votes/verify_title_features.py --field "$field" \
    --source-dir ./data/rel-stack --examples-dir ./relbench-examples --glove-dir ./glove \
    --posts-cache ./post-votes-replay-cache/posts.pt --out "./$field-features.json"
done
```

At the October 1, 2020 validation anchor, the pinned RelBench files contain 156,230 eligible questions. Recomputing their labels from votes matches all 156,230 published rows, including 148,806 questions with zero upvotes. The train and validation splits share zero `(PostId, timestamp)` keys. [Measured result](./validation.json) · [Source revisions and SHA-256 digests](./manifest.json)

The task counts distinct upvote IDs in the interval `(2020-10-01 00:00:00, 2020-12-31 00:00:00]`. The 91-day window comes from the executable task definition. Eligible questions existed at the cutoff and have a nonnull owner ID different from −1. A left join retains questions with zero votes. The comparison uses `EXCEPT ALL` in both directions on `(PostId, timestamp, popularity)`, so extra copies of a row count as differences. [Upstream task definition](https://huggingface.co/datasets/stanford-star/relbench-v1/blob/21d7284df2a9621c71f21bc4a1a30b7e8effb8dd/rel-stack/tasks/post-votes/manifest.yaml) · [Upstream validation-label regeneration](https://huggingface.co/datasets/stanford-star/relbench-v1/commit/d8e976fd0a4b78877204bc8dfbcfc9a9f7f48600)

## Reproduce

From the repository root, install RelFence and use the Hugging Face CLI to download the four pinned Parquet files (about 333 MB).

```sh
python -m pip install -e . duckdb==1.5.6 huggingface_hub
hf download stanford-star/relbench-v1 --repo-type dataset \
  --revision 21d7284df2a9621c71f21bc4a1a30b7e8effb8dd --local-dir ./data \
  rel-stack/db/posts.parquet rel-stack/db/votes.parquet \
  rel-stack/tasks/post-votes/train.parquet rel-stack/tasks/post-votes/val.parquet
python benchmarks/rel_stack_post_votes/replay_labels.py --source-dir ./data/rel-stack --out ./post-votes-validation.json
cmp ./post-votes-validation.json benchmarks/rel_stack_post_votes/validation.json
```

The script verifies the file hashes before opening DuckDB. It returns success when the nonempty validation multiset matches and the splits share zero prediction keys.

## A prediction to trace

Question `24` has a validation label of 1. Vote `1298470`, recorded on November 13, is its only upvote in the window. Run this query in DuckDB from the downloaded `rel-stack/` directory. This identifies a label-generating row. Whether GraphSAGE received that row on October 1 is a separate measurement at the model's batch input.

```sql
SELECT Id, PostId, CreationDate
FROM read_parquet('db/votes.parquet')
WHERE PostId = 24 AND VoteTypeId = 2
  AND CreationDate > TIMESTAMP '2020-10-01'
  AND CreationDate <= TIMESTAMP '2020-12-31'
ORDER BY Id;
```

## Capture and verify the GraphSAGE input

The forward pre-hook for question `24` captured 242 nodes and 314 directed edges at `2020-10-01T00:00:00Z`. The two-layer RelBench GraphSAGE received the same edge tensors and completed its forward pass. Vote `1298470` was absent. An independent DuckDB check matched the captured nodes and edges to the pinned tables, found zero rows after the cutoff, and matched all 37 historical votes on question `24` to its direct sampled vote edges. [Captured model input](./model_batch.json) · [Independent check](./batch_verification.json)

The graph uses all seven database tables and RelBench's default database horizon of `2021-01-01T00:00:00Z`. The temporal loader runs one validation seed with the example's two-hop fanout `[128, 64]`, uniform sampling, and random seed `42`. Each captured node records its batch-local index, its graph-global `n_id`, its `Id` from the pinned Parquet, and its graph time in UTC seconds. Each edge records a relation triple and a pair of batch-local endpoints. [Upstream graph builder](https://github.com/stanford-star/relbench/blob/25cca45dd7a7cd2e17e116bd44a7951ebbdc06d0/relbench/modeling/graph.py) · [Upstream sampling and model configuration](https://github.com/stanford-star/relbench/blob/25cca45dd7a7cd2e17e116bd44a7951ebbdc06d0/examples/gnn_entity.py)

This topology replay uses the pinned upstream model with randomly initialized weights and RelBench's built-in constant feature for each node type. It reads the primary keys, foreign keys, and timestamps and passes them through the upstream graph builder. The constant column keeps the replay independent of text embedding and feature materialization costs. The result describes the input of this one seed and sampler configuration. [Capture script](./capture_model_batch.py) · [Verification script](./verify_batch.py)

Run from the repository root in a Python 3.12 environment. The recorded run used CPU PyTorch on Windows.

```sh
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.9.0
python -m pip install -f https://data.pyg.org/whl/torch-2.9.0+cpu.html 'pyg-lib==0.7.0+pt29cpu'
python -m pip install relbench==3.1.0 torch-geometric==2.8.1 pytorch-frame==0.3.0 \
  pandas==3.1.2 pyarrow==26.0.1 duckdb==1.5.6
hf download stanford-star/relbench-v1 --repo-type dataset \
  --revision 21d7284df2a9621c71f21bc4a1a30b7e8effb8dd --local-dir ./data \
  rel-stack/manifest.yaml rel-stack/tasks/post-votes/manifest.yaml \
  rel-stack/tasks/post-votes/val.parquet rel-stack/db/badges.parquet \
  rel-stack/db/comments.parquet rel-stack/db/postHistory.parquet \
  rel-stack/db/postLinks.parquet rel-stack/db/posts.parquet \
  rel-stack/db/users.parquet rel-stack/db/votes.parquet
mkdir -p ./relbench-examples
curl -fsSL https://raw.githubusercontent.com/stanford-star/relbench/25cca45dd7a7cd2e17e116bd44a7951ebbdc06d0/examples/model.py \
  -o ./relbench-examples/model.py
python benchmarks/rel_stack_post_votes/capture_model_batch.py \
  --source-dir ./data/rel-stack --examples-dir ./relbench-examples --out ./model-batch.json
python benchmarks/rel_stack_post_votes/verify_batch.py \
  --source-dir ./data/rel-stack --capture ./model-batch.json --out ./batch-verification.json
```

## Audit the capture with RelFence

The adapter starts at question `24` and follows incoming GraphSAGE messages for one and two hops. It emits 61 one-hop walks and 253 two-hop walks, including 61 that return to the seed. Together they cover all 314 captured directed edges and 242 nodes. Each walk gets its own input item, with a terminal table and key and an explicit foreign-key column and direction at each hop. The manifest pins projections of the captured rows from the source Parquet files, preserving their raw keys and timestamps. The audit allows source rows at the cutoff, consistent with the measured inclusive sampler boundary. [Audit policy](./audit_policy.json) · [Temporal boundary checks](./temporal_boundary.md)

The pinned source contains zero post-cutoff comments on question `24` and zero post-cutoff comments by its owner, user `21`. The controlled audit adds one walk, `posts/24 → comments/-1 → users/21`, with a synthetic comment dated `2020-10-02T00:00:00Z` in a separate comments Parquet file. The captured `posts/24 → users/21` walk and the injected walk have distinct item IDs and the same terminal, `users/21`. The control adds the two-hop item alone to isolate L2. Adding the one-hop prefix as a separate item would also test direct future-record leakage. The GraphSAGE forward capture supplies the 314 original walks.

| Gate input | CLI exit | Verdict | Future rows from a timestamp-only scan |
| --- | ---: | --- | ---: |
| 314 captured walks | 0 | `PASS` | 0 |
| 315 walks with the controlled injection | 1 | `FAIL_LEAKAGE` (`L2`) | 1 |

The timestamp scan finds the same synthetic future row. RelFence also verifies both foreign-key joins, `posts.Id = comments.PostId` and `comments.UserId = users.Id`, and identifies the comment as the future intermediate row. In a fresh DuckDB connection the emitted SQL returns exactly one row with the comment's timestamp 86,400 seconds after the cutoff. [Measured gate report and replay SQL](./gate-report.json)

With the pinned files downloaded and RelFence installed, run the adapter from the repository root. It uses the checked-in capture by default. To use a regenerated capture, pass `--capture ./model-batch.json`.

```sh
python benchmarks/rel_stack_post_votes/replay_batch_gate.py \
  --source-dir ./data/rel-stack --out-dir ./post24-gate
cmp ./post24-gate/gate-report.json benchmarks/rel_stack_post_votes/gate-report.json
```

The adapter runs both CLI checks and executes the emitted SQL. To run the checks or replay the SQL separately, use the generated audit directory.

```sh
cd ./post24-gate
relfence check --manifest clean.manifest.json --out clean.witnesses.json
relfence check --manifest injected.manifest.json --out injected.witnesses.json
python -c 'import duckdb, json; print(duckdb.connect().execute(json.load(open("injected.witnesses.json"))["witnesses"][0]["repro_duckdb_sql"]).fetchall())'
```

## Feature preprocessing and regression evaluation

The path-budget experiment sampled 128 questions in each of eight equal-size PostId strata, using the same temporal sampler as the post-24 capture. The 1,024 validation seeds yielded 97,285 two-hop walks. Across all 156,230 questions the estimate is 14.84 million two-hop walks, or 16.95 million including one-hop walks. Writing both audit records and lineage in compact JSONL would use about 7.63 GB (approximate 95% sampling interval 7.23–8.03 GB). These figures cover a single pass with one sampled neighborhood per prediction. Two separate processes reproduced the receipt byte for byte with one Torch CPU thread. Generate the full export in batches. [Measured estimates and sampling design](./path_budget.json)

```sh
python benchmarks/rel_stack_post_votes/measure_path_budget.py --source-dir ./data/rel-stack --out ./path-budget.json
cmp ./path-budget.json benchmarks/rel_stack_post_votes/path_budget.json
```

The upstream pipeline materializes TensorFrames and computes column statistics on the database through January 1, 2021, before temporal neighbor sampling. Across the seven pinned tables, 125,517 of the 4,247,264 rows with timestamps at or before the graph horizon fall strictly after the October 1 validation anchor. Those rows are within the preprocessing horizon. Establishing which feature statistics changed would require fitting the same transforms at both cutoffs. Historical versions of mutable snapshot fields are a separate source of uncertainty. [Upstream graph builder](https://github.com/stanford-star/relbench/blob/25cca45dd7a7cd2e17e116bd44a7951ebbdc06d0/relbench/modeling/graph.py) · [Post history measurements](./temporal_boundary.md)

The pinned training split has 2,454,038 targets. Its median is zero and its 2nd and 98th percentiles are 0 and 1, respectively. Upstream GraphSAGE therefore clamps validation predictions to [0, 1] and selects the checkpoint by validation nMAE. A constant prediction of the training median yields validation MAE 0.06168470 across all 156,230 questions. This provides a reference for interpreting a trained model on the zero-heavy task. [Upstream regression evaluation](https://github.com/stanford-star/relbench/blob/25cca45dd7a7cd2e17e116bd44a7951ebbdc06d0/examples/gnn_entity.py)

To reproduce these figures, run DuckDB in the pinned `rel-stack/` directory.

```sql
WITH event_times AS (
  SELECT CreationDate AS t FROM read_parquet([
    'db/comments.parquet', 'db/postHistory.parquet', 'db/postLinks.parquet',
    'db/posts.parquet', 'db/users.parquet', 'db/votes.parquet'
  ], union_by_name = true)
  UNION ALL SELECT Date FROM read_parquet('db/badges.parquet')
)
SELECT count(*) FILTER (WHERE t > TIMESTAMP '2020-10-01') AS after_anchor,
       count(*) AS through_graph_horizon
FROM event_times WHERE t <= TIMESTAMP '2021-01-01';

SELECT count(*), quantile_cont(popularity, [0.02, 0.50, 0.98])
FROM read_parquet('tasks/post-votes/train.parquet');
SELECT count(*), avg(abs(popularity)) AS zero_prediction_mae
FROM read_parquet('tasks/post-votes/val.parquet');
```

## Real-feature GraphSAGE checkpoint

Use a separate Python 3.12 graph environment. The model experiment pins DuckDB 2.0.1 and NumPy 2.5.4. The CLI and standalone source replay use the core environment with DuckDB 1.x. In the graph environment, install the Torch, PyG, RelBench, pandas and PyArrow versions from the capture recipe above, then apply the model-specific pins below. Download the pinned text encoder, upstream example sources and train Parquet once. Use a fresh feature-cache directory (the seven stored tables used 10.8 GB).

```sh
python -m pip install sentence-transformers==6.3.0 transformers==5.24.1 numpy==2.5.4 duckdb==2.0.1
hf download stanford-star/relbench-v1 --repo-type dataset \
  --revision 21d7284df2a9621c71f21bc4a1a30b7e8effb8dd --local-dir ./data \
  rel-stack/tasks/post-votes/train.parquet
hf download sentence-transformers/average_word_embeddings_glove.6B.300d \
  --revision e5e8fec6971be8960cfaa853a77a6ddc62a265d7 --local-dir ./glove \
  --include '*.json' '0_WordEmbeddings/model.safetensors'
curl -fsSL https://raw.githubusercontent.com/stanford-star/relbench/25cca45dd7a7cd2e17e116bd44a7951ebbdc06d0/examples/text_embedder.py \
  -o ./relbench-examples/text_embedder.py
python benchmarks/rel_stack_post_votes/train_graphsage.py \
  --source-dir ./data/rel-stack --examples-dir ./relbench-examples --glove-dir ./glove \
  --cache-dir ./post-votes-feature-cache --out-dir ./post-votes-training --device cpu --threads 4
```

The default schedule uses seed 42, ten epochs, batch size 512, two GraphSAGE layers with fanouts [128, 64], and Adam at 0.005. Each epoch performs up to 2,001 optimizer updates, matching the upstream example's stopping condition. Selection uses the full published validation split. Add `--probe` with a separate output directory to time two training batches and two validation batches before committing to a full run.

The ten measured epochs took 13.20 CPU wall hours for optimization and 0.71 hours for validation. The selected epoch-10 checkpoint is distributed with this checkout (16.9 MB, SHA-256 `803d9aaaf55aecb56ee44ad768d607ccfea740e081923af5aaaeaffb91cd9e75`). To reconstruct the real features without training ten epochs, run the same command with `--probe` and a fresh output directory. The model replay checks the seven cache-file digests. PyTorch includes the writer's filename inside its serialized archives. Prepare a copy of your local materialization with the original names and verified bytes (allow another 10.8 GB). [Frozen weights](./final/best-validation.pt) · [Training receipt](./final/training_receipt.json.gz)

```sh
python benchmarks/rel_stack_post_votes/prepare_graphsage_cache.py \
  --cache-dir ./post-votes-feature-cache --out-cache-dir ./post-votes-replay-cache
```

## Replay the historical Title and Tags repair

From the repository root, verify the archived predictions, exposure counts and paired intervals using DuckDB and NumPy. Use `--source-dir ./data/rel-stack` in place of `--rows-only` to verify raw Parquet digests, reconstruct all qualifying revision pairs, and check the distributed model digest.

```sh
python -m pip install duckdb==1.5.6 numpy
python benchmarks/rel_stack_post_votes/verify_version_repair.py \
  --rows-only --receipt benchmarks/rel_stack_post_votes/final/version_repair.json.gz
```

Run the two model conditions on the same sampled inputs using the pinned CPU environment and feature cache described above. The evaluator checks every natural raw score against the archived run before writing results. Exact agreement across different CPU kernels or library versions has not been established.

```sh
python benchmarks/rel_stack_post_votes/evaluate_version_repair.py \
  --source-dir ./data/rel-stack --examples-dir ./relbench-examples --glove-dir ./glove \
  --cache-dir ./post-votes-replay-cache \
  --training-receipt benchmarks/rel_stack_post_votes/final/training_receipt.json.gz \
  --checkpoint benchmarks/rel_stack_post_votes/final/best-validation.pt \
  --natural-receipt benchmarks/rel_stack_post_votes/final/paired.json.gz \
  --natural-rows benchmarks/rel_stack_post_votes/final/paired.npz \
  --out ./version_repair.json --out-rows ./version_repair.npz
```
