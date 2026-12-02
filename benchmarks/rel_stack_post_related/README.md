# Historical retraining on related-post recommendation

## Comparison fixed before scoring

We chose `rel-stack/post-post-related` because the target is a directed link between two existing posts. Both endpoints have independently timestamped edits. The task changes the outcome from an upvote count to a ranked list, while retaining the source archive whose revision semantics we can check. The experiment uses a supervised lexical ranker so historical features participate in fitting as well as inference. It tests a second task and model in the same database. [Pinned task definition](https://huggingface.co/datasets/stanford-star/relbench-v1/blob/21d7284df2a9621c71f21bc4a1a30b7e8effb8dd/rel-stack/tasks/post-post-related/manifest.yaml)

For each official anchor, rank destinations created by that time. Fit two models on the same official training queries, using the same positive pairs, negative pairs, random seed 42, objective and hyperparameters. The snapshot model sees the archived Title and Tags. The historical model sees the last unambiguous values available by each query's anchor. A field without adequate version evidence is masked in both arms. The comparison estimates the effect of value substitutions on matched field coverage. Post creation times and historical link information are common to both arms.

Freeze both fits before scoring the published validation and held-out test splits. Score all four training/input combinations. The primary endpoint is the test-set difference in MAP@100 between the wholly historical and wholly snapshot pipelines. Scoring both fits with historical inputs isolates the retraining effect at deployment. Scoring the snapshot fit twice isolates the inference-time effect. Report the historical link-popularity baseline on the same candidates. Validation is reported separately. No hyperparameter is selected on the held-out scores.

The unit of analysis is an official source-post query. Compute an average precision for each query and use the same draw of queries for both arms of each contrast (10,000 bootstrap replicates, seed 42). Report the observed number of improved, worsened and tied query APs. Intervals describe question resampling conditional on this dataset and these fits. Graph relationships and uncertainty across training seeds are outside those intervals.

### Unmasked snapshot sensitivity fixed from input coverage

Before fitting, the source audit found archived strings for which the contemporaneous revision was ambiguous or absent. We therefore add a literal snapshot arm. It uses every archived Title and Tags value during training and scoring, with the same examples and optimization. Comparing the historical pipeline against this arm includes both value and field-availability differences. Comparing it against the matched snapshot arm isolates version substitutions under common field availability.

The ranker uses hashed title unigrams, title bigrams and tags, plus historical incoming-link counts and a same-post indicator. A pairwise logistic loss fits five coefficients from zero with L2 penalty `0.001 × ||w||² / 2`. All fits share 64 sampled negatives per query where available, including the source itself when eligible and up to 16 popularity-weighted draws. Evaluation ranks the complete date-visible catalog, resolving score ties by ascending post ID.

## Reproduce

Run from the repository root. The archived destination IDs and relevance sets are sufficient to recompute the paired metrics and intervals.

```sh
python -m pip install numpy==2.5.4
python benchmarks/rel_stack_post_related/verify.py --markdown
```

For full retraining use a separate Python 3.12 environment. The run used NumPy 2.5.4, SciPy 1.18.1, scikit-learn 1.9.1 and DuckDB 1.5.6. The following commands download the eight fixed inputs, refit the three models, and check the top-100 rankings against the source catalog and labels. The receipt records learned coefficients, optimization diagnostics and the digest of the shared training pairs.

```sh
python -m pip install numpy==2.5.4 scipy==1.18.1 scikit-learn==1.9.1 duckdb==1.5.6 huggingface_hub
hf download stanford-star/relbench-v1 --repo-type dataset \
  --revision 21d7284df2a9621c71f21bc4a1a30b7e8effb8dd --local-dir ./data \
  rel-stack/manifest.yaml rel-stack/db/posts.parquet rel-stack/db/postHistory.parquet \
  rel-stack/db/postLinks.parquet rel-stack/tasks/post-post-related/manifest.yaml \
  rel-stack/tasks/post-post-related/train.parquet rel-stack/tasks/post-post-related/val.parquet \
  rel-stack/tasks/post-post-related/test.parquet
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 python benchmarks/rel_stack_post_related/train.py \
  --source-dir ./data/rel-stack --out ./related-replay
python benchmarks/rel_stack_post_related/verify.py --archive ./related-replay/results.npz \
  --source-dir ./data/rel-stack --markdown
```

The task SQL labels a query with distinct outgoing link destinations in the next **91 days**, including the last day and excluding the prediction instant. Both endpoint posts must already exist. Only queries with at least one positive link appear in these published splits. Posts of every type remain eligible as destinations, including previously linked posts. For each query the sum of precisions at relevant ranks is divided by the smaller of 100 and its total number of relevant destinations. Scores are macro-averages over queries. [Pinned task SQL](https://huggingface.co/datasets/stanford-star/relbench-v1/blob/21d7284df2a9621c71f21bc4a1a30b7e8effb8dd/rel-stack/tasks/post-post-related/manifest.yaml) · [Official metric](https://github.com/stanford-star/relbench/blob/v3.1.0/relbench/metrics.py)
