# Frozen GraphSAGE event swaps

The published validation row for question `106561` has anchor `2020-10-01T00:00:00Z` and label `1`. Vote `1313881` is the type-2 upvote counted in its label. Comment `622583` was written on the same question by user `2081`, whose account was created in February 2011. The unmodified temporal sample excludes both future events. Its prediction is `0.0006293953` with the pinned epoch-1 weights.

| Condition | Original event and prediction | Historical replacement and prediction | Future replacement and prediction | Future minus historical absolute error |
| --- | --- | --- | --- | --- |
| A · Upvote | `716268` · 0.0006230315 | `392915` · 0.0006250396 | `1313881` · 0.0006375345 | −0.0000124949 |
| B · Comment and old commenter | `198427` · 0.0006285091 | `198416` · 0.0006285005 | `622583` · 0.0006841604 | −0.0000556600 |

All six predictions are within the training clamp `[0, 1]`. The B condition delivers a genuine `users → comments → posts` message path. Its contrast includes the replacement comment's timestamp and cached attributes. The result measures the change from swapping the complete comment row and retaining the old user link. Each contrast contains one question. The checkpoint was selected after the first epoch and the population effect remains unmeasured by this receipt. [Frozen inference and source receipt](./graphsage_interventions_smoke.json)

## Pair construction

Both experiments use the original two-hop temporal sampler with fanouts `[128, 64]`. The one-question smoke test seeds Torch with `42 + PostId`. Full mode seeds Torch once with 42, samples disjoint graphs in validation source order at the training batch size, and isolates candidate seeds from those same batches. For A, require type-2 upvotes in the 91-day label window and two historical type-2 upvotes on the same question with the same nullable voter key. For B, require a comment in that window with a commenter whose account already existed at the anchor. The two historical comments must be on the same question and have that same commenter. Query the pinned Parquet for these source-level candidates. In the unmodified sample, require both historical rows to appear as direct incoming neighbors with identical directed edges, local endpoints and hop placement. B also requires the actual user-to-comment edge at hop two.

The selected pair of historical rows supplies the original slot event and the historical replacement. Hold the replacement out of the sample in all three matched conditions, removing that row and its incident edges once. Use the original slot for the three model inputs. The original condition keeps its event, the historical condition substitutes the held-out event, and the future condition substitutes the source future event. The slot, remaining nodes, directed edge tensors, hop counts, published label and model weights are shared across those conditions. Each substitute supplies its own time and all cached, task-visible features. The real rows share the focal question and, where present, the same user foreign key. The ordinary temporal sample is scored separately before the shared removal.

## Reproduce and extend

Use the training inputs and runtime from the [benchmark README](./README.md). The feature cache should be the trusted materialization used by the trainer. The evaluator records cache hashes and maps the stored tensors, gathering only sampled feature rows. Use a frozen copy of the checkpoint and its matching training receipt. The measured smoke chose the first question in PostId order with a published label of one and both interventions eligible after sampling.

```sh
python benchmarks/rel_stack_post_votes/evaluate_graphsage_interventions.py \
  --source-dir ./data/rel-stack --examples-dir ./relbench-examples \
  --cache-dir ./post-votes-feature-cache --training-receipt ./frozen/receipt.json \
  --checkpoint ./frozen/best-validation.pt --out ./graphsage-interventions.json --smoke
```

Replace `--smoke` with `--row-artifact ./graphsage-interventions.npz` and use a completed training receipt to score all validation questions under both policies. The receipt counts questions with no qualifying future event, questions with too few historical siblings and questions whose siblings lack matching sampled slots. An actual label-generating future upvote is incompatible with a zero target, so A's zero-label stratum is empty. Only 25 questions meet the B source-level sibling requirement, before checking sampled slots.

For each arm, compute future minus historical absolute error over matched questions, over pairs whose clamped prediction changes by more than `1e-8`, and separately for positive and zero labels. Negative values favor the future event. Report per-condition MAE and nMAE alongside the constant training-median-zero comparator. Use the unchanged training standard deviation for all nMAE calculations. The 95% percentile interval resamples paired differences by question 10,000 times with seed 42. Empty strata have no mean and intervals require at least two pairs. These intervals describe paired-question variability under independent row resampling. Questions linked through the graph can share users or historical neighborhoods. The changed-prediction stratum is a descriptive subset defined using the model output.

Full mode evaluates a natural prediction for every validation question. Within each arm an ineligible question keeps that prediction in all conditions. For eligible questions, each matched substitution uses a single-question forward on the same extracted topology. Original minus unmodified includes the shared holdout and may include batched versus single-question floating-point differences. The row artifact stores raw natural predictions in validation order and raw predictions for the matched substitutions. Clamp predictions before calculating absolute errors. Normalize by the fixed training target standard deviation. This endpoint describes the validation split used for checkpoint selection.

The validation-wide policy and eligible-pair tables use different denominators. In the vote arm the zero-label policy has a measured MAE and zero paired difference, even though its zero-label eligible-pair subgroup is empty. Percentile intervals resample complete questions and preserve pairing across conditions. They describe sensitivity to IID question resampling; the means for this finite validation census are exact. Other graph neighborhoods, training seeds or time periods could produce additional variation.

Recompute the metrics from the raw predictions with DuckDB and NumPy. Place the compressed NumPy row artifact next to the JSON receipt or supply its path with `--row-artifact`.

```sh
python benchmarks/rel_stack_post_votes/verify_graphsage_interventions.py --receipt ./graphsage-interventions.json --source-dir ./data/rel-stack
```
