# A 2010 question carried a 2022 title into a 2020 prediction

In RelBench’s `rel-stack/post-votes` regression task, a creation-time filter admits question **974** correctly. A validation prediction on October 1, 2020 should see its title *Questions about KL divergence?* The pinned RelBench snapshot instead contains *How to interpret KL divergence quantitatively?*, from revision **1333256** on April 29, 2022. Re-encoding that title reproduces the locally materialized GraphSAGE title vector. Re-encoding the title available at prediction time changes a coordinate by **0.594**. [Source revisions](./benchmarks/rel_stack_post_votes/post_snapshot_exposure.json) · [Tensor check](./benchmarks/rel_stack_post_votes/title_features.json)

```mermaid
flowchart LR
  A["2010 · post 974 created<br/>title revision 2043"] --> B["2020 · prediction cutoff<br/>revision 2043 still current"]
  B --> C["2021 · graph horizon"]
  C --> D["2022 · title edited<br/>revision 1333256"]
  D --> E["Pinned posts.Title → GloVe<br/>cached 2020 validation feature"]
```

## What a creation-time scan misses

We compared the latest recorded title and tags at the cutoff with the final recorded revision and the published snapshot for all **156,230** validation questions. The lower bound counts a field only when the endpoints are unambiguous, their values differ, and the snapshot matches the later revision exactly. **4,879 distinct questions (3.12%)** qualify. On **4,172** of them at least one qualifying field even differs from its version at the January 2021 graph horizon. The post creation times pass the cutoff check in all these cases. A version-aware SQL baseline can reproduce this finding. The benchmark query reconstructs field versions from `postHistory`; the core L4 gate requires a selected version in its input lineage. Question 103347 provides a negative control: a later edit was rolled back to exactly the title already available at the cutoff. [Executable measurement](./benchmarks/rel_stack_post_votes/measure_post_snapshots.py) · [Full counts and rollback control](./benchmarks/rel_stack_post_votes/post_snapshot_exposure.json)

| Input field | Confirmed overwritten raw values | Cached vectors matching the final encoding | Cached vectors differing from the as-of encoding |
| --- | ---: | ---: | ---: |
| Title | 836 | 836 | 429 |
| Tags | 4,319 | 4,319 | 671 |

The tensor comparison uses maximum absolute coordinate difference greater than `1e-5`. Of 5,155 changed **field values**, only 1,100 met that threshold. Counts across fields can include the same question. Body text requires a comparison between the revision markup and rendered HTML. User-profile fields without adequate version evidence remain unresolved. Training-time column statistics are a separate exposure. [Title receipt](./benchmarks/rel_stack_post_votes/title_features.json) · [Tags receipt](./benchmarks/rel_stack_post_votes/tags_features.json) · [Preprocessing boundary](./benchmarks/rel_stack_post_votes/README.md#feature-preprocessing-and-regression-evaluation)

For question 974, the frozen epoch-1 model received both treatments in separate passes on the same 136-node, 170-edge graph. A hook verified the title vector at the encoder entry. Replacing only that title with its as-of encoding moved the prediction from **0.0007064163 to 0.0007064099**. This is within `1e-8` on the CPU run. The input violation is measurable even where the score barely moves. [Forward-pass receipt](./benchmarks/rel_stack_post_votes/title_witness.json)

### From version evidence to a CI verdict

For post 974 the adapter writes both authentic title revisions to Parquet and submits the selected version to the existing CLI. Selecting revision 1333256 yields `FAIL_LEAKAGE / L4` and independently replayable SQL. Selecting the corrected revision 2043 yields `PASS`. Omitting the version pointer yields `INSUFFICIENT_EVIDENCE`. [Three CLI outcomes](./benchmarks/rel_stack_post_votes/title_l4.json) · [Parquet adapter](./benchmarks/rel_stack_post_votes/verify_title_l4.py)

## What a path adds when a timestamp already flags the row

Question **106561** had exactly one label-generating upvote, **1313881**, on December 21, 2020. That day user **2081**, registered in 2011, also left comment **622583** on the question. Both future events come from the pinned source. The experiment deliberately swaps them into matched neighborhoods. Checking their timestamps identifies both future records. Following the keys additionally identifies the vote as the label event and connects the prediction to the historical user through the future comment. [Replay the joins](./benchmarks/rel_stack_post_votes/paired_case.sql)

| Frozen epoch-1 prediction (label = 1) | Original slot | Matched historical replacement | Future replacement | Future minus historical absolute error |
| --- | ---: | ---: | ---: | ---: |
| Upvote | 0.00062303 | 0.00062504 | 0.00063753 | −0.00001249 |
| Comment bridge | 0.00062851 | 0.00062850 | 0.00068416 | −0.00005566 |

The unmodified sampled prediction was 0.00062940. The matched arms reserve two historical siblings so one slot can be replaced while preserving topology and true foreign keys. The comment contrast includes both its time and its other cached attributes. This is a one-question pipeline check selected for eligibility, with no population confidence interval. The unmodified epoch-1 model's full-validation MAE was **0.05979** versus **0.06168** for the training-median predictor (zero). The full-validation effect of correcting future versions remains open. [Control protocol and predictions](./benchmarks/rel_stack_post_votes/graphsage_interventions_smoke.json)

## Intervention coverage

The two arms have different coverage. Of the 7,424 questions with a future label vote, 5,753 have two eligible historical siblings in the source tables. For the comment-bridge arm, only 25 of 525 candidates do. Matching the sampled graph can narrow those sets further. A full experiment must report these denominators alongside effects on eligible questions and the validation-wide policy that leaves other inputs unchanged. [Eligibility counts and stratified evaluator](./benchmarks/rel_stack_post_votes/graphsage_interventions.md)

## Replay the evidence

Install `duckdb==1.5.6` and run `python benchmarks/replay_findings.py`. It downloads missing pinned Parquet files, checks their SHA-256 digests, and executes the split-overlap control, title-version query and genuine vote/comment joins. With local inputs the replay took about six seconds on the development machine. A cold replay downloads about 1.15 GB. To reproduce the full 4,879-question count, run `python benchmarks/rel_stack_post_votes/measure_post_snapshots.py --source-dir data/rel-stack --out exposure.json` on the same files. Tensor checks require the pinned graph environment and local feature cache. [Replay script](./benchmarks/replay_findings.py) · [Graph environment](./benchmarks/rel_stack_post_votes/README.md)

Prior work already establishes point-in-time retrieval, leakage audits, provenance and corrected RelBench splits. The evidence here connects a specific source revision to its encoded feature and separates row-level detection, prediction-level attribution, and measured model response. Evidence is scoped to one pinned dataset, task and implementation. [Comparison with prior work](./benchmarks/rel_stack_post_votes/related_work.md)
