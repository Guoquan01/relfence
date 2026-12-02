# When a model reads a future version of an old record

A row can exist before prediction time while the value a model reads from that row is still in the future. We traced this distinction through a question's edited title, the rankings learned from edited posts, and the economic releases used to nowcast real output. The experiments separate a verifiable input violation from its effect on individual predictions and average error. [Output vintages](#can-the-same-check-audit-economic-releases) · [Held-out ranking](#does-historical-retraining-change-a-held-out-ranking) · [Frozen GraphSAGE inputs](#what-changed-when-we-restored-historical-features)

## Can the same check audit economic releases?

For a US real-output nowcast at the end of **1990Q1**, the lagged growth input uses levels from **1989Q4** and **1989Q3**. In the Philadelphia Fed's quarterly workbook, the 1989Q4 numerator is `CU173` in the 1990Q1 vintage and `IH173` in the 2025Q4 vintage. Using both levels from the same vintage gives growth of **0.4993** and **0.7896** annualized log percentage points, respectively. The within-vintage ratio cancels a common rescaling of the dollar base. Revisions and changes in methodology can still affect growth, including the shifts from GNP to GDP and from fixed to chain weights. [Source cells, definitions and hashes](./benchmarks/realtime_output/SOURCE.md)

We replayed both operands of all **139** scored forecasts in two controlled inference scenarios. An observation-date scan flagged **0 of 278** snapshot operands. RelFence flagged **278 of 278** as future versions (`L4`) with the fixed 2025Q4 snapshot and passed **278 of 278** with the forecast-origin versions. An independent point-in-time join reproduced all 278 passing selections. Removing one version pointer from the passing inputs yielded insufficient evidence (`E1`, exit 2). The emitted SQL returned forecast key `1990Q1`, observation key `1989Q4`, and vintage bound `2025-12-31`. The replay then resolved that key and bound to cell `IH173`. The gate audits the versions read at inference. A refit may use a revised value for an older training row if the revision was available by the refit date. [CLI replay](./benchmarks/realtime_output/gate.py) · [Forecast protocol](./benchmarks/realtime_output/README.md)

We fit an expanding autoregression using only mature labels. Training starts with 1980Q1 targets. The nowcast predicts current-quarter growth from the previous quarter's growth. The outcome is always the earliest quarterly archive column containing the two levels required to calculate it. The outcome for 1995Q4 first appears in the 1996Q2 column; its absence from the 1996Q1 column also leaves that nowcast without a lag. This yields **139 of 140** scheduled quarters from 1990Q1 through 2024Q4. We use conservative quarter boundaries for publication ordering. The quarterly columns do not capture every release available during a quarter. [Origin-level data](./benchmarks/realtime_output/forecast_results.csv) · [Forecast replay](./benchmarks/realtime_output/replay.py)

| Training / nowcast inputs | Origins | MAE | RMSE |
| --- | ---: | ---: | ---: |
| 2025Q4 snapshot / snapshot | 139 | 1.9787 | 5.6482 |
| 2025Q4 snapshot / historical | 139 | 2.0783 | 5.9766 |
| Row-origin history / snapshot | 139 | 2.0184 | 5.8398 |
| Row-origin history / historical | 139 | 2.1137 | 6.2108 |
| Forecast-origin refit / historical | 139 | 2.0711 | 5.9721 |
| Expanding mean of mature labels | 139 | 1.9429 | 4.6954 |
| Persistence of the available lag | 139 | 2.5587 | 7.1859 |

| Paired contrast | MAE difference | 95% interval (8-quarter blocks) |
| --- | ---: | ---: |
| End to end | +0.1349 | [-0.0036, +0.3068] |
| Refitting at historical inputs | +0.0354 | [-0.0372, +0.1464] |
| Input repair at snapshot-fitted weights | +0.0995 | [-0.0002, +0.1997] |
| Row-origin minus forecast-origin refit | +0.0426 | [-0.0167, +0.1351] |

Errors are in annualized log percentage points. The 2025Q4 snapshot is a retrospective control. The row-origin historical model and the forecast-origin refit both use available information; they differ in whether a historical training example incorporates revisions already published by the time of refitting. **The expanding mean of mature labels achieved the lowest observed MAE (1.9429)**. A leakage verdict has a clear meaning even when a simple legal model outperforms the leaky one.

The end-to-end MAE difference is **+0.1349** (row-origin historical minus retrospective snapshot). Its eight-quarter interval crosses zero. Four-quarter blocks give **[−0.0118, +0.3234]** and twelve-quarter blocks give **[+0.0096, +0.2912]**. Four 2020 targets account for **58.3% of the cumulative signed error difference**. Excluding them from scoring reduces the mean difference to **+0.0579**. Scoring only chain-weight-era origins gives **+0.1265**; these fits still include earlier training observations. The intervals resample paired quarterly losses on their original calendar, preserving the missing quarter. Their sensitivity to block length limits any directional conclusion. [Paired calculations](./benchmarks/realtime_output/paired.py)

Real-time econometrics already establishes that revised releases can alter forecast evaluation and that the choice of vintage for model estimation matters. The systems contribution here is an executable check of **the version actually consumed**: hold the observation key fixed, replay the selected cell, and quantify the downstream effect on an explicitly dated sequence of fitted models. Transfer has been demonstrated on one macroeconomic series alongside the two relational ML tasks. [Stark and Croushore](https://www.philadelphiafed.org/the-economy/macroeconomics/forecasting-with-a-real-time-data-set-for-macroeconomists) · [Koenig, Dolmas and Piger](https://jeremypiger.com/assets/files/KDP_2003_RESTAT.pdf) · [Clements and Galvão](https://doi.org/10.1002/jae.2274)

## A 2022 title in a 2020 prediction

In RelBench’s `rel-stack/post-votes` regression task, a creation-time filter admits question **974** correctly. A validation prediction on October 1, 2020 should see its title *Questions about KL divergence?* The pinned RelBench snapshot instead contains *How to interpret KL divergence quantitatively?*, from revision **1333256** on April 29, 2022. Re-encoding that title reproduces the locally materialized GraphSAGE title vector. Re-encoding the title available at prediction time changes a coordinate by **0.594**. [Source revisions](./benchmarks/rel_stack_post_votes/post_snapshot_exposure.json) · [Tensor check](./benchmarks/rel_stack_post_votes/title_features.json)

```mermaid
flowchart LR
  A["2010 · post 974 created<br/>title revision 2043"] --> B["2020 · prediction cutoff<br/>revision 2043 still current"]
  B --> C["2021 · graph horizon"]
  C --> D["2022 · title edited<br/>revision 1333256"]
  D --> E["Pinned posts.Title → GloVe<br/>cached 2020 validation feature"]
```

## Does historical retraining change a held-out ranking?

In `rel-stack/post-post-related`, a source post is given and the model ranks existing posts by whether users will link to them in the next 91 days. This changes the prediction target, model family and endpoint from the GraphSAGE vote-count experiment. We chose this task because Title and Tags can be reconstructed at **both** ends of a recommendation. A future edit can affect a query, a candidate, or both. [Protocol recorded before scoring](https://github.com/Guoquan01/relfence/commit/8294b21e972ea54dfef51f82a853ad4cc56b226c) · [Official task and data replay](./benchmarks/rel_stack_post_related/README.md)

**Repairing a fitted model's inputs and retraining on those inputs gave different answers.** On the 258 held-out test queries, switching just the inference inputs from matched snapshot to historical reduced observed MAP@100 from **0.069023 to 0.057245**. Holding those historical inputs fixed and refitting the weights on historical training examples recovered **0.004139** MAP (paired 95% interval **+0.001036 to +0.007481**). The resulting historical pipeline scored **0.061384**. Its difference from the literal, unmasked snapshot pipeline was **−0.007609**, with an interval spanning zero. On validation the historical pipeline scored higher than the snapshot pipeline. These are different anchors and different sets of queries.

| Training / scoring inputs | Validation MAP@100 | Test MAP@100 |
| --- | ---: | ---: |
| Matched snapshot / matched snapshot | 0.066281 | 0.069023 |
| Matched snapshot / historical | 0.064908 | 0.057245 |
| Historical / matched snapshot | 0.074182 | 0.076530 |
| Historical / historical | 0.068524 | 0.061384 |
| Unmasked snapshot / unmasked snapshot | 0.066275 | 0.068992 |
| Historical popularity | 0.011437 | 0.006064 |

| Paired test contrast | MAP@100 difference | 95% interval | Improved / tied / worsened |
| --- | ---: | ---: | ---: |
| Historical pipeline minus matched snapshot pipeline | -0.007639 | [-0.021611, +0.005007] | 48 / 160 / 50 |
| Retraining at fixed historical inputs | +0.004139 | [+0.001036, +0.007481] | 55 / 183 / 20 |
| Input repair at fixed snapshot weights | -0.011778 | [-0.025562, +0.000092] | 15 / 188 / 55 |
| Retraining at fixed snapshot inputs | +0.007507 | [+0.002582, +0.013623] | 59 / 172 / 27 |
| Historical pipeline minus unmasked snapshot pipeline | -0.007609 | [-0.021591, +0.005021] | 48 / 160 / 50 |

All three fits started from zero weights. The shared negative sampler used seed 42. The three fits used identical training queries, negatives and regularization across 40 official training dates: **5,855 queries, 7,162 positive links, 458,368 pairwise comparisons**. Rebuilding titles and tags changed the actual feature differences in **168,211** comparisons. The historical fit assigned more weight to title-unigram similarity (3.99 → 4.46) and less to tag similarity (5.52 → 4.99) than the matched snapshot fit. The historical fit scored highest when supplied with archived snapshot inputs. Those inputs can contain later edits, so this crossing serves only as a diagnostic. The matched snapshot masks unavailable historical fields in both arms. The additional unmasked fit uses the original archived strings, including those with ambiguous history. [Training code](./benchmarks/rel_stack_post_related/train.py) · [Coefficients and per-date coverage](./benchmarks/rel_stack_post_related/receipt.json)

Validation ranked **324,981** eligible posts for each of **226** queries. Test ranked **333,893** posts for each of **258** queries with **359** positive links. At the January 1, 2021 test anchor, reconstructing available versions changed 871 titles and 3,961 tag fields in the catalog. Of these, 771 titles and 3,955 tag fields matched confirmed later edits or rollbacks. Post **55328** links to **202036** on January 29. Its archived title comes from a July 26 revision, months after the link. This source witness is independent of ranking success: the target stayed outside the top 100 in all six conditions. [Replay this example in DuckDB](./benchmarks/rel_stack_post_related/case.sql) · [Per-query destinations and relevance sets](./benchmarks/rel_stack_post_related/results.npz)

Intervals use 10,000 paired resamples of source-post queries with the trained models fixed. A tie means identical query average precision; recommended lists may still differ. The official evaluation includes only source posts with a future link, and some source posts or links recur across time. The results apply to this temporal ranking task, one seed, and its archive of surviving posts. The previous GraphSAGE experiment measures an inference-only repair on a regression task. Neither experiment alone estimates effects across databases. [Independent score and catalog check](./benchmarks/rel_stack_post_related/verify.py)

## What a creation-time scan misses

We compared the latest recorded title and tags at the cutoff with the final recorded revision and the published snapshot for all **156,230** validation questions. The lower bound counts a field only when the endpoints are unambiguous, their values differ, and the snapshot matches the later revision exactly. **4,879 distinct questions (3.12%)** qualify. On **4,172** of them at least one qualifying field even differs from its version at the January 2021 graph horizon. The post creation times pass the cutoff check in all these cases. A version-aware SQL baseline can reproduce this finding. The benchmark query reconstructs field versions from `postHistory`; the core L4 gate requires a selected version in its input lineage. Question 103347 provides a negative control: a later edit was rolled back to exactly the title already available at the cutoff. [Executable measurement](./benchmarks/rel_stack_post_votes/measure_post_snapshots.py) · [Full counts and rollback control](./benchmarks/rel_stack_post_votes/post_snapshot_exposure.json)

| Input field | Confirmed overwritten raw values | Cached vectors matching the final encoding | Cached vectors differing from the as-of encoding |
| --- | ---: | ---: | ---: |
| Title | 836 | 836 | 429 |
| Tags | 4,319 | 4,319 | 671 |

The tensor comparison uses maximum absolute coordinate difference greater than `1e-5`. Of 5,155 changed **field values**, only 1,100 met that threshold. Counts across fields can include the same question. Body text requires a comparison between the revision markup and rendered HTML. User-profile fields without adequate version evidence remain unresolved. Training-time column statistics are a separate exposure. [Title receipt](./benchmarks/rel_stack_post_votes/title_features.json) · [Tags receipt](./benchmarks/rel_stack_post_votes/tags_features.json) · [Preprocessing boundary](./benchmarks/rel_stack_post_votes/README.md#feature-preprocessing-and-regression-evaluation)

For question 974, the frozen epoch-1 model received both treatments in separate passes on the same 136-node, 170-edge graph. A hook verified the title vector at the encoder entry. Replacing only that title with its as-of encoding moved the prediction from **0.0007064163 to 0.0007064099**. This is within `1e-8` on the CPU run. The input violation is measurable even where the score barely moves. [Forward-pass receipt](./benchmarks/rel_stack_post_votes/title_witness.json)

## What changed when we restored historical features?

A seed-only check finds **4,879** validation questions with an overwritten title or tag. Following the sampled posts finds **33,445** questions with a qualifying field in their input (21.41% of validation). For **28,566** the evidence occurs solely on a neighbor. Post 974 illustrates how this happens: the first batch contains its title in its own sample and in those of questions 951 and 1130. A hook saw the historical encoding in all three slots. Each of those three raw predictions stayed exactly the same.

![Counts of validation questions with an overwrite, a changed encoding, and a changed prediction](./benchmarks/rel_stack_post_votes/final/version_repair.png)

Across all 156,230 questions, the intervention changed an encoded input in **8,736**, the raw prediction in **229**, and the clamped prediction in **103**. The mean absolute clamped score change was **0.00000521 votes**. For **49** questions it exceeded 0.0001 votes, a descriptive threshold shown in the figure. The largest shift was on question **252205**: reverting its sole qualifying field, the title, from revision **1398175** (2022) to **879592** (2018) raised its prediction from **0.55946 to 0.80498**. Its observed target was four votes. Across the 103 changed scores, the repair lowered absolute error for 49 questions and raised it for 54. [Per-question scores and revision keys](./benchmarks/rel_stack_post_votes/final/version_repair.npz) · [Figure source](./benchmarks/rel_stack_post_votes/plot_version_repair.py)

We scored each validation question twice on the same sampled graph with the same frozen epoch-10 weights. The retrospective audit used later edits to identify overwritten fields. Only a value recorded at or before the cutoff could supply a replacement. We re-encoded all 5,249 qualifying field values across the 324,981 posts visible by creation time, checked the published snapshot encoding against the cache, and treated every sampled occurrence whose historical vector differed by more than `1e-5` in any coordinate. This left 21 titles with positive differences at or below tolerance unchanged. Unrelated fields, edges, statistics and weights were held fixed. All natural raw predictions exactly matched the earlier archived run. [Evaluation code](./benchmarks/rel_stack_post_votes/evaluate_version_repair.py) · [Input checks and results](./benchmarks/rel_stack_post_votes/final/version_repair.json.gz)

| Validation cohort | Questions | Natural → repaired MAE | Natural → repaired nMAE | ΔMAE [95%] | ΔnMAE [95%] |
| --- | ---: | ---: | ---: | ---: | ---: |
| All validation | 156,230 | 0.05910543 → 0.05910274 | 0.1157974 → 0.1157921 | -2.691241e-06 [-7.809421e-06, 1.137303e-06] | -5.272588e-06 [-1.529995e-05, 2.228165e-06] |
| Any eligible slot | 33,445 | 0.09998886 → 0.09997629 | 0.1958948 → 0.1958702 | -1.257146e-05 [-3.60332e-05, 5.523323e-06] | -2.462958e-05 [-7.059504e-05, 1.082111e-05] |
| Seed only | 3,565 | 0.116467 → 0.1163693 | 0.2281782 → 0.2279869 | -9.764518e-05 [-0.0003156577, 6.164598e-05] | -0.0001913031 [-0.0006184259, 0.0001207747] |
| Neighbor only | 28,566 | 0.08995155 → 0.08995098 | 0.17623 → 0.1762289 | -5.742551e-07 [-1.280562e-06, 1.027572e-07] | -1.125061e-06 [-2.508834e-06, 2.013185e-07] |
| Seed and neighbor | 1,314 | 0.2734905 → 0.273448 | 0.5358134 → 0.53573 | -4.257481e-05 [-0.0001625, 8.210178e-05] | -8.341113e-05 [-0.0003183644, 0.000160851] |
| No eligible slot | 122,785 | 0.04796932 → 0.04796932 | 0.09397988 → 0.09397988 | 0 [0, 0] | 0 [0, 0] |
| Embedding changed | 8,736 | 0.1148113 → 0.1147632 | 0.2249344 → 0.2248402 | -4.812872e-05 [-0.0001383595, 1.919298e-05] | -9.429217e-05 [-0.0002710693, 3.760223e-05] |
| Zero label | 148,806 | 0.002340081 → 0.00233904 | 0.004584608 → 0.004582567 | -1.041639e-06 [-4.438497e-06, 1.114396e-06] | -2.040743e-06 [-8.695754e-06, 2.183287e-06] |
| Nonzero label | 7,424 | 1.196905 → 1.196869 | 2.344936 → 2.344866 | -3.575572e-05 [-0.0001191561, 2.442384e-05] | -7.005139e-05 [-0.0002334465, 4.785037e-05] |

The observed aggregate decrease is small, and the paired resampling interval spans zero. Each interval uses 10,000 paired resamples of questions on this single validation date. Shared neighbors can induce dependence. The same validation set selected this checkpoint; the intervention did not refit preprocessing, retrain weights or evaluate a held-out test split. [Independent source and score verifier](./benchmarks/rel_stack_post_votes/verify_version_repair.py) · [Reproduction commands](./benchmarks/rel_stack_post_votes/README.md#replay-the-historical-title-and-tags-repair)

### From version evidence to a CI verdict

For post 974 the adapter writes both authentic title revisions to Parquet and submits the selected version to the existing CLI. Selecting revision 1333256 yields `FAIL_LEAKAGE / L4` and independently replayable SQL. Selecting the corrected revision 2043 yields `PASS`. Omitting the version pointer yields `INSUFFICIENT_EVIDENCE`. [Three CLI outcomes](./benchmarks/rel_stack_post_votes/title_l4.json) · [Parquet adapter](./benchmarks/rel_stack_post_votes/verify_title_l4.py)

### How often does the same overwrite occur at training time?

Across 46 published training dates, **215,095 of 2,454,038 question–date pairs (8.77%)** have an evidenced overwrite of the title, tags, or both. Counting each question once gives **19,951 of 151,173**. The comparison reconstructs the version valid on each date and requires the archived post to match its latest recorded edit or rollback exactly. All 46 dates have at least one witness, but the same question can recur and the earliest dates have just one question. These are source exposures. Measuring what a fully historical training pipeline would learn requires rebuilding its features and retraining it. All post and revision identifiers in this report are keys in the pinned RelBench tables. [Per-date census](./benchmarks/rel_stack_post_votes/version_exposure_by_anchor.json) · [Interval query](./benchmarks/rel_stack_post_votes/version_exposure_by_anchor.py)

### Past-vote baselines

We counted archived upvote records in the 91 complete days before each anchor. The source provides vote dates at day resolution, so every vote dated on the anchor day is excluded. We fit the bins and clamp on the 2,302,865 training labels whose 91-day outcome windows ended strictly before validation. The published full-training target standard deviation supplies the nMAE unit. Among the fit observations the conditional median target was zero in every preceding-vote-count bin (0, 1, 2, 3, 4, 5+). On 156,230 validation questions this rule yields **MAE 0.061685, nMAE 0.120851**. Predicting the preceding count with the same training-derived clamp yields **0.106286, 0.208231**. With 95.25% zero labels, predicting zero is a competitive reference. [Rules and scores by label](./benchmarks/rel_stack_post_votes/history_baseline.json) · [Executable baseline](./benchmarks/rel_stack_post_votes/history_baseline.py) · [Stack Exchange vote-date definition](https://meta.stackexchange.com/questions/2677/database-schema-documentation-for-the-public-data-dump-and-sede/2678#votes)

## What a path adds when a timestamp already flags the row

Question **106561** had exactly one label-generating upvote, **1313881**, on December 21, 2020. That day user **2081**, registered in 2011, also left comment **622583** on the question. Both future events come from the pinned source. The experiment deliberately swaps them into matched neighborhoods. Checking their timestamps identifies both future records. Following the keys additionally identifies the vote as the label event and connects the prediction to the historical user through the future comment. [Replay the joins](./benchmarks/rel_stack_post_votes/paired_case.sql)

The matched swaps reserve historical siblings to preserve the slot, graph topology and foreign keys. The comment also carries other attributes from the replacement row. Full-validation results below use the final selected checkpoint. [Sampling protocol and single-question control](./benchmarks/rel_stack_post_votes/graphsage_interventions.md)

## Intervention coverage

The two arms have different coverage. Of the 7,424 questions with a future label vote, 5,753 have two eligible historical siblings in the source tables. For the comment-bridge arm, only 25 of 525 candidates do. The final sampled graph retained all 5,753 vote pairs and 23 comment pairs. Only 438 vote pairs and one comment pair changed the clamped prediction by more than 1e-8. [Eligibility counts and stratified evaluator](./benchmarks/rel_stack_post_votes/graphsage_interventions.md)

The final vote substitution reduced MAE relative to its matched historical replacement (0.059609 versus 0.059637 across all questions). The untouched sampler scored 0.059105 and the matched original scored 0.059602. The lower future-versus-historical error therefore does not indicate an improvement over the natural pipeline. Of the 438 vote pairs with a changed prediction, 270 lowered absolute error and 168 raised it. For the comment bridge, post 183758 was the only one of 23 eligible questions with a changed prediction. Its absolute error increased by 0.005884. The eligible-pair interval includes zero.

The numeric report is independently reproducible from the [paired receipt](./benchmarks/rel_stack_post_votes/final/paired.json.gz), [row predictions](./benchmarks/rel_stack_post_votes/final/paired.npz), and [ten-epoch selection history](./benchmarks/rel_stack_post_votes/final/training_receipt.json.gz). From the repository root, run `python benchmarks/rel_stack_post_votes/verify_graphsage_interventions.py --receipt benchmarks/rel_stack_post_votes/final/paired.json.gz --source-dir ./data/rel-stack`. This check requires DuckDB, NumPy and the pinned train/validation Parquet inputs.

## Final paired validation

Among ten epochs, epoch **10** had the lowest validation nMAE (0.115804, MAE 0.05910882). The paired experiment freezes this checkpoint (`803d9aaaf55aecb56ee44ad768d607ccfea740e081923af5aaaeaffb91cd9e75`) and evaluates the published validation anchor used for selection. Its resampled neighborhoods may differ from the checkpoint-selection pass.

The contrast is the future condition’s absolute error minus the matched historical condition’s absolute error. Negative values mean lower error with the future row. Each policy preserves the natural prediction for ineligible questions.

| Arm | Population | Questions | ΔMAE [95% resampling interval] | ΔnMAE [95% resampling interval] |
| --- | --- | ---: | ---: | ---: |
| A · vote | Policy · All validation | 156,230 | -2.856422e-05 [-3.68075e-05, -2.078665e-05] | -5.596206e-05 [-7.211201e-05, -4.072449e-05] |
| A · vote | Policy · Nonzero label | 7,424 | -0.000601103 [-0.0007778437, -0.0004375459] | -0.001177661 [-0.001523925, -0.0008572251] |
| A · vote | Policy · Zero label | 148,806 | 0 [0, 0] | 0 [0, 0] |
| A · vote | Paired · Eligible pairs | 5,753 | -0.0007756976 [-0.0009973065, -0.0005600816] | -0.001519721 [-0.001953889, -0.001097293] |
| A · vote | Paired · Nonzero label | 5,753 | -0.0007756976 [-0.0009973065, -0.0005600816] | -0.001519721 [-0.001953889, -0.001097293] |
| A · vote | Paired · Zero label | 0 | — | — |
| A · vote | Paired · Changed clamped prediction | 438 | -0.01018856 [-0.01297667, -0.007549482] | -0.01996108 [-0.02542345, -0.01479069] |
| B · comment bridge | Policy · All validation | 156,230 | 3.766008e-08 [0, 1.129802e-07] | 7.378235e-08 [0, 2.213471e-07] |
| B · comment bridge | Policy · Nonzero label | 7,424 | 7.925154e-07 [0, 2.377546e-06] | 1.552669e-06 [0, 4.658008e-06] |
| B · comment bridge | Policy · Zero label | 148,806 | 0 [0, 0] | 0 [0, 0] |
| B · comment bridge | Paired · Eligible pairs | 23 | 0.0002558102 [0, 0.0007674305] | 0.0005011747 [0, 0.001503524] |
| B · comment bridge | Paired · Nonzero label | 13 | 0.0004525872 [0, 0.001357762] | 0.0008866936 [0, 0.002660081] |
| B · comment bridge | Paired · Zero label | 10 | 0 [0, 0] | 0 [0, 0] |
| B · comment bridge | Paired · Changed clamped prediction | 1 | 0.005883634 (CI unavailable) | 0.01152702 (CI unavailable) |

Values are exact means over the evaluated rows. The percentile intervals resample questions in pairs (10,000 replicates, seed 42). They describe sensitivity to IID question resampling. Shared graph neighborhoods, other anchors, training seeds and checkpoint selection can introduce additional variation. The changed-prediction group is defined using the model outputs. Empty strata have no estimate.

The archive contains the absolute MAE and nMAE for each arm, condition and stratum. [Measured receipt](./benchmarks/rel_stack_post_votes/final/paired.json.gz) · [Raw paired predictions](./benchmarks/rel_stack_post_votes/final/paired.npz) · [Verification command](./benchmarks/rel_stack_post_votes/graphsage_interventions.md#reproduce-and-extend) · [Full rendered table](https://github.com/Guoquan01/relfence/blob/bea2aae44aaed2ff80510adba5fb5b03c2b818fe/REPORT.md#L132-L207)

## Replay the evidence

Install `duckdb==1.5.6` and run `python benchmarks/replay_findings.py`. It downloads missing pinned Parquet files, checks their SHA-256 digests, and executes the split-overlap control, title-version query and genuine vote/comment joins. With local inputs the replay took about six seconds on the development machine. A cold replay downloads about 1.15 GB. To reproduce the full 4,879-question count, run `python benchmarks/rel_stack_post_votes/measure_post_snapshots.py --source-dir data/rel-stack --out exposure.json` on the same files. Tensor checks require the pinned graph environment and local feature cache. [Replay script](./benchmarks/replay_findings.py) · [Graph environment](./benchmarks/rel_stack_post_votes/README.md)

The RelBench experiments cover two tasks on one pinned database. The Philadelphia Fed experiment exercises the version contract against a separately published revision archive. Performance comparisons use different targets and metrics within each domain. [Related systems and RelBench audits](./benchmarks/rel_stack_post_votes/related_work.md)
