# When a future edit enters a relational prediction

Two experiments on the pinned RelBench Stack Exchange archive trace the same failure from stored text to model behavior. A frozen GraphSAGE model shows how an edit reaches the inputs to neighboring predictions. A second task measures what happens when training examples are also rebuilt at their historical dates. [Regression input audit](#what-changed-when-we-restored-historical-features) · [Held-out ranking experiment](#does-historical-retraining-change-a-held-out-ranking)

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

<details><summary>Absolute MAE and nMAE by arm, condition and stratum</summary>

| Arm | Population | Condition | Questions | MAE [95% resampling interval] | nMAE [95% resampling interval] |
| --- | --- | --- | ---: | ---: | ---: |
| A · vote | Policy · All validation | unmodified sampler | 156,230 | 0.05910543 [0.05744787, 0.06081386] | 0.1157974 [0.1125499, 0.1191445] |
| A · vote | Policy · All validation | original | 156,230 | 0.05960157 [0.05792802, 0.06131542] | 0.1167694 [0.1134906, 0.1201271] |
| A · vote | Policy · All validation | historical | 156,230 | 0.05963747 [0.05796397, 0.06135218] | 0.1168397 [0.1135611, 0.1201991] |
| A · vote | Policy · All validation | future | 156,230 | 0.0596089 [0.05793586, 0.06132177] | 0.1167837 [0.113506, 0.1201395] |
| A · vote | Policy · All validation | train median zero | 156,230 | 0.0616847 [0.05987326, 0.06354093] | 0.1208506 [0.1173017, 0.1244873] |
| A · vote | Policy · Nonzero label | unmodified sampler | 7,424 | 1.196905 [1.174675, 1.221041] | 2.344936 [2.301383, 2.392221] |
| A · vote | Policy · Nonzero label | original | 7,424 | 1.207346 [1.185114, 1.231428] | 2.365391 [2.321836, 2.412572] |
| A · vote | Policy · Nonzero label | historical | 7,424 | 1.208101 [1.185898, 1.232197] | 2.366871 [2.323371, 2.41408] |
| A · vote | Policy · Nonzero label | future | 7,424 | 1.2075 [1.185278, 1.231602] | 2.365693 [2.322157, 2.412914] |
| A · vote | Policy · Nonzero label | train median zero | 7,424 | 1.298087 [1.273572, 1.324488] | 2.543169 [2.49514, 2.594892] |
| A · vote | Policy · Zero label | unmodified sampler | 148,806 | 0.002340081 [0.002125707, 0.002560147] | 0.004584608 [0.004164613, 0.005015754] |
| A · vote | Policy · Zero label | original | 148,806 | 0.002340081 [0.002125707, 0.002560147] | 0.004584608 [0.004164613, 0.005015754] |
| A · vote | Policy · Zero label | historical | 148,806 | 0.002340081 [0.002125707, 0.002560147] | 0.004584608 [0.004164613, 0.005015754] |
| A · vote | Policy · Zero label | future | 148,806 | 0.002340081 [0.002125707, 0.002560147] | 0.004584608 [0.004164613, 0.005015754] |
| A · vote | Policy · Zero label | train median zero | 148,806 | 0 [0, 0] | 0 [0, 0] |
| A · vote | Paired · Eligible pairs | unmodified sampler | 5,753 | 1.230631 [1.202334, 1.260239] | 2.411012 [2.355572, 2.469018] |
| A · vote | Paired · Eligible pairs | original | 5,753 | 1.244105 [1.215739, 1.273727] | 2.437408 [2.381836, 2.495443] |
| A · vote | Paired · Eligible pairs | historical | 5,753 | 1.24508 [1.216706, 1.274651] | 2.439318 [2.383729, 2.497254] |
| A · vote | Paired · Eligible pairs | future | 5,753 | 1.244304 [1.215969, 1.273918] | 2.437798 [2.382286, 2.495818] |
| A · vote | Paired · Eligible pairs | train median zero | 5,753 | 1.361203 [1.330436, 1.39336] | 2.666823 [2.606546, 2.729824] |
| A · vote | Paired · Nonzero label | unmodified sampler | 5,753 | 1.230631 [1.202334, 1.260239] | 2.411012 [2.355572, 2.469018] |
| A · vote | Paired · Nonzero label | original | 5,753 | 1.244105 [1.215739, 1.273727] | 2.437408 [2.381836, 2.495443] |
| A · vote | Paired · Nonzero label | historical | 5,753 | 1.24508 [1.216706, 1.274651] | 2.439318 [2.383729, 2.497254] |
| A · vote | Paired · Nonzero label | future | 5,753 | 1.244304 [1.215969, 1.273918] | 2.437798 [2.382286, 2.495818] |
| A · vote | Paired · Nonzero label | train median zero | 5,753 | 1.361203 [1.330436, 1.39336] | 2.666823 [2.606546, 2.729824] |
| A · vote | Paired · Zero label | unmodified sampler | 0 | — | — |
| A · vote | Paired · Zero label | original | 0 | — | — |
| A · vote | Paired · Zero label | historical | 0 | — | — |
| A · vote | Paired · Zero label | future | 0 | — | — |
| A · vote | Paired · Zero label | train median zero | 0 | — | — |
| A · vote | Paired · Changed clamped prediction | unmodified sampler | 438 | 1.026684 [0.932205, 1.127432] | 2.011444 [1.826345, 2.208827] |
| A · vote | Paired · Changed clamped prediction | original | 438 | 1.176602 [1.081643, 1.278168] | 2.30516 [2.119119, 2.504144] |
| A · vote | Paired · Changed clamped prediction | historical | 438 | 1.189368 [1.093902, 1.291181] | 2.33017 [2.143137, 2.529638] |
| A · vote | Paired · Changed clamped prediction | future | 438 | 1.17918 [1.084064, 1.280938] | 2.310209 [2.123863, 2.509571] |
| A · vote | Paired · Changed clamped prediction | train median zero | 438 | 1.627854 [1.534247, 1.726027] | 3.189236 [3.005844, 3.381575] |
| B · comment bridge | Policy · All validation | unmodified sampler | 156,230 | 0.05910543 [0.05744787, 0.06081386] | 0.1157974 [0.1125499, 0.1191445] |
| B · comment bridge | Policy · All validation | original | 156,230 | 0.05910541 [0.05744787, 0.06081384] | 0.1157973 [0.1125499, 0.1191444] |
| B · comment bridge | Policy · All validation | historical | 156,230 | 0.05910538 [0.05744787, 0.06081382] | 0.1157973 [0.1125499, 0.1191444] |
| B · comment bridge | Policy · All validation | future | 156,230 | 0.05910542 [0.05744787, 0.06081385] | 0.1157973 [0.1125499, 0.1191444] |
| B · comment bridge | Policy · All validation | train median zero | 156,230 | 0.0616847 [0.05987326, 0.06354093] | 0.1208506 [0.1173017, 0.1244873] |
| B · comment bridge | Policy · Nonzero label | unmodified sampler | 7,424 | 1.196905 [1.174675, 1.221041] | 2.344936 [2.301383, 2.392221] |
| B · comment bridge | Policy · Nonzero label | original | 7,424 | 1.196905 [1.174673, 1.221039] | 2.344935 [2.30138, 2.392219] |
| B · comment bridge | Policy · Nonzero label | historical | 7,424 | 1.196904 [1.174671, 1.221038] | 2.344934 [2.301376, 2.392216] |
| B · comment bridge | Policy · Nonzero label | future | 7,424 | 1.196905 [1.174674, 1.22104] | 2.344936 [2.301382, 2.39222] |
| B · comment bridge | Policy · Nonzero label | train median zero | 7,424 | 1.298087 [1.273572, 1.324488] | 2.543169 [2.49514, 2.594892] |
| B · comment bridge | Policy · Zero label | unmodified sampler | 148,806 | 0.002340081 [0.002125707, 0.002560147] | 0.004584608 [0.004164613, 0.005015754] |
| B · comment bridge | Policy · Zero label | original | 148,806 | 0.002340081 [0.002125707, 0.002560147] | 0.004584608 [0.004164613, 0.005015754] |
| B · comment bridge | Policy · Zero label | historical | 148,806 | 0.002340081 [0.002125707, 0.002560147] | 0.004584608 [0.004164613, 0.005015754] |
| B · comment bridge | Policy · Zero label | future | 148,806 | 0.002340081 [0.002125707, 0.002560147] | 0.004584608 [0.004164613, 0.005015754] |
| B · comment bridge | Policy · Zero label | train median zero | 148,806 | 0 [0, 0] | 0 [0, 0] |
| B · comment bridge | Paired · Eligible pairs | unmodified sampler | 23 | 0.577272 [0.3598807, 0.8067179] | 1.130972 [0.7050661, 1.580495] |
| B · comment bridge | Paired · Eligible pairs | original | 23 | 0.5771331 [0.3597418, 0.8064402] | 1.1307 [0.704794, 1.57995] |
| B · comment bridge | Paired · Eligible pairs | historical | 23 | 0.5769595 [0.3595682, 0.8060929] | 1.13036 [0.7044538, 1.57927] |
| B · comment bridge | Paired · Eligible pairs | future | 23 | 0.5772153 [0.359824, 0.8066045] | 1.130861 [0.704955, 1.580272] |
| B · comment bridge | Paired · Eligible pairs | train median zero | 23 | 0.6086957 [0.3913043, 0.826087] | 1.192536 [0.7666303, 1.618442] |
| B · comment bridge | Paired · Nonzero label | unmodified sampler | 13 | 1.021327 [0.833213, 1.230769] | 2.00095 [1.632403, 2.411282] |
| B · comment bridge | Paired · Nonzero label | original | 13 | 1.021082 [0.8324759, 1.230769] | 2.000469 [1.630959, 2.411282] |
| B · comment bridge | Paired · Nonzero label | historical | 13 | 1.020774 [0.8315541, 1.230769] | 1.999867 [1.629153, 2.411282] |
| B · comment bridge | Paired · Nonzero label | future | 13 | 1.021227 [0.8329119, 1.230769] | 2.000754 [1.631813, 2.411282] |
| B · comment bridge | Paired · Nonzero label | train median zero | 13 | 1.076923 [1, 1.230769] | 2.109871 [1.959166, 2.411282] |
| B · comment bridge | Paired · Zero label | unmodified sampler | 10 | 0 [0, 0] | 0 [0, 0] |
| B · comment bridge | Paired · Zero label | original | 10 | 0 [0, 0] | 0 [0, 0] |
| B · comment bridge | Paired · Zero label | historical | 10 | 0 [0, 0] | 0 [0, 0] |
| B · comment bridge | Paired · Zero label | future | 10 | 0 [0, 0] | 0 [0, 0] |
| B · comment bridge | Paired · Zero label | train median zero | 10 | 0 [0, 0] | 0 [0, 0] |
| B · comment bridge | Paired · Changed clamped prediction | unmodified sampler | 1 | 0.2772561 (CI unavailable) | 0.5431908 (CI unavailable) |
| B · comment bridge | Paired · Changed clamped prediction | original | 1 | 0.274062 (CI unavailable) | 0.5369331 (CI unavailable) |
| B · comment bridge | Paired · Changed clamped prediction | historical | 1 | 0.2700678 (CI unavailable) | 0.5291077 (CI unavailable) |
| B · comment bridge | Paired · Changed clamped prediction | future | 1 | 0.2759514 (CI unavailable) | 0.5406348 (CI unavailable) |
| B · comment bridge | Paired · Changed clamped prediction | train median zero | 1 | 1 (CI unavailable) | 1.959166 (CI unavailable) |

</details>

## Replay the evidence

Install `duckdb==1.5.6` and run `python benchmarks/replay_findings.py`. It downloads missing pinned Parquet files, checks their SHA-256 digests, and executes the split-overlap control, title-version query and genuine vote/comment joins. With local inputs the replay took about six seconds on the development machine. A cold replay downloads about 1.15 GB. To reproduce the full 4,879-question count, run `python benchmarks/rel_stack_post_votes/measure_post_snapshots.py --source-dir data/rel-stack --out exposure.json` on the same files. Tensor checks require the pinned graph environment and local feature cache. [Replay script](./benchmarks/replay_findings.py) · [Graph environment](./benchmarks/rel_stack_post_votes/README.md)

Prior work already establishes point-in-time retrieval, leakage audits, provenance and corrected RelBench splits. The evidence here connects a specific source revision to its encoded feature and separates row-level detection, prediction-level attribution, and measured model response. The public measurements cover two tasks and two model families on one pinned database. [Comparison with prior work](./benchmarks/rel_stack_post_votes/related_work.md)
