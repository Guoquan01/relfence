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

The unmodified sampled prediction was 0.00062940. The matched arms reserve two historical siblings so one slot can be replaced while preserving topology and true foreign keys. The comment contrast includes both its time and its other cached attributes. This is a one-question pipeline check selected for eligibility, with no population confidence interval. The unmodified epoch-1 model's full-validation MAE was **0.05979** versus **0.06168** for the training-median predictor (zero). The full-validation effect of correcting historical text versions remains open. The final results below evaluate event substitutions with frozen features. [Control protocol and predictions](./benchmarks/rel_stack_post_votes/graphsage_interventions_smoke.json)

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

Prior work already establishes point-in-time retrieval, leakage audits, provenance and corrected RelBench splits. The evidence here connects a specific source revision to its encoded feature and separates row-level detection, prediction-level attribution, and measured model response. Evidence is scoped to one pinned dataset, task and implementation. [Comparison with prior work](./benchmarks/rel_stack_post_votes/related_work.md)
