"""Replay the completed version repair census from pinned inputs and raw predictions."""

import argparse
import gzip
import hashlib
import json
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path

import duckdb
import numpy as np

if __package__:
    from .verify_graphsage_interventions import check, checked_array, compare, file_sha256
else:
    from verify_graphsage_interventions import check, checked_array, compare, file_sha256


ROOT = Path(__file__).resolve().parent
FINAL = ROOT / "final"
FIELDS = ("Tags", "Title")
COHORTS = {
    "all_validation": "All validation",
    "exposed": "Any eligible slot",
    "seed_only": "Seed only",
    "neighbor_only": "Neighbor only",
    "seed_and_neighbor": "Seed and neighbor",
    "unexposed": "No eligible slot",
    "embedding_changed": "Embedding changed",
    "zero_label": "Zero label",
    "nonzero_label": "Nonzero label",
}
TRAIN = "tasks/post-votes/train.parquet"
VALIDATION = "tasks/post-votes/val.parquet"


def read_json(path):
    data = path.read_bytes()
    return json.loads(gzip.decompress(data) if path.suffix == ".gz" else data)


def expected_candidates(db, source_dir, cutoff):
    # First find endpoint timestamps using metadata alone. Join text only after selecting
    # those endpoints, and reject ties before comparing any snapshot values.
    return db.execute("""
        WITH parameters AS (SELECT ?::TIMESTAMP_NS AS cutoff),
        history AS NOT MATERIALIZED (
            SELECT Id, PostId, CreationDate, PostHistoryTypeId, Text,
                   CASE WHEN PostHistoryTypeId IN (1, 4, 7) THEN 'Title' ELSE 'Tags' END AS field
            FROM read_parquet(?)
            WHERE PostHistoryTypeId IN (1, 3, 4, 6, 7, 9)
        ), endpoints AS (
            SELECT PostId, field,
                   max(CreationDate) FILTER (WHERE CreationDate <= cutoff) AS as_of_time,
                   max(CreationDate) AS final_time
            FROM history CROSS JOIN parameters
            GROUP BY PostId, field
            HAVING count(*) = count(CreationDate) AND as_of_time IS NOT NULL
               AND final_time > max(cutoff)
        ), unique_endpoints AS (
            SELECT h.PostId, h.field,
                   min(h.Id) FILTER (WHERE h.CreationDate = as_of_time) AS as_of_id,
                   min(h.Id) FILTER (WHERE h.CreationDate = final_time) AS final_id,
                   min(h.Text) FILTER (WHERE h.CreationDate = as_of_time) AS as_of_text,
                   min(h.Text) FILTER (WHERE h.CreationDate = final_time) AS final_text,
                   min(h.PostHistoryTypeId) FILTER (WHERE h.CreationDate = final_time) AS final_type
            FROM history h JOIN endpoints e ON h.PostId = e.PostId AND h.field = e.field
                AND h.CreationDate IN (e.as_of_time, e.final_time)
            GROUP BY h.PostId, h.field
            HAVING count(*) FILTER (WHERE h.CreationDate = as_of_time) = 1
               AND count(*) FILTER (WHERE h.CreationDate = final_time) = 1
        )
        SELECT e.PostId, e.field, e.as_of_id, e.final_id
        FROM unique_endpoints e JOIN read_parquet(?) p ON p.Id = e.PostId CROSS JOIN parameters
        WHERE p.CreationDate <= cutoff AND final_type IN (4, 6, 7, 9)
          AND final_text = CASE WHEN e.field = 'Title' THEN p.Title ELSE p.Tags END
          AND final_text <> as_of_text
        ORDER BY e.PostId, e.field
    """, [cutoff, str(source_dir / "db/postHistory.parquet"), str(source_dir / "db/posts.parquet")]).fetchall()


def archived_candidates(artifact):
    candidate_posts = checked_array(artifact, "candidate_post_id", "iu")
    count = len(candidate_posts)
    fields = artifact["candidate_field"]
    check(fields.shape == (count,) and fields.dtype.kind == "U" and set(fields) == set(FIELDS),
          "Invalid candidate field array")
    as_of = checked_array(artifact, "candidate_as_of_history_id", "iu", count)
    final = checked_array(artifact, "candidate_final_history_id", "iu", count)
    keys = list(zip(candidate_posts, fields, strict=True))
    check(keys == sorted(set(keys)), "Candidate post and field keys must be unique and sorted")
    return list(zip(candidate_posts, fields, as_of, final, strict=True))


def verify_coverage(report, artifact, candidates, post_ids):
    count = len(post_ids)
    candidate_count = len(candidates)
    fields = artifact["candidate_field"]
    candidate_posts = artifact["candidate_post_id"]

    changed = checked_array(artifact, "candidate_embedding_changed", "b", candidate_count)
    distances = checked_array(artifact, "candidate_cache_as_of_max_abs_difference", "f", candidate_count)
    residuals = checked_array(artifact, "candidate_cache_snapshot_max_abs_residual", "f", candidate_count)
    tolerance = report["embedding_absolute_tolerance"]
    check(np.all(distances >= 0) and np.all((residuals >= 0) & (residuals <= tolerance))
          and np.array_equal(changed, distances > tolerance),
          "Embedding distances do not support the reported treatment flags or snapshot parity")
    seed_exposed = np.zeros(count, dtype=bool)
    neighbor_exposed = np.zeros(count, dtype=bool)
    embedding_changed = np.zeros(count, dtype=bool)
    seed_membership = np.isin(candidate_posts, post_ids)
    by_field = {}
    for field in FIELDS:
        name = field.lower()
        selected = fields == field
        changed_field = selected & changed
        coverage = by_field[field] = {
            "field_rows": int(selected.sum()),
            "embedding_changed_field_rows": int(changed_field.sum()),
            "validation_seed_field_rows": int((seed_membership & selected).sum()),
        }
        evidence = report["embedding_evidence"][field]
        compare(f"{field}.cache_snapshot_max_abs_residual", evidence["cache_snapshot_max_abs_residual"],
                float(residuals[selected].max()))
        compare(f"{field}.cache_as_of_max_abs_difference", evidence["cache_as_of_max_abs_difference"],
                float(distances[selected].max()))
        check(evidence["cache_as_of_exactly_equal"] == np.count_nonzero(selected & (distances == 0))
              and evidence["cache_as_of_positive_at_or_below_tolerance"]
              == np.count_nonzero(selected & (distances > 0) & ~changed),
              f"{field}: embedding comparison counts do not match the candidate distances")
        for placement, exposed in (("seed", seed_exposed), ("neighbor", neighbor_exposed)):
            slots = checked_array(artifact, f"{name}_{placement}_slots", "iu", count)
            changed_slots = checked_array(artifact, f"{name}_{placement}_changed_slots", "iu", count)
            candidate_slots = checked_array(artifact, f"candidate_{placement}_slots", "iu", candidate_count)
            check((slots >= 0).all() and (changed_slots >= 0).all() and (changed_slots <= slots).all()
                  and (candidate_slots >= 0).all(), f"Invalid {field} {placement} slot counts")
            if placement == "seed":
                check(np.array_equal(candidate_slots, seed_membership)
                      and np.array_equal(slots, np.isin(post_ids, candidate_posts[selected]))
                      and np.array_equal(changed_slots, np.isin(post_ids, candidate_posts[changed_field])),
                      f"{field} seed coverage does not match eligible validation IDs")
            check(slots.sum() == candidate_slots[selected].sum()
                  and changed_slots.sum() == candidate_slots[changed_field].sum(),
                  f"{field} {placement} coverage does not reconcile across validation rows and candidates")
            exposed |= slots > 0
            embedding_changed |= changed_slots > 0
            coverage[f"{placement}_slots"] = int(slots.sum())
            coverage[f"{placement}_changed_slots"] = int(changed_slots.sum())
    for key, expected in (("seed_exposed", seed_exposed), ("neighbor_exposed", neighbor_exposed),
                          ("embedding_changed", embedding_changed)):
        check(np.array_equal(checked_array(artifact, key, "b", count), expected),
              f"{key} does not match per-row slot counts")
    return seed_exposed, neighbor_exposed, embedding_changed, by_field


def verify_forward_evidence(report, artifact, posts, candidates, changed):
    batch_size = report["sampler"]["batch_size"]
    starts = np.arange(0, len(posts), batch_size)
    repaired = int(np.count_nonzero(np.logical_or.reduceat(changed, starts)))
    check(report["same_batch_checks"] == {"sampled_batches": len(starts), "repaired_forwards": repaired,
                                          "unchanged_batches": len(starts) - repaired},
          "Forward counts do not match validation batches and embedding changes")

    witness = report["repeated_post_witness"]
    field, post = witness["field"], witness["post_id"]
    version = (post, field, witness["as_of_history_id"], witness["final_history_id"])
    check(version in candidates and artifact["candidate_embedding_changed"][candidates.index(version)],
          "Repeated-post witness does not identify an eligible changed version")
    batch, local_slots = witness["batch"], witness["local_slots"]
    check(1 <= batch <= len(starts) and len(set(local_slots)) == len(local_slots) >= 2
          and all(slot >= 0 for slot in local_slots) and not all(witness["is_seed_slot"])
          and witness["snapshot_restore_exact"] is True,
          "Missing distinct witness slots or exact restoration control")
    start = starts[batch - 1]
    batch_posts = posts[start:start + batch_size].tolist()
    seed_slots = len(batch_posts)
    roles = list(zip(witness["seed_post_ids"], witness["is_seed_slot"], strict=True))
    for slot, (seed, is_seed) in zip(local_slots, roles, strict=True):
        check(seed in batch_posts and is_seed == (slot < seed_slots)
              and (not is_seed or batch_posts[slot] == seed == post),
              "Witness slot does not match its validation batch and placement")
    for (seed, is_seed), occurrences in Counter(roles).items():
        role = "seed" if is_seed else "neighbor"
        slots = artifact[f"{field.lower()}_{role}_changed_slots"]
        check(slots[start + batch_posts.index(seed)] >= occurrences, "Witness seed has too few matching changed slots")
    witness_rows = [start + batch_posts.index(seed) for seed, _ in roles]
    for key in ("natural_raw", "repaired_raw"):
        check(np.array_equal(witness[key], artifact[key][witness_rows]), f"Witness {key} differs from the archive")
    distance = artifact["candidate_cache_as_of_max_abs_difference"][candidates.index(version)]
    compare("repeated_post_witness.embedding_max_abs_difference", witness["embedding_max_abs_difference"],
            float(distance))


def interval(differences, seed, resamples):
    count = len(differences)
    if count < 2:
        return None
    if not differences.any():
        return [0.0, 0.0]
    rng = np.random.default_rng(seed)
    means = np.empty(resamples)
    for start in range(0, resamples, 16):
        size = min(16, resamples - start)
        indices = rng.integers(count, size=(size, count), dtype=np.int32)
        # Directly gather the paired differences, independently of the evaluator's weights.
        means[start:start + size] = differences[indices].mean(axis=1)
    return np.quantile(means, [0.025, 0.975], method="linear").tolist()


def verify_cohorts(report, artifact, labels, natural, repaired, slots, check_intervals):
    seed, neighbor, changed, _ = slots
    check(np.array_equal(natural[~changed], repaired[~changed]),
          "Repaired prediction changed without an embedding change")
    masks = {
        "all_validation": np.ones(len(labels), dtype=bool),
        "exposed": seed | neighbor,
        "seed_only": seed & ~neighbor,
        "neighbor_only": neighbor & ~seed,
        "seed_and_neighbor": seed & neighbor,
        "unexposed": ~seed & ~neighbor,
        "embedding_changed": changed,
        "zero_label": labels == 0,
        "nonzero_label": labels != 0,
    }
    natural_clamped, repaired_clamped = np.clip((natural, repaired), *report["prediction_clamp"])
    natural_errors = np.abs(natural_clamped - labels)
    repaired_errors = np.abs(repaired_clamped - labels)
    differences = repaired_errors - natural_errors
    check(np.array_equal(differences, checked_array(artifact, "absolute_error_difference", "f", len(labels))),
          "Per-row clamped absolute error differences are inconsistent")
    std = report["nmae_train_std"]
    check(report["bootstrap_seed"] == 42 and report["bootstrap_resamples"] == 10_000,
          "Unexpected question bootstrap configuration")

    check(report["cohorts"].keys() == masks.keys(), "Unexpected repair cohorts")
    for name, mask in masks.items():
        count = int(mask.sum())
        row = report["cohorts"][name]
        shifts = np.abs(natural_clamped[mask] - repaired_clamped[mask])
        check(row["count"] == count, f"{name}: inconsistent cohort size")
        check(row["raw_prediction_changes"] == np.count_nonzero(natural[mask] != repaired[mask])
              and row["clamped_prediction_changes"] == np.count_nonzero(shifts),
              f"{name}: inconsistent prediction change counts")
        compare(f"{name}.mean_absolute_clamped_prediction_change", row["mean_absolute_clamped_prediction_change"],
                float(shifts.mean()) if count else None)
        compare(f"{name}.max_absolute_clamped_prediction_change", row["max_absolute_clamped_prediction_change"],
                float(shifts.max()) if count else None)
        for mae, nmae, errors in (("natural_mae", "natural_nmae", natural_errors),
                                  ("repaired_mae", "repaired_nmae", repaired_errors),
                                  ("mae_difference", "nmae_difference", differences)):
            value = float(errors[mask].mean()) if count else None
            compare(f"{name}.{mae}", row[mae], value)
            compare(f"{name}.{nmae}", row[nmae], None if value is None else value / std)
        if check_intervals:
            bounds = interval(differences[mask], report["bootstrap_seed"], report["bootstrap_resamples"])
            compare(f"{name}.mae_difference_ci95", row["mae_difference_ci95"], bounds)
            compare(f"{name}.nmae_difference_ci95", row["nmae_difference_ci95"],
                    None if bounds is None else [value / std for value in bounds])


def verify_source(report, source_dir, cutoff, post_ids, targets, candidates):
    for name, sha256 in report["source_sha256"].items():
        check(file_sha256(source_dir / name) == sha256, f"Pinned source SHA-256 mismatch: {name}")
    with duckdb.connect(config={"threads": 1}) as db:
        anchors, posts, labels = zip(*db.execute("""
            SELECT timestamp, PostId, popularity
            FROM read_parquet(?, file_row_number=true) ORDER BY file_row_number
        """, [str(source_dir / VALIDATION)]).fetchall(), strict=True)
        check(set(anchors) == {cutoff} and np.array_equal(posts, post_ids) and np.array_equal(labels, targets),
              "Repair IDs, anchors or labels differ from the ordered validation Parquet")
        std, limits = db.execute("""
            SELECT stddev_samp(popularity), quantile_cont(popularity, [0.02, 0.98]) FROM read_parquet(?)
        """, [str(source_dir / TRAIN)]).fetchone()
        compare("nmae_train_std", report["nmae_train_std"], std)
        compare("prediction_clamp", report["prediction_clamp"], limits)
        check(candidates == expected_candidates(db, source_dir, cutoff),
              "Repair candidates differ from the pinned as-of and final revisions")
        visible_posts, = db.execute("""
            SELECT count(*) FROM read_parquet(?) WHERE CreationDate <= ?::TIMESTAMP_NS
        """, [str(source_dir / "db/posts.parquet"), cutoff]).fetchone()
        check(visible_posts == report["candidate_counts"]["posts_visible_at_anchor"],
              "Visible post count differs from the pinned source")


def verify(receipt, source_dir=None, *, row_artifact=None, checkpoint=None, check_intervals=True):
    report = read_json(receipt)
    baseline = read_json(FINAL / "paired.json.gz")
    training_bytes = gzip.decompress((FINAL / "training_receipt.json.gz").read_bytes())
    training = json.loads(training_bytes)
    selection = training["checkpoint"]
    history = training["history"]
    check(report["training_complete"] and not report.get("smoke", False) and training["complete"]
          and len(history) == 10 and baseline["training_complete"] and not baseline["smoke"],
          "Expected the full validation census and completed training")
    selected = min(history, key=lambda row: (row["nmae"], -row["epoch"]))
    check(all(selection[k] == selected[k] for k in ("epoch", "mae", "nmae"))
          and report["checkpoint"] == baseline["checkpoint"] == selection,
          "Repair does not use the final validation-selected checkpoint")
    check(report["training_receipt_sha256"] == baseline["training_receipt_sha256"]
          == hashlib.sha256(training_bytes).hexdigest(), "Training receipt SHA-256 mismatch")
    if source_dir is not None:
        weights = checkpoint or FINAL / selection["file"]
        check(file_sha256(weights) == selection["sha256"], "Checkpoint file SHA-256 mismatch")
    for key in ("task", "dataset_revision", "relbench_commit", "source_sha256", "feature_cache_sha256",
                "validation_rows", "prediction_clamp", "nmae_train_std", "runtime", "torch_threads", "graph_horizon"):
        check(report[key] == baseline[key], f"Repair provenance differs from the final evaluation for {key}")
    check(report["example_sha256"] == training["example_sha256"]
          and report["example_sha256"]["model.py"] == baseline["example_model_sha256"]
          and report["glove_sha256"] == training["glove_sha256"], "Model or embedding provenance mismatch")
    for key, expected in baseline["sampler"].items():
        check(report["sampler"][key] == expected, f"Repair sampler differs from the final evaluation for {key}")

    baseline_path = FINAL / baseline["row_artifact"]["file"]
    row_artifact = row_artifact or receipt.with_name(report["row_artifact"]["file"])
    for path, provenance in ((baseline_path, baseline), (row_artifact, report)):
        check(file_sha256(path) == provenance["row_artifact"]["sha256"], f"Row artifact SHA-256 mismatch: {path.name}")
    check(report["natural_parity"] == {"reference_sha256": baseline["row_artifact"]["sha256"],
                                       "exact_equal": True, "max_abs_difference": 0.0},
          "Natural parity receipt disagrees with the final paired archive")
    check(report["embedding_absolute_tolerance"] == 1e-5, "Unexpected embedding change threshold")
    check(report["contrast"] == "repaired minus natural absolute error", "Unexpected repair contrast direction")

    cutoff = datetime.fromisoformat(read_json(ROOT / "manifest.json")["validation_cutoff"])
    check(datetime.fromisoformat(report["validation_anchor"]) == cutoff, "Unexpected validation anchor")
    count = report["validation_rows"]
    with np.load(row_artifact, allow_pickle=False) as artifact, np.load(baseline_path, allow_pickle=False) as previous:
        post_ids = checked_array(artifact, "post_id", "iu", count)
        targets = checked_array(artifact, "label", "iu", count)
        check(len(np.unique(post_ids)) == count and np.array_equal(previous["post_id"], post_ids)
              and np.array_equal(previous["label"], targets), "Repair IDs or labels differ from the paired archive")
        natural = checked_array(artifact, "natural_raw", "f", count)
        repaired = checked_array(artifact, "repaired_raw", "f", count)
        check(np.array_equal(natural, previous["unmodified_sampler"]),
              "Natural predictions differ from the final paired archive")
        candidates = archived_candidates(artifact)
        if source_dir is not None:
            verify_source(report, source_dir, cutoff, post_ids, targets, candidates)
        slots = verify_coverage(report, artifact, candidates, post_ids)
        candidate_counts = {"field_rows": len(candidates), "distinct_posts": len({row[0] for row in candidates}),
                            "by_field": slots[-1]}
        check(all(report["candidate_counts"][k] == v for k, v in candidate_counts.items()),
              "Repair candidate counts differ from replayed coverage")
        verify_forward_evidence(report, artifact, post_ids, candidates, slots[2])
        verify_cohorts(report, artifact, targets, natural, repaired, slots, check_intervals)
    return {"verification": "pinned source, checkpoint and archived arithmetic" if source_dir else "archived arithmetic only",
            "intervals_recomputed": check_intervals, "validation_rows": count, "checkpoint": selection,
            "natural_predictions_equal_paired_archive": True, "candidate_counts": candidate_counts,
            "cohorts": report["cohorts"]}


def render_cohorts(cohorts):
    def number(value):
        return "—" if value is None else f"{value:.7g}"

    lines = [
        "| Validation cohort | Questions | Natural → repaired MAE | Natural → repaired nMAE | ΔMAE [95%] | ΔnMAE [95%] |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for cohort, label in COHORTS.items():
        row = cohorts[cohort]
        scores, differences = [], []
        for metric in ("mae", "nmae"):
            scores.append(f"{number(row[f'natural_{metric}'])} → {number(row[f'repaired_{metric}'])}")
            delta = number(row[f"{metric}_difference"])
            bounds = row[f"{metric}_difference_ci95"]
            differences.append(delta if bounds is None else f"{delta} [{', '.join(map(number, bounds))}]")
        lines.append(f"| {label} | {row['count']:,} | {' | '.join(scores + differences)} |")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--source-dir", type=Path, help="replay the pinned raw Parquet and arithmetic")
    inputs.add_argument("--rows-only", action="store_true", help="check archived prediction arithmetic")
    parser.add_argument("--receipt", required=True, type=Path)
    parser.add_argument("--row-artifact", type=Path)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--markdown", action="store_true", help="render the verified validation table")
    args = parser.parse_args()
    if args.rows_only and args.checkpoint is not None:
        parser.error("--checkpoint requires --source-dir")
    result = verify(args.receipt, args.source_dir, row_artifact=args.row_artifact, checkpoint=args.checkpoint)
    if args.markdown:
        sys.stdout.buffer.write((render_cohorts(result["cohorts"]) + "\n").encode("utf-8"))
    else:
        print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
