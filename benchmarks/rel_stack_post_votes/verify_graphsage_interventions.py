"""Recompute a full validation intervention receipt from its raw prediction arrays."""

import argparse
import gzip
import hashlib
import json
import math
from pathlib import Path

import duckdb
import numpy as np


ARMS = ("A_vote", "B_comment_bridge")
CONDITIONS = ("unmodified_sampler", "original", "historical", "future", "train_median_zero")
CONTRASTS = (("original", "unmodified_sampler"), ("historical", "original"),
             ("future", "original"), ("future", "historical"))
MAE_INTERVAL = "mae_percentile_bootstrap_95_ci"
NMAE_INTERVAL = "nmae_percentile_bootstrap_95_ci"


def check(condition, message):
    if not condition:
        raise ValueError(message)


def compare(location, reported, expected):
    if expected is None:
        check(reported is None, f"{location}: expected null, got {reported!r}")
    elif isinstance(expected, list):
        check(isinstance(reported, list) and len(reported) == len(expected),
              f"{location}: expected {expected!r}, got {reported!r}")
        for index, (actual, value) in enumerate(zip(reported, expected, strict=True)):
            compare(f"{location}[{index}]", actual, value)
    else:
        check(isinstance(reported, (float, int)) and not isinstance(reported, bool)
              and math.isclose(reported, expected, rel_tol=1e-11, abs_tol=1e-13),
              f"{location}: expected {expected!r}, got {reported!r}")


def file_sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def checked_array(artifact, name, kind, size=None):
    values = artifact[name]
    check(values.ndim == 1 and values.dtype.kind in kind and (size is None or len(values) == size)
          and np.isfinite(values).all(), f"Invalid prediction artifact array: {name}")
    return values


def bootstrap(errors, count, seed, resamples):
    if count < 2:
        return None, None
    rng = np.random.default_rng(seed)
    replicates = np.empty((resamples, len(CONDITIONS)))
    for start in range(0, resamples, 16):
        size = min(16, resamples - start)
        indices = rng.integers(0, count, size=(size, count), dtype=np.int32)
        # Gather errors directly so this check is independent of the evaluator's weighted sums.
        for column, values in enumerate(errors):
            replicates[start:start + size, column] = values[indices].mean(axis=1)
    contrasts = np.column_stack([
        replicates[:, CONDITIONS.index(left)] - replicates[:, CONDITIONS.index(right)]
        for left, right in CONTRASTS
    ])
    return tuple(np.quantile(values, [0.025, 0.975], axis=0, method="linear").T.tolist()
                 for values in (replicates, contrasts))


def verify_stratum(db, location, stratum, where, normalizer, seed, resamples):
    columns = (*CONDITIONS, *(f"{left} - {right}" for left, right in CONTRASTS))
    aggregates = ", ".join([f"avg({column})" for column in columns] + [
        f"list({column} ORDER BY validation_index)" for column in CONDITIONS
    ])
    count, *results = db.execute(f"SELECT count(*), {aggregates} FROM errors WHERE {where}").fetchone()
    check(stratum["count"] == count, f"{location}: expected {count} rows, got {stratum['count']!r}")
    means = results[:len(columns)]
    errors = [np.asarray(values, dtype=np.float64) for values in results[len(columns):]]
    condition_intervals, contrast_intervals = bootstrap(errors, count, seed, resamples)

    for index, condition in enumerate(CONDITIONS):
        mean = means[index]
        interval = None if condition_intervals is None else condition_intervals[index]
        compare(f"{location}.mae.{condition}", stratum["mae"][condition], mean)
        compare(f"{location}.nmae.{condition}", stratum["nmae"][condition],
                None if mean is None else mean / normalizer)
        compare(f"{location}.{MAE_INTERVAL}.{condition}", stratum[MAE_INTERVAL][condition], interval)
        compare(f"{location}.{NMAE_INTERVAL}.{condition}", stratum[NMAE_INTERVAL][condition],
                None if interval is None else [value / normalizer for value in interval])

    for index, (left, right) in enumerate(CONTRASTS):
        name = f"{left}_minus_{right}"
        actual = stratum["contrasts"][name]
        mean = means[len(CONDITIONS) + index]
        interval = None if contrast_intervals is None else contrast_intervals[index]
        compare(f"{location}.{name}.mae", actual["mae"], mean)
        compare(f"{location}.{name}.nmae", actual["nmae"], None if mean is None else mean / normalizer)
        compare(f"{location}.{name}.{MAE_INTERVAL}", actual[MAE_INTERVAL], interval)
        compare(f"{location}.{name}.{NMAE_INTERVAL}", actual[NMAE_INTERVAL],
                None if interval is None else [value / normalizer for value in interval])
    primary = stratum["contrasts"]["future_minus_historical"]
    for alias, field in (("mae_future_minus_historical", "mae"),
                         ("nmae_future_minus_historical", "nmae"),
                         ("paired_percentile_bootstrap_95_ci", MAE_INTERVAL)):
        compare(f"{location}.{alias}", stratum[alias], primary[field])
    return count


def verify(report_path, source_dir, artifact_path=None):
    payload = report_path.read_bytes()
    report = json.loads(gzip.decompress(payload) if report_path.suffix == ".gz" else payload)
    check(not report["smoke"] and report["training_complete"], "Expected a completed full validation receipt")
    artifact_receipt = report["row_artifact"]
    artifact_path = artifact_path or report_path.with_name(artifact_receipt["file"])
    digest = file_sha256(artifact_path)
    check(digest == artifact_receipt["sha256"], "Prediction artifact SHA-256 does not match the receipt")

    task_dir = "tasks/post-votes"
    train_path, val_path = (source_dir / task_dir / f"{split}.parquet" for split in ("train", "val"))
    for path in (train_path, val_path):
        key = f"{task_dir}/{path.name}"
        check(file_sha256(path) == report["source_sha256"][key], f"Source SHA-256 does not match for {key}")

    with duckdb.connect(config={"threads": 1}) as db, np.load(artifact_path, allow_pickle=False) as artifact:
        minimum, maximum = report["prediction_clamp"]
        normalizer = report["nmae_train_std"]
        train_median = report["train_median"]
        train_summary = db.execute("""
            SELECT stddev_samp(popularity), median(popularity), quantile_cont(popularity, [0.02, 0.98])
            FROM read_parquet(?)
        """, [str(train_path)]).fetchone()
        check(train_summary[0] > 0, "Expected a positive training label standard deviation")
        compare("nmae_train_std", normalizer, train_summary[0])
        compare("train_median", train_median, train_summary[1])
        compare("prediction_clamp", [minimum, maximum], train_summary[2])

        count = report["validation_rows"]
        posts = checked_array(artifact, "post_id", "iu", count)
        labels = checked_array(artifact, "label", "iuf", count)
        baseline = checked_array(artifact, "unmodified_sampler", "f", count)
        source_anchors, source_posts, source_labels = zip(*db.execute("""
            SELECT timestamp, PostId, popularity FROM read_parquet(?)
        """, [str(val_path)]).fetchall(), strict=True)
        check(len(set(source_anchors)) == 1 and len(np.unique(posts)) == count
              and np.array_equal(source_posts, posts) and np.array_equal(source_labels, labels),
              "Prediction artifact does not match the ordered validation IDs, anchor and labels")
        db.execute("""
            CREATE TEMP TABLE baseline AS SELECT unnest(?::BIGINT[]) AS validation_index,
                unnest(?::DOUBLE[]) AS label, unnest(?::DOUBLE[]) AS raw
        """, [list(range(count)), labels.tolist(), baseline.tolist()])

        threshold = report["changed_threshold"]
        seed, resamples = report["bootstrap_seed"], report["bootstrap_resamples"]
        check(threshold == 1e-8 and seed == 42 and resamples == 10_000,
              "Unexpected changed-prediction threshold or bootstrap configuration")
        bootstrap_spec = report["bootstrap"]
        check(bootstrap_spec["unit"] == "validation question" and bootstrap_spec["index_dtype"] == "int32"
              and bootstrap_spec["draw_batch_size"] == 16
              and bootstrap_spec["draws_shared_within"] == "arm and cohort"
              and bootstrap_spec["interval"] == "two-sided percentile with linear interpolation",
              "Unexpected bootstrap unit, draw or interval method")
        summary = {"row_artifact_sha256": digest, "validation_rows": count, "arms": {}}
        for arm in ARMS:
            arm_report = report["arms"][arm]
            indices = checked_array(artifact, f"{arm}_validation_index", "iu")
            check((indices < count).all() and (indices >= 0).all()
                  and (indices[1:] > indices[:-1]).all(), f"Invalid validation indices for {arm}")
            eligible = len(indices)
            overrides = {
                condition: checked_array(artifact, f"{arm}_{condition}", "f", eligible)
                for condition in ("original", "historical", "future")
            }
            cases = arm_report["cases"]
            source_candidates = arm_report["source_population"]["has_two_historical_siblings_in_source"]
            check(len(cases) == eligible <= source_candidates == arm_report["sample_attempts"]
                  and source_candidates - eligible == arm_report["historical_siblings_without_matching_sample_slots"],
                  f"{arm}: paired count does not reconcile with cases and source-level attempts")
            for row, (index, case) in enumerate(zip(indices, cases, strict=True)):
                check(case["post_id"] == posts[index] and case["label"] == labels[index]
                      and case["cutoff"].removesuffix("Z") == source_anchors[index].isoformat(),
                      f"{arm}: inconsistent question, label or cutoff at validation index {index}")
                predictions = {condition: values[row] for condition, values in overrides.items()}
                predictions["unmodified_sampler"] = baseline[index]
                for condition, raw in predictions.items():
                    reported = case["predictions"][condition]
                    check(reported["raw"] == raw and reported["clamped"] == min(max(raw, minimum), maximum),
                          f"{arm}: inconsistent {condition} prediction at validation index {index}")

            db.execute("""
                CREATE OR REPLACE TEMP TABLE intervention AS SELECT unnest(?::BIGINT[]) AS validation_index,
                    unnest(?::DOUBLE[]) AS original, unnest(?::DOUBLE[]) AS historical,
                    unnest(?::DOUBLE[]) AS future
            """, [indices.tolist(), *(values.tolist() for values in overrides.values())])
            db.execute("""
                CREATE OR REPLACE TEMP TABLE errors AS
                WITH parameters AS (SELECT ? AS clamp_min, ? AS clamp_max, ? AS median, ? AS threshold),
                predictions AS (
                    SELECT b.validation_index, label, i.validation_index IS NOT NULL AS eligible,
                           greatest(clamp_min, least(clamp_max, raw)) AS baseline,
                           greatest(clamp_min, least(clamp_max, coalesce(original, raw))) AS original,
                           greatest(clamp_min, least(clamp_max, coalesce(historical, raw))) AS historical,
                           greatest(clamp_min, least(clamp_max, coalesce(future, raw))) AS future,
                           median, threshold
                    FROM baseline b LEFT JOIN intervention i USING (validation_index) CROSS JOIN parameters
                )
                SELECT validation_index, label, eligible, abs(future - historical) > threshold AS changed,
                       abs(baseline - label) AS unmodified_sampler, abs(original - label) AS original,
                       abs(historical - label) AS historical, abs(future - label) AS future,
                       abs(median - label) AS train_median_zero
                FROM predictions
            """, [minimum, maximum, train_median, threshold])
            masks = {
                "validation_policy": {"all_validation": "TRUE", "nonzero_label": "label <> 0",
                                      "zero_label": "label = 0"},
                "paired": {"eligible_pairs": "eligible", "changed_clamped_prediction": "eligible AND changed",
                           "nonzero_label": "eligible AND label <> 0", "zero_label": "eligible AND label = 0"},
            }
            summary["arms"][arm] = {}
            for population, strata in masks.items():
                summary["arms"][arm][population] = {
                    name: verify_stratum(db, f"{arm}.{population}.{name}", arm_report[population][name],
                                         where, normalizer, seed, resamples)
                    for name, where in strata.items()
                }
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--receipt", type=Path, required=True)
    parser.add_argument("--source-dir", type=Path, required=True)
    parser.add_argument("--row-artifact", type=Path, help="NPZ path if stored separately from the receipt")
    args = parser.parse_args()
    print(json.dumps(verify(args.receipt, args.source_dir, args.row_artifact), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
