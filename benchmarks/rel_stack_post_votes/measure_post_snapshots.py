"""Compare published post features with the pinned post-history versions."""

import argparse
import hashlib
import json
from datetime import datetime
from pathlib import Path

import duckdb


ROOT = Path(__file__).resolve().parent
POSTS_FILE = "db/posts.parquet"
HISTORY_FILE = "db/postHistory.parquet"
VALIDATION_FILE = "tasks/post-votes/val.parquet"
WITNESS_POST_ID = 974


VERSION_TYPES_SQL = """
CREATE TEMP VIEW version_types(field, type_id, kind) AS
    VALUES ('Title', 1, 'initial'), ('Body', 2, 'initial'), ('Tags', 3, 'initial'),
           ('Title', 4, 'edit'), ('Body', 5, 'edit'), ('Tags', 6, 'edit'),
           ('Title', 7, 'rollback'), ('Body', 8, 'rollback'), ('Tags', 9, 'rollback')
"""

COMPARISON_SQL = """
CREATE TEMP TABLE compared AS
WITH revision_times AS (
    SELECT h.PostId, t.field, h.CreationDate, v.timestamp,
           struct_pack(
               event := CASE WHEN count(*) = 1
                   THEN first(struct_pack(id := h.Id, type_id := t.type_id, kind := t.kind, text := h.Text)) END,
               occurred_at := h.CreationDate,
               event_count := count(*)
           ) AS revision
    FROM read_parquet('db/postHistory.parquet') h
    JOIN validation v USING (PostId)
    JOIN version_types t ON h.PostHistoryTypeId = t.type_id
    GROUP BY h.PostId, t.field, h.CreationDate, v.timestamp
), timelines AS (
    SELECT PostId, field,
           arg_max(revision, CreationDate) FILTER (WHERE CreationDate <= timestamp) AS as_of,
           arg_max(revision, CreationDate) FILTER (WHERE CreationDate <= ?) AS at_horizon,
           arg_max(revision, CreationDate) AS final,
           count(*) FILTER (WHERE CreationDate IS NULL) AS undated
    FROM revision_times
    GROUP BY PostId, field
), fields AS (
    SELECT v.PostId, v.timestamp, f.field, f.snapshot, t.as_of, t.at_horizon, t.final, t.undated
    FROM validation v
    JOIN read_parquet('db/posts.parquet') p ON p.Id = v.PostId
    CROSS JOIN LATERAL (VALUES ('Title', p.Title), ('Body', p.Body), ('Tags', p.Tags)) f(field, snapshot)
    LEFT JOIN timelines t ON t.PostId = v.PostId AND t.field = f.field
), flags AS (
    SELECT *,
           coalesce(undated, 0) = 0 AND as_of.event_count = 1 AND final.event_count = 1
             AND as_of.event.text IS NOT NULL AND final.event.text IS NOT NULL AS comparable,
           coalesce(undated, 0) = 0 AND at_horizon.event_count = 1 AND final.event_count = 1
             AND at_horizon.event.text IS NOT NULL AND final.event.text IS NOT NULL AS horizon_comparable
    FROM fields
)
SELECT *,
       coalesce(field IN ('Title', 'Tags') AND comparable
           AND final.occurred_at > timestamp AND final.event.kind IN ('edit', 'rollback')
           AND final.event.text = snapshot AND as_of.event.text <> snapshot, false) AS overwritten,
       coalesce(horizon_comparable AND final.occurred_at > ? AND final.event.kind IN ('edit', 'rollback')
           AND final.event.text = snapshot AND at_horizon.event.text <> snapshot, false) AS changed_after_horizon
FROM flags
"""


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def records(query):
    keys = [column[0] for column in query.description]
    return [dict(zip(keys, row)) for row in query.fetchall()]


def revision_record(value):
    return {
        "history_id": value["event"]["id"],
        "history_type_id": value["event"]["type_id"],
        "time_utc": value["occurred_at"].isoformat(timespec="milliseconds") + "Z",
        "text": value["event"]["text"],
    }


def measure_snapshots(source_dir):
    manifest = json.loads((ROOT / "manifest.json").read_bytes())
    batch = json.loads((ROOT / "model_batch.json").read_bytes())
    training = json.loads((ROOT / "training_probe.json").read_bytes())
    if batch["dataset_revision"] != manifest["dataset_revision"]:
        raise ValueError("Model batch and label manifest dataset revisions differ")
    source_hashes = {
        POSTS_FILE: manifest["sha256"][POSTS_FILE],
        HISTORY_FILE: batch["source_sha256"][HISTORY_FILE],
        VALIDATION_FILE: manifest["sha256"][VALIDATION_FILE],
    }
    for name, expected in source_hashes.items():
        if digest(source_dir / name) != expected:
            raise ValueError(f"Source SHA-256 mismatch: {name}")

    cutoff = datetime.fromisoformat(manifest["validation_cutoff"])
    horizon_utc = batch["graph"]["built_through"]
    horizon = datetime.fromisoformat(horizon_utc).replace(tzinfo=None)
    feature_columns = sorted({"Title", "Body", "Tags"} & set(training["feature_columns"]["posts"]["embedding"]))
    if (
        training["dataset_revision"] != manifest["dataset_revision"]
        or any(training["source_sha256"][name] != expected for name, expected in source_hashes.items())
        or datetime.fromisoformat(training["graph_horizon"]) != horizon
        or feature_columns != ["Body", "Tags", "Title"]
    ):
        raise ValueError("Expected the pinned real-feature probe to consume the three post columns")

    with duckdb.connect(config={"threads": 1}) as db:
        db.execute("SET file_search_path = ?", [str(source_dir.resolve())])
        db.execute("CREATE TEMP VIEW validation AS SELECT * FROM read_parquet('tasks/post-votes/val.parquet')")
        rows, distinct_posts, dated_rows, first, last = db.execute("""
            SELECT count(*), count(DISTINCT PostId), count(timestamp), min(timestamp), max(timestamp)
            FROM validation
        """).fetchone()
        available_rows, available_posts = db.execute("""
            SELECT count(*), count(DISTINCT v.PostId)
            FROM validation v JOIN read_parquet('db/posts.parquet') p ON p.Id = v.PostId
            WHERE p.CreationDate <= v.timestamp AND p.PostTypeId = 1
        """).fetchone()
        if not rows or rows != distinct_posts or rows != dated_rows or (first, last) != (cutoff, cutoff):
            raise ValueError("Expected one published validation row per post at the pinned cutoff")
        if (available_rows, available_posts) != (rows, rows):
            raise ValueError("Expected one published question snapshot per validation row at the cutoff")

        db.execute(VERSION_TYPES_SQL)
        db.execute(COMPARISON_SQL, [horizon, horizon])
        fields = records(db.execute("""
            SELECT field, count(*) AS posts,
                   count(*) FILTER (WHERE undated > 0) AS undated_history,
                   count(*) FILTER (WHERE as_of IS NULL) AS missing_as_of,
                   count(*) FILTER (WHERE final IS NULL) AS missing_final,
                   count(*) FILTER (WHERE as_of.event_count > 1) AS tied_as_of,
                   count(*) FILTER (WHERE at_horizon.event_count > 1) AS tied_at_horizon,
                   count(*) FILTER (WHERE final.event_count > 1) AS tied_final,
                   count(*) FILTER (WHERE as_of.event_count = 1 AND as_of.event.text IS NULL) AS null_as_of,
                   count(*) FILTER (WHERE final.event_count = 1 AND final.event.text IS NULL) AS null_final,
                   count(*) FILTER (WHERE snapshot IS NULL) AS null_snapshot,
                   count(*) FILTER (WHERE comparable) AS comparable_history_pairs,
                   count(*) FILTER (WHERE comparable AND final.occurred_at > timestamp
                       AND as_of.event.text = final.event.text) AS final_post_cutoff_version_equals_as_of,
                   count(*) FILTER (WHERE comparable AND final.occurred_at > timestamp
                       AND as_of.event.text <> final.event.text) AS final_post_cutoff_version_differs_from_as_of,
                   count(*) FILTER (WHERE final.event_count = 1 AND snapshot = final.event.text) AS raw_final_snapshot_matches,
                   count(*) FILTER (WHERE overwritten) AS overwritten_feature_inputs,
                   count(*) FILTER (WHERE overwritten AND final.event.kind = 'rollback') AS overwritten_by_rollback,
                   count(*) FILTER (WHERE overwritten AND changed_after_horizon) AS overwritten_after_graph_horizon
            FROM compared
            GROUP BY field
            ORDER BY field
        """))
        overwritten, after_horizon = db.execute("""
            SELECT count(DISTINCT PostId) FILTER (WHERE overwritten),
                   count(DISTINCT PostId) FILTER (WHERE overwritten AND changed_after_horizon)
            FROM compared
        """).fetchone()
        db.execute("""
            CREATE TEMP TABLE restorations AS
            SELECT c.PostId, c.field, h.CreationDate,
                   first(struct_pack(event := struct_pack(id := h.Id, type_id := t.type_id, text := h.Text),
                                     occurred_at := h.CreationDate)) AS intermediate
            FROM compared c
            JOIN read_parquet('db/postHistory.parquet') h USING (PostId)
            JOIN version_types t ON h.PostHistoryTypeId = t.type_id AND t.field = c.field
            WHERE c.comparable AND c.as_of.event.text = c.final.event.text
              AND h.CreationDate > c.timestamp AND h.CreationDate < c.final.occurred_at
            GROUP BY c.PostId, c.field, h.CreationDate
            HAVING count(*) = 1 AND first(h.Text) <> first(c.as_of.event.text)
        """)
        restored = dict(db.execute("SELECT field, count(DISTINCT PostId) FROM restorations GROUP BY field").fetchall())
        for field in fields:
            field["final_version_restored_as_of_after_intermediate_change"] = restored.get(field["field"], 0)

        witness = db.execute("""
            SELECT p.CreationDate, c.as_of, c.at_horizon, c.final, c.snapshot
            FROM compared c JOIN read_parquet('db/posts.parquet') p ON p.Id = c.PostId
            WHERE c.PostId = ? AND c.field = 'Title' AND c.overwritten AND c.changed_after_horizon
        """, [WITNESS_POST_ID]).fetchone()
        if witness is None:
            raise ValueError("Expected the pinned Title snapshot witness")
        created, as_of, at_horizon, final, snapshot = witness
        control = db.execute("""
            SELECT c.PostId, c.as_of, r.intermediate, c.final, c.snapshot
            FROM restorations r JOIN compared c USING (PostId, field)
            WHERE c.field = 'Title' AND c.final.event.text = c.snapshot
            ORDER BY c.PostId, r.CreationDate
            LIMIT 1
        """).fetchone()
        if control is None:
            raise ValueError("Expected the pinned Title reversion control")
        control_id, control_as_of, control_intermediate, control_final, control_snapshot = control

    return {
        "task": manifest["task"],
        "dataset_revision": manifest["dataset_revision"],
        "source_sha256": source_hashes,
        "validation_cutoff_utc": cutoff.isoformat() + "Z",
        "graph_built_through_utc": horizon_utc,
        "real_feature_probe": {
            "receipt": "training_probe.json",
            "trainer_sha256": training["trainer_sha256"],
            "posts_embedding_source_columns": feature_columns,
        },
        "published_validation_posts": rows,
        "fields": {field.pop("field"): field for field in fields},
        "posts_with_overwritten_feature_inputs": overwritten,
        "percent_of_validation_posts_with_overwritten_feature_inputs": round(100 * overwritten / rows, 6),
        "posts_with_overwritten_feature_inputs_after_graph_horizon": after_horizon,
        "title_witness": {
            "post_id": WITNESS_POST_ID,
            "post_creation_time_utc": created.isoformat(timespec="milliseconds") + "Z",
            "as_of_validation": revision_record(as_of),
            "as_of_graph_horizon": revision_record(at_horizon),
            "final_pinned_history": revision_record(final),
            "published_snapshot": snapshot,
        },
        "title_reversion_control": {
            "post_id": control_id,
            "as_of_validation": revision_record(control_as_of),
            "intermediate_change": revision_record(control_intermediate),
            "final_pinned_history": revision_record(control_final),
            "published_snapshot": control_snapshot,
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    result = measure_snapshots(args.source_dir)
    args.out.write_bytes((json.dumps(result, sort_keys=True, indent=2) + "\n").encode("utf-8"))


if __name__ == "__main__":
    main()
