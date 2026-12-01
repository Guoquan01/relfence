"""Count post-history events after the published rel-stack/post-votes validation cutoff."""

import argparse
import hashlib
import json
from datetime import datetime
from pathlib import Path

import duckdb


ROOT = Path(__file__).resolve().parent
VALIDATION_FILE = "tasks/post-votes/val.parquet"
HISTORY_FILE = "db/postHistory.parquet"


def measure_history(source_dir):
    manifest = json.loads((ROOT / "manifest.json").read_bytes())
    baseline = json.loads((ROOT / "model_batch.json").read_bytes())
    if baseline["dataset_revision"] != manifest["dataset_revision"]:
        raise ValueError("Model batch and label manifest dataset revisions differ")

    source_hashes = {
        VALIDATION_FILE: manifest["sha256"][VALIDATION_FILE],
        HISTORY_FILE: baseline["source_sha256"][HISTORY_FILE],
    }
    for filename, expected in source_hashes.items():
        with (source_dir / filename).open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
                raise ValueError(f"Source SHA-256 mismatch: {filename}")

    cutoff = datetime.fromisoformat(manifest["validation_cutoff"])
    graph_horizon_utc = baseline["graph"]["built_through"]
    graph_horizon = datetime.fromisoformat(graph_horizon_utc).replace(tzinfo=None)
    with duckdb.connect() as db:
        db.execute("SET file_search_path = ?", [str(source_dir.resolve())])
        db.execute("""
            CREATE TEMP VIEW published AS
            SELECT PostId, timestamp FROM read_parquet('tasks/post-votes/val.parquet');
            CREATE TEMP VIEW history AS
            SELECT PostId, PostHistoryTypeId, CreationDate FROM read_parquet('db/postHistory.parquet');
            CREATE TEMP VIEW future AS
            SELECT h.* FROM history h JOIN published p USING (PostId)
            WHERE h.CreationDate > p.timestamp;
        """)

        validation_rows, validation_posts, earliest_anchor, latest_anchor = db.execute("""
            SELECT count(*), count(DISTINCT PostId), min(timestamp), max(timestamp) FROM published
        """).fetchone()
        if (
            not validation_rows
            or validation_rows != validation_posts
            or (earliest_anchor, latest_anchor) != (cutoff, cutoff)
        ):
            raise ValueError("Expected one published validation row per distinct post at the pinned cutoff")

        latest_history, rows_after_horizon = db.execute("""
            SELECT max(CreationDate), count(*) FILTER (WHERE CreationDate > ?) FROM history
        """, [graph_horizon]).fetchone()

        slices = {}
        for scope, upper in (("full_pinned_history", None), ("through_graph_horizon", graph_horizon)):
            rows = db.execute("""
                WITH categories AS (
                    SELECT * FROM (VALUES
                        ('any_event', NULL, NULL),
                        ('edit', 4, 6),
                        ('rollback', 7, 9)
                    ) AS t(category, first_type, last_type)
                )
                SELECT c.category, count(h.PostId), count(DISTINCT h.PostId)
                FROM categories c LEFT JOIN future h
                  ON (?::TIMESTAMP IS NULL OR h.CreationDate <= ?::TIMESTAMP)
                  AND (c.first_type IS NULL OR h.PostHistoryTypeId BETWEEN c.first_type AND c.last_type)
                GROUP BY c.category
            """, [upper, upper]).fetchall()
            slices[scope] = {
                name: {
                    "history_rows": events,
                    "distinct_posts": posts,
                    "percent_of_validation_posts": round(100 * posts / validation_posts, 6),
                }
                for name, events, posts in rows
            }

    return {
        "task": manifest["task"],
        "dataset_revision": manifest["dataset_revision"],
        "source_sha256": source_hashes,
        "validation_cutoff_utc": cutoff.isoformat() + "Z",
        "published_validation_rows": validation_rows,
        "published_validation_distinct_posts": validation_posts,
        "graph_built_through_utc": graph_horizon_utc,
        "latest_post_history_time_in_file_utc": latest_history.isoformat() + "Z",
        "post_history_rows_in_file_after_graph_horizon": rows_after_horizon,
        "history_type_ids": {"edit": [4, 5, 6], "rollback": [7, 8, 9]},
        **slices,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    result = measure_history(args.source_dir)
    args.out.write_bytes((json.dumps(result, sort_keys=True, indent=2) + "\n").encode("utf-8"))


if __name__ == "__main__":
    main()
