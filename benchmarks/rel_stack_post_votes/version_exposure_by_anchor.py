"""Count as-of title and tag overwrites at every published train/validation anchor."""
import argparse
import json
from pathlib import Path

import duckdb

from measure_post_snapshots import digest


ROOT = Path(__file__).resolve().parent


def census(source):
    manifest = json.loads((ROOT / "manifest.json").read_bytes())
    tables = dict(manifest["sha256"])
    tables.pop("db/votes.parquet")
    history = "db/postHistory.parquet"
    tables[history] = json.loads((ROOT / "model_batch.json").read_bytes())["source_sha256"][history]
    for name, expected in tables.items():
        if digest(source / name) != expected:
            raise ValueError(f"Digest mismatch: {name}")
    with duckdb.connect(config={"threads": 1}) as db:
        db.execute("SET file_search_path = ?", [str(source.resolve())])
        db.execute("""
            CREATE TEMP TABLE observations AS
            SELECT 'train' AS split, PostId, timestamp AS anchor FROM read_parquet('tasks/post-votes/train.parquet')
            UNION ALL SELECT 'validation', PostId, timestamp FROM read_parquet('tasks/post-votes/val.parquet');
            CREATE TEMP TABLE versions AS
            WITH revision_times AS (
                SELECT PostId, CASE WHEN PostHistoryTypeId IN (1,4,7) THEN 'Title' ELSE 'Tags' END AS field,
                       CreationDate AS start_time, count(*) AS events, any_value(Text) AS value,
                       bool_and(PostHistoryTypeId IN (4,6,7,9)) AS edit_or_rollback
                FROM read_parquet('db/postHistory.parquet')
                WHERE PostHistoryTypeId IN (1,3,4,6,7,9) GROUP BY ALL
            )
            SELECT *, lead(start_time) OVER w AS end_time,
                   count(*) FILTER (WHERE start_time IS NULL) OVER (PARTITION BY PostId, field) AS undated
            FROM revision_times WINDOW w AS (PARTITION BY PostId, field ORDER BY start_time);
            CREATE TEMP TABLE mismatched_intervals AS
            SELECT a.PostId, a.field, a.start_time, a.end_time, p.CreationDate AS post_created
            FROM versions a JOIN versions f USING (PostId, field)
            JOIN read_parquet('db/posts.parquet') p ON p.Id = a.PostId
            WHERE f.end_time IS NULL AND f.edit_or_rollback AND f.events = 1 AND a.events = 1 AND a.undated = 0
              AND f.value = CASE f.field WHEN 'Title' THEN p.Title ELSE p.Tags END
              AND a.value <> f.value;
        """)
        if db.execute("SELECT count(*) <> count(DISTINCT (split, PostId, anchor)) FROM observations").fetchone()[0]:
            raise ValueError("Repeated prediction key")
        db.execute("""
            CREATE TEMP TABLE per_seed AS
                SELECT s.split, s.PostId, s.anchor,
                       count(*) FILTER (WHERE i.field = 'Title') AS title,
                       count(*) FILTER (WHERE i.field = 'Tags') AS tags
                FROM observations s LEFT JOIN mismatched_intervals i
                  ON s.PostId = i.PostId AND i.post_created <= s.anchor
                 AND i.start_time <= s.anchor AND s.anchor < i.end_time
                GROUP BY ALL
        """)
        unique = db.execute("""SELECT count(DISTINCT PostId), count(DISTINCT PostId) FILTER (WHERE title + tags > 0) FROM per_seed WHERE split='train'""").fetchone()
        rows = db.execute("""SELECT split, anchor, count(*), sum(title), sum(tags),
                     count(*) FILTER (WHERE title + tags > 0) FROM per_seed GROUP BY ALL ORDER BY anchor
        """).fetchall()
    anchors = [{"split": split, "anchor": anchor.isoformat(), "predictions": n, "titles": title, "tags": tag,
                "any_confirmed_overwrite": hits} for split, anchor, n, title, tag, hits in rows]
    validation, = [r for r in anchors if r["split"] == "validation"]
    reference = json.loads((ROOT / "post_snapshot_exposure.json").read_bytes())
    if (validation["any_confirmed_overwrite"], validation["titles"], validation["tags"]) != (
        reference["posts_with_overwritten_feature_inputs"], reference["fields"]["Title"]["overwritten_feature_inputs"],
        reference["fields"]["Tags"]["overwritten_feature_inputs"]
    ):
        raise ValueError("Validation intervals disagree with the independent endpoint comparison")
    return {"dataset_revision": manifest["dataset_revision"], "sources": tables, "train_unique_posts": unique[0],
            "train_unique_posts_with_overwrite": unique[1], "anchors": anchors}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    args.out.write_bytes((json.dumps(census(args.source_dir), indent=2) + "\n").encode())
