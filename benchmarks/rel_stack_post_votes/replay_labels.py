"""Recompute rel-stack/post-votes validation labels from pinned RelBench Parquet."""

import argparse
import hashlib
import json
from datetime import date
from pathlib import Path

import duckdb


ROOT = Path(__file__).resolve().parent


def records(query):
    columns = [c[0] for c in query.description]
    return [dict(zip(columns, row)) for row in query.fetchall()]


def compare(source_dir, cutoff, days):
    with duckdb.connect() as db:
        db.execute("SET file_search_path = ?", [str(source_dir.resolve())])
        db.execute("CREATE TEMP TABLE anchor AS SELECT ?::TIMESTAMP AS t, ?::INTEGER AS days", [cutoff, days])
        db.execute("""
            CREATE TEMP VIEW eligible AS
            SELECT p.Id AS PostId, a.t AS timestamp
            FROM read_parquet('db/posts.parquet') p CROSS JOIN anchor a
            WHERE p.CreationDate <= a.t AND p.PostTypeId = 1
              AND p.OwnerUserId IS NOT NULL AND p.OwnerUserId <> -1;

            CREATE TEMP VIEW window_votes AS
            SELECT v.Id AS vote_id, v.PostId, v.CreationDate
            FROM read_parquet('db/votes.parquet') v CROSS JOIN anchor a
            WHERE v.VoteTypeId = 2 AND v.CreationDate > a.t
              AND v.CreationDate <= a.t + a.days * INTERVAL '1 day';

            CREATE TEMP TABLE rebuilt AS
            SELECT p.PostId, p.timestamp, count(DISTINCT v.vote_id) AS popularity
            FROM eligible p LEFT JOIN window_votes v USING (PostId)
            GROUP BY p.PostId, p.timestamp;

            CREATE TEMP VIEW published AS
            SELECT PostId, timestamp, popularity FROM read_parquet('tasks/post-votes/val.parquet');
            CREATE TEMP VIEW train_keys AS
            SELECT DISTINCT PostId, timestamp FROM read_parquet('tasks/post-votes/train.parquet');
            CREATE TEMP VIEW only_published AS SELECT * FROM published EXCEPT ALL SELECT * FROM rebuilt;
            CREATE TEMP VIEW only_rebuilt AS SELECT * FROM rebuilt EXCEPT ALL SELECT * FROM published;
        """)
        counts, = records(db.execute("""
            SELECT (SELECT count(*) FROM published) AS published_rows,
                   (SELECT count(*) FROM rebuilt) AS rebuilt_rows,
                   (SELECT count(*) FROM rebuilt WHERE popularity = 0) AS zero_vote_rows,
                   (SELECT count(*) FROM only_published) AS only_published,
                   (SELECT count(*) FROM only_rebuilt) AS only_rebuilt,
                   (SELECT count(*) FROM (
                       SELECT PostId, timestamp FROM published INTERSECT SELECT * FROM train_keys
                   )) AS overlapping_train_validation_keys
        """))
        differences = records(db.execute("""
            SELECT * FROM (
                SELECT 'published' AS source, * FROM only_published
                UNION ALL SELECT 'rebuilt' AS source, * FROM only_rebuilt
            ) ORDER BY PostId, timestamp, source, popularity LIMIT 10
        """))
        # Keep one real voting row for the later batch-tracing experiment.
        example = records(db.execute("""
            SELECT p.PostId, p.timestamp, p.popularity, v.vote_id, v.CreationDate AS vote_time
            FROM rebuilt p JOIN published USING (PostId, timestamp, popularity)
            JOIN window_votes v USING (PostId)
            WHERE p.popularity = 1 ORDER BY p.PostId, v.vote_id, v.CreationDate LIMIT 1
        """))
    return {"counts": counts, "difference_examples": differences, "one_vote_example": example[0] if example else None}


def verified_replay(source_dir):
    content = (ROOT / "manifest.json").read_bytes()
    manifest = json.loads(content)
    for name, expected in manifest["sha256"].items():
        with (source_dir / name).open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
                raise ValueError(f"SHA-256 mismatch: {name}")

    cutoff = date.fromisoformat(manifest["validation_cutoff"])
    report = compare(source_dir, cutoff, manifest["label_window_days"])
    counts = report["counts"]
    match = counts["published_rows"] > 0 and not (counts["only_published"] or counts["only_rebuilt"])
    report.update(task=manifest["task"], dataset_revision=manifest["dataset_revision"],
                  manifest_sha256=hashlib.sha256(content).hexdigest(), validation_cutoff=cutoff,
                  label_window_days=manifest["label_window_days"], labels_match=match)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", required=True, type=Path, help="rel-stack directory containing db/ and tasks/")
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    report = verified_replay(args.source_dir)
    payload = json.dumps(report, default=lambda value: value.isoformat(), sort_keys=True, indent=2)
    args.out.write_bytes((payload + "\n").encode("utf-8"))
    print(json.dumps(report["counts"], sort_keys=True))
    return int(not report["labels_match"] or report["counts"]["overlapping_train_validation_keys"] != 0)


if __name__ == "__main__":
    raise SystemExit(main())
