"""Download or verify pinned Parquet and replay two public findings (DuckDB only)."""
import argparse
import json
from pathlib import Path

import duckdb

from rel_event_user_ignore.run_trace import json_default, record, sources


ROOT = Path(__file__).resolve().parent


def replay(event_dir, stack_dir):
    event = ROOT / "rel_event_user_ignore"
    stack = ROOT / "rel_stack_post_votes"
    sources(event_dir, json.loads((event / "manifest.json").read_bytes()))
    control = json.loads((event / "witness.json").read_bytes())
    with duckdb.connect() as db:
        db.execute("SET file_search_path = ?", [str(event_dir.resolve())])
        result = record(db.execute(control["repro_duckdb_sql"]))
        if json.loads(json.dumps(result, default=json_default)) != control["example"]:
            raise ValueError("Split-control witness changed")

    manifest = json.loads((stack / "manifest.json").read_bytes())
    pinned = json.loads((stack / "model_batch.json").read_bytes())["source_sha256"]
    manifest["sha256"] = {p: pinned[p] for p in (
        "tasks/post-votes/val.parquet", "db/posts.parquet", "db/postHistory.parquet",
        "db/votes.parquet", "db/comments.parquet", "db/users.parquet")}
    sources(stack_dir, manifest, "rel-stack")
    with duckdb.connect() as db:
        db.execute("SET threads = 1")
        db.execute("SET file_search_path = ?", [str(stack_dir.resolve())])
        rows = db.execute((stack / "title_versions.sql").read_text()).fetchall()
        case, = db.execute((stack / "paired_case.sql").read_text()).fetchall()
        if (case[0], case[2], case[3], case[5], case[7]) != (106561, 1, 1313881, 622583, 2081):
            raise ValueError("Real two-arm control changed")
    expected = json.loads((stack / "title_features.json").read_bytes())
    example = expected["example"]
    match, = [r for r in rows if r[0] == example["post_id"]]
    if (len(rows), match[3], match[5]) != (
        expected["version_pairs"], example["asof_revision_id"], example["future_revision_id"]
    ):
        raise ValueError("Title-version witness changed")
    print(f"rel-event/user-ignore: user {result['user']}, pre-fix {result['old_validation_target']}, "
          f"published {result['fixed_validation_target']}")
    print(f"rel-stack/post-votes: {len(rows)} changed titles; post {match[0]}, "
          f"as-of revision {match[3]}, snapshot matches revision {match[5]} from {match[6]}")
    print(f"post {case[0]}: label vote {case[3]}, future comment {case[5]}, historical user {case[7]}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--event-dir", type=Path, default=Path("data/rel-event"))
    parser.add_argument("--stack-dir", type=Path, default=Path("data/rel-stack"))
    args = parser.parse_args()
    replay(args.event_dir, args.stack_dir)
