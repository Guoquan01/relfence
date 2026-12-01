"""Replay the real post 974 title versions through the RelFence CLI."""

import argparse
import json
import subprocess
import sys
from pathlib import Path

import duckdb

from measure_post_snapshots import HISTORY_FILE, POSTS_FILE, ROOT, VALIDATION_FILE, WITNESS_POST_ID, digest


SOURCE_SQL = """
SELECT p.Id::VARCHAR AS post_id, p.CreationDate AS created_at, v.timestamp AS cutoff,
       h.Id AS revision_id, h.PostHistoryTypeId AS type_id, h.Text AS title,
       h.CreationDate AS valid_from,
       lead(h.CreationDate) OVER (ORDER BY h.CreationDate) AS valid_to,
       p.Title AS snapshot_title
FROM read_parquet('tasks/post-votes/val.parquet') v
JOIN read_parquet('db/posts.parquet') p ON p.Id = v.PostId
JOIN read_parquet('db/postHistory.parquet') h ON h.PostId = p.Id
WHERE p.Id = ? AND h.PostHistoryTypeId IN (1, 4, 7)
ORDER BY valid_from
"""


def write_json(path, value, *, indent=None):
    path.write_bytes((json.dumps(value, sort_keys=True, indent=indent) + "\n").encode("utf-8"))


def utc(value):
    return value.isoformat() + "Z"


def run(source_dir, out_dir):
    manifest = json.loads((ROOT / "manifest.json").read_bytes())
    source_hashes = {name: manifest["sha256"][name] for name in (POSTS_FILE, VALIDATION_FILE)}
    batch = json.loads((ROOT / "model_batch.json").read_bytes())
    source_hashes[HISTORY_FILE] = batch["source_sha256"][HISTORY_FILE]
    if batch["dataset_revision"] != manifest["dataset_revision"]:
        raise ValueError("Model batch and label manifest dataset revisions differ")
    for name, expected in source_hashes.items():
        if digest(source_dir / name) != expected:
            raise ValueError(f"Source SHA-256 mismatch: {name}")

    out_dir.mkdir()
    versions_path = out_dir / "post_titles.parquet"
    with duckdb.connect(config={"threads": 1}) as db:
        db.execute("SET file_search_path = ?", [str(source_dir.resolve())])
        db.execute("CREATE TEMP TABLE source_versions AS " + SOURCE_SQL, [WITNESS_POST_ID])
        historical, snapshot = db.execute("SELECT * FROM source_versions ORDER BY valid_from").fetchall()
        post_id, created, cutoff, history_id, history_type, old_title, old_start, old_end, _ = historical
        _, _, _, final_id, final_type, final_title, final_start, final_end, published = snapshot
        if not (history_type == 1 and final_type == 4 and created == old_start < cutoff < final_start
                and old_end == final_start and final_end is None and old_title != published == final_title):
            raise ValueError("Expected one recorded title at validation and the later published title revision")
        db.execute("""
            COPY (SELECT post_id, created_at, revision_id, title, valid_from, valid_to
                  FROM source_versions ORDER BY valid_from) TO ? (FORMAT PARQUET)
        """, [str(versions_path.resolve())])

    prediction = f"validation-{post_id}"
    item_path = out_dir / "input.jsonl"
    write_json(item_path, {"prediction_id": prediction, "item_id": post_id, "entity_id": post_id, "cutoff": utc(cutoff)})
    audit_manifest = {
        "tables": [{
            "name": "post_titles", "uri": versions_path.name, "sha256": digest(versions_path),
            "primary_key": "post_id", "available_at_col": "created_at", "foreign_keys": [], "is_mutable": True,
            "valid_from_col": "valid_from", "valid_to_col": "valid_to",
        }],
        "task": {
            "task_id": manifest["task"], "task_type": "regression", "entity_table": "post_titles",
            "entity_pk": "post_id", "prediction_cutoff_col": "cutoff", "label_window_end_col": "label_window_end",
        },
        "model_inputs": {"format": "graph_subgraph", "uri": item_path.name, "sha256": digest(item_path)},
        "policy": {"strict_inequality": True, "timezone": "UTC"},
    }
    cases = {}
    expected_results = (
        ("snapshot", final_id, final_start, 1, "FAIL_LEAKAGE"),
        ("as_of", history_id, old_start, 0, "PASS"),
        ("missing_version", None, None, 2, "INSUFFICIENT_EVIDENCE"),
    )
    for name, revision_id, selected, expected_exit, expected_verdict in expected_results:
        hop = {"table": "post_titles", "pk": post_id}
        if selected is not None:
            hop["valid_from"] = utc(selected)
        lineage_path = out_dir / f"{name}.lineage.jsonl"
        write_json(lineage_path, {"prediction_id": prediction, "item_id": post_id, "join_path": [hop]})
        audit_manifest["model_inputs"].update(lineage_map_uri=lineage_path.name, lineage_map_sha256=digest(lineage_path))
        manifest_path = out_dir / f"{name}.manifest.json"
        result_path = out_dir / f"{name}.report.json"
        write_json(manifest_path, audit_manifest, indent=2)
        audit = subprocess.run([
            sys.executable, "-m", "relfence.cli", "check", "--manifest", manifest_path.name, "--out", result_path.name,
        ], cwd=out_dir, capture_output=True, text=True)
        if audit.returncode != expected_exit or not result_path.is_file():
            raise RuntimeError(f"Unexpected RelFence result for {name}\n{audit.stdout}{audit.stderr}")
        result = json.loads(result_path.read_bytes())
        if result["verdict"] != expected_verdict:
            raise ValueError(f"Unexpected RelFence verdict for {name}: {result}")
        cases[name] = {"exit_code": audit.returncode, "verdict": result["verdict"], "selected_revision_id": revision_id}
        if name == "missing_version":
            cases[name]["reason"] = result["reason"]
        if name == "snapshot":
            witness, = result["witnesses"]
            if witness["violation_code"] != "L4" or result["violation_count"] != 1:
                raise ValueError(f"Expected only an L4 violation for the selected snapshot version: {result}")
            with duckdb.connect(config={"threads": 1}) as replay:
                replay.execute("SET file_search_path = ?", [str(out_dir.resolve())])
                row, = replay.execute(witness["repro_duckdb_sql"]).fetchall()
            actual = (row[0], *(value.replace(tzinfo=None) for value in row[1:4]), row[4], row[5])
            expected = (post_id, created, cutoff, final_start, None, (final_start - cutoff).total_seconds())
            if actual != expected:
                raise ValueError(f"Independent SQL replay disagrees with pinned source values: {actual}")
            cases[name].update({
                "violation_code": witness["violation_code"],
                "offending_row": witness["offending_row"],
                "repro_duckdb_sql": witness["repro_duckdb_sql"],
                "sql_replay_rows": 1,
            })

    return {
        "task": manifest["task"], "dataset_revision": manifest["dataset_revision"], "source_sha256": source_hashes,
        "post_id": int(post_id), "post_creation_time_utc": utc(created), "validation_cutoff_utc": utc(cutoff),
        "title_versions": [
            {"revision_id": history_id, "title": old_title, "valid_from_utc": utc(old_start), "valid_to_utc": utc(old_end)},
            {"revision_id": final_id, "title": final_title, "valid_from_utc": utc(final_start), "valid_to_utc": final_end},
        ],
        "cases": cases,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", required=True, type=Path)
    parser.add_argument("--out-dir", required=True, type=Path, help="New directory for the adapter and CLI receipts")
    args = parser.parse_args()
    write_json(args.out_dir / "receipt.json", run(args.source_dir, args.out_dir), indent=2)


if __name__ == "__main__":
    main()
