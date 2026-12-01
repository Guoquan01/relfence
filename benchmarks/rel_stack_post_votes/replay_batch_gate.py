"""Audit the captured post-24 batch and a controlled future-comment injection."""

import argparse
import hashlib
import json
import subprocess
import sys
from collections import defaultdict
from datetime import timedelta
from pathlib import Path

import duckdb

from verify_batch import FOREIGN_KEYS, utc, verify


ROOT = Path(__file__).resolve().parent
COMMENT_ID = -1


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def timestamp(table):
    return "Date" if table == "badges" else "CreationDate"


def utc_text(value):
    return utc(value).isoformat().replace("+00:00", "Z")


def capture_paths(capture):
    seed = capture["seed"]
    root = {"table": seed["node_type"], "pk": str(seed["raw_id"])}
    node = (seed["node_type"], seed["local_index"])
    if capture["nodes"][node[0]][node[1]]["raw_id"] != seed["raw_id"]:
        raise ValueError("The capture seed does not match its local endpoint")
    incoming = defaultdict(list)
    edge_count = 0
    for relation in capture["edges"]:
        src, name, dst = relation["edge_type"]
        reverse_message = name.startswith("rev_f2p_")
        fk = name.removeprefix("rev_").removeprefix("f2p_")
        # Follow incoming messages from the seed, opposite to tensor edge direction.
        direction = "forward" if reverse_message else "reverse"
        for left, right in relation["endpoints"]:
            hop = {"table": src, "pk": str(capture["nodes"][src][left]["raw_id"]),
                   "fk_column": fk, "fk_direction": direction}
            incoming[dst, right].append((edge_count, (src, left), hop))
            edge_count += 1

    direct = incoming[node]
    one_hop = [[root, hop] for _, _, hop in direct]
    two_hop = []
    covered = {index for index, _, _ in direct}
    for _, endpoint, first in direct:
        for index, _, second in incoming[endpoint]:
            two_hop.append([root, first, second])
            covered.add(index)
    if len(covered) != edge_count:
        raise ValueError("Some captured message edges are outside the two-hop walks to the seed")
    return one_hop + two_hop, {
        "one_hop_walks": len(one_hop), "two_hop_walks": len(two_hop),
        "two_hop_returns_to_seed": sum((path[-1]["table"], path[-1]["pk"]) == (root["table"], root["pk"])
                                      for path in two_hop),
        "covered_directed_edges": len(covered),
        "captured_directed_edges": edge_count,
        "captured_nodes": sum(map(len, capture["nodes"].values())),
    }


def inject_comment(paths, comment):
    owner = {"table": "users", "pk": str(comment["UserId"]),
             "fk_column": "OwnerUserId", "fk_direction": "forward"}
    clean_index, = [index for index, path in enumerate(paths, 1) if len(path) == 2 and path[-1] == owner]
    root = paths[clean_index - 1][0]
    # Append a single controlled walk, so the future intermediate is tested as L2 alone.
    injected = [
        root,
        {"table": "comments", "pk": str(comment["Id"]), "fk_column": "PostId", "fk_direction": "reverse"},
        owner | {"fk_column": "UserId"},
    ]
    return injected, clean_index


def materialize(db, source, directory, capture):
    seed = capture["seed"]
    cutoff = utc(seed["cutoff_utc"]).replace(tzinfo=None)
    post_id = seed["raw_id"]
    posts, users, comments = (str(source / "db" / f"{table}.parquet")
                              for table in ("posts", "users", "comments"))
    owner_id, owner_created = db.execute("""
        SELECT u.Id, u.CreationDate FROM read_parquet(?) p
        JOIN read_parquet(?) u ON p.OwnerUserId = u.Id WHERE p.Id = ?
    """, [posts, users, post_id]).fetchone()
    if owner_created > cutoff:
        raise ValueError("The captured post owner is not available at the cutoff")
    post_future, owner_future, owner_count, owner_latest, id_collision = db.execute("""
        SELECT count(*) FILTER (WHERE PostId = ? AND CreationDate > ?),
               count(*) FILTER (WHERE UserId = ? AND CreationDate > ?),
               count(*) FILTER (WHERE UserId = ?), max(CreationDate) FILTER (WHERE UserId = ?),
               count(*) FILTER (WHERE Id = ?)
        FROM read_parquet(?)
    """, [post_id, cutoff, owner_id, cutoff, owner_id, owner_id, COMMENT_ID, comments]).fetchone()
    if post_future or owner_future or id_collision:
        raise ValueError("The pinned source no longer matches the assumptions of the injection control")

    tables = []
    for table, nodes in capture["nodes"].items():
        uri = f"{table}.parquet"
        fks = FOREIGN_KEYS[table]
        columns = ", ".join(("Id", timestamp(table), *fks))
        db.sql(f"""
            SELECT {columns} FROM read_parquet(?)
            WHERE Id IN (SELECT unnest(?::BIGINT[])) ORDER BY Id
        """, params=[str(source / "db" / uri), [node["raw_id"] for node in nodes]]).write_parquet(str(directory / uri))
        tables.append({
            "name": table, "uri": uri, "sha256": sha256(directory / uri),
            "primary_key": "Id", "available_at_col": timestamp(table), "is_mutable": False,
            "foreign_keys": [{"column": col, "references_table": parent, "references_column": "Id"}
                             for col, parent in fks.items()],
        })

    overlay = "comments-injected.parquet"
    injected_at = cutoff + timedelta(days=1)
    db.sql("""
        SELECT Id, CreationDate, PostId, UserId FROM read_parquet(?)
        UNION ALL SELECT ?::BIGINT, ?::TIMESTAMP_NS, ?::BIGINT, ?::BIGINT
        ORDER BY Id
    """, params=[str(directory / "comments.parquet"), COMMENT_ID, injected_at, post_id, owner_id]
    ).write_parquet(str(directory / overlay))
    injected_tables = [table | {"uri": overlay, "sha256": sha256(directory / overlay)}
                       if table["name"] == "comments" else table for table in tables]
    return tables, injected_tables, {
        "pinned_comment_probe": {
            "post_id": post_id, "post_owner_user_id": owner_id, "post_owner_created_at": utc_text(owner_created),
            "post_comments_after_cutoff": post_future, "owner_comments_after_cutoff": owner_future,
            "owner_comments": owner_count, "owner_latest_comment_at": utc_text(owner_latest),
        },
        "synthetic_comment": {
            "Id": COMMENT_ID, "CreationDate": utc_text(injected_at), "PostId": post_id, "UserId": owner_id,
        },
    }


def encode_jsonl(records):
    payload = "".join(json.dumps(record, separators=(",", ":")) + "\n" for record in records)
    return payload.encode("utf-8")


def write_jsonl(path, records):
    path.write_bytes(encode_jsonl(records))
    return sha256(path)


def path_records(seed, paths):
    prediction_id = f"post-{seed['raw_id']}@{seed['cutoff_utc']}"
    items, lineage = [], []
    for index, path in enumerate(paths, 1):
        key = {"prediction_id": prediction_id, "item_id": f"path-{index:04d}"}
        items.append({**key, "entity_id": str(seed["raw_id"]), "cutoff": seed["cutoff_utc"],
                      "terminal_table": path[-1]["table"], "terminal_pk": path[-1]["pk"]})
        lineage.append({**key, "join_path": path})
    return items, lineage


def audit(directory, name, capture, tables, paths, policy, expected_exit):
    seed = capture["seed"]
    items, lineage = path_records(seed, paths)

    inputs, mapping = f"{name}.jsonl", f"{name}.lineage.jsonl"
    manifest = {
        "tables": tables,
        "task": {
            "task_id": capture["task"], "task_type": "regression", "entity_table": seed["node_type"],
            "entity_pk": "Id", "prediction_cutoff_col": "cutoff", "label_window_end_col": "label_window_end",
        },
        "model_inputs": {
            "format": "graph_subgraph", "uri": inputs, "sha256": write_jsonl(directory / inputs, items),
            "lineage_map_uri": mapping, "lineage_map_sha256": write_jsonl(directory / mapping, lineage),
        },
        "policy": policy,
    }
    manifest_file, witness_file = f"{name}.manifest.json", f"{name}.witnesses.json"
    (directory / manifest_file).write_bytes((json.dumps(manifest, indent=2) + "\n").encode("utf-8"))
    cli = subprocess.run([sys.executable, "-m", "relfence.cli", "check", "--manifest", manifest_file,
                          "--out", witness_file], cwd=directory)
    if cli.returncode != expected_exit:
        raise ValueError(f"{name} audit exited {cli.returncode}, expected {expected_exit}")
    report = json.loads((directory / witness_file).read_bytes())
    if report["input_count"] != len(paths):
        raise ValueError("The CLI did not audit every generated walk")
    return {"cli_exit_status": cli.returncode, "audit": report}, items


def timestamp_scan(db, directory, tables, cutoff):
    return [
        {"table": table["name"], "pk": str(key), "available_at": utc_text(available_at)}
        for table in tables
        for key, available_at in db.execute(f"""
            SELECT Id, {timestamp(table['name'])} FROM read_parquet(?)
            WHERE {timestamp(table['name'])} > ? ORDER BY Id
        """, [str(directory / table["uri"]), cutoff]).fetchall()
    ]


def replay(source, capture_path, directory):
    capture = json.loads(capture_path.read_bytes())
    verified = verify(source, capture)
    paths, coverage = capture_paths(capture)
    policy = json.loads((ROOT / "audit_policy.json").read_bytes())["policy"]
    cutoff = utc(capture["seed"]["cutoff_utc"])
    directory.mkdir(parents=True)
    with duckdb.connect() as db:
        tables, injected_tables, control = materialize(db, source, directory, capture)
        clean_scan = timestamp_scan(db, directory, tables, cutoff.replace(tzinfo=None))
        injected_scan = timestamp_scan(db, directory, injected_tables, cutoff.replace(tzinfo=None))

    comment = control["synthetic_comment"]
    injected_path, owner_index = inject_comment(paths, comment)
    clean, clean_items = audit(directory, "clean", capture, tables, paths, policy, 0)
    injected, injected_items = audit(directory, "injected", capture, injected_tables, paths + [injected_path], policy, 1)
    owner_item, injected_item = clean_items[owner_index - 1], injected_items[-1]
    witness, = injected["audit"]["witnesses"]
    if (clean["audit"]["verdict"], injected["audit"]["verdict"], witness["violation_code"]) != (
        "PASS", "FAIL_LEAKAGE", "L2"
    ) or injected["audit"]["violation_count"] != 1:
        raise ValueError("Expected a clean pass and exactly one injected L2 violation")
    if any(any(hop[key] != value for key, value in expected.items())
           for hop, expected in zip(witness["join_path"], injected_path, strict=True)):
        raise ValueError("The L2 witness does not match the injected path")
    terminal = {"terminal_table": "users", "terminal_pk": str(comment["UserId"])}
    if (injected_items[:-1] != clean_items or owner_item["item_id"] == injected_item["item_id"]
            or witness["item_id"] != injected_item["item_id"]
            or any(record[key] != value for record in (owner_item, injected_item, witness)
                   for key, value in terminal.items())):
        raise ValueError("The injected walk and the captured owner walk must share the same terminal user")

    with duckdb.connect() as db:
        db.execute("SET file_search_path = ?", [str(directory.resolve())])
        query = db.execute(witness["repro_duckdb_sql"])
        row, = [dict(zip((col[0] for col in query.description), values)) for values in query.fetchall()]
    expected_scan = {"table": "comments", "pk": str(comment["Id"]), "available_at": comment["CreationDate"]}
    expected_offender = {"table": "comments", "primary_key": {"Id": str(comment["Id"])},
                         "available_at": comment["CreationDate"], "delta_seconds": 86400}
    if ([row[f"hop_{i}_pk"] for i in range(len(injected_path))] != [hop["pk"] for hop in injected_path]
            or row["prediction_cutoff"] != cutoff or utc_text(row["available_at"]) != expected_scan["available_at"]
            or row["delta_seconds"] != 86400 or witness["offending_row"] != expected_offender
            or clean_scan or injected_scan != [expected_scan]):
        raise ValueError("The SQL replay and independent scan did not confirm the control")
    return {
        "task": capture["task"], "dataset_revision": capture["dataset_revision"],
        "model_batch_sha256": sha256(capture_path), "seed": capture["seed"], "capture_coverage": coverage,
        "vote_1298470_in_model_input": verified["vote_1298470_in_model_input"],
        "vote_1298470_source_time": verified["vote_1298470_source_time"],
        **control,
        "shared_terminal": terminal | {"captured_item_id": owner_item["item_id"],
                                       "injected_item_id": injected_item["item_id"]},
        "clean": clean | {"timestamp_scan_future_rows": clean_scan},
        "injected": injected | {"timestamp_scan_future_rows": injected_scan},
        "witness_sql_replay": row,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", required=True, type=Path, help="Pinned rel-stack directory")
    parser.add_argument("--capture", default=ROOT / "model_batch.json", type=Path)
    parser.add_argument("--out-dir", required=True, type=Path, help="New directory for audit inputs and reports")
    args = parser.parse_args()
    report = replay(args.source_dir, args.capture, args.out_dir)
    payload = json.dumps(report, indent=2, sort_keys=True, default=utc_text)
    (args.out_dir / "gate-report.json").write_bytes((payload + "\n").encode("utf-8"))


if __name__ == "__main__":
    main()
