"""Reconcile a captured model input with the published rel-stack rows and foreign keys."""

import argparse
import hashlib
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import duckdb


# From rel-stack/manifest.yaml at the dataset revision in manifest.json.
FOREIGN_KEYS = {
    "badges": {"UserId": "users"},
    "comments": {"PostId": "posts", "UserId": "users"},
    "postHistory": {"PostId": "posts", "UserId": "users"},
    "postLinks": {"PostId": "posts", "RelatedPostId": "posts"},
    "posts": {"OwnerUserId": "users", "ParentId": "posts"},
    "users": {},
    "votes": {"PostId": "posts", "UserId": "users"},
}


def utc(value):
    dt = datetime.fromisoformat(value) if isinstance(value, str) else value
    return dt.replace(tzinfo=timezone.utc) if dt.tzinfo is None else dt.astimezone(timezone.utc)


def verify(source, capture):
    for filename, digest in capture["source_sha256"].items():
        with (source / filename).open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != digest:
                raise ValueError(f"Source differs from model run: {filename}")
    cutoff = utc(capture["seed"]["cutoff_utc"])
    if (capture["seed"]["node_type"], capture["seed"]["raw_id"], cutoff.isoformat()) != (
        "posts", 24, "2020-10-01T00:00:00+00:00"
    ):
        raise ValueError("Unexpected seed or cutoff")
    nodes = capture["nodes"]
    if nodes["posts"][0]["raw_id"] != 24:
        raise ValueError("The first post in the input must be the prediction seed")
    raw_rows = {}
    later = []
    with duckdb.connect() as db:
        for table, batch in nodes.items():
            fks = list(FOREIGN_KEYS[table])
            stamp = "Date" if table == "badges" else "CreationDate"
            cols = ", ".join(["Id", stamp, *fks])
            ids = [n["raw_id"] for n in batch]
            rows = db.execute(
                f"SELECT {cols} FROM read_parquet(?) WHERE Id IN (SELECT unnest(?::BIGINT[]))",
                [str(source / "db" / (table + ".parquet")), ids],
            ).fetchall()
            if len(rows) != len(set(ids)):
                raise ValueError(f"Missing or duplicate raw primary key in {table}")
            raw_rows[table] = {row[0]: row for row in rows}
            for index, node in enumerate(batch):
                key = node["raw_id"]
                row = raw_rows[table][key]
                if node["local_index"] != index or node["relbench_id"] != key:
                    raise ValueError(f"Graph to Parquet index mismatch for {table}/{key}")
                instant = utc(row[1])
                if int(instant.timestamp()) != int(utc(node["time_utc"]).timestamp()):
                    raise ValueError(f"Timestamp mismatch for {table}/{key}")
                if instant > cutoff:
                    later.append([table, key, instant.isoformat()])
        vote, = db.execute(
            "SELECT PostId, VoteTypeId, CreationDate FROM read_parquet(?) WHERE Id = 1298470",
            [str(source / "db/votes.parquet")],
        ).fetchall()
        history = {row[0] for row in db.execute(
            "SELECT Id FROM read_parquet(?) WHERE PostId = 24 AND CreationDate <= ?",
            [str(source / "db/votes.parquet"), cutoff.replace(tzinfo=None)],
        ).fetchall()}
    if vote[:2] != (24, 2) or utc(vote[2]) <= cutoff:
        raise ValueError("Expected the future upvote for question 24")
    edges = Counter()
    incoming = {}
    direct_votes = set()
    for relation in capture["edges"]:
        src, name, dst = relation["edge_type"]
        reverse = name.startswith("rev_")
        fk = name.removeprefix("rev_").removeprefix("f2p_")
        child, parent = (dst, src) if reverse else (src, dst)
        if name != ("rev_f2p_" if reverse else "f2p_") + fk or FOREIGN_KEYS[child].get(fk) != parent:
            raise ValueError(f"Unknown edge type {relation['edge_type']}")
        column = list(FOREIGN_KEYS[child]).index(fk) + 2
        for s, d in relation["endpoints"]:
            if not (0 <= s < len(nodes[src]) and 0 <= d < len(nodes[dst])):
                raise ValueError(f"Invalid local endpoint for {name}")
            left, right = nodes[src][s]["raw_id"], nodes[dst][d]["raw_id"]
            child_pk, parent_pk = (right, left) if reverse else (left, right)
            if raw_rows[child][child_pk][column] != parent_pk:
                raise ValueError(f"Invalid FK {child}/{child_pk}.{fk} -> {parent}/{parent_pk}")
            incoming.setdefault((dst, d), set()).add((src, s))
            if (src, name, dst, d) == ("votes", "f2p_PostId", "posts", 0):
                direct_votes.add(left)
            edges["/".join((src, name, dst))] += 1
    reached = {("posts", 0)}
    for _ in range(2):
        reached |= {endpoint for center in reached for endpoint in incoming.get(center, ())}
    if len(reached) != sum(map(len, nodes.values())):
        raise ValueError("A captured node has no sampled path to the seed within two hops")
    return {
        "node_count": sum(map(len, nodes.values())),
        "directed_edge_count": sum(edges.values()),
        "verified_nodes": {t: len(items) for t, items in nodes.items()},
        "verified_directed_edges": dict(edges),
        "future_rows": later,
        "direct_vote_ids_match_all_historical_votes": direct_votes == history,
        "direct_historical_votes": len(history),
        "direct_sampled_votes": len(direct_votes),
        "vote_1298470_in_model_input": any(n["raw_id"] == 1298470 for n in nodes["votes"]),
        "vote_1298470_source_time": utc(vote[2]).isoformat(),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", type=Path, required=True)
    parser.add_argument("--capture", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = verify(args.source_dir, json.loads(args.capture.read_bytes()))
    args.out.write_bytes((json.dumps(result, sort_keys=True, indent=2) + "\n").encode())
