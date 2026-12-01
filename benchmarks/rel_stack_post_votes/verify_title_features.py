"""Compare as-of and final titles with the local training TensorFrame."""
import argparse
import json
from pathlib import Path

import duckdb
import torch
from torch_frame import TensorFrame
from torch_frame.utils.io import deserialize_feat_dict

from train_graphsage import GLOVE_HASHES, ROOT, TEXT_EMBEDDER_HASH, load_embedder, sha256, verify_hashes


def measure(source, examples, glove, cache, field):
    source_hashes = json.loads((ROOT / "model_batch.json").read_bytes())["source_sha256"]
    verify_hashes(source, {p: source_hashes[p] for p in (
        "db/posts.parquet", "db/postHistory.parquet", "tasks/post-votes/val.parquet")})
    verify_hashes(examples, {"text_embedder.py": TEXT_EMBEDDER_HASH})
    verify_hashes(glove, GLOVE_HASHES)
    with duckdb.connect() as db:
        db.execute("SET threads = 1")
        db.execute("SET file_search_path = ?", [str(source.resolve())])
        db.execute("SET VARIABLE post_field = ?", [field])
        rows = db.execute((ROOT / "title_versions.sql").read_text()).fetchall()
        # Both the raw file and the graph use zero-based consecutive post keys.
        ids = db.execute("""SELECT Id FROM read_parquet('db/posts.parquet')
            WHERE CreationDate <= TIMESTAMP '2021-01-01'""").fetchnumpy()["Id"]
        if not all(i == key for i, key in enumerate(ids)):
            raise ValueError("Unexpected post key order")
    torch.set_num_threads(1)
    tf, _ = torch.load(cache, weights_only=False, mmap=True, map_location="cpu")
    tf["feat_dict"] = deserialize_feat_dict(tf.pop("feat_serialized_dict"))
    frame = TensorFrame(**tf)
    if frame.num_rows != len(ids) or not rows:
        raise ValueError("Unexpected cache size or empty witness set")
    embed = load_embedder(examples, glove)
    cached = frame[torch.tensor([row[0] for row in rows])].get_col_feat(field).values
    current = embed([row[7] for row in rows])
    old = embed([row[4] for row in rows])
    tolerance = 1e-5
    residual = (current - cached).abs().amax(dim=1)
    if not torch.all(residual <= tolerance):
        raise ValueError(f"Snapshot encoder mismatch: {residual.max()}")
    differs = (old - cached).abs().amax(dim=1) > tolerance
    i = int(differs.nonzero()[0]) if differs.any() else 0
    row = rows[i]
    return {"field": field, "version_pairs": len(rows), "cached_matches_snapshot": len(rows),
            "cached_distinct_from_asof": int(differs.sum()), "absolute_tolerance": tolerance,
            "max_cache_snapshot_residual": float(residual.max()), "posts_cache_sha256": sha256(cache),
            "example": {"post_id": row[0], "cutoff": str(row[1]), "post_created": str(row[2]),
                        "asof_revision_id": row[3], "future_revision_id": row[5],
                        "future_revision_time": str(row[6]),
                        "cached_asof_max_abs_diff": float((cached[i]-old[i]).abs().max())}}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source-dir", "examples-dir", "glove-dir", "posts-cache", "out"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--field", choices=["Title", "Tags"], default="Title")
    args = parser.parse_args()
    report = measure(args.source_dir, args.examples_dir, args.glove_dir, args.posts_cache, args.field)
    args.out.write_bytes((json.dumps(report, indent=2, allow_nan=False) + "\n").encode())
