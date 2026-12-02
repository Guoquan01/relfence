"""Score two past-upvote baselines on the pinned validation split."""
import argparse
import gzip
import json
from pathlib import Path

import duckdb

from measure_post_snapshots import digest


ROOT = Path(__file__).resolve().parent
TRAINING_RECEIPT = "final/training_receipt.json.gz"


def evaluate(source):
    manifest = json.loads((ROOT / "manifest.json").read_bytes())
    inputs = ["db/votes.parquet", "tasks/post-votes/train.parquet", "tasks/post-votes/val.parquet"]
    for name in inputs:
        if digest(source / name) != manifest["sha256"][name]:
            raise ValueError(f"Input digest mismatch: {name}")
    with gzip.open(ROOT / TRAINING_RECEIPT, "rb") as stream:
        published = json.load(stream)
    if (published["dataset_revision"] != manifest["dataset_revision"]
            or published["source_sha256"][inputs[1]] != manifest["sha256"][inputs[1]]):
        raise ValueError("Published nMAE scale refers to different training labels")
    scale = published["configuration"]["nmae_train_std"]
    with duckdb.connect(config={"threads": 1}) as db:
        db.execute("SET file_search_path = ?", [str(source.resolve())])
        db.execute("""
            CREATE TEMP VIEW validation AS SELECT * FROM read_parquet('tasks/post-votes/val.parquet')
        """)
        cutoff, latest_validation = db.execute("SELECT min(timestamp), max(timestamp) FROM validation").fetchone()
        if cutoff != latest_validation or cutoff is None:
            raise ValueError("Expected one validation anchor")
        # A label window ending on the boundary includes votes dated on the
        # validation anchor day. Keep only outcomes known before that day.
        db.execute("""
            CREATE TEMP VIEW fit AS
            SELECT * FROM read_parquet('tasks/post-votes/train.parquet')
            WHERE timestamp + INTERVAL '91 days' < (SELECT min(timestamp) FROM validation)
        """)
        fit_rows, fit_anchor, fit_end, low, high = db.execute("""
            SELECT count(*), max(timestamp), max(timestamp) + INTERVAL '91 days',
                   quantile_cont(popularity, 0.02), quantile_cont(popularity, 0.98)
            FROM fit
        """).fetchone()
        if not fit_rows:
            raise ValueError("No training labels matured before the validation anchor")
        db.execute("""
            CREATE TEMP VIEW observations AS
            SELECT 'train' AS split, * FROM fit
            UNION ALL SELECT 'validation', * FROM validation
        """)
        db.execute("""
            CREATE TEMP TABLE history AS
            SELECT o.split, o.PostId, o.timestamp, o.popularity AS target, count(v.Id) AS previous_upvotes
            FROM observations o LEFT JOIN read_parquet('db/votes.parquet') v
              ON o.PostId = v.PostId AND v.VoteTypeId = 2
              AND v.CreationDate >= o.timestamp - INTERVAL '91 days' AND v.CreationDate < o.timestamp
            GROUP BY ALL
        """)
        # Integer target: the lower median is an L1 minimizer. Pool high counts
        # in one bin to avoid fitting a separate parameter on each rare count.
        db.execute("""
            CREATE TEMP TABLE bins AS SELECT least(previous_upvotes, 5) AS bin,
                   quantile_disc(target, 0.5) AS pred, count(*) AS training_rows
            FROM history WHERE split = 'train' GROUP BY 1
        """)
        db.execute("""
            CREATE TEMP VIEW scores AS SELECT h.target, h.previous_upvotes, b.pred
            FROM history h JOIN bins b ON least(h.previous_upvotes, 5) = b.bin
            WHERE h.split = 'validation'
        """)
        scores = {}
        for name, where in (("all", "true"), ("nonzero_label", "target > 0"), ("zero_label", "target = 0")):
            count, median_error, persistence_error = db.execute(f"""
                SELECT count(*), avg(abs(target - greatest(?, least(?, pred)))),
                       avg(abs(target - greatest(?, least(?, previous_upvotes))))
                FROM scores WHERE {where}
            """, [low, high, low, high]).fetchone()
            scores[name] = {"count": count, "median_mae": median_error, "median_nmae": median_error / scale,
                            "persistence_mae": persistence_error, "persistence_nmae": persistence_error / scale}
        expected = db.execute("SELECT count(*) FROM validation").fetchone()[0]
        if scores["all"]["count"] != expected:
            raise ValueError("Missing predictions")
        return {"dataset_revision": manifest["dataset_revision"], "source_sha256": {n: manifest["sha256"][n] for n in inputs},
                "validation_cutoff": cutoff.isoformat(), "fit_training_rows": fit_rows,
                "latest_fit_anchor": fit_anchor.isoformat(), "latest_fit_label_window_end": fit_end.isoformat(),
                "previous_window": "[anchor - 91 days, anchor)", "clamp": [low, high], "training_target_std": scale,
                "nmae_scoring_reference": {"receipt": TRAINING_RECEIPT, "training_rows": published["train_rows"]},
                "bins": [dict(zip(("previous_upvotes_capped_at_5", "median", "training_rows"), row))
                         for row in db.execute("SELECT * FROM bins ORDER BY bin").fetchall()],
                "metrics": scores}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.write_bytes((json.dumps(evaluate(args.source_dir), indent=2, allow_nan=False) + "\n").encode())
