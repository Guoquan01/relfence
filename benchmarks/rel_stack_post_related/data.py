"""Verify and replay the pinned RelBench related-post recommendation splits."""

import hashlib
from datetime import datetime, timedelta
from pathlib import Path

import duckdb


TASK = "rel-stack/post-post-related"
TASK_DIR = "tasks/post-post-related"
DATASET_URL = "https://huggingface.co/datasets/stanford-star/relbench-v1"
DATASET_REVISION = "21d7284df2a9621c71f21bc4a1a30b7e8effb8dd"
WINDOW_DAYS = 91
EVAL_K = 100
VAL_ANCHOR = datetime(2020, 10, 1)
TEST_ANCHOR = datetime(2021, 1, 1)
SOURCE_SHA256 = {
    "manifest.yaml": "154ff5950daf9a283ead0654abf24f6e72bd705cce1aeea7b7647f25613772e8",
    "db/posts.parquet": "a49e3c5e55e45212230c6ad290bb352930e9a4dc4a3a9882b36121a0566fbd3b",
    "db/postHistory.parquet": "ceb2680328d30b2e5ce57572dcc659446556450481fadab4e6384a35979ec8ec",
    "db/postLinks.parquet": "a3b6f7fcd52115004bed2e077a842e3e625c19cec838daed77941990195ce40d",
    f"{TASK_DIR}/manifest.yaml": "8be2548354dde3e291d79dfecfc8b1d32b1283bd5eb1fe58fcef9b2a6350f59e",
    f"{TASK_DIR}/train.parquet": "7f80dc478a33c93cc45155b706bc0ac504a84d2f38430005098423efa403cade",
    f"{TASK_DIR}/val.parquet": "929fea1f1b0233b4ead396d034de053fc00235c8903e074900f9693360a8dc92",
    f"{TASK_DIR}/test.parquet": "0ace58143510e69510dd12e1e576d2e8d31efe579682d6af776c79cb6dd68bb6",
}

Query = tuple[datetime, int, tuple[int, ...]]


def connect_source(source_dir: Path) -> duckdb.DuckDBPyConnection:
    """Expose source tables with the published RelBench post IDs."""
    db = duckdb.connect()
    try:
        for name in ("posts", "postLinks"):
            db.read_parquet(str(source_dir / f"db/{name}.parquet")).create_view(name)
    except Exception:
        db.close()
        raise
    return db


def candidate_ids(db: duckdb.DuckDBPyConnection, cutoff: datetime) -> list[int]:
    """Return every post ID available at cutoff, ordered by ID."""
    rows = db.execute(
        "SELECT Id FROM posts WHERE CreationDate <= ?::TIMESTAMP_NS ORDER BY Id", [cutoff]
    ).fetchall()
    return [post_id for (post_id,) in rows]


def load_task(source_dir: Path) -> tuple[dict[str, list[Query]], dict]:
    """Check the source pins and reproduce all published labels before returning them."""
    for name, expected in SOURCE_SHA256.items():
        with (source_dir / name).open("rb") as file:
            if hashlib.file_digest(file, "sha256").hexdigest() != expected:
                raise ValueError(f"SHA-256 mismatch for {name}")

    splits = {}
    stats = {}
    with connect_source(source_dir) as db:
        window = timedelta(days=WINDOW_DAYS)
        first_post, = db.execute("SELECT min(CreationDate) FROM posts").fetchone()
        last_train = VAL_ANCHOR - window
        # No earlier window can produce a label because both posts must exist at its anchor.
        train_anchors = [
            last_train - i * window for i in range((last_train - first_post) // window + 1)
        ]
        for split, anchors in (
            ("train", train_anchors),
            ("val", [VAL_ANCHOR]),
            ("test", [TEST_ANCHOR]),
        ):
            published = db.execute("""
                SELECT timestamp, PostId, list_sort(postLinksIdList)
                FROM read_parquet(?)
                ORDER BY timestamp, PostId
            """, [str(source_dir / TASK_DIR / f"{split}.parquet")]).fetchall()
            replayed = db.execute("""
                SELECT anchor.timestamp, pl.PostId, list_sort(list(DISTINCT pl.RelatedPostId))
                FROM unnest(?::TIMESTAMP_NS[]) AS anchor(timestamp)
                JOIN postLinks pl ON pl.CreationDate > anchor.timestamp
                    AND pl.CreationDate <= anchor.timestamp + ? * INTERVAL '1 day'
                JOIN posts src ON src.Id = pl.PostId AND src.CreationDate <= anchor.timestamp
                JOIN posts dst ON dst.Id = pl.RelatedPostId AND dst.CreationDate <= anchor.timestamp
                GROUP BY anchor.timestamp, pl.PostId
                ORDER BY anchor.timestamp, pl.PostId
            """, [anchors, WINDOW_DAYS]).fetchall()
            if not published or published != replayed:
                raise ValueError(f"{split} label replay differs from the published split")

            splits[split] = [(anchor, post, tuple(positives)) for anchor, post, positives in published]
            stats[split] = {
                "queries": len(published),
                "anchors": len({anchor for anchor, _, _ in published}),
                "positive_pairs": sum(len(positives) for _, _, positives in published),
                "first_anchor": published[0][0].isoformat(),
                "last_anchor": published[-1][0].isoformat(),
            }
            if split != "train":
                stats[split]["candidates"] = db.execute(
                    "SELECT count(*) FROM posts WHERE CreationDate <= ?::TIMESTAMP_NS", anchors
                ).fetchone()[0]
    return splits, {
        "task": TASK,
        "dataset_url": DATASET_URL,
        "dataset_revision": DATASET_REVISION,
        "source_sha256": SOURCE_SHA256.copy(),
        "label_window_days": WINDOW_DAYS,
        "eval_k": EVAL_K,
        "label_replay": stats,
    }
