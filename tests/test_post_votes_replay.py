import hashlib
import json
from datetime import date

import duckdb

from benchmarks.rel_stack_post_votes import measure_post_snapshots
from benchmarks.rel_stack_post_votes.replay_labels import compare


def test_window_edges_zero_votes_and_multiset_differences(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "db").mkdir()
    (tmp_path / "tasks/post-votes").mkdir(parents=True)
    with duckdb.connect() as db:
        db.execute("""
            COPY (SELECT * FROM (VALUES
                (1, 1,  9, DATE '2020-10-01'), (2, 1,  9, DATE '2020-09-01'),
                (3, 2,  9, DATE '2020-09-01'), (4, 1, -1, DATE '2020-09-01'),
                (5, 1, NULL, DATE '2020-09-01'), (6, 1, 9, DATE '2020-10-02')
            ) p(Id, PostTypeId, OwnerUserId, CreationDate)) TO 'db/posts.parquet';
            COPY (SELECT * FROM (VALUES
                (10, 1, 2, TIMESTAMP '2020-10-01'), (11, 1, 2, TIMESTAMP '2020-12-31'),
                (11, 1, 2, TIMESTAMP '2020-12-31'), (12, 1, 2, TIMESTAMP '2020-12-31 00:00:01'),
                (13, 2, 3, TIMESTAMP '2020-10-02')
            ) v(Id, PostId, VoteTypeId, CreationDate)) TO 'db/votes.parquet';
            COPY (SELECT 1 AS PostId, TIMESTAMP '2020-07-01' AS timestamp)
            TO 'tasks/post-votes/train.parquet';
            CREATE TEMP TABLE expected AS SELECT * FROM (VALUES
                (1, TIMESTAMP '2020-10-01', 1), (2, TIMESTAMP '2020-10-01', 0)
            ) val(PostId, timestamp, popularity);
            COPY expected TO 'tasks/post-votes/val.parquet';
        """)
    report = compare(tmp_path, date(2020, 10, 1), 91)
    assert report["counts"] == {
        "rebuilt_rows": 2, "published_rows": 2, "zero_vote_rows": 1,
        "only_published": 0, "only_rebuilt": 0, "overlapping_train_validation_keys": 0,
    }
    assert report["one_vote_example"]["vote_id"] == 11

    with duckdb.connect() as db:
        db.execute("""
            COPY (SELECT * FROM (VALUES (1, TIMESTAMP '2020-10-01', 1),
                  (1, TIMESTAMP '2020-10-01', 1)) v(PostId, timestamp, popularity))
            TO 'tasks/post-votes/val.parquet';
            COPY (SELECT 1 AS PostId, TIMESTAMP '2020-10-01' AS timestamp)
            TO 'tasks/post-votes/train.parquet';
        """)
    counts = compare(tmp_path, date(2020, 10, 1), 91)["counts"]
    assert counts["only_published"] == counts["only_rebuilt"] == 1
    assert counts["overlapping_train_validation_keys"] == 1


def test_post_snapshots_distinguish_restorations_ambiguous_history_and_markup(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "db").mkdir()
    (tmp_path / "tasks/post-votes").mkdir(parents=True)
    with duckdb.connect() as db:
        db.execute("""
            CREATE TEMP TABLE posts AS
            SELECT *, 1 AS PostTypeId, TIMESTAMP '2020-01-01' AS CreationDate FROM (VALUES
                (1, 'original', '<p>Body</p>', '<tag-b>'),
                (2, 'final', '<p>Body</p>', '<tag-b>'),
                (3, 'final', '<p>Body</p>', NULL),
                (974, 'final', '<p>Changed</p>', '<tag-a>')
            ) p(Id, Title, Body, Tags);
            COPY posts TO 'db/posts.parquet';
            COPY (SELECT Id AS PostId, TIMESTAMP '2020-10-01' AS timestamp FROM posts)
                TO 'tasks/post-votes/val.parquet';
            COPY (
                SELECT Id, PostId, PostHistoryTypeId, Text, CreationDate::TIMESTAMP_NS AS CreationDate FROM (VALUES
                    (1,  1,   1, 'original', '2020-01-01'),
                    (2,  1,   4, 'temporary', '2020-10-02'),
                    (3,  1,   7, 'original', '2020-10-03'),
                    (4,  1,   3, '<tag-a>', '2020-01-01'),
                    (5,  1,   6, '<tag-b>', '2021-01-01'),
                    (6,  2,   1, 'original', '2020-01-01'),
                    (7,  2,   4, 'tied', '2020-01-01'),
                    (8,  2,   4, 'final', '2020-10-02'),
                    (9,  2,   3, '<tag-a>', '2020-01-01'),
                    (10, 2,   6, '<tag-b>', '2020-10-02'),
                    (11, 2,   9, '<tag-a>', '2020-10-02'),
                    (12, 3,   1, NULL, '2020-01-01'),
                    (13, 3,   4, 'final', '2020-10-02'),
                    (14, 3,   4, 'undated', NULL),
                    (15, 974, 1, 'older', '2020-01-01'),
                    (16, 974, 4, 'at cutoff', '2020-10-01'),
                    (17, 974, 4, 'final', '2021-01-02'),
                    (18, 974, 2, 'Body', '2020-01-01'),
                    (19, 974, 5, 'Changed', '2020-10-01 00:00:00.000000001'),
                    (20, 2,   2, 'Body', '2020-01-01'),
                    (21, 2,   5, '<p>Body</p>', '2020-10-02')
                ) h(Id, PostId, PostHistoryTypeId, Text, CreationDate)
            ) TO 'db/postHistory.parquet';
        """)
    source_hashes = {
        name: hashlib.sha256((tmp_path / name).read_bytes()).hexdigest()
        for name in ("db/posts.parquet", "db/postHistory.parquet", "tasks/post-votes/val.parquet")
    }
    receipts = {
        "manifest.json": {
            "dataset_revision": "fixture", "task": "rel-stack/post-votes",
            "validation_cutoff": "2020-10-01", "sha256": source_hashes,
        },
        "model_batch.json": {
            "dataset_revision": "fixture", "source_sha256": source_hashes,
            "graph": {"built_through": "2021-01-01T00:00:00Z"},
        },
        "training_probe.json": {
            "dataset_revision": "fixture", "source_sha256": source_hashes,
            "graph_horizon": "2021-01-01T00:00:00", "trainer_sha256": "fixture",
            "feature_columns": {"posts": {"embedding": ["Body", "Tags", "Title"]}},
        },
    }
    for name, value in receipts.items():
        (tmp_path / name).write_text(json.dumps(value), encoding="utf-8")
    monkeypatch.setattr(measure_post_snapshots, "ROOT", tmp_path)

    report = measure_post_snapshots.measure_snapshots(tmp_path)

    assert report["posts_with_overwritten_feature_inputs"] == 2
    assert report["posts_with_overwritten_feature_inputs_after_graph_horizon"] == 1
    assert report["title_witness"]["as_of_validation"]["history_id"] == 16
    control = report["title_reversion_control"]
    assert control["post_id"] == 1
    assert control["intermediate_change"]["text"] == "temporary"
    assert control["as_of_validation"]["text"] == control["published_snapshot"] == "original"
    title, tags, body = (report["fields"][name] for name in ("Title", "Tags", "Body"))
    assert title["tied_as_of"] == title["null_as_of"] == title["undated_history"] == 1
    assert title["final_version_restored_as_of_after_intermediate_change"] == 1
    assert tags["tied_final"] == tags["null_snapshot"] == 1
    assert (tags["overwritten_feature_inputs"], tags["overwritten_after_graph_horizon"]) == (1, 0)
    assert body["final_post_cutoff_version_differs_from_as_of"] == 2
    assert body["raw_final_snapshot_matches"] == 1
    assert body["overwritten_feature_inputs"] == 0
