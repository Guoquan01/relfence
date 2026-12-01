from datetime import date

import duckdb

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
