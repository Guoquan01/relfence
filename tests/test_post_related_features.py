from datetime import datetime

import duckdb

from benchmarks.rel_stack_post_related.features import features_at, prepare_features


def test_features_respect_post_and_revision_cutoffs_and_mask_insufficient_evidence(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "db").mkdir()
    with duckdb.connect() as db:
        db.execute("""
            COPY (
                SELECT Id, Title, Tags, created::TIMESTAMP_NS AS CreationDate FROM (VALUES
                    (7, 'archived title', '<same>', '2020-01-01'),
                    (6, NULL, NULL, '2020-01-01'),
                    (5, 'new post', NULL, '2020-10-01 00:00:00.000000001'),
                    (4, NULL, NULL, '2020-01-01'),
                    (3, 'later title', '<tag>', '2020-01-01'),
                    (2, 'later edit', '<late-tag>', '2020-01-01'),
                    (1, 'original title', '<original>', '2020-10-01')
                ) p(Id, Title, Tags, created)
            ) TO 'db/posts.parquet';
            COPY (
                SELECT PostId, PostHistoryTypeId, Text, occurred::TIMESTAMP_NS AS CreationDate FROM (VALUES
                    (1, 1, 'original title', '2020-10-01'),
                    (1, 4, 'at cutoff', '2020-10-01 00:00:00.001'),
                    (1, 7, 'original title', '2020-10-01 00:00:00.001000001'),
                    (1, 3, '<original>', '2020-10-01'),
                    (1, 6, '<edited>', '2020-10-01 00:00:00.001'),
                    (1, 9, '<original>', '2020-10-01 00:00:00.001000001'),
                    (1, 5, 'body edit', '2020-10-02'),
                    (2, 1, 'first', '2020-01-01'),
                    (2, 4, 'same-time edit', '2020-01-01'),
                    (2, 4, 'later edit', '2020-10-02'),
                    (2, 3, '<late-tag>', '2020-10-02'),
                    (3, 1, 'first', '2020-01-01'),
                    (3, 4, NULL, '2020-10-01'),
                    (3, 4, 'later title', '2020-10-02'),
                    (3, 3, '<tag>', '2020-01-01'),
                    (3, 6, '<undated>', NULL),
                    (4, 1, 'history title', '2020-01-01'),
                    (5, 1, 'new post', '2020-10-01 00:00:00.000000001'),
                    (7, 1, 'historical title', '2020-01-01'),
                    (7, 4, 'archived title', '2020-10-02'),
                    (7, 7, 'historical title', '2020-10-02'),
                    (7, 3, '<same>', '2020-01-01'),
                    (7, 6, '<temporary>', '2020-10-02'),
                    (7, 9, '<same>', '2020-10-03')
                ) h(PostId, PostHistoryTypeId, Text, occurred)
            ) TO 'db/postHistory.parquet';
        """)
        prepare_features(db, tmp_path)
        at_creation = features_at(db, datetime(2020, 10, 1)).fetchall()
        assert [row[0] for row in at_creation] == [1, 2, 3, 4, 6, 7]
        assert at_creation[0] == (
            1, "original title", "<original>", "original title", "<original>",
            "available", "available", False, False, None, None,
        )
        at_edit = features_at(db, datetime(2020, 10, 1, microsecond=1000)).fetchall()
        assert at_edit == [
            (1, "original title", "<original>", "at cutoff", "<edited>", "available", "available", True, True, None, None),
            (2, None, None, None, None, "tied_history", "missing_history", False, False, "later edit", "<late-tag>"),
            (3, None, None, None, None, "null_history", "undated_history", False, False, "later title", "<tag>"),
            (4, None, None, None, None, "null_snapshot", "missing_history", False, False, None, None),
            (5, "new post", None, "new post", None, "available", "missing_history", False, False, None, None),
            (6, None, None, None, None, "missing_history", "missing_history", False, False, None, None),
            (7, "archived title", "<same>", "historical title", "<same>", "available", "available", False, False, None, None),
        ]
        after_rollback = features_at(db, datetime(2020, 10, 2)).fetchall()
        assert after_rollback[0] == at_creation[0]
        assert after_rollback[1] == (
            2, "later edit", "<late-tag>", "later edit", "<late-tag>",
            "available", "available", False, False, None, None,
        )
