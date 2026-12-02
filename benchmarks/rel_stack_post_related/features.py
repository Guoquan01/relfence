"""Recover title and tag features from recorded revisions at each task anchor."""

from datetime import datetime
from pathlib import Path

from duckdb import DuckDBPyConnection


def prepare_features(db: DuckDBPyConnection, source_dir: Path) -> None:
    """Read each pinned source table once for reuse across the task's anchors."""
    db.execute("""
        CREATE TEMP TABLE rank_feature_posts AS
        SELECT Id AS post_id, CreationDate AS created_at, Title, Tags
        FROM read_parquet(?)
    """, [str(source_dir / "db/posts.parquet")])
    db.execute("""
        CREATE TEMP TABLE rank_feature_revisions AS
        SELECT PostId AS post_id,
               CASE WHEN PostHistoryTypeId IN (1, 4, 7) THEN 'Title' ELSE 'Tags' END AS field,
               CreationDate AS occurred_at,
               count(*) AS revision_count,
               CASE WHEN count(*) = 1 THEN min(Text) END AS text,
               CASE WHEN count(*) = 1 THEN min(PostHistoryTypeId) END AS history_type
        FROM read_parquet(?)
        WHERE PostHistoryTypeId IN (1, 3, 4, 6, 7, 9)
        GROUP BY post_id, field, occurred_at
    """, [str(source_dir / "db/postHistory.parquet")])
    db.execute("""
        CREATE TEMP TABLE rank_feature_history AS
        SELECT post_id, field,
               bool_or(occurred_at IS NULL) AS undated,
               arg_max(
                   struct_pack(occurred_at := occurred_at, text := text, history_type := history_type),
                   occurred_at
               ) AS latest
        FROM rank_feature_revisions
        GROUP BY post_id, field
    """)


def features_at(db: DuckDBPyConnection, cutoff: datetime) -> DuckDBPyConnection:
    """Return paired features in raw post ID order and masked text for the raw snapshot control."""
    return db.execute("""
        WITH anchor AS (
            SELECT ?::TIMESTAMP_NS AS cutoff
        ), visible AS (
            SELECT p.post_id, a.cutoff, f.field, f.snapshot
            FROM anchor a
            JOIN rank_feature_posts p ON p.created_at <= a.cutoff
            CROSS JOIN LATERAL (VALUES ('Title', p.Title), ('Tags', p.Tags)) f(field, snapshot)
        ), matched AS (
            SELECT p.post_id, p.field, p.snapshot, r.text AS historical,
                   CASE
                       WHEN h.undated THEN 'undated_history'
                       WHEN r.revision_count IS NULL THEN 'missing_history'
                       WHEN r.revision_count > 1 THEN 'tied_history'
                       WHEN r.text IS NULL THEN 'null_history'
                       WHEN p.snapshot IS NULL THEN 'null_snapshot'
                       ELSE 'available'
                   END AS status,
                   h.latest.occurred_at > p.cutoff
                       AND h.latest.history_type IN (4, 6, 7, 9)
                       AND h.latest.text = p.snapshot
                       AND p.snapshot <> r.text AS future_overwrite
            FROM visible p
            ASOF LEFT JOIN rank_feature_revisions r
                ON p.post_id = r.post_id AND p.field = r.field AND p.cutoff >= r.occurred_at
            LEFT JOIN rank_feature_history h ON p.post_id = h.post_id AND p.field = h.field
        )
        SELECT post_id,
               max(snapshot) FILTER (WHERE field = 'Title' AND status = 'available') AS snapshot_title,
               max(snapshot) FILTER (WHERE field = 'Tags' AND status = 'available') AS snapshot_tags,
               max(historical) FILTER (WHERE field = 'Title' AND status = 'available') AS asof_title,
               max(historical) FILTER (WHERE field = 'Tags' AND status = 'available') AS asof_tags,
               max(status) FILTER (WHERE field = 'Title') AS title_status,
               max(status) FILTER (WHERE field = 'Tags') AS tags_status,
               bool_or(coalesce(future_overwrite, false) AND status = 'available')
                   FILTER (WHERE field = 'Title') AS title_future_overwrite,
               bool_or(coalesce(future_overwrite, false) AND status = 'available')
                   FILTER (WHERE field = 'Tags') AS tags_future_overwrite,
               max(snapshot) FILTER (
                   WHERE field = 'Title' AND status <> 'available' AND trim(snapshot) <> ''
               ) AS title_snapshot_if_masked,
               max(snapshot) FILTER (
                   WHERE field = 'Tags' AND status <> 'available' AND trim(snapshot) <> ''
               ) AS tags_snapshot_if_masked
        FROM matched
        GROUP BY post_id
        ORDER BY post_id
    """, [cutoff])
