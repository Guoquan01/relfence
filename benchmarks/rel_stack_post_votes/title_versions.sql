-- One row per validation question whose final title matches a future revision
-- and differs from the last recorded title available at the prediction cutoff.
WITH selected AS (
    SELECT coalesce(getvariable('post_field'), 'Title') AS field
), revisions AS (
    SELECT v.PostId, v.timestamp AS cutoff, h.CreationDate AS changed, h.Text AS title,
           h.Id AS revision_id, h.CreationDate <= v.timestamp AS historical
    FROM read_parquet('tasks/post-votes/val.parquet') v
    JOIN read_parquet('db/postHistory.parquet') h ON h.PostId = v.PostId
    CROSS JOIN selected
    WHERE (field = 'Title' AND h.PostHistoryTypeId IN (1, 4, 7))
       OR (field = 'Tags' AND h.PostHistoryTypeId IN (3, 6, 9))
), latest AS (
    SELECT * FROM revisions
    QUALIFY changed = max(changed) OVER (PARTITION BY PostId, historical)
), unique_latest AS (
    SELECT * FROM latest
    QUALIFY count(*) OVER (PARTITION BY PostId, historical) = 1
)
SELECT p.Id, a.cutoff, p.CreationDate AS created,
       a.revision_id AS historical_id, a.title AS asof_title,
       b.revision_id AS future_id, b.changed AS future_time, snapshot AS snapshot_text
FROM unique_latest a JOIN unique_latest b ON a.PostId = b.PostId
JOIN read_parquet('db/posts.parquet') p ON p.Id = a.PostId
CROSS JOIN selected
CROSS JOIN LATERAL (SELECT CASE field WHEN 'Title' THEN p.Title WHEN 'Tags' THEN p.Tags END AS snapshot)
WHERE a.historical AND NOT b.historical AND p.CreationDate <= a.cutoff
  AND snapshot = b.title AND a.title <> snapshot
ORDER BY p.Id;
