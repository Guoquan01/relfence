-- Run against the pinned rel-stack directory. IDs are RelBench keys.
WITH versions AS (
    SELECT Id, CreationDate, Text
    FROM read_parquet('db/postHistory.parquet')
    WHERE PostId = 55328 AND PostHistoryTypeId IN (1, 4, 7)
), historical AS (
    SELECT * FROM versions WHERE CreationDate <= TIMESTAMP '2021-01-01'
    ORDER BY CreationDate DESC LIMIT 1
), latest AS (
    SELECT * FROM versions ORDER BY CreationDate DESC LIMIT 1
)
SELECT post.Id AS source, link.RelatedPostId AS target, historical.Id AS historical_revision,
       historical.Text AS historical_title, link.CreationDate AS label_event,
       latest.Id AS snapshot_revision, latest.CreationDate AS snapshot_edit,
       latest.Text AS snapshot_title
FROM read_parquet('db/posts.parquet') post
JOIN read_parquet('db/postLinks.parquet') link ON link.PostId = post.Id
CROSS JOIN historical CROSS JOIN latest
WHERE post.Id = 55328 AND link.Id = 78184 AND link.RelatedPostId = 202036
  AND link.CreationDate > TIMESTAMP '2021-01-01'
  AND link.CreationDate <= TIMESTAMP '2021-01-01' + INTERVAL '91 days'
  AND link.CreationDate < latest.CreationDate
  AND post.Title = latest.Text AND latest.Text <> historical.Text;
