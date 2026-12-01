-- Replay the two genuine future rows used in the controlled model input.
WITH seed AS (
    SELECT PostId, timestamp AS cutoff, popularity FROM read_parquet('tasks/post-votes/val.parquet')
    WHERE PostId = 106561 AND timestamp = TIMESTAMP '2020-10-01'
), label_votes AS (
    SELECT s.*, v.Id AS vote_id, v.CreationDate AS vote_time FROM seed s
    JOIN read_parquet('db/votes.parquet') v USING (PostId)
    WHERE v.VoteTypeId = 2 AND v.CreationDate > cutoff AND v.CreationDate <= cutoff + INTERVAL '91 days'
)
SELECT s.PostId, s.cutoff, s.popularity, s.vote_id, s.vote_time, c.Id AS comment_id,
       c.CreationDate AS comment_time, u.Id AS user_id, u.CreationDate AS registered
FROM label_votes s JOIN read_parquet('db/comments.parquet') c USING (PostId)
JOIN read_parquet('db/users.parquet') u ON c.UserId = u.Id
WHERE c.Id = 622583 AND c.CreationDate > cutoff AND c.CreationDate <= cutoff + INTERVAL '91 days'
  AND u.CreationDate < cutoff;
