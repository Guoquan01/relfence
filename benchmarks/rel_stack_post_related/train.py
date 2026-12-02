"""Fit matched snapshot and historical rankers and score every eligible post."""

import argparse
import hashlib
import json
import platform
import re
from collections import Counter
from itertools import groupby
from pathlib import Path
from time import perf_counter

import duckdb
import numpy as np
import scipy
import sklearn
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.feature_extraction.text import HashingVectorizer

if __package__:
    from .data import candidate_ids, connect_source, load_task
    from .features import features_at, prepare_features
else:
    from data import candidate_ids, connect_source, load_task
    from features import features_at, prepare_features


SEED = 42
K = 100
NEGATIVES = 64
POPULAR_NEGATIVES = 16
L2 = 0.001
HASH_SIZE = 2**20
DUCKDB_THREADS = 4
TEXT_ARMS = ("s", "h", "raw")
FEATURE_NAMES = (
    "title_unigram_cosine",
    "title_bigram_cosine",
    "tag_cosine",
    "log1p_past_incoming_links",
    "same_post",
)
WORD_PATTERN = r"(?u)\b\w+\b"
TAG_PATTERN = re.compile(r"<([^<>]+)>")
VECTORIZERS = (
    HashingVectorizer(ngram_range=(1, 1), stop_words="english", token_pattern=WORD_PATTERN,
                      n_features=HASH_SIZE, binary=True, alternate_sign=False),
    HashingVectorizer(ngram_range=(2, 2), stop_words="english", token_pattern=WORD_PATTERN,
                      n_features=HASH_SIZE, binary=True, alternate_sign=False),
    HashingVectorizer(analyzer=TAG_PATTERN.findall, n_features=HASH_SIZE,
                      binary=True, alternate_sign=False),
)


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_anchor(db, anchor):
    rows = features_at(db, anchor).fetchall()
    ids = np.fromiter((row[0] for row in rows), dtype=np.int64, count=len(rows))
    if not np.array_equal(ids, candidate_ids(db, anchor)):
        raise ValueError(f"Feature rows disagree with the candidate catalog at {anchor}")
    incoming = np.zeros(len(ids), dtype=np.int64)
    past_links = db.execute("""
        SELECT l.RelatedPostId AS post_id, count(*) AS links
        FROM postLinks l
        JOIN posts s ON l.PostId = s.Id
        JOIN posts d ON l.RelatedPostId = d.Id
        WHERE l.CreationDate <= ? AND s.CreationDate <= ? AND d.CreationDate <= ?
        GROUP BY l.RelatedPostId
    """, [anchor, anchor, anchor]).fetchnumpy()
    incoming[np.searchsorted(ids, past_links["post_id"])] = past_links["links"]
    changed = np.array([(st != ht, sg != hg) for _, st, sg, ht, hg, *_ in rows])
    receipt = {
        "anchor": anchor.isoformat(),
        "catalog_size": len(ids),
        "historical_link_count": int(incoming.sum()),
        "title_status": dict(Counter(row[5] for row in rows)),
        "tags_status": dict(Counter(row[6] for row in rows)),
        "masked_snapshot_titles_by_status": dict(Counter(row[5] for row in rows if row[9])),
        "masked_snapshot_tags_by_status": dict(Counter(row[6] for row in rows if row[10])),
        "substituted_title_slots": int(changed[:, 0].sum()),
        "substituted_tag_slots": int(changed[:, 1].sum()),
        "confirmed_future_title_overwrites": sum(bool(row[7]) for row in rows),
        "confirmed_future_tag_overwrites": sum(bool(row[8]) for row in rows),
        "posts_with_substituted_text": int(changed.any(axis=1).sum()),
    }
    return ids, rows, incoming, changed, receipt


def text_matrices(rows, arm):
    col = 1 if arm == "s" else 3
    if arm == "raw":
        titles = [row[9] or row[1] or "" for row in rows]
        tags = [row[10] or row[2] or "" for row in rows]
    else:
        titles = [row[col] or "" for row in rows]
        tags = [row[col + 1] or "" for row in rows]
    return [vectorizer.transform(text) for vectorizer, text in zip(
        VECTORIZERS, (titles, titles, tags), strict=True
    )]


def draw_negatives(rng, source, truth, incoming, popular):
    excluded = set(truth)
    count = min(NEGATIVES, len(incoming) - len(excluded))
    negative = [source] if source not in excluded and count else []
    excluded.update(negative)

    eligible_popular = popular[~np.isin(popular, tuple(excluded))]
    n_popular = min(POPULAR_NEGATIVES, len(eligible_popular), count - len(negative))
    if n_popular:
        weights = incoming[eligible_popular] / incoming[eligible_popular].sum()
        drawn = rng.choice(eligible_popular, n_popular, replace=False, p=weights)
        negative.extend(drawn.tolist())
        excluded.update(drawn)

    remaining = count - len(negative)
    if remaining:
        draws = rng.choice(len(incoming), remaining + len(excluded), replace=False)
        negative.extend([int(i) for i in draws if i not in excluded][:remaining])
    return negative


def sampled_pairs(queries, ids, incoming, rng, sample_hash):
    popular = np.flatnonzero(incoming)
    source_rows, positive_rows, negative_rows = [], [], []
    for anchor, post, truth in queries:
        source = np.searchsorted(ids, post)
        positives = np.searchsorted(ids, truth)
        negatives = draw_negatives(rng, source, positives, incoming, popular)
        # Hash the raw IDs in selection order to identify the shared training input.
        record = [anchor.isoformat(), post, list(truth), ids[negatives].tolist()]
        sample_hash.update((json.dumps(record, separators=(",", ":")) + "\n").encode())
        source_rows.extend([source] * (len(positives) * len(negatives)))
        positive_rows.extend(np.repeat(positives, len(negatives)))
        negative_rows.extend(negatives * len(positives))
    return tuple(np.asarray(col, dtype=np.int64) for col in (source_rows, positive_rows, negative_rows))


def training_features(rows, incoming, changed, pairs, receipt):
    sources, positives, negatives = pairs
    used, inverse = np.unique(np.concatenate(pairs), return_inverse=True)
    source_rows, positive_rows, negative_rows = inverse.reshape(3, -1)
    subset = [rows[i] for i in used]
    log_popularity = np.log1p(incoming)
    popularity_difference = log_popularity[positives] - log_popularity[negatives]
    self_difference = (sources == positives).astype(np.int8) - (sources == negatives)
    differences = {}
    for arm in TEXT_ARMS:
        features = []
        for matrix in text_matrices(subset, arm):
            source_text = matrix[source_rows]
            positive_sim = source_text.multiply(matrix[positive_rows]).sum(axis=1).A1
            negative_sim = source_text.multiply(matrix[negative_rows]).sum(axis=1).A1
            features.append(positive_sim - negative_sim)
        differences[arm] = np.column_stack([*features, popularity_difference, self_difference])
    changed_post = changed.any(axis=1)
    receipt.update({
        "training_comparisons": len(sources),
        "comparisons_with_substituted_text": int((
            changed_post[sources] | changed_post[positives] | changed_post[negatives]
        ).sum()),
        "comparisons_with_substituted_source": int(changed_post[sources].sum()),
        "comparisons_with_substituted_positive": int(changed_post[positives].sum()),
        "comparisons_with_substituted_negative": int(changed_post[negatives].sum()),
        "comparisons_with_changed_feature_differences": int(np.any(
            differences["s"] != differences["h"], axis=1
        ).sum()),
        "comparisons_with_changed_feature_differences_from_snapshot_masking": int(np.any(
            differences["s"] != differences["raw"], axis=1
        ).sum()),
    })
    return differences


def fit(differences):
    def objective(weights):
        margins = differences @ weights
        loss = np.logaddexp(0, -margins).mean() + (L2 / 2) * (weights @ weights)
        gradient = -(differences.T @ expit(-margins)) / len(margins) + L2 * weights
        return loss, gradient

    result = minimize(objective, np.zeros(len(FEATURE_NAMES)), method="L-BFGS-B", jac=True,
                      options={"ftol": 1e-13, "gtol": 1e-10, "maxiter": 250})
    if not result.success or not np.isfinite(result.fun) or not np.isfinite(result.x).all():
        raise RuntimeError(f"Pairwise optimization failed: {result.message}")
    return result.x, {
        "weights": dict(zip(FEATURE_NAMES, result.x.tolist(), strict=True)),
        "iterations": int(result.nit),
        "objective_evaluations": int(result.nfev),
        "initial_objective": float(np.log(2)),
        "final_objective": float(result.fun),
        "gradient_max_abs": float(np.abs(result.jac).max()),
        "paired_feature_matrix_sha256": hashlib.sha256(differences.astype("<f8", copy=False)).hexdigest(),
    }


def exact_top_k(ids, scores):
    # Candidate rows are ordered by raw ID. Resolve ties at the kth score before sorting.
    boundary = np.partition(scores, len(ids) - K)[-K]
    above = np.flatnonzero(scores > boundary)
    tied = np.flatnonzero(scores == boundary)[:K - len(above)]
    top = np.concatenate((above, tied))
    return ids[top[np.lexsort((ids[top], -scores[top]))]]


def score_anchor(ids, rows, incoming, queries, weights, arm):
    matrices = text_matrices(rows, arm)
    indexes = [matrix.T.tocsr() for matrix in matrices]
    popularity = weights[:, 3, None] * np.log1p(incoming)
    predictions = np.empty((len(weights), len(queries), K), dtype=np.int64)
    for index, source in enumerate(np.searchsorted(ids, queries)):
        scores = popularity.copy()
        scores[:, source] += weights[:, 4]
        for feature, (matrix, inverted) in enumerate(zip(matrices, indexes, strict=True)):
            similarity = matrix[source] @ inverted
            scores[:, similarity.indices] += weights[:, feature, None] * similarity.data
        for model, candidate_scores in enumerate(scores):
            predictions[model, index] = exact_top_k(ids, candidate_scores)
    return predictions


def evaluation_rows(db, queries, weights):
    rows_by_key = {key: [] for key in ("ss", "sh", "hs", "hh", "raw", "popularity")}
    query_ids, truth_ids, offsets, receipts = [], [], [0], []
    for anchor, group in groupby(queries, key=lambda row: row[0]):
        group = list(group)
        posts = [row[1] for row in group]
        ids, rows, incoming, changed, receipt = read_anchor(db, anchor)
        receipt["queries"] = len(group)
        receipt["queries_with_substituted_text"] = int(changed[np.searchsorted(ids, posts)].any(axis=1).sum())
        receipts.append(receipt)
        for arm in ("s", "h"):
            predictions = score_anchor(ids, rows, incoming, posts, weights[:2], arm)
            for model, rank_lists in zip(("s", "h"), predictions, strict=True):
                rows_by_key[model + arm].append(rank_lists)
        raw, = score_anchor(ids, rows, incoming, posts, weights[2:], "raw")
        rows_by_key["raw"].append(raw)
        popularity = exact_top_k(ids, incoming)
        rows_by_key["popularity"].append(np.tile(popularity, (len(group), 1)))
        query_ids.extend(posts)
        for _, _, truth in group:
            truth_ids.extend(truth)
            offsets.append(len(truth_ids))
    archive = {key: np.concatenate(parts) for key, parts in rows_by_key.items()}
    archive.update(post_id=np.array(query_ids, dtype=np.int64), truth_offsets=np.array(offsets, dtype=np.int64),
                   truth_ids=np.array(truth_ids, dtype=np.int64))
    return archive, receipts


def run(source_dir, out):
    started = perf_counter()
    runtime = {"python": platform.python_version(), "duckdb": duckdb.__version__,
               "numpy": np.__version__, "scipy": scipy.__version__, "scikit-learn": sklearn.__version__}
    print(json.dumps(runtime), flush=True)
    splits, sources = load_task(source_dir)
    rng = np.random.default_rng(SEED)
    sample_hash = hashlib.sha256()
    training_parts = {arm: [] for arm in TEXT_ARMS}
    training_anchors = []
    with connect_source(source_dir) as db:
        db.execute("SET threads = ?", [DUCKDB_THREADS])
        prepare_features(db, source_dir)
        for anchor, group in groupby(splits["train"], key=lambda row: row[0]):
            anchor_started = perf_counter()
            group = list(group)
            ids, rows, incoming, changed, receipt = read_anchor(db, anchor)
            receipt["queries"] = len(group)
            pairs = sampled_pairs(group, ids, incoming, rng, sample_hash)
            for arm, differences in training_features(rows, incoming, changed, pairs, receipt).items():
                training_parts[arm].append(differences)
            training_anchors.append(receipt)
            print(f"Train {anchor.date()} ({len(group)} queries, {perf_counter() - anchor_started:.1f}s)", flush=True)
        fits = [fit(np.concatenate(training_parts[arm])) for arm in TEXT_ARMS]
        weights = np.stack([weights for weights, _ in fits])
        print(f"All fits frozen at {perf_counter() - started:.1f}s", flush=True)
        archive, evaluation = {}, {}
        for split in ("val", "test"):
            split_archive, evaluation[split] = evaluation_rows(db, splits[split], weights)
            archive.update({f"{split}_{key}": values for key, values in split_archive.items()})
            print(f"Ranked {split} ({len(splits[split])} queries)", flush=True)

    out.mkdir(parents=True, exist_ok=True)
    path = out / "results.npz"
    np.savez_compressed(path, **archive)
    script = Path(__file__).resolve()
    receipt = {
        "task": "rel-stack/post-post-related",
        "sources": sources,
        "training_script_sha256": sha256(script),
        "data_script_sha256": sha256(script.with_name("data.py")),
        "features_script_sha256": sha256(script.with_name("features.py")),
        "configuration": {
            "seed": SEED,
            "rng": type(rng.bit_generator).__name__,
            "features": FEATURE_NAMES,
            "hash_bins": HASH_SIZE,
            "title_token_pattern": WORD_PATTERN,
            "title_stop_words": "sklearn english",
            "tag_token_pattern": TAG_PATTERN.pattern,
            "text_representation": "Binary nonnegative hashed term presence with L2 row normalization, no fitted vocabulary or IDF",
            "snapshot_sensitivity": "Fit and score original unmasked Title and Tags with the same pairs, features, objective and optimizer",
            "anchor_history": "Link CreationDate <= query anchor with both posts created by the anchor, all link types",
            "historical_popularity": "Raw count of those links by RelatedPostId",
            "negative_sampling": "Official positives excluded. Include source if eligible, then up to 16 draws weighted by prior incoming link count, then fill with uniform draws, all without replacement.",
            "negatives_per_query_max": NEGATIVES,
            "popularity_draws_per_query_max": POPULAR_NEGATIVES,
            "training_objective": "Mean logistic loss over every positive-minus-negative feature difference, with L2 penalty of lambda/2 times squared weight norm",
            "l2_lambda": L2,
            "optimizer": "SciPy L-BFGS-B, zero initialization, analytic gradient, ftol 1e-13, gtol 1e-10, maxiter 250",
            "scoring": "Exhaustive dot-product scoring on all posts with CreationDate <= anchor. Equal scores broken by ascending raw post ID.",
            "top_k": K,
        },
        "runtime_packages": runtime,
        "duckdb_threads": DUCKDB_THREADS,
        "training_query_and_negative_ids_sha256": sample_hash.hexdigest(),
        "fits": {arm: summary for arm, (_, summary) in zip(("snapshot", "historical", "raw_snapshot"), fits, strict=True)},
        "training_anchors": training_anchors,
        "evaluation_anchors": evaluation,
        "results_sha256": sha256(path),
    }
    (out / "receipt.json").write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", type=Path, required=True, help="Pinned rel-stack source directory")
    parser.add_argument("--out", type=Path, required=True, help="Directory for results.npz and receipt.json")
    args = parser.parse_args()
    run(args.source_dir, args.out)


if __name__ == "__main__":
    main()
