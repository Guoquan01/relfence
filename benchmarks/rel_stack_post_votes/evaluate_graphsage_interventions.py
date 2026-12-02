"""Measure matched historical and future event swaps in a frozen GraphSAGE."""

import argparse
import json
from collections import Counter, defaultdict
from copy import copy
from importlib.metadata import version
from pathlib import Path

import duckdb
import numpy as np
import torch
from relbench import load_dataset
from relbench.modeling.graph import drop_tensor_frame_columns, make_pkey_fkey_graph
from torch_frame.data import TensorFrame
from torch_frame.utils.io import deserialize_feat_dict

from capture_model_batch import (
    EXAMPLE_MODEL_HASH,
    GRAPH_SOURCE_HASHES,
    NUM_NEIGHBORS,
    RANDOM_SEED,
    RELBENCH_COMMIT,
    ROOT,
    load_key_time_columns,
    load_model,
    sha256,
    utc_time,
)
from train_graphsage import make_loader, verify_hashes


ARMS = {"votes": "A_vote", "comments": "B_comment_bridge"}
MATCHED_CONDITIONS = ("original", "historical", "future")
CONDITIONS = ("unmodified_sampler", *MATCHED_CONDITIONS, "train_median_zero")
CONTRASTS = (
    ("original", "unmodified_sampler"), ("historical", "original"),
    ("future", "original"), ("future", "historical"),
)
CHANGED_THRESHOLD = 1e-8
BOOTSTRAP_RESAMPLES = 10_000
BOOTSTRAP_BATCH_SIZE = 16


def event_candidates(source_dir, cutoff, end):
    candidates, pool_counts = {}, {}
    with duckdb.connect(config={"threads": 1}) as db:
        db.execute("SET file_search_path = ?", [str(source_dir.resolve())])
        db.execute("CREATE TEMP TABLE dates AS SELECT ?::TIMESTAMP AS t, ?::TIMESTAMP AS end_t", [cutoff, end])
        db.execute("""
            CREATE TEMP VIEW val AS SELECT PostId, popularity
            FROM read_parquet('tasks/post-votes/val.parquet'), dates WHERE timestamp = t;
        """)
        for table in ARMS:
            event_rule = (
                "e.VoteTypeId = 2 AND (e.UserId IS NULL OR u.CreationDate <= t)"
                if table == "votes" else "u.CreationDate <= t"
            )
            # Source event identities stay attached to the original post and user keys.
            rows = db.execute(f"""
                SELECT e.PostId, e.UserId, first(v.popularity), first(u.CreationDate),
                       list(struct_pack(id := e.Id, time := e.CreationDate)
                            ORDER BY e.CreationDate DESC, e.Id)
                           FILTER (WHERE e.CreationDate <= t) AS history,
                       list(struct_pack(id := e.Id, time := e.CreationDate)
                            ORDER BY e.CreationDate, e.Id)
                           FILTER (WHERE e.CreationDate > t) AS future
                FROM read_parquet('db/{table}.parquet') e
                JOIN val v ON e.PostId = v.PostId
                LEFT JOIN read_parquet('db/users.parquet') u ON e.UserId = u.Id
                CROSS JOIN dates
                WHERE {event_rule} AND e.CreationDate <= end_t
                GROUP BY e.PostId, e.UserId
                HAVING count(*) FILTER (WHERE e.CreationDate > t) > 0
                ORDER BY e.PostId, min(e.CreationDate) FILTER (WHERE e.CreationDate > t), e.UserId
            """)
            by_post = defaultdict(list)
            future_posts = set()
            while chunk := rows.fetchmany(2048):
                for post, user, label, user_time, history, future in chunk:
                    future_posts.add(post)
                    if history is not None and len(history) >= 2:
                        by_post[post].append((user, label, user_time, history, future[0]))
            candidates[table] = by_post
            pool_counts[table] = {
                "has_eligible_kind_of_future_event": len(future_posts),
                "has_two_historical_siblings_in_source": len(by_post),
            }
        train_median = db.execute("""
            SELECT median(popularity) FROM read_parquet('tasks/post-votes/train.parquet')
        """).fetchone()[0]
    return candidates, pool_counts, train_median


def mmap_features(data, task, cache_dir, receipt):
    stats, cache_hashes = {}, {}
    for node_type in data.node_types:
        path = cache_dir / f"{node_type}.pt"
        cache_hashes[path.name] = sha256(path)
        # This cache is the trusted local training artifact. Map it into memory and
        # gather only the rows consumed by the sampled batch.
        frame_data, col_stats = torch.load(path, mmap=True, map_location="cpu", weights_only=False)
        features = deserialize_feat_dict(frame_data.pop("feat_serialized_dict"))
        frame = TensorFrame(feat_dict=features, **frame_data)
        if frame.num_rows != data[node_type].num_nodes:
            raise ValueError(f"Cached feature row count does not match the graph: {node_type}")
        hidden = {column for table, column in task.hidden_columns() if table == node_type}
        if hidden:
            frame, col_stats = drop_tensor_frame_columns(frame, col_stats, hidden)
        columns = {kind.value: names for kind, names in frame.col_names_dict.items()}
        if columns != receipt["feature_columns"][node_type]:
            raise ValueError(f"Checkpoint input feature columns do not match cache: {node_type}")
        data[node_type].tf, stats[node_type] = frame, col_stats
    return stats, cache_hashes


def incident_edges(sample, table, slot):
    signature = []
    for edge_type, row in sample.row.items():
        source, _, destination = edge_type
        if table not in (source, destination):
            continue
        col = sample.col[edge_type]
        hop_start = 0
        for hop, count in enumerate(sample.num_sampled_edges[edge_type], start=1):
            edge_slice = slice(hop_start, hop_start + count)
            event, neighbor = (row, col) if source == table else (col, row)
            ends = neighbor[edge_slice][event[edge_slice] == slot].tolist()
            signature.extend((edge_type, hop, end) for end in ends)
            hop_start += count
    return tuple(sorted(signature))


def select_pair(sample, table, groups):
    slots = {event_id: idx for idx, event_id in enumerate(sample.node.get(table, torch.empty(0)).tolist())}
    direct = (table, "f2p_PostId", "posts")
    user_edge = ("users", "rev_f2p_UserId", table)
    for user, label, user_time, history, future in groups:
        if future["id"] in slots:
            raise RuntimeError(f"A post-cutoff {table} row is already present in the temporal sample")
        signatures = {}
        for event in history:
            slot = slots.get(event["id"])
            if slot is None:
                continue
            signature = incident_edges(sample, table, slot)
            if (direct, 1, 0) not in signature:
                continue
            if user is not None and not any(
                edge_type == user_edge and hop == 2 and sample.node["users"][end].item() == user
                for edge_type, hop, end in signature
            ):
                continue
            if signature in signatures:
                original, original_slot = signatures[signature]
                return (user, label, user_time, original, original_slot, event, slot, future, signature)
            signatures[signature] = event, slot
    return None


def hold_out(sample, table, slot):
    result = copy(sample)
    result.node, result.batch = dict(sample.node), dict(sample.batch)
    result.row, result.col, result.edge = dict(sample.row), dict(sample.col), dict(sample.edge)
    result.num_sampled_nodes = dict(sample.num_sampled_nodes)
    result.num_sampled_edges = dict(sample.num_sampled_edges)
    node_keep = torch.arange(sample.node[table].numel()) != slot
    result.node[table] = sample.node[table][node_keep]
    result.batch[table] = sample.batch[table][node_keep]
    result.num_sampled_nodes[table] = [int(mask.sum()) for mask in node_keep.split(sample.num_sampled_nodes[table])]
    for edge_type, row in sample.row.items():
        source, _, destination = edge_type
        col = sample.col[edge_type]
        if table not in (source, destination):
            continue
        attachment = row if source == table else col
        edge_keep = attachment != slot
        row, col = row[edge_keep], col[edge_keep]
        result.row[edge_type] = row - (row > slot).long() if source == table else row
        result.col[edge_type] = col - (col > slot).long() if destination == table else col
        result.edge[edge_type] = sample.edge[edge_type][edge_keep]
        result.num_sampled_edges[edge_type] = [
            int(mask.sum()) for mask in edge_keep.split(sample.num_sampled_edges[edge_type])
        ]
    return result


def swap_event(sample, table, slot, event, signature):
    result = copy(sample)
    result.node = dict(sample.node)
    result.node[table] = sample.node[table].clone()
    result.node[table][slot] = event["id"]
    # PyG edge IDs refer to the original sample. The model consumes the unchanged
    # local edges, and has no use for edge IDs on the substituted relations.
    result.edge = dict(sample.edge)
    for edge_type, _, _ in signature:
        result.edge[edge_type] = None
    return result


def isolate_seed(sample, seed):
    # Temporal sampling disjoins the seeds. Keep the original order within each
    # hop, and reindex the filtered edges into the seed's local node arrays.
    result = copy(sample)
    node_keep = {kind: batch == seed for kind, batch in sample.batch.items()}
    local_index = {kind: mask.cumsum(0) - 1 for kind, mask in node_keep.items()}
    result.node = {kind: ids[node_keep[kind]] for kind, ids in sample.node.items()}
    result.batch = {kind: torch.zeros_like(ids) for kind, ids in result.node.items()}
    result.num_sampled_nodes = {
        kind: [int(part.sum()) for part in mask.split(sample.num_sampled_nodes[kind])]
        for kind, mask in node_keep.items()
    }
    result.row, result.col, result.edge, result.num_sampled_edges = {}, {}, {}, {}
    for edge_type, row in sample.row.items():
        source, _, destination = edge_type
        col = sample.col[edge_type]
        edge_keep = node_keep[source][row]
        result.row[edge_type] = local_index[source][row[edge_keep]]
        result.col[edge_type] = local_index[destination][col[edge_keep]]
        result.edge[edge_type] = sample.edge[edge_type][edge_keep]
        result.num_sampled_edges[edge_type] = [
            int(part.sum()) for part in edge_keep.split(sample.num_sampled_edges[edge_type])
        ]
    result.metadata = tuple(value[seed:seed + 1] for value in sample.metadata)
    return result


def predict_raw(loader, model, sample):
    # The PyG filter fills omitted node and edge types in the input dictionaries.
    output = copy(sample)
    output.node, output.row, output.col, output.edge = (
        dict(sample.node), dict(sample.row), dict(sample.col), dict(sample.edge)
    )
    batch = loader.filter_fn(output)
    values = model(batch, "posts").reshape(-1).numpy().astype(np.float64)
    if len(values) != len(sample.metadata[0]) or not np.isfinite(values).all():
        raise ValueError("GraphSAGE did not return one finite prediction per seed")
    return values


def prediction_record(value, clamp):
    return {"raw": value, "clamped": float(np.clip(value, *clamp))}


def evaluate_pair(loader, model, sample, table, pair, clamp, unmodified):
    user, label, user_time, original, slot, historical, held_out_slot, future, signature = pair
    base = hold_out(sample, table, held_out_slot)
    matched_slot = slot - int(held_out_slot < slot)
    preds = {"unmodified_sampler": unmodified}
    for name, event in (("original", original), ("historical", historical), ("future", future)):
        condition = swap_event(base, table, matched_slot, event, signature)
        preds[name] = prediction_record(predict_raw(loader, model, condition).item(), clamp)

    return {
        "post_id": sample.node["posts"][0].item(), "cutoff": utc_time(sample.metadata[1].item()),
        "label": label, "event_table": table, "user_id": user, "user_creation_time": user_time,
        "events": {"original": original, "historical": historical, "future": future},
        "predictions": preds,
        "graph": {
            "unmodified_nodes": {kind: ids.numel() for kind, ids in sample.node.items()},
            "matched_nodes": {kind: ids.numel() for kind, ids in base.node.items()},
            "unmodified_edges": {"/".join(kind): ids.numel() for kind, ids in sample.row.items()},
            "matched_edges": {"/".join(kind): ids.numel() for kind, ids in base.row.items()},
            "matched_event_slot": matched_slot,
            "slot_incident_edges": [
                {"edge_type": kind, "hop": hop,
                 "other_node_id": int(sample.node[kind[2] if kind[0] == table else kind[0]][end])}
                for kind, hop, end in signature
            ],
        },
    }


def bootstrap_means(errors):
    count, columns = errors.shape
    means = np.empty((BOOTSTRAP_RESAMPLES, columns))
    rng = np.random.default_rng(RANDOM_SEED)
    for start in range(0, BOOTSTRAP_RESAMPLES, BOOTSTRAP_BATCH_SIZE):
        stop = min(start + BOOTSTRAP_BATCH_SIZE, BOOTSTRAP_RESAMPLES)
        draw = rng.integers(0, count, size=(stop - start, count), dtype=np.int32)
        # The same sampled validation rows contribute to each condition. Use their
        # frequencies to avoid materializing a copy of every selected error.
        frequency = np.asarray([np.bincount(sample, minlength=count) for sample in draw])
        means[start:stop] = np.einsum("bi,ij->bj", frequency, errors) / count
    return means


def summarize_errors(errors, train_std):
    count = len(errors)
    mean = errors.mean(axis=0) if count else None
    means = bootstrap_means(errors) if count >= 2 else None
    quantiles = [0.025, 0.975]
    bounds = np.quantile(means, quantiles, axis=0).T if means is not None else [None] * len(CONDITIONS)
    contrasts = {}
    for condition, reference in CONTRASTS:
        left, right = CONDITIONS.index(condition), CONDITIONS.index(reference)
        delta = float(mean[left] - mean[right]) if count else None
        ci = np.quantile(means[:, left] - means[:, right], quantiles) if means is not None else None
        contrasts[f"{condition}_minus_{reference}"] = {
            "mae": delta,
            "nmae": delta / train_std if count else None,
            "mae_percentile_bootstrap_95_ci": ci.tolist() if ci is not None else None,
            "nmae_percentile_bootstrap_95_ci": (ci / train_std).tolist() if ci is not None else None,
        }
    primary = contrasts["future_minus_historical"]
    return {
        "count": count,
        "mae": dict(zip(CONDITIONS, mean.tolist() if count else [None] * len(CONDITIONS))),
        "nmae": dict(zip(CONDITIONS, (mean / train_std).tolist() if count else [None] * len(CONDITIONS))),
        "mae_percentile_bootstrap_95_ci": {
            name: ci.tolist() if ci is not None else None for name, ci in zip(CONDITIONS, bounds)
        },
        "nmae_percentile_bootstrap_95_ci": {
            name: (ci / train_std).tolist() if ci is not None else None for name, ci in zip(CONDITIONS, bounds)
        },
        "contrasts": contrasts,
        "mae_future_minus_historical": primary["mae"],
        "nmae_future_minus_historical": primary["nmae"],
        "paired_percentile_bootstrap_95_ci": primary["mae_percentile_bootstrap_95_ci"],
    }


def summarize_cohorts(labels, predictions, train_std, *, paired, smoke=False):
    masks = {
        "eligible_pairs" if paired else "all_validation": np.ones(len(labels), dtype=bool),
        "positive_label" if smoke else "nonzero_label": labels != 0,
        "zero_label": labels == 0,
    }
    if paired:
        masks["changed_clamped_prediction"] = (
            np.abs(predictions[:, CONDITIONS.index("future")] - predictions[:, CONDITIONS.index("historical")])
            > CHANGED_THRESHOLD
        )
    error = np.abs(predictions - labels[:, None])
    return {name: summarize_errors(error[mask], train_std) for name, mask in masks.items()}


def measure_policy(rows, arm, clamp, train_median, train_std):
    labels = rows["label"]
    matched = rows[f"{arm}_validation_index"]
    natural = np.clip(rows["unmodified_sampler"], *clamp)
    # Every nonmatch shares its one natural prediction across all interventions.
    predictions = np.column_stack([natural] * (1 + len(MATCHED_CONDITIONS)) + [np.full(len(labels), train_median)])
    for column, name in enumerate(MATCHED_CONDITIONS, start=1):
        predictions[matched, column] = np.clip(rows[f"{arm}_{name}"], *clamp)
    return {
        "paired": summarize_cohorts(labels[matched], predictions[matched], train_std, paired=True),
        "validation_policy": summarize_cohorts(labels, predictions, train_std, paired=False),
    }


def summarize_smoke(cases, train_median, train_std):
    labels = np.asarray([case["label"] for case in cases])
    predictions = np.column_stack([
        [case["predictions"][name]["clamped"] for case in cases] for name in CONDITIONS[:-1]
    ] + [np.full(len(labels), train_median)])
    return summarize_cohorts(labels, predictions, train_std, paired=True, smoke=True)


def verify_sample_times(data, sample):
    anchors = sample.metadata[1]
    for kind, ids in sample.node.items():
        if (data[kind].time[ids] > anchors[sample.batch[kind]]).any():
            raise ValueError(f"The unmodified sample includes a post-cutoff {kind} row")


def match_arms(sample, post, candidates, attempts):
    pairs = {}
    for table, by_post in candidates.items():
        if post in by_post:
            attempts[table] += 1
            pair = select_pair(sample, table, by_post[post])
            if pair is not None:
                pairs[table] = pair
    return pairs


@torch.inference_mode()
def smoke_predictions(loader, model, posts, index_by_post, candidates, clamp):
    attempts = Counter()
    for post in posts:
        torch.manual_seed(RANDOM_SEED + post)
        sample = loader.node_sampler.sample_from_nodes(loader.input_data[[index_by_post[post]]])
        pairs = match_arms(sample, post, candidates, attempts)
        if len(pairs) == len(ARMS):
            verify_sample_times(loader.data, sample)
            natural = prediction_record(predict_raw(loader, model, sample).item(), clamp)
            return {table: [evaluate_pair(loader, model, sample, table, pair, clamp, natural)]
                    for table, pair in pairs.items()}, attempts
    raise RuntimeError("No jointly eligible one-upvote smoke case in the temporal sample")


@torch.inference_mode()
def full_predictions(loader, model, post_ids, labels, candidates, clamp):
    if not loader.node_sampler.disjoint:
        raise ValueError("Full validation evaluation requires disjoint temporal samples")
    natural = np.empty(len(post_ids))
    rows = {"post_id": post_ids, "label": labels, "unmodified_sampler": natural}
    results = {table: [] for table in ARMS}
    attempts = Counter()
    candidate_posts = set().union(*(groups.keys() for groups in candidates.values()))
    torch.manual_seed(RANDOM_SEED)
    rows_seen = 0
    for step, indices in enumerate(loader.batch_sampler, start=1):
        sample = loader.node_sampler.sample_from_nodes(loader.input_data[indices])
        verify_sample_times(loader.data, sample)
        predictions = predict_raw(loader, model, sample)
        stop = rows_seen + len(predictions)
        batch_posts = sample.node["posts"][:len(predictions)].numpy()
        if (not np.array_equal(sample.metadata[0].numpy(), np.arange(rows_seen, stop))
                or not np.array_equal(batch_posts, post_ids[rows_seen:stop])):
            raise ValueError("Natural predictions do not align with published validation row order")
        natural[rows_seen:stop] = predictions
        for seed, post in enumerate(batch_posts.tolist()):
            if post not in candidate_posts:
                continue
            isolated = isolate_seed(sample, seed)
            pairs = match_arms(isolated, post, candidates, attempts)
            baseline = prediction_record(predictions[seed].item(), clamp)
            for table, pair in pairs.items():
                results[table].append(evaluate_pair(loader, model, isolated, table, pair, clamp, baseline))
        rows_seen = stop
        if step == 1 or step % 50 == 0 or rows_seen == len(post_ids):
            print(f"Scored {rows_seen}/{len(post_ids)} validation questions", flush=True)
    if rows_seen != len(post_ids):
        raise ValueError("Missing natural predictions for validation rows")

    index_by_post = {post: idx for idx, post in enumerate(post_ids.tolist())}
    for table, arm in ARMS.items():
        cases = results[table]
        matched = np.asarray([index_by_post[case["post_id"]] for case in cases], dtype=np.int64)
        if any(case["label"] != labels[index] for case, index in zip(cases, matched)):
            raise ValueError("Matched prediction labels disagree with published validation rows")
        rows[f"{arm}_validation_index"] = matched
        for name in MATCHED_CONDITIONS:
            rows[f"{arm}_{name}"] = np.asarray([case["predictions"][name]["raw"] for case in cases], dtype=np.float64)
    return rows, results, attempts


def run(args):
    manifest = json.loads((ROOT / "manifest.json").read_bytes())
    receipt = json.loads(args.training_receipt.read_bytes())
    source_hashes = GRAPH_SOURCE_HASHES | manifest["sha256"]
    if receipt["source_sha256"] != source_hashes or receipt["relbench_commit"] != RELBENCH_COMMIT:
        raise ValueError("Training receipt does not identify the pinned graph and task")
    if not args.smoke and not receipt["complete"]:
        raise ValueError("Full evaluation requires a completed training receipt; use --smoke for an early checkpoint")
    digest = sha256(args.checkpoint)
    if digest != receipt["checkpoint"]["sha256"]:
        raise ValueError("Checkpoint hash does not match the training receipt")
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    if any(checkpoint["validation_selection"][k] != receipt["checkpoint"][k] for k in ("epoch", "mae", "nmae")):
        raise ValueError("Checkpoint selection does not match the training receipt")
    configuration = receipt["configuration"]
    if configuration["fanouts"] != NUM_NEIGHBORS or configuration["temporal_strategy"] != "uniform":
        raise ValueError("Checkpoint does not match the temporal sampler configuration")
    verify_hashes(args.source_dir, source_hashes)

    torch.set_num_threads(args.threads)
    dataset = load_dataset(args.source_dir)
    task = dataset.load_task("post-votes")
    validation = task.get_table("val")
    candidates, pool_counts, train_median = event_candidates(
        args.source_dir, dataset.val_timestamp.to_pydatetime(),
        (dataset.val_timestamp + task.timedelta).to_pydatetime(),
    )
    if train_median != 0:
        raise ValueError("The pinned training median should be zero")
    val_rows = len(validation.df)
    if not validation.df[task.entity_col].is_unique or not (validation.df[task.time_col] == dataset.val_timestamp).all():
        raise ValueError("Expected a single published validation anchor per question")
    post_ids = validation.df[task.entity_col].to_numpy(dtype=np.int64)
    labels = validation.df[task.target_col].to_numpy(dtype=np.int64)

    db = load_key_time_columns(dataset)
    data, _ = make_pkey_fkey_graph(db, {name: {} for name in db.table_dict})
    del db
    print("Verifying and mapping the trainer's feature cache", flush=True)
    stats, cache_hashes = mmap_features(data, task, args.cache_dir, receipt)
    batch_size = 1 if args.smoke else args.batch_size or configuration["batch_size"]
    loader = make_loader(data, validation, task, batch_size=batch_size)
    model_class = load_model(args.examples_dir)
    model = model_class(
        data=data, col_stats_dict=stats, num_layers=configuration["num_layers"],
        channels=configuration["channels"], out_channels=1, aggr=configuration["aggr"],
        norm="batch_norm", gnn=configuration["gnn"],
    ).eval()
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    clamp = configuration["prediction_clamp"]
    train_std = configuration["nmae_train_std"]
    print("Running frozen-weights comparisons", flush=True)
    if args.smoke:
        posts = sorted(
            post for post in candidates["votes"].keys() & candidates["comments"].keys()
            if candidates["votes"][post][0][1] == 1
        )
        index_by_post = {post: idx for idx, post in enumerate(post_ids.tolist())}
        results, attempts = smoke_predictions(loader, model, posts, index_by_post, candidates, clamp)
    else:
        rows, results, attempts = full_predictions(loader, model, post_ids, labels, candidates, clamp)
        print("Computing condition metrics and paired intervals", flush=True)

    arms = {}
    for table, arm in ARMS.items():
        counts = pool_counts[table]
        counts["no_eligible_kind_of_future_event"] = val_rows - counts["has_eligible_kind_of_future_event"]
        counts["future_event_without_two_historical_siblings"] = (
            counts["has_eligible_kind_of_future_event"] - counts["has_two_historical_siblings_in_source"]
        )
        arms[arm] = {"source_population": counts, "sample_attempts": attempts[table],
                     "cases": results[table]}
        if args.smoke:
            arms[arm]["paired"] = summarize_smoke(results[table], train_median, train_std)
        else:
            arms[arm]["historical_siblings_without_matching_sample_slots"] = attempts[table] - len(results[table])
            arms[arm].update(measure_policy(rows, arm, clamp, train_median, train_std))

    report = {
        "task": manifest["task"], "dataset_revision": manifest["dataset_revision"],
        "source_sha256": source_hashes, "relbench_commit": RELBENCH_COMMIT,
        "example_model_sha256": EXAMPLE_MODEL_HASH, "feature_cache_sha256": cache_hashes,
        "script_sha256": sha256(Path(__file__)), "training_receipt_sha256": sha256(args.training_receipt),
        "checkpoint": receipt["checkpoint"], "training_complete": receipt["complete"],
        "smoke": args.smoke, "validation_rows": val_rows,
        "graph_horizon": dataset.test_timestamp.isoformat(), "nmae_train_std": train_std,
        "train_median": train_median,
        "runtime": {package: version(package) for package in (*receipt["runtime"], "duckdb")},
        "prediction_clamp": clamp, "inference_device": "cpu", "torch_threads": torch.get_num_threads(),
        "sampler": {
            "fanouts": NUM_NEIGHBORS, "temporal_strategy": "uniform", "batch_size": batch_size,
            "torch_seed": f"{RANDOM_SEED} + post_id" if args.smoke else RANDOM_SEED,
        },
        "contrast": "future absolute error minus historical absolute error",
        "changed_threshold": CHANGED_THRESHOLD, "bootstrap_resamples": BOOTSTRAP_RESAMPLES,
        "bootstrap_seed": RANDOM_SEED,
        "bootstrap": {
            "unit": "validation question", "index_dtype": "int32", "draw_batch_size": BOOTSTRAP_BATCH_SIZE,
            "draws_shared_within": "arm and cohort", "interval": "two-sided percentile with linear interpolation",
            "interpretation": "row-resampling variability, with the frozen checkpoint and realized graph samples held fixed",
        },
        "arms": arms,
    }
    if not args.smoke:
        report["validation_policy"] = (
            "Every GraphSAGE condition starts with the prediction on the same disjoint unmodified temporal sample. "
            "Only eligible rows use matched original, historical or future predictions for that arm."
        )
        if args.row_artifact is not None:
            report["row_artifact"] = write_row_artifact(args.row_artifact, rows)
    return report


def write_row_artifact(path, rows):
    with path.open("wb") as stream:
        np.savez_compressed(stream, **rows)
    return {"file": path.name, "sha256": sha256(path)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source-dir", "examples-dir", "cache-dir", "training-receipt", "checkpoint", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--row-artifact", type=Path, help="Write full-mode per-question predictions as a compressed NPZ")
    parser.add_argument("--batch-size", type=int, help="Full-mode temporal sample batch size (trainer's by default)")
    parser.add_argument("--threads", type=int, default=1, help="CPU inference threads")
    parser.add_argument("--smoke", action="store_true", help="Report one joint case with a published label of one")
    args = parser.parse_args()
    if args.threads < 1 or (args.batch_size is not None and args.batch_size < 1):
        parser.error("threads and batch size must be positive")
    if args.row_artifact is not None and (args.smoke or args.row_artifact.resolve() == args.out.resolve()):
        parser.error("the row artifact requires full mode and a separate output path")
    report = run(args)
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False, default=lambda t: t.isoformat()) + "\n",
                        encoding="utf-8")


if __name__ == "__main__":
    main()
