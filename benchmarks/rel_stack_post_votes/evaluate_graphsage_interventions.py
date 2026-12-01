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
CHANGED_THRESHOLD = 1e-8
BOOTSTRAP_RESAMPLES = 10_000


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
    return candidates, pool_counts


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


def predict(loader, model, sample, clamp):
    # The PyG filter fills omitted node and edge types in the input dictionaries.
    output = copy(sample)
    output.node, output.row, output.col, output.edge = (
        dict(sample.node), dict(sample.row), dict(sample.col), dict(sample.edge)
    )
    batch = loader.filter_fn(output)
    value = model(batch, "posts").item()
    if not np.isfinite(value):
        raise ValueError("GraphSAGE returned a nonfinite prediction")
    return {"raw": value, "clamped": float(np.clip(value, *clamp))}


def evaluate_pair(loader, model, sample, table, pair, clamp, unmodified):
    user, label, user_time, original, slot, historical, held_out_slot, future, signature = pair
    base = hold_out(sample, table, held_out_slot)
    matched_slot = slot - int(held_out_slot < slot)
    preds = {"unmodified_sampler": unmodified}
    for name, event in (("original", original), ("historical", historical), ("future", future)):
        condition = swap_event(base, table, matched_slot, event, signature)
        preds[name] = predict(loader, model, condition, clamp)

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


def summarize_pairs(pairs, train_std):
    labels = np.asarray([pair["label"] for pair in pairs])
    predictions = {
        name: np.asarray([pair["predictions"][name]["clamped"] for pair in pairs])
        for name in ("unmodified_sampler", "original", "historical", "future")
    }
    errors = {name: np.abs(pred - labels) for name, pred in predictions.items()}
    errors["train_median_zero"] = np.abs(labels)
    changed = np.abs(predictions["future"] - predictions["historical"]) > CHANGED_THRESHOLD
    rng = np.random.default_rng(RANDOM_SEED)
    stats = {}
    for name, mask in (("eligible_pairs", np.ones(len(pairs), dtype=bool)),
                       ("changed_clamped_prediction", changed),
                       ("positive_label", labels > 0), ("zero_label", labels == 0)):
        future = errors["future"][mask]
        delta = future - errors["historical"][mask]
        count = delta.size
        interval = None
        if count >= 2:
            bootstrap = np.concatenate([
                rng.choice(delta, size=(100, count), replace=True).mean(axis=1)
                for _ in range(BOOTSTRAP_RESAMPLES // 100)
            ])
            interval = np.quantile(bootstrap, [0.025, 0.975]).tolist()
        mae = {kind: float(values[mask].mean()) if count else None for kind, values in errors.items()}
        mean = float(delta.mean()) if count else None
        stats[name] = {
            "count": count,
            "mae": mae,
            "nmae": {kind: value / train_std if count else None for kind, value in mae.items()},
            "mae_future_minus_historical": mean,
            "nmae_future_minus_historical": mean / train_std if count else None,
            "paired_percentile_bootstrap_95_ci": interval,
        }
    return stats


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

    torch.set_num_threads(1)
    dataset = load_dataset(args.source_dir)
    task = dataset.load_task("post-votes")
    validation = task.get_table("val")
    candidates, pool_counts = event_candidates(
        args.source_dir, dataset.val_timestamp.to_pydatetime(),
        (dataset.val_timestamp + task.timedelta).to_pydatetime(),
    )
    val_rows = len(validation.df)
    index_by_post = {post: idx for idx, post in enumerate(validation.df[task.entity_col])}
    if len(index_by_post) != val_rows or not (validation.df[task.time_col] == dataset.val_timestamp).all():
        raise ValueError("Expected a single published validation anchor per question")
    if args.smoke:
        posts = sorted(
            post for post in candidates["votes"].keys() & candidates["comments"].keys()
            if candidates["votes"][post][0][1] == 1
        )
    else:
        posts = sorted(set().union(*(groups.keys() for groups in candidates.values())))
    print(f"Source candidate questions to sample: {len(posts)}", flush=True)

    db = load_key_time_columns(dataset)
    data, _ = make_pkey_fkey_graph(db, {name: {} for name in db.table_dict})
    del db
    print("Verifying and mapping the trainer's feature cache", flush=True)
    stats, cache_hashes = mmap_features(data, task, args.cache_dir, receipt)
    loader = make_loader(data, validation, task, batch_size=1)
    model_class = load_model(args.examples_dir)
    model = model_class(
        data=data, col_stats_dict=stats, num_layers=configuration["num_layers"],
        channels=configuration["channels"], out_channels=1, aggr=configuration["aggr"],
        norm="batch_norm", gnn=configuration["gnn"],
    ).eval()
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    clamp = configuration["prediction_clamp"]
    train_std = configuration["nmae_train_std"]
    results = {table: [] for table in ARMS}
    attempts = Counter()
    print("Running frozen-weights comparisons", flush=True)
    with torch.inference_mode():
        for post in posts:
            torch.manual_seed(RANDOM_SEED + post)
            sample = loader.node_sampler.sample_from_nodes(loader.input_data[[index_by_post[post]]])
            pairs = {}
            for table, by_post in candidates.items():
                if post in by_post:
                    attempts[table] += 1
                    pair = select_pair(sample, table, by_post[post])
                    if pair is not None:
                        pairs[table] = pair
            if not pairs or (args.smoke and len(pairs) != len(ARMS)):
                continue
            anchor = sample.metadata[1].item()
            if any((data[kind].time[indices] > anchor).any() for kind, indices in sample.node.items()):
                raise ValueError(f"The unmodified graph contains a future row for post {post}")
            unmodified = predict(loader, model, sample, clamp)
            for table, pair in pairs.items():
                results[table].append(evaluate_pair(loader, model, sample, table, pair, clamp, unmodified))
            if args.smoke:
                break
    if args.smoke and not all(results.values()):
        raise RuntimeError("No jointly eligible one-upvote smoke case in the temporal sample")

    arms = {}
    for table, arm in ARMS.items():
        counts = pool_counts[table]
        paired = summarize_pairs(results[table], train_std)
        counts["no_eligible_kind_of_future_event"] = val_rows - counts["has_eligible_kind_of_future_event"]
        counts["future_event_without_two_historical_siblings"] = (
            counts["has_eligible_kind_of_future_event"] - counts["has_two_historical_siblings_in_source"]
        )
        arms[arm] = {"source_population": counts, "sample_attempts": attempts[table],
                     "paired": paired, "cases": results[table]}
        if not args.smoke:
            arms[arm]["historical_siblings_without_matching_sample_slots"] = attempts[table] - len(results[table])
            mean = paired["eligible_pairs"]["mae_future_minus_historical"]
            delta = (mean or 0.0) * len(results[table]) / val_rows
            arms[arm]["validation_wide_delta_with_ineligible_unchanged"] = {
                "count": val_rows, "mae_future_minus_historical": delta,
                "nmae_future_minus_historical": delta / train_std,
            }

    return {
        "task": manifest["task"], "dataset_revision": manifest["dataset_revision"],
        "source_sha256": source_hashes, "relbench_commit": RELBENCH_COMMIT,
        "example_model_sha256": EXAMPLE_MODEL_HASH, "feature_cache_sha256": cache_hashes,
        "script_sha256": sha256(Path(__file__)), "training_receipt_sha256": sha256(args.training_receipt),
        "checkpoint": receipt["checkpoint"], "training_complete": receipt["complete"],
        "smoke": args.smoke, "validation_rows": val_rows,
        "graph_horizon": dataset.test_timestamp.isoformat(), "nmae_train_std": train_std,
        "runtime": {package: version(package) for package in (*receipt["runtime"], "duckdb")},
        "prediction_clamp": clamp, "inference_device": "cpu", "torch_threads": torch.get_num_threads(),
        "sampler": {"fanouts": NUM_NEIGHBORS, "temporal_strategy": "uniform", "batch_size": 1,
                    "torch_seed": f"{RANDOM_SEED} + post_id"},
        "contrast": "future absolute error minus historical absolute error",
        "changed_threshold": CHANGED_THRESHOLD, "bootstrap_resamples": BOOTSTRAP_RESAMPLES,
        "bootstrap_seed": RANDOM_SEED, "arms": arms,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source-dir", "examples-dir", "cache-dir", "training-receipt", "checkpoint", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--smoke", action="store_true", help="Report one joint case with a published label of one")
    args = parser.parse_args()
    report = run(args)
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False, default=lambda t: t.isoformat()) + "\n",
                        encoding="utf-8")


if __name__ == "__main__":
    main()
