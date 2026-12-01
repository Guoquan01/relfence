"""Replay one historical title change with a frozen GraphSAGE checkpoint."""

import argparse
import json
from copy import copy
from importlib.metadata import version
from pathlib import Path

import duckdb
import torch
from relbench import load_dataset
from relbench.modeling.graph import make_pkey_fkey_graph

from capture_model_batch import (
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
from evaluate_graphsage_interventions import mmap_features
from train_graphsage import GLOVE_HASHES, TEXT_EMBEDDER_HASH, load_embedder, make_loader, verify_hashes


POST_ID = 974
TITLE = "Title"


def title_pair(source):
    sql = (ROOT / "title_versions.sql").read_text(encoding="utf-8").strip().rstrip(";")
    with duckdb.connect(config={"threads": 1}) as db:
        db.execute("SET file_search_path = ?", [str(source.resolve())])
        db.execute("SET VARIABLE post_field = ?", [TITLE])
        row, = db.execute(f"SELECT * FROM ({sql}) WHERE Id = ?", [POST_ID]).fetchall()
    return row


def run(args):
    manifest = json.loads((ROOT / "manifest.json").read_bytes())
    training = json.loads(args.training_receipt.read_bytes())
    expected_title = json.loads((ROOT / "title_features.json").read_bytes())
    source_hashes = GRAPH_SOURCE_HASHES | manifest["sha256"]
    checkpoint_hash = sha256(args.checkpoint)
    selection = training["checkpoint"]
    configuration = training["configuration"]
    runtime = {name: version(name) for name in training["runtime"]}
    if (training["dataset_revision"] != manifest["dataset_revision"]
            or training["source_sha256"] != source_hashes
            or training["relbench_commit"] != RELBENCH_COMMIT
            or runtime != training["runtime"]
            or checkpoint_hash != selection["sha256"]
            or selection["epoch"] != 1
            or configuration["fanouts"] != NUM_NEIGHBORS
            or configuration["temporal_strategy"] != "uniform"):
        raise ValueError("Expected the pinned epoch-one checkpoint and sampler")
    verify_hashes(args.source_dir, source_hashes)
    verify_hashes(args.examples_dir, {"text_embedder.py": TEXT_EMBEDDER_HASH})
    verify_hashes(args.glove_dir, GLOVE_HASHES)
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    if any(checkpoint["validation_selection"][key] != selection[key] for key in ("epoch", "mae", "nmae")):
        raise ValueError("Checkpoint selection does not match its receipt")

    _, cutoff, created, previous_id, previous_title, future_id, future_time, snapshot_title = title_pair(args.source_dir)
    torch.set_num_threads(1)
    embed = load_embedder(args.examples_dir, args.glove_dir)
    previous, snapshot = embed([previous_title, snapshot_title])
    del embed
    dataset = load_dataset(args.source_dir)
    task = dataset.load_task("post-votes")
    validation = task.get_table("val")
    validation.df = validation.df.loc[validation.df[task.entity_col].eq(POST_ID)
                                      & validation.df[task.time_col].eq(cutoff)]
    if len(validation.df) != 1:
        raise ValueError("Expected one published validation target for post 974")
    label = int(validation.df[task.target_col].item())

    db = load_key_time_columns(dataset)
    data, _ = make_pkey_fkey_graph(db, {name: {} for name in db.table_dict})
    del db
    stats, cache_hashes = mmap_features(data, task, args.cache_dir, training)
    if cache_hashes["posts.pt"] != expected_title["posts_cache_sha256"]:
        raise ValueError("Post feature cache differs from the title audit")
    model = load_model(args.examples_dir)(
        data=data, col_stats_dict=stats, num_layers=configuration["num_layers"],
        channels=configuration["channels"], out_channels=1, aggr=configuration["aggr"],
        norm="batch_norm", gnn=configuration["gnn"],
    ).eval()
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    loader = make_loader(data, validation, task, batch_size=1)
    seed = RANDOM_SEED + POST_ID
    torch.manual_seed(seed)
    sample = loader.node_sampler.sample_from_nodes(loader.input_data[[0]])
    batch = loader.filter_fn(sample)
    post = batch[task.entity_table]
    if post.n_id[0].item() != POST_ID or int(post.y.item()) != label:
        raise ValueError("Unexpected seed or label in the sampled batch")
    mask = post.n_id.eq(POST_ID)
    original_frame = post.tf
    original_title, kind = original_frame.get_col_feat(TITLE, return_stype=True)
    cached = original_title.values[mask]
    residual = (cached - snapshot).abs().max().item()
    difference = (cached - previous).abs().max().item()
    tolerance = expected_title["absolute_tolerance"]
    if residual > tolerance or difference <= tolerance:
        raise ValueError("Sampled Title does not reproduce the cached version witness")

    patched_frame = copy(original_frame)
    patched_frame.feat_dict[kind] = original_frame.feat_dict[kind].clone()
    patched_frame.get_col_feat(TITLE).values[mask] = previous
    observed = []

    def record_encoder_title(_encoder, inputs):
        observed.append(inputs[0][task.entity_table].get_col_feat(TITLE).values[mask].clone())

    lower, upper = configuration["prediction_clamp"]
    predictions = {}
    with torch.inference_mode(), model.encoder.register_forward_pre_hook(record_encoder_title):
        for name, frame in (
            ("snapshot", original_frame), ("asof_title", patched_frame), ("restored", original_frame)
        ):
            post.tf = frame
            prediction = model(batch, task.entity_table)
            clamped = prediction.clamp(lower, upper).item()
            predictions[name] = {"raw": prediction.item(), "clamped": clamped, "absolute_error": abs(clamped - label)}
    if (len(observed) != 3 or not torch.equal(observed[0], cached)
            or not torch.equal(observed[1], previous.expand_as(cached))
            or not torch.equal(observed[2], cached)):
        raise ValueError("Encoder input does not match the intended Title treatments")
    if predictions.pop("restored") != predictions["snapshot"]:
        raise ValueError("Restoring the snapshot tensor did not reproduce the original prediction")
    return {
        "task": manifest["task"], "dataset_revision": manifest["dataset_revision"],
        "post_id": POST_ID, "cutoff": utc_time(post.seed_time.item()), "label": label,
        "post_created": created.isoformat(), "asof_revision_id": previous_id,
        "snapshot_revision_id": future_id, "snapshot_revision_time": future_time.isoformat(),
        "title_embedding_max_abs_difference": difference, "cached_snapshot_max_abs_residual": residual,
        "title_changed_batch_slots": mask.nonzero(as_tuple=True)[0].tolist(),
        "checkpoint_epoch": selection["epoch"], "checkpoint_sha256": checkpoint_hash,
        "training_receipt_sha256": sha256(args.training_receipt), "feature_cache_sha256": cache_hashes,
        "sampling": {"fanout": NUM_NEIGHBORS, "strategy": "uniform", "torch_seed": seed,
                     "nodes": batch.num_nodes, "edges": batch.num_edges},
        "prediction_clamp": [lower, upper], "predictions": predictions, "snapshot_restore_exact": True,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source-dir", "examples-dir", "glove-dir", "cache-dir", "training-receipt", "checkpoint", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    report = run(args)
    args.out.write_bytes((json.dumps(report, indent=2, allow_nan=False) + "\n").encode())


if __name__ == "__main__":
    main()
