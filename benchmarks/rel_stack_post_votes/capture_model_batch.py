"""Capture one RelBench 3.1.0 validation batch with constant node features."""

import argparse
import hashlib
import importlib.util
import json
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

import pandas as pd
import torch
from relbench import load_dataset
from relbench.base import Database, Table
from relbench.modeling.graph import get_node_train_table_input, make_pkey_fkey_graph
from torch_geometric.loader import NeighborLoader
from torch_geometric.seed import seed_everything


RELBENCH_COMMIT = "25cca45dd7a7cd2e17e116bd44a7951ebbdc06d0"
EXAMPLE_MODEL_HASH = "e119d8578b9c7f3dd90e59801959483fdde6f503def8597edb5e57a90b6fec44"
GRAPH_SOURCE_HASHES = {
    "manifest.yaml": "154ff5950daf9a283ead0654abf24f6e72bd705cce1aeea7b7647f25613772e8",
    "tasks/post-votes/manifest.yaml": "2b60175257718c298fc51fc8bc88ab2212d3f4d3a4f43c3d693f2932b98384ef",
    "db/badges.parquet": "14d75037870632795cda368fd6516adb1e0fa24fcbdad8e21011f8f81d0c8bb6",
    "db/comments.parquet": "a31d0e7faf17298f3eddab6a13463be05ac60a0bc1cdbc84cafc45bdcbf80f94",
    "db/postHistory.parquet": "ceb2680328d30b2e5ce57572dcc659446556450481fadab4e6384a35979ec8ec",
    "db/postLinks.parquet": "a3b6f7fcd52115004bed2e077a842e3e625c19cec838daed77941990195ce40d",
    "db/users.parquet": "6326edcecdc02f0364114a12d8ea602b01e9b23798f3a71ca6d884030712e96f",
}
ROOT = Path(__file__).resolve().parent
RAW_POST_ID = 24
NUM_NEIGHBORS = [128, 64]
RANDOM_SEED = 42


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def load_model(examples_dir):
    path = examples_dir / "model.py"
    if sha256(path) != EXAMPLE_MODEL_HASH:
        raise ValueError(f"RelBench example SHA-256 mismatch: {path}")
    spec = importlib.util.spec_from_file_location("relbench_example_model", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.Model


def utc_time(seconds):
    return datetime.fromtimestamp(seconds, timezone.utc).isoformat().replace("+00:00", "Z")


def serialize_edges(edge_indices):
    return [
        {"edge_type": list(edge_type), "endpoints": edge_index.t().tolist()}
        for edge_type, edge_index in edge_indices.items()
    ]


def serialize_batch(batch, entity_table, raw_ids):
    nodes = {}
    for node_type in batch.node_types:
        store = batch[node_type]
        global_ids = store.n_id.tolist()
        timestamps = (
            [utc_time(value) for value in store.time.tolist()]
            if "time" in store else [None] * len(global_ids)
        )
        nodes[node_type] = [
            {
                "local_index": index,
                "raw_id": int(raw_ids[node_type][global_id]),
                "relbench_id": global_id,
                "time_utc": timestamp,
            }
            for index, (global_id, timestamp) in enumerate(zip(global_ids, timestamps, strict=True))
        ]

    entity = batch[entity_table]
    seed, = nodes[entity_table][:entity.batch_size]
    return {
        "seed": {
            "node_type": entity_table,
            "raw_id": seed["raw_id"],
            "relbench_id": seed["relbench_id"],
            "local_index": seed["local_index"],
            "cutoff_utc": utc_time(entity.seed_time.item()),
            "batch_input_id": entity.input_id.item(),
        },
        "nodes": nodes,
        "edges": serialize_edges(batch.edge_index_dict),
    }


def load_key_time_columns(dataset):
    tables = {}
    for name, spec in dataset.manifest.tables.items():
        columns = list(dict.fromkeys([spec.pkey, *spec.fkeys, spec.time_col]))
        df = pd.read_parquet(dataset.db_dir / f"{name}.parquet", columns=columns)
        tables[name] = Table(df, dict(spec.fkeys), spec.pkey, spec.time_col)
    db = Database(tables).upto(dataset.test_timestamp)
    dataset.validate_and_correct_db(db)
    return db


def capture(source_dir, examples_dir):
    packages = ("relbench", "torch", "torch-geometric", "pyg-lib", "pytorch-frame", "pandas", "pyarrow")
    runtime = {package: version(package) for package in packages}
    if runtime["relbench"] != "3.1.0":
        raise ValueError("This replay requires RelBench 3.1.0")
    manifest = json.loads((ROOT / "manifest.json").read_bytes())
    model_class = load_model(examples_dir)

    replay_hashes = manifest["sha256"]
    source_hashes = GRAPH_SOURCE_HASHES | {
        name: replay_hashes[name] for name in (
            "db/posts.parquet", "db/votes.parquet", "tasks/post-votes/val.parquet"
        )
    }
    for name, digest in source_hashes.items():
        if sha256(source_dir / name) != digest:
            raise ValueError(f"Source SHA-256 mismatch: {name}")

    dataset = load_dataset(source_dir)
    task = dataset.load_task("post-votes")

    seed_everything(RANDOM_SEED)
    torch.set_num_threads(2)
    print("Loading the RelBench database and the published validation row", flush=True)
    db = load_key_time_columns(dataset)
    raw_ids = {
        name: table.df[table.pkey_col].to_numpy(dtype="int64", copy=True)
        for name, table in db.table_dict.items()
    }
    val = task.get_table("val")
    val.df = val.df.loc[
        (val.df[task.entity_col] == RAW_POST_ID)
        & (val.df[task.time_col] == dataset.val_timestamp)
    ]
    if len(val.df) != 1:
        raise ValueError(f"Expected one published validation row for post {RAW_POST_ID}")
    table_input = get_node_train_table_input(table=val, task=task)

    print("Materializing the full RelBench graph with constant features", flush=True)
    # RelBench adds a constant feature to every table with no feature columns.
    stypes = {name: {} for name in db.table_dict}
    data, stats = make_pkey_fkey_graph(db, stypes, remove_columns=task.hidden_columns())
    del db

    print("Sampling the temporal neighborhood and running the pinned GraphSAGE model", flush=True)
    loader = NeighborLoader(
        data, num_neighbors=NUM_NEIGHBORS, time_attr="time", input_nodes=table_input.nodes,
        input_time=table_input.time, transform=table_input.transform, batch_size=1,
        temporal_strategy="uniform", shuffle=False, num_workers=0,
    )
    model = model_class(
        data=data, col_stats_dict=stats, num_layers=len(NUM_NEIGHBORS), channels=128,
        out_channels=1, aggr="sum", norm="batch_norm", gnn="sage",
    ).eval()
    captured = []
    sage_inputs = []

    def capture_model_input(_model, args):
        batch, entity_table = args
        captured.append(serialize_batch(batch, entity_table, raw_ids))

    def capture_sage_input(_sage, args):
        sage_inputs.append(serialize_edges(args[1]))

    # Feature encoder initialization can consume the RNG before the loader runs.
    seed_everything(RANDOM_SEED)
    with (
        model.register_forward_pre_hook(capture_model_input),
        model.gnn.register_forward_pre_hook(capture_sage_input),
        torch.inference_mode(),
    ):
        prediction = model(next(iter(loader)), task.entity_table)

    batch_input, = captured
    sage_edges, = sage_inputs
    if sage_edges != batch_input["edges"]:
        raise RuntimeError("GraphSAGE received different edges from the model input")
    expected_cutoff = manifest["validation_cutoff"] + "T00:00:00Z"
    seed = batch_input["seed"]
    if seed["raw_id"] != RAW_POST_ID or seed["cutoff_utc"] != expected_cutoff:
        raise RuntimeError(f"Unexpected seed passed to the model: {seed}")
    if prediction.shape != (1, 1) or not torch.isfinite(prediction).all():
        raise RuntimeError("The model did not produce a finite scalar prediction for the seed")

    return {
        "task": manifest["task"],
        "dataset_revision": manifest["dataset_revision"],
        "source_sha256": source_hashes,
        "published_label": int(val.df[task.target_col].item()),
        "runtime": runtime,
        "graph": {
            "built_through": dataset.test_timestamp.tz_localize("UTC").isoformat().replace("+00:00", "Z"),
            "nodes_per_type": data.num_nodes_dict,
        },
        "sampler": {
            "class": "torch_geometric.loader.NeighborLoader",
            "num_neighbors": NUM_NEIGHBORS,
            "time_attr": "time",
            "temporal_strategy": "uniform",
            "random_seed": RANDOM_SEED,
            "batch_size": 1,
            "shuffle": False,
            "num_workers": 0,
            "disjoint": loader.node_sampler.disjoint,
            "subgraph_type": loader.node_sampler.subgraph_type.value,
        },
        "model": {
            "class": "examples.model.Model",
            "gnn_class": "relbench.modeling.nn.HeteroGraphSAGE",
            "source_commit": RELBENCH_COMMIT,
            "example_model_sha256": EXAMPLE_MODEL_HASH,
            "num_layers": len(model.gnn.convs),
            "aggr": "sum",
            "channels": 128,
            "feature_mode": "relbench_constant_column",
            "weights": "random_initialization",
            "device": "cpu",
            "capture": "register_forward_pre_hook",
            "gnn_edge_input_matches_capture": True,
            "forward_completed": True,
            "output_shape": list(prediction.shape),
        },
        **batch_input,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", required=True, type=Path)
    parser.add_argument("--examples-dir", required=True, type=Path, help="Examples at the pinned RelBench commit")
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    result = capture(args.source_dir, args.examples_dir)
    args.out.write_bytes((json.dumps(result, sort_keys=True, indent=2) + "\n").encode("utf-8"))


if __name__ == "__main__":
    main()
