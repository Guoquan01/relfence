"""Train the pinned RelBench GraphSAGE model and save its best validation weights."""

import argparse
import importlib.util
import json
from importlib.metadata import version
from itertools import islice
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch
import torch_frame
from relbench import load_dataset
from relbench.base import Database, Table
from relbench.load import _coerce_string_dtype
from relbench.modeling.graph import drop_tensor_frame_columns, get_node_train_table_input, make_pkey_fkey_graph
from relbench.modeling.utils import get_stype_proposal, remove_pkey_fkey
from torch_frame.config.text_embedder import TextEmbedderConfig
from torch_frame.data import Dataset as FrameDataset
from torch_geometric.loader import NeighborLoader
from torch_geometric.seed import seed_everything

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
)


GLOVE_REVISION = "e5e8fec6971be8960cfaa853a77a6ddc62a265d7"
GLOVE_HASHES = {
    "config_sentence_transformers.json": "b8c64b5cece00d8424b4896ea75b512b6008576088497609dfeb6bd63e6d36b8",
    "modules.json": "e9040e0e962f4ec335e8c3d014e9db082a465c8e2729b62226cb1e6eb3ec156b",
    "0_WordEmbeddings/model.safetensors": "abceea64fb805a48bef99368c5c5596c291830117653069628691c503f2bb217",
    "0_WordEmbeddings/whitespacetokenizer_config.json": "f00d3c04e20e878a5894ba707fd733edd524bbf816a314d36465e50b546cd9a7",
    "0_WordEmbeddings/wordembedding_config.json": "cec5c7a31fd291fd570d4b7f108b327f4bf9e3b08af56ee57256c923ab842f18",
    "1_Pooling/config.json": "6bcd59831fb58cc6ecc2fb04bd03ae6f693452ad2826716e59ec2361185687e6",
}
TEXT_EMBEDDER_HASH = "b0e168758e3ddd1058f58151067c4ec5be255ba431ceb5d88115282bf824684c"


def verify_hashes(directory, hashes):
    for name, digest in hashes.items():
        if sha256(directory / name) != digest:
            raise ValueError(f"SHA-256 mismatch: {directory / name}")


def load_embedder(examples_dir, glove_dir):
    from sentence_transformers import SentenceTransformer

    spec = importlib.util.spec_from_file_location("relbench_text_embedder", examples_dir / "text_embedder.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    class LocalGlove(module.GloveTextEmbedding):
        def __init__(self):
            self.model = SentenceTransformer(str(glove_dir.resolve()), device="cpu", local_files_only=True)

    return LocalGlove()


def materialize_graph(dataset, task, args):
    args.cache_dir.mkdir(parents=True, exist_ok=True)
    text_config = TextEmbedderConfig(
        text_embedder=load_embedder(args.examples_dir, args.glove_dir), batch_size=256,
    )
    for name, spec in dataset.manifest.tables.items():
        path = args.cache_dir / f"{name}.pt"
        if path.is_file():
            continue
        print(f"Materializing features for {name}", flush=True)
        df = _coerce_string_dtype(pd.read_parquet(dataset.db_dir / f"{name}.parquet"))
        table = Table(df, dict(spec.fkeys), spec.pkey, spec.time_col).upto(dataset.test_timestamp)
        del df
        # This is the example's feature recipe. Source keys are used only for topology.
        stypes = get_stype_proposal(Database({name: table}))[name]
        remove_pkey_fkey(stypes, table)
        temporary = path.with_suffix(".pt.tmp")
        FrameDataset(table.df, stypes, col_to_text_embedder_cfg=text_config).materialize(path=temporary)
        temporary.replace(path)
        del table
    del text_config

    print("Building the temporal graph and loading materialized features", flush=True)
    db = load_key_time_columns(dataset)
    data, stats = make_pkey_fkey_graph(db, {name: {} for name in db.table_dict})
    del db
    for name in data.node_types:
        frame, col_stats = torch_frame.load(args.cache_dir / f"{name}.pt")
        if frame.num_rows != data[name].num_nodes:
            raise ValueError(f"Cached feature row count does not match the graph: {name}")
        hidden = {column for table, column in task.hidden_columns() if table == name}
        if hidden:
            frame, col_stats = drop_tensor_frame_columns(frame, col_stats, hidden)
        data[name].tf, stats[name] = frame, col_stats
    return data, stats


def make_loader(data, table, task, batch_size, *, shuffle=False):
    inputs = get_node_train_table_input(table, task)
    return NeighborLoader(
        data, num_neighbors=NUM_NEIGHBORS, time_attr="time", input_nodes=inputs.nodes,
        input_time=inputs.time, transform=inputs.transform, batch_size=batch_size,
        temporal_strategy="uniform", shuffle=shuffle, num_workers=0,
    )


def write_receipt(directory, receipt):
    temporary = directory / "receipt.json.tmp"
    temporary.write_text(json.dumps(receipt, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(directory / "receipt.json")


def run(args):
    packages = (
        "relbench", "torch", "torch-geometric", "pyg-lib", "pytorch-frame",
        "numpy", "pandas", "pyarrow", "sentence-transformers", "transformers",
    )
    runtime = {package: version(package) for package in packages}
    if runtime["relbench"] != "3.1.0":
        raise ValueError("Training requires RelBench 3.1.0")
    manifest = json.loads((ROOT / "manifest.json").read_bytes())
    source_hashes = GRAPH_SOURCE_HASHES | manifest["sha256"]
    verify_hashes(args.source_dir, source_hashes)
    verify_hashes(args.glove_dir, GLOVE_HASHES)
    verify_hashes(args.examples_dir, {"text_embedder.py": TEXT_EMBEDDER_HASH})
    model_class = load_model(args.examples_dir)

    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    if args.threads is not None:
        torch.set_num_threads(args.threads)
    elif device.type == "cuda":
        torch.set_num_threads(1)
    seed_everything(RANDOM_SEED)
    start = perf_counter()
    dataset = load_dataset(args.source_dir)
    task = dataset.load_task("post-votes")
    data, stats = materialize_graph(dataset, task, args)

    train_table, val_table = task.get_table("train"), task.get_table("val")
    clamp_min, clamp_max = np.percentile(train_table.df[task.target_col].to_numpy(), [2, 98])
    train_loader = make_loader(data, train_table, task, args.batch_size, shuffle=True)
    val_loader = make_loader(data, val_table, task, args.batch_size)
    model = model_class(
        data=data, col_stats_dict=stats, num_layers=len(NUM_NEIGHBORS), channels=128,
        out_channels=1, aggr="sum", norm="batch_norm", gnn="sage",
    ).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.005)
    loss_fn = torch.nn.L1Loss()
    steps = min(len(train_loader), args.max_steps_per_epoch)
    setup_seconds = perf_counter() - start
    print(f"Training on {device} after {setup_seconds:.1f}s of setup", flush=True)
    receipt = {
        "task": manifest["task"], "dataset_revision": manifest["dataset_revision"],
        "source_sha256": source_hashes, "relbench_commit": RELBENCH_COMMIT,
        "example_sha256": {"model.py": EXAMPLE_MODEL_HASH, "text_embedder.py": TEXT_EMBEDDER_HASH},
        "glove_revision": GLOVE_REVISION, "glove_sha256": GLOVE_HASHES,
        "trainer_sha256": sha256(Path(__file__)), "runtime": runtime,
        "device": str(device), "torch_threads": torch.get_num_threads(),
        "graph_horizon": dataset.test_timestamp.isoformat(), "nodes_per_type": data.num_nodes_dict,
        "feature_columns": {
            name: {kind.value: cols for kind, cols in data[name].tf.col_names_dict.items()}
            for name in data.node_types
        },
        "configuration": {
            "channels": 128, "aggr": "sum", "gnn": "sage", "num_layers": len(NUM_NEIGHBORS),
            "sampler": "NeighborLoader", "fanouts": NUM_NEIGHBORS, "temporal_strategy": "uniform",
            "seed": RANDOM_SEED, "batch_size": args.batch_size, "lr": 0.005, "loss": "l1",
            "epochs": args.epochs, "train_steps_per_epoch": steps, "selection_metric": "nmae",
            "prediction_clamp": [float(clamp_min), float(clamp_max)], "nmae_train_std": float(task.nmae_std),
        },
        "train_rows": len(train_table.df), "validation_rows": len(val_table.df),
        "setup_seconds": setup_seconds, "probe": args.probe, "complete": False, "history": [],
    }

    best_nmae = float("inf")
    checkpoint_path = args.out_dir / "best-validation.pt"
    for epoch in range(1, 2 if args.probe else args.epochs + 1):
        start = perf_counter()
        model.train()
        loss_sum, count = 0.0, 0
        train_steps = min(steps, 2) if args.probe else steps
        for step, batch in enumerate(islice(train_loader, train_steps), start=1):
            batch = batch.to(device)
            optimizer.zero_grad()
            pred = model(batch, task.entity_table).view(-1)
            loss = loss_fn(pred.float(), batch[task.entity_table].y.float())
            loss.backward()
            optimizer.step()
            loss_sum += loss.detach().item() * pred.numel()
            count += pred.numel()
            if step == 1 or step % 50 == 0:
                print(f"Epoch {epoch} training {step}/{train_steps} ({perf_counter() - start:.1f}s)", flush=True)
        train_seconds = perf_counter() - start

        start = perf_counter()
        model.eval()
        preds = []
        val_steps = min(len(val_loader), 2) if args.probe else len(val_loader)
        with torch.no_grad():
            for step, batch in enumerate(islice(val_loader, val_steps), start=1):
                pred = model(batch.to(device), task.entity_table).view(-1)
                preds.append(pred.clamp(clamp_min, clamp_max).cpu())
                if step == 1 or step % 50 == 0:
                    print(f"Epoch {epoch} validation {step}/{val_steps} ({perf_counter() - start:.1f}s)", flush=True)
        predictions = torch.cat(preds).numpy()
        result = {
            "epoch": epoch, "l1_train_loss": loss_sum / count, "train_steps": train_steps,
            "train_rows": count, "train_seconds": train_seconds,
            "val_steps": val_steps, "val_rows": len(predictions), "val_seconds": perf_counter() - start,
        }
        if not args.probe:
            nmae = task.evaluate(predictions, val_table)["nmae"]
            result["nmae"] = nmae
            result["mae"] = float(np.abs(predictions - val_table.df[task.target_col].to_numpy()).mean())
            if nmae <= best_nmae:
                best_nmae = nmae
                temporary = checkpoint_path.with_suffix(".pt.tmp")
                torch.save({
                    "model_state_dict": {name: param.detach().cpu() for name, param in model.state_dict().items()},
                    "validation_selection": result,
                }, temporary)
                checkpoint = torch.load(temporary, map_location="cpu", weights_only=True)
                model.load_state_dict(checkpoint["model_state_dict"], strict=True)
                temporary.replace(checkpoint_path)
                receipt["checkpoint"] = {
                    "file": checkpoint_path.name, "sha256": sha256(checkpoint_path),
                    "epoch": epoch, "nmae": nmae, "mae": result["mae"], "strict_reload": True,
                }
        print(json.dumps(result, allow_nan=False), flush=True)
        receipt["history"].append(result)
        write_receipt(args.out_dir, receipt)

    receipt["complete"] = True
    write_receipt(args.out_dir, receipt)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", type=Path, required=True)
    parser.add_argument("--examples-dir", type=Path, required=True)
    parser.add_argument("--glove-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True, help="New directory for the run artifacts")
    parser.add_argument("--cache-dir", type=Path, required=True, help="Exclusive RelBench feature cache for these pinned inputs")
    parser.add_argument("--device", choices=("cpu", "cuda"))
    parser.add_argument("--threads", type=int)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=512)
    # The upstream loop checks its 2,000-step limit after processing the batch.
    parser.add_argument("--max-steps-per-epoch", type=int, default=2001)
    parser.add_argument("--probe", action="store_true", help="Time two batches per split without selecting a checkpoint")
    args = parser.parse_args()
    if min(args.epochs, args.batch_size, args.max_steps_per_epoch, args.threads or 1) < 1 or args.threads == 0:
        parser.error("epochs, batch size, steps and threads must be positive")
    args.out_dir.mkdir(parents=True)
    run(args)


if __name__ == "__main__":
    main()
