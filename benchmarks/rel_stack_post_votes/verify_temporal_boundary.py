"""Measure the inclusive cutoff in the pinned CPU PyG temporal sampler."""

import argparse
import hashlib
import json
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

import torch
import torch_geometric.typing
from torch_geometric.data import HeteroData
from torch_geometric.loader import NeighborLoader
from torch_geometric.seed import seed_everything


ROOT = Path(__file__).resolve().parent
RUNTIME = {"torch": "2.9.0+cpu", "torch-geometric": "2.8.1", "pyg-lib": "0.7.0+pt29cpu"}
VOTE_EDGE = ("votes", "f2p_PostId", "posts")


def measure_boundary():
    runtime = {package: version(package) for package in RUNTIME}
    if runtime != RUNTIME or not torch_geometric.typing.WITH_PYG_LIB:
        raise RuntimeError(f"Expected the pinned CPU PyG runtime, found {runtime}")

    manifest_bytes = (ROOT / "manifest.json").read_bytes()
    manifest = json.loads(manifest_bytes)
    baseline = json.loads((ROOT / "model_batch.json").read_bytes())
    if baseline["dataset_revision"] != manifest["dataset_revision"]:
        raise ValueError("Model batch and label manifest dataset revisions differ")
    cutoff = datetime.fromisoformat(manifest["validation_cutoff"]).replace(tzinfo=timezone.utc)
    seed_time = int(cutoff.timestamp())
    settings = baseline["sampler"]

    graph = HeteroData()
    graph["posts"].num_nodes = 1
    graph["posts"].time = torch.tensor([seed_time - 60], device="cpu")
    graph["votes"].num_nodes = 3
    graph["votes"].time = torch.tensor([seed_time - 1, seed_time, seed_time + 1], device="cpu")
    graph[VOTE_EDGE].edge_index = torch.tensor([[0, 1, 2], [0, 0, 0]], device="cpu")
    graph["posts", "rev_f2p_PostId", "votes"].edge_index = graph[VOTE_EDGE].edge_index.flip(0)

    seed_everything(settings["random_seed"])
    loader = NeighborLoader(
        graph, num_neighbors=settings["num_neighbors"], time_attr=settings["time_attr"],
        input_nodes=("posts", torch.tensor([0], device="cpu")),
        input_time=torch.tensor([seed_time], device="cpu"),
        batch_size=settings["batch_size"], temporal_strategy=settings["temporal_strategy"],
        shuffle=settings["shuffle"], num_workers=settings["num_workers"],
        disjoint=settings["disjoint"], subgraph_type=settings["subgraph_type"],
    )
    batch = next(iter(loader))
    sampled_edges = {
        (batch["votes"].n_id[src].item(), batch["posts"].n_id[dst].item())
        for src, dst in batch[VOTE_EDGE].edge_index.t().tolist()
    }
    candidates = [
        {"vote_node_id": node_id, "offset_seconds": offset, "edge_sampled": (node_id, 0) in sampled_edges}
        for node_id, offset in enumerate((-1, 0, 1))
    ]
    before, at, after = (candidate["edge_sampled"] for candidate in candidates)
    if not before or after:
        raise RuntimeError(f"Unexpected PyG cutoff observations: {candidates}")

    return {
        "task": manifest["task"],
        "dataset_revision": manifest["dataset_revision"],
        "label_manifest_sha256": hashlib.sha256(manifest_bytes).hexdigest(),
        "policy": {"strict_inequality": not at, "timezone": "UTC"},
        "graph_time_unit": "unix_seconds",
        "graph_built_through_utc": baseline["graph"]["built_through"],
        "microtest": {
            "device": "cpu",
            "runtime": runtime,
            "sampler": settings,
            "seed_time_utc": cutoff.isoformat().replace("+00:00", "Z"),
            "seed_node_id": 0,
            "seed_node_offset_seconds": -60,
            "edge_type": list(VOTE_EDGE),
            "candidates": candidates,
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    result = measure_boundary()
    args.out.write_bytes((json.dumps(result, sort_keys=True, indent=2) + "\n").encode("utf-8"))


if __name__ == "__main__":
    main()
