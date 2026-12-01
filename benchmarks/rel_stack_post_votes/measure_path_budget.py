"""Estimate the cost of exporting sampled validation walks as audit JSONL."""

import argparse
import hashlib
import json
import math
import random
from importlib.metadata import version
from pathlib import Path
from statistics import mean, variance

import torch
from relbench import load_dataset
from relbench.modeling.graph import get_node_train_table_input, make_pkey_fkey_graph
from torch_geometric.loader import NeighborLoader
from torch_geometric.seed import seed_everything

from capture_model_batch import ROOT, load_key_time_columns, serialize_batch, sha256
from replay_batch_gate import capture_paths, encode_jsonl, path_records


STRATA = 8
SAMPLE_PER_STRATUM = 128
SELECTION_SEED = 1729
METRICS = (
    "one_hop_walks", "two_hop_walks", "total_walks", "input_jsonl_bytes",
    "lineage_jsonl_bytes", "total_jsonl_bytes",
)


def sample_validation(val, entity_col, control):
    population = sorted(val.df[entity_col].tolist())
    rng = random.Random(SELECTION_SEED)
    strata = []
    for i in range(STRATA):
        lower = i * len(population) // STRATA
        upper = (i + 1) * len(population) // STRATA
        group = population[lower:upper]
        strata.append({
            "population": len(group), "min_post_id": group[0], "max_post_id": group[-1],
            "selected": sorted(rng.sample(group, SAMPLE_PER_STRATUM)),
        })
    requested = [control] + [post for group in strata for post in group["selected"]]
    val.df = val.df.set_index(entity_col, drop=False).loc[requested].reset_index(drop=True)
    return strata, requested


def measure_batch(capture):
    paths, coverage = capture_paths(capture)
    items, lineage = path_records(capture["seed"], paths)
    input_bytes = len(encode_jsonl(items))
    lineage_bytes = len(encode_jsonl(lineage))
    return coverage | {
        "post_id": capture["seed"]["raw_id"], "total_walks": len(paths),
        "input_jsonl_bytes": input_bytes, "lineage_jsonl_bytes": lineage_bytes,
        "total_jsonl_bytes": input_bytes + lineage_bytes,
    }


def summarize(strata, rows):
    population = sum(group["population"] for group in strata)
    measurements = [[rows[post] for post in group["selected"]] for group in strata]

    report = {}
    for metric in METRICS:
        values = sorted(row[metric] for row in rows.values())
        estimate = 0.0
        sampling_variance = 0.0
        for group, measured in zip(strata, measurements, strict=True):
            stratum_values = [row[metric] for row in measured]
            count, size = len(stratum_values), group["population"]
            estimate += size * mean(stratum_values)
            sampling_variance += size**2 * (1 - count / size) * variance(stratum_values) / count
        margin = 1.96 * math.sqrt(sampling_variance)
        report[metric] = {
            "sum": sum(values), "mean": round(mean(values), 2),
            "min": values[0], "max": values[-1],
            **{f"p{p}": values[math.ceil(p / 100 * len(values)) - 1] for p in (50, 95, 99)},
            "estimated_validation_mean": round(estimate / population, 2),
            "estimated_validation_total": round(estimate),
            "approximate_95_percent_total_interval": [round(estimate - margin), round(estimate + margin)],
        }

    groups = []
    for group, measured in zip(strata, measurements, strict=True):
        groups.append({
            "population": group["population"], "min_post_id": group["min_post_id"],
            "max_post_id": group["max_post_id"], "sample_size": len(measured),
            "sample_sums": {metric: sum(row[metric] for row in measured) for metric in METRICS},
        })
    return report, groups


def measure(source_dir):
    baseline_path = ROOT / "model_batch.json"
    baseline = json.loads(baseline_path.read_bytes())
    for name, digest in baseline["source_sha256"].items():
        if sha256(source_dir / name) != digest:
            raise ValueError(f"Source SHA-256 mismatch: {name}")
    runtime = {package: version(package) for package in baseline["runtime"]}
    if runtime != baseline["runtime"]:
        raise ValueError(f"Expected the pinned model-batch runtime, got {runtime}")

    settings = baseline["sampler"]
    # The pinned CPU sampler gave byte-identical budget receipts with one thread.
    torch.set_num_threads(1)
    dataset = load_dataset(source_dir)
    task = dataset.load_task("post-votes")
    val = task.get_table("val")
    population = json.loads((ROOT / "validation.json").read_bytes())["counts"]["published_rows"]
    if (len(val.df) != population or not val.df[task.entity_col].is_unique
            or not val.df[task.time_col].eq(dataset.val_timestamp).all()):
        raise ValueError("Expected one published validation row per question at the validation cutoff")
    strata, requested = sample_validation(val, task.entity_col, baseline["seed"]["raw_id"])
    table_input = get_node_train_table_input(table=val, task=task)

    seed_everything(settings["random_seed"])
    print("Building the pinned RelBench topology with constant node features", flush=True)
    db = load_key_time_columns(dataset)
    raw_ids = {name: table.df[table.pkey_col].to_numpy(dtype="int64", copy=True)
               for name, table in db.table_dict.items()}
    data, _ = make_pkey_fkey_graph(db, {name: {} for name in db.table_dict}, remove_columns=task.hidden_columns())
    del db
    if data.num_nodes_dict != baseline["graph"]["nodes_per_type"]:
        raise ValueError("The graph node counts do not match the post-24 capture")

    loader = NeighborLoader(
        data, num_neighbors=settings["num_neighbors"], time_attr=settings["time_attr"],
        input_nodes=table_input.nodes, input_time=table_input.time, transform=table_input.transform,
        batch_size=settings["batch_size"], temporal_strategy=settings["temporal_strategy"],
        shuffle=settings["shuffle"], num_workers=settings["num_workers"],
    )
    if (loader.node_sampler.disjoint != settings["disjoint"]
            or loader.node_sampler.subgraph_type.value != settings["subgraph_type"]):
        raise ValueError("The temporal sampler settings do not match the post-24 capture")

    print(f"Sampling the post-24 control and {len(requested) - 1:,} validation questions", flush=True)
    seed_everything(settings["random_seed"])
    batches = iter(loader)
    control = serialize_batch(next(batches), task.entity_table, raw_ids)
    if control != {key: baseline[key] for key in ("seed", "nodes", "edges")}:
        raise ValueError("The post-24 sampler control differs from the recorded model input")

    rows = {}
    for post, batch in zip(requested[1:], batches, strict=True):
        capture = serialize_batch(batch, task.entity_table, raw_ids)
        if capture["seed"]["raw_id"] != post or capture["seed"]["cutoff_utc"] != baseline["seed"]["cutoff_utc"]:
            raise ValueError(f"Unexpected sampled seed: {capture['seed']}")
        rows[post] = measure_batch(capture)

    summary, groups = summarize(strata, rows)
    return {
        "task": baseline["task"], "dataset_revision": baseline["dataset_revision"],
        "model_batch_sha256": sha256(baseline_path), "runtime": runtime, "graph": baseline["graph"],
        "sampler": settings, "validation_cutoff": baseline["seed"]["cutoff_utc"],
        "validation_population": population, "sample_size": len(rows),
        "selection": {
            "method": "simple random sampling without replacement within nearly equal-size PostId strata",
            "strata": groups,
            "python_random_seed": SELECTION_SEED,
        },
        "post_24_control": measure_batch(control),
        "sample_measurements_sha256": hashlib.sha256(encode_jsonl(rows.values())).hexdigest(),
        "projection": {
            "method": "sum of stratum sample means multiplied by stratum population sizes",
            "interval": "normal approximation with finite-population correction within each stratum",
            "byte_scope": ("compact UTF-8 audit input and lineage JSONL with LF; "
                           "excludes source tables, manifests and reports"),
            "metrics": summary,
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    result = measure(args.source_dir)
    args.out.write_bytes((json.dumps(result, indent=2, sort_keys=True) + "\n").encode("utf-8"))


if __name__ == "__main__":
    main()
