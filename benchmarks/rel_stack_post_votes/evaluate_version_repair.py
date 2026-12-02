"""Restore evidenced Title and Tags versions throughout each frozen validation sample."""

import argparse
import gzip
import hashlib
import json
from importlib.metadata import version
from pathlib import Path

import duckdb
import numpy as np
import torch
from relbench import load_dataset
from relbench.modeling.graph import make_pkey_fkey_graph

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
from evaluate_graphsage_interventions import (
    BOOTSTRAP_RESAMPLES,
    bootstrap_means,
    mmap_features,
    verify_sample_times,
    write_row_artifact,
)
from measure_post_snapshots import COMPARISON_SQL, VERSION_TYPES_SQL
from train_graphsage import GLOVE_HASHES, TEXT_EMBEDDER_HASH, load_embedder, make_loader, verify_hashes


FIELDS = ("Title", "Tags")
EMBEDDING_TOLERANCE = 1e-5


def witnessed_versions(source_dir, anchor, horizon):
    with duckdb.connect(config={"threads": 1}) as db:
        db.execute("SET file_search_path = ?", [str(source_dir.resolve())])
        db.execute("""
            CREATE TEMP TABLE validation AS
            SELECT Id AS PostId, ?::TIMESTAMP AS timestamp
            FROM read_parquet('db/posts.parquet') WHERE CreationDate <= ?
        """, [anchor, anchor])
        visible_posts = db.execute("SELECT count(*) FROM validation").fetchone()[0]
        db.execute(VERSION_TYPES_SQL)
        db.execute(COMPARISON_SQL, [horizon, horizon])
        candidates = db.execute("""
            SELECT PostId, field, as_of.event.id, final.event.id, as_of.event.text, snapshot
            FROM compared WHERE overwritten ORDER BY PostId, field
        """).fetchall()
    return visible_posts, candidates


def candidate_embeddings(embed, candidates, frame):
    post_ids, fields, as_of_ids, final_ids, historical, snapshot = zip(*candidates, strict=True)
    row_data = {
        "candidate_post_id": np.asarray(post_ids, dtype=np.int64),
        "candidate_field": np.asarray(fields, dtype="U5"),
        "candidate_as_of_history_id": np.asarray(as_of_ids, dtype=np.int64),
        "candidate_final_history_id": np.asarray(final_ids, dtype=np.int64),
        "candidate_embedding_changed": np.zeros(len(candidates), dtype=bool),
        "candidate_cache_as_of_max_abs_difference": np.zeros(len(candidates), dtype=np.float64),
        "candidate_cache_snapshot_max_abs_residual": np.zeros(len(candidates), dtype=np.float64),
        "candidate_seed_slots": np.zeros(len(candidates), dtype=np.int64),
        "candidate_neighbor_slots": np.zeros(len(candidates), dtype=np.int64),
    }
    lookup, treatments, evidence = {}, {}, {}
    for field in FIELDS:
        indices = np.flatnonzero(row_data["candidate_field"] == field)
        nodes = row_data["candidate_post_id"][indices]
        matrix = frame.get_col_feat(field).values
        if (len(np.unique(nodes)) != len(nodes) or np.any(nodes < 0)
                or np.any(nodes >= matrix.size(0))):
            raise ValueError(f"{field} candidates do not identify unique graph cache rows")
        cached = matrix[nodes]
        as_of = embed([historical[i] for i in indices]).to(dtype=cached.dtype)
        current = embed([snapshot[i] for i in indices]).to(dtype=cached.dtype)
        if cached.shape != as_of.shape or cached.shape != current.shape:
            raise ValueError(f"{field} embeddings have incompatible dimensions")
        residual = (cached - current).abs().amax(dim=1)
        distance = (cached - as_of).abs().amax(dim=1)
        if not torch.isfinite(distance).all() or not (residual <= EMBEDDING_TOLERANCE).all():
            raise ValueError(f"{field} embeddings do not reproduce the pinned snapshot cache")
        changed = distance > EMBEDDING_TOLERANCE
        row_data["candidate_embedding_changed"][indices] = changed.numpy()
        row_data["candidate_cache_as_of_max_abs_difference"][indices] = distance.numpy()
        row_data["candidate_cache_snapshot_max_abs_residual"][indices] = residual.numpy()
        lookup[field] = torch.full((frame.num_rows,), -1, dtype=torch.long)
        lookup[field][nodes] = torch.from_numpy(indices)
        treatments[field] = (torch.from_numpy(indices), as_of, cached)
        evidence[field] = {
            "cache_snapshot_max_abs_residual": residual.max().item(),
            "cache_as_of_max_abs_difference": distance.max().item(),
            "cache_as_of_exactly_equal": int((distance == 0).sum()),
            "cache_as_of_positive_at_or_below_tolerance": int(((distance > 0) & ~changed).sum()),
            "embedding_dimensions": cached.size(1),
        }
    return row_data, lookup, treatments, evidence


def prediction(model, batch, entity_table):
    values = model(batch, entity_table).reshape(-1).numpy().astype(np.float64)
    if not np.isfinite(values).all() or len(values) != batch[entity_table].batch_size:
        raise ValueError("GraphSAGE did not return one finite prediction per seed")
    return values


@torch.inference_mode()
def score_batches(loader, model, rows, lookup, treatments, reference):
    entity = loader.input_data.input_type
    if not loader.node_sampler.disjoint:
        raise ValueError("The paired experiment requires disjoint temporal samples")
    target_rows = len(rows["post_id"])
    checks = {"sampled_batches": 0, "repaired_forwards": 0, "unchanged_batches": 0}
    witness = None
    torch.manual_seed(RANDOM_SEED)
    batches = loader.batch_sampler
    for step, indices in enumerate(batches, start=1):
        sample = loader.node_sampler.sample_from_nodes(loader.input_data[indices])
        verify_sample_times(loader.data, sample)
        batch = loader.filter_fn(sample)
        post = batch[entity]
        seed_count = post.batch_size
        ordered_rows = post.input_id.numpy()
        if (not np.array_equal(ordered_rows, indices)
                or not np.array_equal(post.n_id[:seed_count].numpy(), rows["post_id"][ordered_rows])
                or not np.array_equal(post.y.numpy(), rows["label"][ordered_rows])
                or not torch.equal(post.batch[:seed_count], torch.arange(seed_count))):
            raise ValueError("Sampled seed order, membership or labels disagree with validation rows")
        checks["sampled_batches"] += 1
        changed_seed = torch.zeros(seed_count, dtype=torch.long)
        edits = []
        for field in FIELDS:
            prefix = field.lower()
            candidate_at_slot = lookup[field][post.n_id]
            slots = (candidate_at_slot >= 0).nonzero(as_tuple=True)[0]
            candidate_at_slot = candidate_at_slot[slots]
            is_seed = slots < seed_count
            changed = torch.from_numpy(rows["candidate_embedding_changed"])[candidate_at_slot]
            for role, role_mask in (("seed", is_seed), ("neighbor", ~is_seed)):
                members = post.batch[slots[role_mask]]
                changed_members = post.batch[slots[role_mask & changed]]
                rows[f"{prefix}_{role}_slots"][ordered_rows] = torch.bincount(
                    members, minlength=seed_count
                ).numpy()
                changed_counts = torch.bincount(changed_members, minlength=seed_count)
                rows[f"{prefix}_{role}_changed_slots"][ordered_rows] = changed_counts.numpy()
                changed_seed += changed_counts
                np.add.at(rows[f"candidate_{role}_slots"], candidate_at_slot[role_mask].numpy(), 1)

            changed_slots = slots[changed]
            if changed_slots.numel() == 0:
                continue
            global_rows = candidate_at_slot[changed]
            field_rows, replacements, originals = treatments[field]
            local_rows = torch.searchsorted(field_rows, global_rows)
            actual = post.tf.get_col_feat(field).values
            expected = originals[local_rows]
            replacements = replacements[local_rows]
            if not torch.equal(actual[changed_slots], expected):
                raise ValueError(f"Sampled {field} inputs disagree with the verified snapshot cache")
            if actual.untyped_storage().data_ptr() == loader.data[entity].tf.get_col_feat(
                field
            ).values.untyped_storage().data_ptr():
                raise ValueError("Sampled embedding storage aliases the trusted feature cache")
            edits.append((field, actual, changed_slots, expected, replacements))
            if witness is None:
                repeated, multiplicity = torch.unique(global_rows, return_counts=True)
                repeated = repeated[multiplicity > 1]
                if repeated.numel():
                    candidate = repeated[0].item()
                    belongs = global_rows == candidate
                    examples = changed_slots[belongs]
                    witness = {
                        "field": field,
                        "post_id": int(rows["candidate_post_id"][candidate]),
                        "as_of_history_id": int(rows["candidate_as_of_history_id"][candidate]),
                        "final_history_id": int(rows["candidate_final_history_id"][candidate]),
                        "batch": step,
                        "local_slots": examples.tolist(),
                        "seed_post_ids": post.n_id[post.batch[examples]].tolist(),
                        "is_seed_slot": (examples < seed_count).tolist(),
                        "embedding_max_abs_difference": (expected[belongs] - replacements[belongs]).abs().max().item(),
                    }

        natural = prediction(model, batch, entity)
        if not np.array_equal(natural, reference[ordered_rows]):
            residual = np.max(np.abs(natural - reference[ordered_rows]))
            raise ValueError(f"Natural predictions differ from the archived run in batch {step}: {residual}")
        rows["natural_raw"][ordered_rows] = natural
        repaired = natural
        if edits:
            observed = False

            def check_encoder(_encoder, args):
                nonlocal observed
                inputs = args[0][entity]
                if inputs is not post.tf:
                    raise ValueError("Encoder received a different post feature frame")
                for field, _, slots, _, replacement in edits:
                    if not torch.equal(inputs.get_col_feat(field).values[slots], replacement):
                        raise ValueError(f"Encoder did not receive the intended {field} replacements")
                observed = True

            try:
                for _, matrix, slots, _, replacement in edits:
                    matrix[slots] = replacement
                with model.encoder.register_forward_pre_hook(check_encoder):
                    repaired = prediction(model, batch, entity)
                if not observed:
                    raise ValueError("Repaired forward did not enter the feature encoder")
            finally:
                for _, matrix, slots, original, _ in edits:
                    matrix[slots] = original
            if witness is not None and witness["batch"] == step:
                if not np.array_equal(prediction(model, batch, entity), natural):
                    raise ValueError("Restoring original embeddings failed to reproduce the natural predictions")
                owners = post.batch[witness["local_slots"]].numpy()
                witness["natural_raw"] = natural[owners].tolist()
                witness["repaired_raw"] = repaired[owners].tolist()
                witness["snapshot_restore_exact"] = True
            checks["repaired_forwards"] += 1
        else:
            checks["unchanged_batches"] += 1

        unaffected = changed_seed.numpy() == 0
        if not np.array_equal(repaired[unaffected], natural[unaffected]):
            raise ValueError(f"Predictions changed without an embedding treatment in batch {step}")
        rows["repaired_raw"][ordered_rows] = repaired
        if step == 1 or step % 25 == 0 or ordered_rows[-1] + 1 == target_rows:
            print(f"Scored {ordered_rows[-1] + 1}/{target_rows} validation questions", flush=True)
    if (not np.isfinite(rows["natural_raw"]).all() or not np.isfinite(rows["repaired_raw"]).all()
            or not checks["repaired_forwards"] or witness is None):
        raise ValueError("Missing full validation coverage or repeated-post treatment witness")
    return checks, witness


def summarize(rows, clamp, train_std):
    labels = rows["label"]
    natural = np.clip(rows["natural_raw"], *clamp)
    repaired = np.clip(rows["repaired_raw"], *clamp)
    natural_error = np.abs(natural - labels)
    repaired_error = np.abs(repaired - labels)
    prediction_shift = np.abs(repaired - natural)
    delta = repaired_error - natural_error
    rows["absolute_error_difference"] = delta
    for role in ("seed", "neighbor"):
        rows[f"{role}_exposed"] = np.logical_or.reduce([rows[f"{field.lower()}_{role}_slots"] > 0 for field in FIELDS])
    rows["embedding_changed"] = np.logical_or.reduce([
        rows[f"{field.lower()}_{role}_changed_slots"] > 0 for field in FIELDS for role in ("seed", "neighbor")
    ])
    seed, neighbor = rows["seed_exposed"], rows["neighbor_exposed"]
    masks = {
        "all_validation": np.ones(len(labels), dtype=bool),
        "exposed": seed | neighbor,
        "seed_only": seed & ~neighbor,
        "neighbor_only": neighbor & ~seed,
        "seed_and_neighbor": seed & neighbor,
        "unexposed": ~(seed | neighbor),
        "embedding_changed": rows["embedding_changed"],
        "zero_label": labels == 0,
        "nonzero_label": labels != 0,
    }
    cohorts = {}
    for name, mask in masks.items():
        errors = delta[mask]
        count = len(errors)
        mae_natural = natural_error[mask].mean().item() if count else None
        mae_repaired = repaired_error[mask].mean().item() if count else None
        difference = errors.mean().item() if count else None
        ci = None
        shifts = prediction_shift[mask]
        if count >= 2:
            ci = (np.quantile(bootstrap_means(errors[:, None])[:, 0], [0.025, 0.975])
                  if errors.any() else np.zeros(2))
        cohorts[name] = {
            "count": count,
            "natural_mae": mae_natural,
            "repaired_mae": mae_repaired,
            "mae_difference": difference,
            "natural_nmae": mae_natural / train_std if count else None,
            "repaired_nmae": mae_repaired / train_std if count else None,
            "nmae_difference": difference / train_std if count else None,
            "mae_difference_ci95": ci.tolist() if ci is not None else None,
            "nmae_difference_ci95": (ci / train_std).tolist() if ci is not None else None,
            "raw_prediction_changes": int(np.count_nonzero(rows["natural_raw"][mask] != rows["repaired_raw"][mask])),
            "clamped_prediction_changes": int(np.count_nonzero(shifts)),
            "mean_absolute_clamped_prediction_change": shifts.mean().item() if count else None,
            "max_absolute_clamped_prediction_change": shifts.max().item() if count else None,
        }
    return cohorts


def count_candidates(visible_posts, rows):
    counts = {}
    ids, fields = rows["candidate_post_id"], rows["candidate_field"]
    changed = rows["candidate_embedding_changed"]
    for field in FIELDS:
        eligible = fields == field
        seed = rows["candidate_seed_slots"][eligible]
        expected_seed = np.isin(ids[eligible], rows["post_id"])
        if not np.array_equal(seed, expected_seed):
            raise ValueError(f"Missed or repeated an eligible validation seed for {field}")
        counts[field] = {
            "field_rows": int(eligible.sum()),
            "embedding_changed_field_rows": int((eligible & changed).sum()),
            "validation_seed_field_rows": int(expected_seed.sum()),
        }
        for role in ("seed", "neighbor"):
            occurrences = rows[f"candidate_{role}_slots"]
            for measure, selection in (("slots", eligible), ("changed_slots", eligible & changed)):
                total = int(occurrences[selection].sum())
                if total != rows[f"{field.lower()}_{role}_{measure}"].sum():
                    raise ValueError(f"{field} candidate and validation {role} {measure} totals disagree")
                counts[field][f"{role}_{measure}"] = total
    return {
        "posts_visible_at_anchor": visible_posts,
        "distinct_posts": len(np.unique(ids)),
        "field_rows": len(ids),
        "by_field": counts,
    }


def json_bytes(path):
    stored = path.read_bytes()
    return gzip.decompress(stored) if path.suffix == ".gz" else stored


def run(args):
    manifest = json.loads(json_bytes(ROOT / "manifest.json"))
    training_bytes = json_bytes(args.training_receipt)
    receipt = json.loads(training_bytes)
    training_hash = hashlib.sha256(training_bytes).hexdigest()
    published = json.loads(json_bytes(args.natural_receipt))
    configuration = receipt["configuration"]
    source_hashes = GRAPH_SOURCE_HASHES | manifest["sha256"]
    runtime = {name: version(name) for name in (*receipt["runtime"], "duckdb")}
    sampler = {
        "fanouts": configuration["fanouts"], "temporal_strategy": configuration["temporal_strategy"],
        "batch_size": configuration["batch_size"], "torch_seed": configuration["seed"],
    }
    selection = receipt["checkpoint"]
    reference_hash = sha256(args.natural_rows)
    if (
        not receipt["complete"] or not published["training_complete"] or published["smoke"]
        or receipt["dataset_revision"] != manifest["dataset_revision"]
        or receipt["source_sha256"] != source_hashes or receipt["relbench_commit"] != RELBENCH_COMMIT
        or published["source_sha256"] != source_hashes or published["checkpoint"] != selection
        or published["training_receipt_sha256"] != training_hash
        or published["row_artifact"]["sha256"] != reference_hash or published["sampler"] != sampler
        or runtime != published["runtime"] or sha256(args.checkpoint) != selection["sha256"]
        or sampler["fanouts"] != NUM_NEIGHBORS or sampler["temporal_strategy"] != "uniform"
        or sampler["torch_seed"] != RANDOM_SEED
    ):
        raise ValueError("Expected the completed pinned training and frozen validation pair receipts")
    verify_hashes(args.source_dir, source_hashes)
    verify_hashes(args.examples_dir, {"text_embedder.py": TEXT_EMBEDDER_HASH})
    verify_hashes(args.glove_dir, GLOVE_HASHES)
    torch.set_num_threads(published["torch_threads"])
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    if any(checkpoint["validation_selection"][key] != selection[key] for key in ("epoch", "mae", "nmae")):
        raise ValueError("Checkpoint selection does not match its receipt")

    dataset = load_dataset(args.source_dir)
    task = dataset.load_task("post-votes")
    validation = task.get_table("val")
    anchor = dataset.val_timestamp
    horizon = dataset.test_timestamp
    post_ids = validation.df[task.entity_col].to_numpy(dtype=np.int64)
    labels = validation.df[task.target_col].to_numpy(dtype=np.int64)
    with np.load(args.natural_rows, allow_pickle=False) as archived:
        reference = archived["unmodified_sampler"]
        if (len(post_ids) != receipt["validation_rows"] or len(post_ids) != published["validation_rows"]
                or not validation.df[task.entity_col].is_unique
                or not validation.df[task.time_col].eq(anchor).all()
                or not np.array_equal(post_ids, archived["post_id"])
                or not np.array_equal(labels, archived["label"])):
            raise ValueError("Published natural predictions do not match the pinned validation rows")

    print("Finding witnessed versions for all posts visible at the validation anchor", flush=True)
    visible, candidates = witnessed_versions(args.source_dir, anchor.to_pydatetime(), horizon.to_pydatetime())
    db = load_key_time_columns(dataset)
    data, _ = make_pkey_fkey_graph(db, {name: {} for name in db.table_dict})
    del db
    print("Verifying and mapping all seven training feature caches", flush=True)
    stats, cache_hashes = mmap_features(data, task, args.cache_dir, receipt)
    if cache_hashes != published["feature_cache_sha256"]:
        raise ValueError("Feature caches differ from the archived natural run")
    print(f"Embedding {len(candidates)} witnessed feature values", flush=True)
    embed = load_embedder(args.examples_dir, args.glove_dir)
    rows, lookup, treatments, embedding_evidence = candidate_embeddings(embed, candidates, data[task.entity_table].tf)
    del embed, candidates
    rows.update(post_id=post_ids, label=labels, natural_raw=np.full(len(post_ids), np.nan),
                repaired_raw=np.full(len(post_ids), np.nan))
    for field in FIELDS:
        for role in ("seed", "neighbor"):
            for suffix in ("slots", "changed_slots"):
                rows[f"{field.lower()}_{role}_{suffix}"] = np.zeros(len(post_ids), dtype=np.int64)
    loader = make_loader(data, validation, task, batch_size=sampler["batch_size"])
    model = load_model(args.examples_dir)(
        data=data, col_stats_dict=stats, num_layers=configuration["num_layers"],
        channels=configuration["channels"], out_channels=1, aggr=configuration["aggr"],
        norm="batch_norm", gnn=configuration["gnn"],
    ).eval()
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    print("Scoring natural and repaired inputs on the same sampled graphs", flush=True)
    checks, witness = score_batches(loader, model, rows, lookup, treatments, reference)
    candidate_counts = count_candidates(visible, rows)
    clamp = configuration["prediction_clamp"]
    train_std = configuration["nmae_train_std"]
    print("Computing paired validation statistics and intervals", flush=True)
    cohorts = summarize(rows, clamp, train_std)
    report = {
        "task": manifest["task"],
        "dataset_revision": manifest["dataset_revision"],
        "source_sha256": source_hashes,
        "relbench_commit": RELBENCH_COMMIT,
        "example_sha256": {"model.py": EXAMPLE_MODEL_HASH, "text_embedder.py": TEXT_EMBEDDER_HASH},
        "glove_sha256": GLOVE_HASHES,
        "feature_cache_sha256": cache_hashes,
        "script_sha256": sha256(Path(__file__)),
        "witness_source_sha256": sha256(ROOT / "measure_post_snapshots.py"),
        "training_receipt_sha256": training_hash,
        "checkpoint": selection,
        "training_complete": receipt["complete"],
        "runtime": runtime,
        "torch_threads": torch.get_num_threads(),
        "sampler": sampler,
        "validation_rows": len(post_ids),
        "validation_anchor": anchor.isoformat(),
        "graph_horizon": horizon.isoformat(),
        "prediction_clamp": clamp,
        "nmae_train_std": train_std,
        "contrast": "repaired minus natural absolute error",
        "bootstrap_resamples": BOOTSTRAP_RESAMPLES,
        "bootstrap_seed": RANDOM_SEED,
        "embedding_absolute_tolerance": EMBEDDING_TOLERANCE,
        "candidate_counts": candidate_counts,
        "embedding_evidence": embedding_evidence,
        "same_batch_checks": checks,
        "repeated_post_witness": witness,
        "natural_parity": {
            "reference_sha256": reference_hash, "exact_equal": True, "max_abs_difference": 0.0,
        },
        "cohorts": cohorts,
        "row_artifact": write_row_artifact(args.out_rows, rows),
    }
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source-dir", "examples-dir", "glove-dir", "cache-dir", "training-receipt", "checkpoint",
                 "natural-receipt", "natural-rows", "out", "out-rows"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    if args.out.resolve() == args.out_rows.resolve():
        parser.error("the JSON receipt and compressed row artifact require separate paths")
    report = run(args)
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
