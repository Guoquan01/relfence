"""Recompute paired MAP@100 from the archived destination rankings."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parent
ARMS = {"ss": "Matched snapshot / matched snapshot", "sh": "Matched snapshot / historical",
        "hs": "Historical / matched snapshot", "hh": "Historical / historical",
        "raw": "Unmasked snapshot / unmasked snapshot", "popularity": "Historical popularity"}
CONTRASTS = {"end_to_end": ("hh", "ss"), "retraining": ("hh", "sh"),
             "inference": ("sh", "ss"), "retraining_on_snapshot_inputs": ("hs", "ss"),
             "original_snapshot": ("hh", "raw")}
K = 100
REPLICATES = 10_000
SEED = 42


def average_precision(predicted, positives):
    if len(set(predicted)) != len(predicted):
        raise ValueError("Repeated destination in a predicted ranking")
    if not positives or len(set(positives)) != len(positives):
        raise ValueError("Expected distinct, nonempty relevant destinations")
    ranks = np.flatnonzero(np.isin(predicted, positives)) + 1
    return float((np.arange(1, len(ranks) + 1) / ranks).sum() / min(len(predicted), len(positives)))


def paired_estimates(scores):
    names = list(scores) + list(CONTRASTS)
    columns = list(scores.values()) + [scores[left] - scores[right] for left, right in CONTRASTS.values()]
    values = np.column_stack(columns)
    count = len(values)
    means = values.mean(axis=0)
    rng = np.random.default_rng(SEED)
    draws = np.empty((REPLICATES, len(names)))
    for start in range(0, REPLICATES, 100):
        indices = rng.integers(0, count, size=(min(100, REPLICATES - start), count))
        draws[start:start + len(indices)] = values[indices].mean(axis=1)
    low, high = np.quantile(draws, [0.025, 0.975], axis=0)
    summary = {}
    for i, name in enumerate(names):
        entry = {"map": float(means[i]), "interval": [float(low[i]), float(high[i])]}
        if name in CONTRASTS:
            entry.update(improved=int(np.sum(values[:, i] > 0)), tied=int(np.sum(values[:, i] == 0)),
                         worsened=int(np.sum(values[:, i] < 0)))
        summary[name] = entry
    return summary


def compute(path, source=None):
    splits = {}
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    receipt = json.loads(path.with_name("receipt.json").read_bytes())
    if receipt["results_sha256"] != digest:
        raise ValueError("Rankings differ from the training receipt")
    if source is not None:
        if __package__:
            from .data import connect_source, candidate_ids, load_task
        else:
            from data import connect_source, candidate_ids, load_task
        official, _ = load_task(source)
    with np.load(path, allow_pickle=False) as archive:
        for split in ("val", "test"):
            ids = archive[f"{split}_post_id"]
            offsets = archive[f"{split}_truth_offsets"]
            targets = archive[f"{split}_truth_ids"]
            count = len(ids)
            if (ids.ndim != 1 or len(set(ids)) != count or not count or targets.ndim != 1
                    or offsets.shape != (count + 1,) or offsets[0] != 0 or offsets[-1] != len(targets)
                    or np.any(np.diff(offsets.astype(np.int64)) <= 0)
                    or any(item.dtype.kind not in "iu" for item in (ids, offsets, targets))):
                raise ValueError(f"{split}: invalid archived query keys or relevance lists")
            truth = [targets[offsets[i]:offsets[i + 1]].tolist() for i in range(count)]
            if source is not None:
                by_id = {post: set(positives) for _, post, positives in official[split]}
                if not (len(by_id) == count and all(set(items) == by_id.get(post) for post, items in zip(ids, truth))):
                    raise ValueError(f"{split}: relevance sets differ from official labels")
                dates = {date for date, _, _ in official[split]}
                if len(dates) != 1:
                    raise ValueError(f"{split}: expected one prediction anchor")
                with connect_source(source) as db:
                    eligible = np.asarray(candidate_ids(db, dates.pop()))
            scores = {}
            for arm in ARMS:
                predictions = archive[f"{split}_{arm}"]
                if predictions.shape != (count, K) or predictions.dtype.kind not in "iu":
                    raise ValueError(f"{split}/{arm}: expected exactly {K} integer destinations per query")
                if source is not None and not np.isin(predictions, eligible).all():
                    raise ValueError(f"{split}/{arm}: recommendation outside cutoff-visible catalog")
                scores[arm] = np.array([average_precision(p, y) for p, y in zip(predictions, truth)])
            splits[split] = {"queries": count, "positive_links": len(targets), "metrics": paired_estimates(scores)}
    return {"rankings_sha256": digest, "k": K,
            "bootstrap_replicates": REPLICATES, "bootstrap_seed": SEED, "splits": splits}


def markdown(result):
    splits = result["splits"]
    rows = ["| Training / scoring inputs | Validation MAP@100 | Test MAP@100 |",
            "| --- | ---: | ---: |"]
    for name, label in ARMS.items():
        val, test = [splits[s]["metrics"][name]["map"] for s in ("val", "test")]
        rows.append(f"| {label} | {val:.6f} | {test:.6f} |")
    rows.extend(["", "| Paired test contrast | MAP@100 difference | 95% interval | Improved / tied / worsened |",
                 "| --- | ---: | ---: | ---: |"])
    labels = ("Historical pipeline minus matched snapshot pipeline", "Retraining at fixed historical inputs",
              "Input repair at fixed snapshot weights", "Retraining at fixed snapshot inputs",
              "Historical pipeline minus unmasked snapshot pipeline")
    for key, label in zip(CONTRASTS, labels):
        item = splits["test"]["metrics"][key]
        lo, hi = item["interval"]
        rows.append(f"| {label} | {item['map']:+.6f} | [{lo:+.6f}, {hi:+.6f}] | "
                    f"{item['improved']} / {item['tied']} / {item['worsened']} |")
    return "\n".join(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=ROOT / "results.npz")
    parser.add_argument("--source-dir", type=Path)
    parser.add_argument("--markdown", action="store_true")
    args = parser.parse_args()
    result = compute(args.archive, args.source_dir)
    print(markdown(result) if args.markdown else json.dumps(result, indent=2, allow_nan=False))
