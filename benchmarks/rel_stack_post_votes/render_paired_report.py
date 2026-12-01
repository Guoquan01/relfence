"""Render the final paired-validation tables in REPORT.md from the measured receipts."""
import argparse
import json
from pathlib import Path


START = "## Final paired validation"
END = "## Replay the evidence"
ARMS = {"A_vote": "A · vote", "B_comment_bridge": "B · comment bridge"}
COHORTS = {
    "all_validation": "All validation", "nonzero_label": "Nonzero label",
    "zero_label": "Zero label", "eligible_pairs": "Eligible pairs",
    "changed_clamped_prediction": "Changed clamped prediction",
}


def number(value):
    return "—" if value is None else f"{value:.7g}"


def estimate(value, interval):
    if value is None:
        return "—"
    if interval is None:
        return f"{number(value)} (CI unavailable)"
    lo, hi = interval
    return f"{number(value)} [{number(lo)}, {number(hi)}]"


def render(training, result):
    if not training["complete"] or len(training["history"]) != 10 or result["smoke"]:
        raise ValueError("Expected ten completed epochs and a full evaluation")
    selected = min(training["history"], key=lambda r: (r["nmae"], -r["epoch"]))
    checkpoint = result["checkpoint"]
    if checkpoint != training["checkpoint"] or selected["epoch"] != checkpoint["epoch"]:
        raise ValueError("Selected checkpoint differs across receipts")
    lines = [
        START, "",
        f"Among ten epochs, epoch **{selected['epoch']}** had the lowest validation nMAE "
        f"({number(selected['nmae'])}, MAE {number(selected['mae'])}). "
        f"The paired experiment freezes this checkpoint (`{checkpoint['sha256']}`) and "
        "evaluates the published validation anchor used for selection. "
        "Its resampled neighborhoods may differ from the checkpoint-selection pass.", "",
        "The contrast is the future condition’s absolute error minus the matched historical "
        "condition’s absolute error. Negative values mean lower error with the future row. "
        "Each policy preserves the natural prediction for ineligible questions.", "",
        "| Arm | Population | Questions | ΔMAE [95% resampling interval] | ΔnMAE [95% resampling interval] |",
        "| --- | --- | ---: | ---: | ---: |",
    ]
    tables = []
    for arm, label in ARMS.items():
        stats = result["arms"][arm]
        for scope, rows in (("Policy", stats["validation_policy"]), ("Paired", stats["paired"])):
            for name, row in rows.items():
                cohort = COHORTS[name]
                population = f"{scope} · {cohort}"
                diff = row["contrasts"]["future_minus_historical"]
                lines.append(f"| {label} | {population} | {row['count']:,} | "
                             + " | ".join(estimate(diff[m], diff[f"{m}_percentile_bootstrap_95_ci"])
                                          for m in ("mae", "nmae")) + " |")
                for condition in ("unmodified_sampler", "original", "historical", "future", "train_median_zero"):
                    cells = [estimate(row[m][condition], row[f"{m}_percentile_bootstrap_95_ci"][condition])
                             for m in ("mae", "nmae")]
                    tables.append(f"| {label} | {population} | {condition.replace('_', ' ')} | "
                                  f"{row['count']:,} | {' | '.join(cells)} |")
    lines.extend(["", "Values are exact means over the evaluated rows. The percentile intervals "
                  f"resample questions in pairs ({result['bootstrap_resamples']:,} replicates, "
                  f"seed {result['bootstrap_seed']}). They describe sensitivity to IID question "
                  "resampling. Shared graph neighborhoods, other anchors, training seeds and "
                  "checkpoint selection can introduce additional variation. The changed-prediction "
                  "group is defined using the model outputs. Empty strata have no estimate.", "",
                  "<details><summary>Absolute MAE and nMAE by arm, condition and stratum</summary>", "",
                  "| Arm | Population | Condition | Questions | MAE [95% resampling interval] | nMAE [95% resampling interval] |",
                  "| --- | --- | --- | ---: | ---: | ---: |", *tables, "", "</details>"])
    return "\n".join(lines) + "\n\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("training-receipt", "evaluation", "report"):
        parser.add_argument("--" + flag, required=True, type=Path)
    args = parser.parse_args()
    section = render(json.loads(args.training_receipt.read_bytes()), json.loads(args.evaluation.read_bytes()))
    old = args.report.read_text(encoding="utf-8")
    left, right = old.split(END, maxsplit=1)
    text = left.partition(START)[0] + section + END + right
    args.report.write_bytes(text.encode("utf-8"))
