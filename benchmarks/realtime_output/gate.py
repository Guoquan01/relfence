"""Audit the recorded GDP vintages of every scored forecast predictor."""

import argparse
import csv
import hashlib
import json
import subprocess
import sys
from datetime import UTC, datetime, time
from pathlib import Path

import duckdb

from .replay import (
    SNAPSHOT_VINTAGE,
    SOURCE_PATH,
    SOURCE_WORKBOOK_SHA256,
    SOURCE_WORKBOOK_URL,
    SOURCE_WORKSHEET,
    format_quarter,
    growth,
    load_levels,
    parse_quarter,
    prediction_cutoff,
    vintage_available_at,
)


FORECAST_PATH = Path(__file__).with_name("forecast_results.csv")
OPERANDS = ("numerator", "denominator")


def utc_text(day):
    return datetime.combine(day, time.min, UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def pinned(path):
    return {"uri": path.name, "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def write_json(path, record):
    path.write_bytes((json.dumps(record, indent=2, sort_keys=True) + "\n").encode())


def write_jsonl(path, records):
    path.write_bytes("".join(json.dumps(row, sort_keys=True) + "\n" for row in records).encode())


def table(path, primary_key, foreign_keys, *, mutable=False):
    columns = {"valid_from_col": "valid_from", "valid_to_col": "valid_to"} if mutable else {}
    return {**pinned(path), "name": path.stem, "primary_key": primary_key, "available_at_col": "available_at",
            "is_mutable": mutable, "foreign_keys": foreign_keys, **columns}


def read_forecasts(levels, forecast_path):
    with forecast_path.open(encoding="utf-8", newline="") as stream:
        forecasts = sorted(csv.DictReader(stream), key=lambda row: row["origin"])
    if not forecasts or len({row["origin"] for row in forecasts}) != len(forecasts):
        raise ValueError("Expected unique scored forecast origins")
    for row in forecasts:
        origin = parse_quarter(row["origin"])
        maturity = vintage_available_at(parse_quarter(row["label_vintage"]))
        cutoff = prediction_cutoff(origin)
        numerator = parse_quarter(row["feature_numerator_observation"])
        denominator = parse_quarter(row["feature_denominator_observation"])
        if not (row["origin"] == row["target"] and cutoff.isoformat() == row["cutoff"]
                and maturity.isoformat() == row["label_mature_at"] and cutoff < maturity
                and (numerator, denominator) == (origin - 1, origin - 2)
                and parse_quarter(row["pit_feature_vintage"]) == origin
                and parse_quarter(row["latest_feature_vintage"]) == SNAPSHOT_VINTAGE):
            raise ValueError(f"Recorded input disagrees with the forecast protocol at {row['origin']}")
        for vintage, field in ((origin, "x_history"), (SNAPSHOT_VINTAGE, "x_snapshot")):
            observed = growth(levels, vintage, numerator)
            if observed is None or f"{observed:.10f}" != row[field]:
                raise ValueError(f"Recorded operands disagree with the scored predictor at {row['origin']}")
    return forecasts


def version_history(levels, observations):
    histories = {parse_quarter(observation): [] for observation in sorted(observations)}
    for (vintage, period), cell in levels.items():
        if period in histories and vintage <= SNAPSHOT_VINTAGE and cell.level:
            histories[period].append((vintage, cell))
    rows = {}
    for period, history in histories.items():
        history.sort()
        observation = format_quarter(period)
        period_end = utc_text(vintage_available_at(period))
        starts = [utc_text(vintage_available_at(vintage)) for vintage, _ in history]
        for (vintage, cell), start, end in zip(history, starts, starts[1:] + [None], strict=True):
            version = format_quarter(vintage)
            rows[observation, version] = {
                "observation_id": observation, "observation_end": period_end, "available_at": starts[0],
                "valid_from": start, "valid_to": end, "vintage": version, "cell": cell.address, "level": cell.level,
            }
    return rows


def project_inputs(forecasts, versions):
    requests, latest_inputs, pit_inputs = [], [], []
    for row in forecasts:
        origin = parse_quarter(row["origin"])
        cutoff = utc_text(prediction_cutoff(origin))
        observations = {role: row[f"feature_{role}_observation"] for role in OPERANDS}
        # The fixed lags are defined by the forecast calendar and known when the quarter starts.
        requests.append({"request_id": row["origin"], "available_at": utc_text(prediction_cutoff(origin - 1)),
                         **{f"{role}_observation_id": observation for role, observation in observations.items()}})
        for index, role in enumerate(OPERANDS, 1):
            observation = observations[role]
            item = {"prediction_id": row["origin"], "item_id": f"{index}:{role}", "entity_id": row["origin"],
                    "cutoff": cutoff, "terminal_table": "gdp_level", "terminal_pk": observation, "operand": role}
            for inputs, vintage in ((latest_inputs, row["latest_feature_vintage"]), (pit_inputs, row["pit_feature_vintage"])):
                version = versions[observation, vintage]
                inputs.append((item | {"selected_level": version["level"], "selected_vintage": vintage}, version))
    return requests, latest_inputs, pit_inputs


def audit(directory, variant, tables, selections, *, omit_version_for=None):
    paths = []
    for item, version in selections:
        keys = {key: item[key] for key in ("prediction_id", "item_id")}
        terminal = {"table": "gdp_level", "pk": item["terminal_pk"],
                    "fk_column": f"{item['operand']}_observation_id", "fk_direction": "forward"}
        if tuple(keys.values()) != omit_version_for:
            terminal["valid_from"] = version["valid_from"]
        paths.append({**keys, "join_path": [{"table": "forecast_lag_request", "pk": item["entity_id"]}, terminal]})
    inputs, lineage = (directory / f"{variant}.{name}.jsonl" for name in ("inputs", "lineage"))
    write_jsonl(inputs, (item for item, _ in selections))
    write_jsonl(lineage, paths)
    manifest, output = (directory / f"{variant}.{name}.json" for name in ("manifest", "witnesses"))
    write_json(manifest, {
        "tables": tables,
        "task": {
            "task_id": "philadelphia-fed/real-output-growth", "task_type": "regression",
            "entity_table": "forecast_lag_request", "entity_pk": "request_id",
            "prediction_cutoff_col": "cutoff", "label_window_end_col": "label_window_end",
        },
        "model_inputs": {"format": "graph_subgraph", **pinned(inputs), "lineage_map_uri": lineage.name,
                         "lineage_map_sha256": pinned(lineage)["sha256"]},
    })
    cli = subprocess.run([sys.executable, "-m", "relfence.cli", "check", "--manifest", str(manifest), "--out", str(output)])
    report = json.loads(output.read_bytes())
    return {"cli_exit_status": cli.returncode, "manifest": pinned(manifest), "report": output.name,
            **{key: report[key] for key in ("verdict", "input_count", "violation_count") if key in report}}, report


def replay_sql(directory, witness, item, latest, point_in_time, input_count):
    cutoff = datetime.fromisoformat(item["cutoff"])
    start = datetime.fromisoformat(latest["valid_from"])
    available = datetime.fromisoformat(latest["available_at"])
    delta = (start - cutoff).total_seconds()
    with duckdb.connect() as db:
        db.execute("SET file_search_path = ?", [str(directory.resolve())])
        cursor = db.execute(witness["repro_duckdb_sql"])
        values, = cursor.fetchall()
        row = dict(zip((column[0] for column in cursor.description), values, strict=True))
        source = "read_csv('gdp_level.csv', header=true, all_varchar=true)"
        observed = db.execute(f"""
            SELECT vintage, cell, level FROM {source}
            WHERE observation_id = ? AND valid_from::TIMESTAMPTZ = ?
        """, [row["hop_1_pk"], row["valid_from"]]).fetchall()
        latest_count, future_periods, future_versions = db.execute(f"""
            SELECT count(*),
                   count(*) FILTER (WHERE h.observation_end::TIMESTAMPTZ >= i.cutoff::TIMESTAMPTZ),
                   count(*) FILTER (WHERE h.valid_from::TIMESTAMPTZ >= i.cutoff::TIMESTAMPTZ)
            FROM read_json_auto('latest.inputs.jsonl') i JOIN {source} h
              ON i.terminal_pk = h.observation_id AND i.selected_vintage = h.vintage AND i.selected_level = h.level
        """).fetchone()
        as_of = db.execute(f"""
            SELECT i.prediction_id, i.item_id, h.vintage, h.cell, h.level,
                   h.vintage = i.selected_vintage AND h.level = i.selected_level AS matches_input
            FROM read_json_auto('point_in_time.inputs.jsonl') i ASOF LEFT JOIN {source} h
              ON i.terminal_pk = h.observation_id AND i.cutoff::TIMESTAMPTZ > h.valid_from::TIMESTAMPTZ
        """).fetchall()
    pit, = [(vintage, cell, level) for prediction_id, item_id, vintage, cell, level, _ in as_of
            if (prediction_id, item_id) == (item["prediction_id"], item["item_id"])]
    fields = ("vintage", "cell", "level")
    expected = {
        "hop_0_pk": item["entity_id"], "hop_1_pk": item["terminal_pk"], "available_at": available,
        "prediction_cutoff": cutoff, "valid_from": start, "valid_to": None, "delta_seconds": delta,
    }
    if (row != expected or observed != [tuple(latest[key] for key in fields)]
            or (latest_count, future_periods, future_versions) != (input_count, 0, input_count)
            or len(as_of) != input_count or not all(entry[-1] for entry in as_of)
            or pit != tuple(point_in_time[key] for key in fields)):
        raise ValueError("Witness SQL, observation-period scan or independent as-of query disagrees with the captured input")
    receipt = {key: value.isoformat().replace("+00:00", "Z") if isinstance(value, datetime) else value
               for key, value in row.items()}
    return receipt | dict(zip(fields, observed[0], strict=True)), {
        "observation_period_scan_future_rows": future_periods, "latest_versions_after_cutoff": future_versions,
        "as_of_matching_inputs": len(as_of), "as_of_query": dict(zip(fields, pit, strict=True)),
    }


def replay(source_path, forecast_path, directory):
    levels = load_levels(source_path)
    forecasts = read_forecasts(levels, forecast_path)
    observations = {row[f"feature_{role}_observation"] for row in forecasts for role in OPERANDS}
    versions = version_history(levels, observations)
    requests, latest_inputs, pit_inputs = project_inputs(forecasts, versions)
    input_count = len(latest_inputs)
    forecast = forecasts[0]
    item, latest = latest_inputs[0]
    _, pit = pit_inputs[0]
    if float(latest["level"]) == float(pit["level"]) or forecast["x_snapshot"] == forecast["x_history"]:
        raise ValueError("Expected the first forecast's witnessed operand and growth to differ across vintages")

    directory.mkdir(parents=True)
    root, series = (directory / f"{name}.csv" for name in ("forecast_lag_request", "gdp_level"))
    write_csv(root, requests)
    write_csv(series, list(versions.values()))
    tables = [table(root, "request_id", [{"column": f"{role}_observation_id", "references_table": "gdp_level",
                                         "references_column": "observation_id"} for role in OPERANDS]),
              table(series, "observation_id", [], mutable=True)]

    outcomes = {}
    for name, selections, expected in (("latest", latest_inputs, (1, "FAIL_LEAKAGE")),
                                       ("point_in_time", pit_inputs, (0, "PASS")),
                                       ("missing_version", pit_inputs, (2, "INSUFFICIENT_EVIDENCE"))):
        omit = (item["prediction_id"], item["item_id"]) if name == "missing_version" else None
        summary, report = audit(directory, name, tables, selections, omit_version_for=omit)
        if (summary["cli_exit_status"], summary["verdict"]) != expected:
            raise ValueError(f"Unexpected audit result for {name}: {report}")
        outcomes[name] = summary
        if name == "latest":
            witness, = report["witnesses"]
            if (report["input_count"], report["violation_count"], witness["violation_code"],
                    witness["join_path"][-1]["valid_from"], witness["manifest_sha256"]) != (
                input_count, input_count, "L4", latest["valid_from"], summary["manifest"]["sha256"],
            ):
                raise ValueError("Expected one L4 per recorded latest version in the pinned manifest")
        elif name == "missing_version":
            if report["witnesses"] or "version history for path forecast_lag_request -> gdp_level" not in report["reason"]:
                raise ValueError("Expected missing version evidence for the same multi-version key")
            summary.update(evidence_class="E1", reason=report["reason"])
        elif report["input_count"] != input_count or report["violation_count"] or report["witnesses"]:
            raise ValueError("Expected every input to pass with the recorded point-in-time version pointers")

    sql_row, baselines = replay_sql(directory, witness, item, latest, pit, input_count)
    sources = {
        name: {role: {key: version[key] for key in ("observation_id", "vintage", "cell", "level")}
               for role, (_, version) in zip(OPERANDS, selections[:len(OPERANDS)], strict=True)}
        for name, selections in (("latest", latest_inputs), ("point_in_time", pit_inputs))
    }
    return {
        "source": {"workbook_url": SOURCE_WORKBOOK_URL, "workbook_sha256": SOURCE_WORKBOOK_SHA256,
                   "worksheet": SOURCE_WORKSHEET, "extract": pinned(source_path)},
        "forecast_results": pinned(forecast_path), "selected_operand": OPERANDS[0],
        "forecast": {field: forecast[field] for field in ("origin", "target", "label_vintage", "x_snapshot", "x_history")},
        "feature_sources": sources, "prediction_cutoff": item["cutoff"],
        "label_maturity_bound": forecast["label_mature_at"] + "T00:00:00Z",
        "forecast_count": len(forecasts), "operand_count": input_count, "archive_version_rows": len(versions),
        "operands_with_different_version_identity": sum(
            left["valid_from"] != right["valid_from"] for (_, left), (_, right) in zip(latest_inputs, pit_inputs, strict=True)
        ),
        "operands_with_different_numeric_level": sum(
            float(left["level"]) != float(right["level"]) for (_, left), (_, right) in zip(latest_inputs, pit_inputs, strict=True)
        ),
        "origins_with_different_growth": sum(row["x_snapshot"] != row["x_history"] for row in forecasts),
        "audits": outcomes, "witness_sql_replay": sql_row, **baselines,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-levels", default=SOURCE_PATH, type=Path)
    parser.add_argument("--forecast-results", default=FORECAST_PATH, type=Path)
    parser.add_argument("--out-dir", required=True, type=Path, help="New directory for audit artifacts")
    args = parser.parse_args()
    result = replay(args.source_levels, args.forecast_results, args.out_dir)
    write_json(args.out_dir / "gate-report.json", result)


if __name__ == "__main__":
    main()
