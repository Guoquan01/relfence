"""Replay the ROUTPUT growth nowcasts from a pinned quarterly vintage matrix."""

import argparse
import csv
import gzip
import hashlib
import io
import json
import math
import re
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path
from statistics import fmean, linear_regression
from xml.etree import ElementTree
from zipfile import ZipFile


DIRECTORY = Path(__file__).resolve().parent
SOURCE_PATH = DIRECTORY / "source_levels.csv.gz"
SOURCE_WORKBOOK_URL = (
    "https://www.philadelphiafed.org/-/media/FRBP/Assets/Surveys-And-Data/"
    "real-time-data/data-files/xlsx/ROUTPUTQvQd.xlsx"
    "?hash=34FA1C6BF0007996E1885C8C32E3BEF9&sc_lang=en"
)
SOURCE_WORKBOOK_SHA256 = "f4713b7a4bdf718500b415ca8e0b55b624af1211daeb286a1703b07776003764"
SOURCE_WORKSHEET = "ROUTPUT"
SOURCE_CSV_SHA256 = "a37ebcee8567249506f1e239ac82ab80b2f5efd25d38ee8a5cd04535aa4e0b72"
SOURCE_FIELDS = ("vintage", "observation", "cell", "level")
METHODS = (
    "history_history",
    "history_snapshot",
    "snapshot_history",
    "snapshot_snapshot",
    "current_history",
    "history_mean",
    "history_persistence",
)


def parse_quarter(value: str) -> int:
    if not re.fullmatch(r"[0-9]{4}Q[1-4]", value):
        raise ValueError(f"Invalid quarter {value!r}")
    year, quarter = value.split("Q")
    return int(year) * 4 + int(quarter) - 1


def format_quarter(quarter: int) -> str:
    year, index = divmod(quarter, 4)
    return f"{year:04d}Q{index + 1}"


def prediction_cutoff(origin: int) -> date:
    year, quarter = divmod(origin + 1, 4)
    return date(year, quarter * 3 + 1, 1)


def vintage_available_at(vintage: int) -> date:
    return prediction_cutoff(vintage) - timedelta(days=1)


TRAIN_START = parse_quarter("1980Q1")
TEST_START = parse_quarter("1990Q1")
TEST_END = parse_quarter("2024Q4")
SNAPSHOT_VINTAGE = parse_quarter("2025Q4")


@dataclass(frozen=True)
class Cell:
    address: str
    level: str


@dataclass(frozen=True)
class Case:
    origin: int
    label_vintage: int
    label: float
    history: float
    snapshot: float


def csv_bytes(fields, rows) -> bytes:
    stream = io.StringIO(newline="")
    writer = csv.writer(stream, lineterminator="\n")
    writer.writerow(fields)
    writer.writerows(rows)
    return stream.getvalue().encode("utf-8")


def workbook_projection(path: Path) -> bytes:
    content = path.read_bytes()
    if hashlib.sha256(content).hexdigest() != SOURCE_WORKBOOK_SHA256:
        raise ValueError("Workbook does not match the pinned Philadelphia Fed file")
    with ZipFile(io.BytesIO(content)) as workbook:
        strings = ElementTree.fromstring(workbook.read("xl/sharedStrings.xml"))
        shared = [entry.findtext("{*}t") for entry in strings]
        sheet = ElementTree.fromstring(workbook.read("xl/worksheets/sheet1.xml"))
        workbook_xml = ElementTree.fromstring(workbook.read("xl/workbook.xml"))
    if workbook_xml.find(".//{*}sheet").get("name") != SOURCE_WORKSHEET:
        raise ValueError("Unexpected workbook sheet")

    def read_cell(node):
        value = node.findtext("{*}v")
        return shared[int(value)] if node.get("t") == "s" else value

    rows = [row for row in sheet.find("{*}sheetData") if len(row)]
    first_vintage = parse_quarter("1965Q4")
    columns = range(first_vintage, first_vintage + len(rows[0]) - 1)
    expected = ["DATE", *(f"ROUTPUT{format_quarter(v)[2:]}" for v in columns)]
    if [read_cell(node) for node in rows[0]] != expected:
        raise ValueError("Unexpected workbook vintage headers")

    first_observation = parse_quarter("1947Q1")
    selected = {}
    for observation, row in enumerate(rows[1:], start=first_observation):
        if parse_quarter(read_cell(row[0]).replace(":", "")) != observation:
            raise ValueError("Nonconsecutive observation quarters")
        for vintage, node in zip(columns, row[1:], strict=True):
            level = read_cell(node)
            if observation > vintage and level != "#N/A":
                raise ValueError(f"Observation after vintage at {node.get('r')}")
            if (TRAIN_START <= vintage <= SNAPSHOT_VINTAGE
                    and TRAIN_START - 2 <= observation <= min(vintage, TEST_END)):
                selected[vintage, observation] = (node.get("r"), "" if level == "#N/A" else level)
    return csv_bytes(
        SOURCE_FIELDS,
        (
            (format_quarter(vintage), format_quarter(observation), *entry)
            for (vintage, observation), entry in sorted(selected.items())
        ),
    )


def read_source(path: Path) -> bytes:
    content = gzip.decompress(path.read_bytes())
    if hashlib.sha256(content).hexdigest() != SOURCE_CSV_SHA256:
        raise ValueError("Numeric vintage extract does not match its pinned checksum")
    return content


def load_levels(path: Path = SOURCE_PATH) -> dict[tuple[int, int], Cell]:
    rows = csv.DictReader(io.StringIO(read_source(path).decode("utf-8")))
    return {
        (parse_quarter(row["vintage"]), parse_quarter(row["observation"])): Cell(row["cell"], row["level"])
        for row in rows
    }


def growth(levels, vintage: int, observation: int) -> float | None:
    numerator = levels[vintage, observation].level
    denominator = levels[vintage, observation - 1].level
    if numerator and denominator:
        return 400 * math.log(float(numerator) / float(denominator))
    return None


def build_cases(levels):
    cases, exclusions = [], {}
    for origin in range(TRAIN_START, TEST_END + 1):
        historical = growth(levels, origin, origin - 1)
        snapshot = growth(levels, SNAPSHOT_VINTAGE, origin - 1)
        for label_vintage in range(origin, SNAPSHOT_VINTAGE + 1):
            label = growth(levels, label_vintage, origin)
            if label is not None:
                break

        if label is None:
            exclusions[format_quarter(origin)] = "no paired label by fixed snapshot"
        elif label_vintage == origin:
            exclusions[format_quarter(origin)] = "label available at origin"
        elif historical is None or snapshot is None:
            exclusions[format_quarter(origin)] = "missing preceding-quarter growth"
        else:
            cases.append(Case(origin, label_vintage, label, historical, snapshot))
    return cases, exclusions


def fit_and_score(cases, levels):
    results = []
    fit_exclusions = {}
    for case in cases:
        origin = case.origin
        if origin < TEST_START:
            continue
        train, current, missing = [], [], []
        for row in cases:
            if row.origin >= origin or row.label_vintage > origin:
                continue
            revised_lag = growth(levels, origin, row.origin - 1)
            if revised_lag is None:
                missing.append(format_quarter(row.origin))
            else:
                train.append(row)
                current.append(revised_lag)
        if missing:
            fit_exclusions[format_quarter(origin)] = missing

        labels = [row.label for row in train]
        historical_fit = linear_regression([row.history for row in train], labels)
        snapshot_fit = linear_regression([row.snapshot for row in train], labels)
        current_fit = linear_regression(current, labels)
        results.append({
            "origin": format_quarter(origin),
            "cutoff": prediction_cutoff(origin).isoformat(),
            "target": format_quarter(origin),
            "label_vintage": format_quarter(case.label_vintage),
            "label_mature_at": vintage_available_at(case.label_vintage).isoformat(),
            "label": case.label,
            "train_n": len(train),
            "feature_numerator_observation": format_quarter(origin - 1),
            "feature_denominator_observation": format_quarter(origin - 2),
            "latest_feature_vintage": format_quarter(SNAPSHOT_VINTAGE),
            "pit_feature_vintage": format_quarter(origin),
            "x_history": case.history,
            "x_snapshot": case.snapshot,
            "history_history": historical_fit.intercept + historical_fit.slope * case.history,
            "history_snapshot": historical_fit.intercept + historical_fit.slope * case.snapshot,
            "snapshot_history": snapshot_fit.intercept + snapshot_fit.slope * case.history,
            "snapshot_snapshot": snapshot_fit.intercept + snapshot_fit.slope * case.snapshot,
            "current_history": current_fit.intercept + current_fit.slope * case.history,
            "history_mean": fmean(labels),
            "history_persistence": case.history,
        })
    return results, fit_exclusions


def run(out_dir: Path, workbook: Path | None) -> None:
    if workbook is not None and workbook_projection(workbook) != read_source(SOURCE_PATH):
        raise ValueError("Pinned workbook projection differs from the offline extract")
    levels = load_levels()
    cases, exclusions = build_cases(levels)
    results, fit_exclusions = fit_and_score(cases, levels)
    metrics = {}
    for method in METHODS:
        errors = [row[method] - row["label"] for row in results]
        metrics[method] = {
            "mae": round(fmean(abs(error) for error in errors), 10),
            "rmse": round(math.sqrt(fmean(error ** 2 for error in errors)), 10),
        }
    summary = {
        "first_training_target": format_quarter(TRAIN_START),
        "first_test_target": format_quarter(TEST_START),
        "last_test_target": format_quarter(TEST_END),
        "snapshot_vintage": format_quarter(SNAPSHOT_VINTAGE),
        "candidate_test_origins": TEST_END - TEST_START + 1,
        "scored_test_origins": len(results),
        "origin_exclusions": exclusions,
        "additional_training_exclusions_by_test_origin": fit_exclusions,
        "metrics": metrics,
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "forecast_results.csv").write_bytes(csv_bytes(
        results[0].keys(),
        (
            (f"{value:.10f}" if isinstance(value, float) else value for value in row.values())
            for row in results
        ),
    ))
    (out_dir / "forecast_metrics.json").write_bytes(
        (json.dumps(summary, indent=2, allow_nan=False) + "\n").encode("utf-8")
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=DIRECTORY)
    parser.add_argument("--workbook", type=Path, help="Verify the offline projection against the pinned XLSX")
    args = parser.parse_args()
    run(args.out_dir, args.workbook)
