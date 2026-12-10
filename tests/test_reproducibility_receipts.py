"""Check the published receipt bindings, without rerunning archived training."""
import hashlib
import json
from pathlib import Path

from relfence.report_schema import EXIT_CODES, REPORT_ADAPTER
from relfence.schema import Manifest

ROOT = Path(__file__).resolve().parents[1]
RECEIPTS = ROOT / "benchmarks" / "reproducibility"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def test_archived_artifact_digests():
    receipt = read(RECEIPTS / "artifact-checks.json")
    for comparison in receipt["comparisons"]:
        path = ROOT / comparison["repository_path"]
        assert digest(path) == comparison["repository_sha256"], path


def test_million_edge_receipt_bindings():
    directory = RECEIPTS / "million_edges"
    reports = {}
    for case in ("clean", "seeded"):
        manifest = directory / f"{case}.manifest.json"
        Manifest.model_validate_json(manifest.read_bytes())
        report = REPORT_ADAPTER.validate_json((directory / f"{case}.report.json").read_bytes())
        assert report.manifest_sha256 == digest(manifest)
        reports[case] = report
    for entry in read(directory / "runs.json")["runs"]:
        run = entry["receipt"]
        for case, report in reports.items():
            recorded = run[case]
            assert reported_tuple(report) == (
                recorded["verdict"], recorded["violations"], sorted(recorded["witness_codes"])
            )
            assert report.manifest_sha256 == recorded["manifest_sha256"]
            assert report.input_count == run["paths_per_case"]
        assert run["edges_per_case"] == 2 * run["paths_per_case"]


def reported_tuple(report):
    return (
        report.verdict, report.violation_count,
        sorted(w.violation_code for w in report.witnesses),
    )


def test_vintage_receipt_bindings():
    directory = RECEIPTS / "realtime_output"
    gate = read(directory / "gate-report.json")
    source_dir = ROOT / "benchmarks" / "realtime_output"
    for bound in (gate["forecast_results"], gate["source"]["extract"]):
        assert digest(source_dir / bound["uri"]) == bound["sha256"]
    for audit in gate["audits"].values():
        manifest = directory / audit["manifest"]["uri"]
        Manifest.model_validate_json(manifest.read_bytes())
        assert digest(manifest) == audit["manifest"]["sha256"]
        report = REPORT_ADAPTER.validate_json((directory / audit["report"]).read_bytes())
        assert report.verdict == audit["verdict"]
        assert EXIT_CODES[report.verdict] == audit["cli_exit_status"]
        if report.verdict == "INSUFFICIENT_EVIDENCE":
            assert report.reason == audit["reason"]
        else:
            assert report.manifest_sha256 == audit["manifest"]["sha256"]
            assert report.input_count == audit["input_count"]
            assert report.violation_count == audit["violation_count"]
