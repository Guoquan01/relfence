import hashlib
import json
import shutil
from pathlib import Path

import pytest
from pydantic import ValidationError

from relfence.cli import main
from relfence.report_schema import EXIT_CODES, REPORT_ADAPTER
from relfence.schema import Manifest

SEED = Path(__file__).resolve().parents[1] / "examples" / "seed"


@pytest.mark.parametrize("case", ["clean", "l1", "l2", "l3", "missing"])
def test_cli_report_contract(case, tmp_path):
    path = SEED / f"{case}.manifest.json"
    Manifest.model_validate_json(path.read_bytes())
    out = tmp_path / "report.json"
    code = main(["check", "--manifest", str(path), "--out", str(out)])
    report = REPORT_ADAPTER.validate_json(out.read_bytes())
    assert code == EXIT_CODES[report.verdict]


def test_invalid_evidence_dominates_proven_leak(tmp_path):
    seed = Path(shutil.copytree(SEED, tmp_path / "seed"))
    path = seed / "l2.manifest.json"
    manifest = json.loads(path.read_text())
    inputs = manifest["model_inputs"]
    lineage = seed / inputs["lineage_map_uri"]
    rows = [json.loads(line) for line in lineage.read_text().splitlines()]
    # Keep the late vote path intact and invalidate the clean one.
    rows[0]["join_path"][1]["pk"] = "nonexistent"
    lineage.write_text("".join(json.dumps(row) + "\n" for row in rows))
    inputs["lineage_map_sha256"] = hashlib.sha256(lineage.read_bytes()).hexdigest()
    path.write_text(json.dumps(manifest))
    out = tmp_path / "report.json"
    assert main(["check", "--manifest", str(path), "--out", str(out)]) == 2
    assert REPORT_ADAPTER.validate_json(out.read_bytes()).verdict == "INSUFFICIENT_EVIDENCE"


def test_reject_false_clean_report():
    obj = json.loads((SEED / "l2.witness.json").read_text())
    obj["verdict"] = "PASS"
    with pytest.raises(ValidationError):
        REPORT_ADAPTER.validate_python(obj)
