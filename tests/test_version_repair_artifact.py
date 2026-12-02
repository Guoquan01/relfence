import json

import pytest

pytest.importorskip("numpy")

from benchmarks.rel_stack_post_votes.verify_version_repair import FINAL, ROOT, read_json, render_cohorts, verify


def test_published_version_repair_arithmetic(tmp_path):
    receipt = FINAL / "version_repair.json.gz"
    summary = verify(receipt, check_intervals=False)
    assert summary["verification"] == "archived arithmetic only"
    assert summary["validation_rows"] == 156_230
    assert summary["natural_predictions_equal_paired_archive"] is True
    assert render_cohorts(summary["cohorts"]) in (ROOT.parents[1] / "REPORT.md").read_text(encoding="utf-8")

    report = read_json(receipt)
    report["cohorts"]["all_validation"]["mae_difference"] += 1
    altered_receipt = tmp_path / "version_repair.json"
    altered_receipt.write_text(json.dumps(report), encoding="utf-8")
    with pytest.raises(ValueError, match=r"all_validation\.mae_difference"):
        verify(altered_receipt, row_artifact=FINAL / report["row_artifact"]["file"], check_intervals=False)
