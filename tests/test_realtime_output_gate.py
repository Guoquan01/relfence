from pathlib import Path

from benchmarks.realtime_output import gate, replay


def test_recorded_real_output_vintage_through_cli(tmp_path):
    forecast_dir = tmp_path / "forecasts"
    replay.run(forecast_dir, None)
    for filename in ("forecast_results.csv", "forecast_metrics.json"):
        assert (forecast_dir / filename).read_bytes() == (replay.DIRECTORY / filename).read_bytes()
    result = gate.replay(replay.SOURCE_PATH, forecast_dir / "forecast_results.csv", tmp_path / "gate")

    assert result["forecast"]["origin"] == "1990Q1"
    assert result["selected_operand"] == "numerator"
    assert result["prediction_cutoff"] == "1990-04-01T00:00:00Z"
    assert result["forecast_count"] == 139
    assert result["operand_count"] == result["as_of_matching_inputs"] == 278
    assert result["observation_period_scan_future_rows"] == 0
    assert {variant: report["cli_exit_status"] for variant, report in result["audits"].items()} == {
        "latest": 1,
        "point_in_time": 0,
        "missing_version": 2,
    }
    assert result["audits"]["latest"]["input_count"] == result["audits"]["latest"]["violation_count"] == 278
    assert result["audits"]["point_in_time"]["input_count"] == 278
    assert result["audits"]["point_in_time"]["violation_count"] == 0
    assert result["as_of_query"] == {"vintage": "1990Q1", "cell": "CU173", "level": "4168.1000"}
    witness = result["witness_sql_replay"]
    assert (witness["hop_1_pk"], witness["vintage"], witness["cell"], witness["level"]) == (
        "1989Q4", "2025Q4", "IH173", "9938.8000",
    )


def test_paired_results_match_published_report():
    import pytest

    pytest.importorskip("numpy")
    from benchmarks.realtime_output.paired import markdown

    report = (Path(__file__).resolve().parents[1] / "REPORT.md").read_text(encoding="utf-8")
    assert markdown(replay.DIRECTORY / "forecast_results.csv") in report
