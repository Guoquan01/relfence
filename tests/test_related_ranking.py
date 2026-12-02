from pathlib import Path

import pytest

np = pytest.importorskip("numpy")

from benchmarks.rel_stack_post_related.verify import ROOT, average_precision, compute, markdown


def test_average_precision_uses_the_rank_and_clipped_relevant_count():
    assert average_precision(np.array([9, 7, 3, 8]), [3, 7, 12]) == pytest.approx((1 / 2 + 2 / 3) / 3)
    assert average_precision(np.array([4, 1]), [1, 3, 4, 6]) == 1
    with pytest.raises(ValueError, match="Repeated destination"):
        average_precision(np.array([5, 5]), [5])


def test_public_rankings_reproduce_report():
    report = (Path(__file__).resolve().parents[1] / "REPORT.md").read_text(encoding="utf-8")
    result = compute(ROOT / "results.npz")
    assert markdown(result) in report
    for n, split in [(226, "val"), (258, "test")]:
        stats = result["splits"][split]
        assert stats["queries"] == n
        paired = stats["metrics"]["end_to_end"]
        assert sum(paired[key] for key in ("improved", "tied", "worsened")) == n
