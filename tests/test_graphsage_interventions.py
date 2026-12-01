from pathlib import Path

import pytest


@pytest.fixture
def evaluator(monkeypatch):
    pytest.importorskip("numpy")
    pytest.importorskip("relbench")
    pytest.importorskip("torch_frame")
    benchmark = Path(__file__).resolve().parents[1] / "benchmarks" / "rel_stack_post_votes"
    monkeypatch.syspath_prepend(str(benchmark))
    import evaluate_graphsage_interventions

    return evaluate_graphsage_interventions


def test_validation_policy_scores_real_natural_predictions_and_only_overrides_matches(evaluator, monkeypatch):
    np = evaluator.np
    monkeypatch.setattr(evaluator, "BOOTSTRAP_RESAMPLES", 32)
    arm = "A_vote"
    rows = {
        "post_id": np.array([10, 20, 30, 40]),
        "label": np.array([0, 1, 0, 2]),
        "unmodified_sampler": np.array([-1, 0.5, 1.5, 0.4]),
        f"{arm}_validation_index": np.array([1, 2]),
        f"{arm}_original": np.array([0.25, 0.75]),
        f"{arm}_historical": np.array([-0.5, 2]),
        f"{arm}_future": np.array([0.5, 1.5]),
    }
    result = evaluator.measure_policy(rows, arm, (0, 1), train_median=0, train_std=0.5)
    census = result["validation_policy"]
    assert [census[name]["count"] for name in ("all_validation", "nonzero_label", "zero_label")] == [4, 2, 2]
    assert census["all_validation"]["mae"] == pytest.approx({
        "unmodified_sampler": 0.775, "original": 0.775, "historical": 0.9, "future": 0.775,
        "train_median_zero": 0.75,
    })
    assert census["all_validation"]["nmae"]["historical"] == pytest.approx(1.8)
    assert census["all_validation"]["mae_future_minus_historical"] == pytest.approx(-0.125)
    assert census["zero_label"]["contrasts"]["future_minus_historical"]["mae_percentile_bootstrap_95_ci"] == [0, 0]
    paired = result["paired"]
    assert paired["eligible_pairs"]["count"] == 2
    assert paired["changed_clamped_prediction"]["count"] == 1
    assert paired["changed_clamped_prediction"]["mae_percentile_bootstrap_95_ci"]["future"] is None
    assert paired["zero_label"]["mae_future_minus_historical"] == 0

    for name in evaluator.CONDITIONS[1:4]:
        rows[f"{arm}_{name}"] = np.array([])
    rows[f"{arm}_validation_index"] = np.array([], dtype=np.int64)
    no_matches = evaluator.measure_policy(rows, arm, (0, 1), train_median=0, train_std=0.5)
    assert no_matches["paired"]["eligible_pairs"]["mae"]["future"] is None
    assert no_matches["validation_policy"]["all_validation"]["mae"]["future"] == pytest.approx(0.775)


def test_bootstrap_shares_row_draws_for_condition_intervals_and_contrasts(evaluator, monkeypatch):
    np = evaluator.np
    monkeypatch.setattr(evaluator, "BOOTSTRAP_RESAMPLES", 37)
    errors = np.array([[0., 1., 0., 1., 0.], [1., 0., 1., 0., 1.], [2., 2., 0., 0., 2.]])
    rng = np.random.default_rng(evaluator.RANDOM_SEED)
    indices = np.concatenate([rng.integers(0, 3, size=(batch, 3), dtype=np.int32) for batch in (16, 16, 5)])
    expected = errors[indices].mean(axis=1)
    result = evaluator.summarize_errors(errors, train_std=0.5)
    assert result["mae_percentile_bootstrap_95_ci"]["future"] == pytest.approx(
        np.quantile(expected[:, 3], [0.025, 0.975]),
    )
    contrast = result["contrasts"]["future_minus_historical"]
    expected_delta = np.quantile(expected[:, 3] - expected[:, 2], [0.025, 0.975])
    assert contrast["mae_percentile_bootstrap_95_ci"] == pytest.approx(expected_delta)
    assert contrast["nmae_percentile_bootstrap_95_ci"] == pytest.approx(expected_delta / 0.5)


def test_isolated_seed_keeps_edge_order_local_endpoints_and_hop_counts(evaluator):
    from torch_geometric.sampler import HeteroSamplerOutput

    tensor = evaluator.torch.tensor
    first_edge = ("votes", "f2p_PostId", "posts")
    second_edge = ("users", "rev_f2p_UserId", "votes")
    sample = HeteroSamplerOutput(
        node={"posts": tensor([10, 20]), "votes": tensor([30, 40, 41]), "users": tensor([50, 51])},
        row={first_edge: tensor([0, 1, 2]), second_edge: tensor([0, 1, 1])},
        col={first_edge: tensor([0, 1, 1]), second_edge: tensor([0, 1, 2])},
        edge={first_edge: tensor([100, 101, 102]), second_edge: tensor([103, 104, 105])},
        batch={"posts": tensor([0, 1]), "votes": tensor([0, 1, 1]), "users": tensor([0, 1])},
        num_sampled_nodes={"posts": [2, 0, 0], "votes": [0, 3, 0], "users": [0, 0, 2]},
        num_sampled_edges={first_edge: [3, 0], second_edge: [0, 3]},
        metadata=(tensor([8, 9]), tensor([11, 12])),
    )
    seed = evaluator.isolate_seed(sample, 1)
    assert {kind: values.tolist() for kind, values in seed.node.items()} == {
        "posts": [20], "votes": [40, 41], "users": [51],
    }
    assert seed.num_sampled_nodes == {"posts": [1, 0, 0], "votes": [0, 2, 0], "users": [0, 0, 1]}
    assert seed.num_sampled_edges == {first_edge: [2, 0], second_edge: [0, 2]}
    assert seed.row[first_edge].tolist() == seed.col[second_edge].tolist() == [0, 1]
    assert seed.col[first_edge].tolist() == seed.row[second_edge].tolist() == [0, 0]
    assert seed.edge[first_edge].tolist() == [101, 102]
    assert seed.edge[second_edge].tolist() == [104, 105]
    assert [part.tolist() for part in seed.metadata] == [[9], [12]]
    assert evaluator.incident_edges(seed, "votes", 0) == evaluator.incident_edges(seed, "votes", 1)
