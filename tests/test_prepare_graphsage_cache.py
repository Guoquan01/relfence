from pathlib import Path

import pytest


@pytest.fixture
def prep(monkeypatch):
    pytest.importorskip("torch")
    benchmark = Path(__file__).resolve().parents[1] / "benchmarks" / "rel_stack_post_votes"
    monkeypatch.syspath_prepend(str(benchmark))
    import prepare_graphsage_cache

    return prepare_graphsage_cache


def test_repack_restores_archive_prefixes(prep, tmp_path):
    source = tmp_path / "source"
    archive = tmp_path / "archive"
    destination = tmp_path / "replay"
    source.mkdir()
    archive.mkdir()
    expected = {}
    original = {}
    for table, source_name, writer_name in (
        ("postLinks.pt", "postLinks.pt.tmp", "postLinks.pt"),
        ("postHistory.pt", "postHistory.pt", "postHistory.pt.tmp"),
        ("users.pt", "users.pt", "users.pt"),
    ):
        values = {"features": prep.torch.arange(len(table))}
        prep.torch.save(values, source / source_name)
        if source_name != table:
            (source / source_name).rename(source / table)
        prep.torch.save(values, archive / writer_name)
        if writer_name != table:
            (archive / writer_name).rename(archive / table)
        expected[table] = prep.sha256(archive / table)
        original[table] = prep.sha256(source / table)

    assert original["postLinks.pt"] != expected["postLinks.pt"]
    assert original["postHistory.pt"] != expected["postHistory.pt"]
    prep.prepare_cache(source, destination, expected)
    assert {path.name: prep.sha256(path) for path in destination.iterdir()} == expected
    assert {path.name: prep.sha256(path) for path in source.iterdir()} == original


def test_incorrect_contents_leave_no_output_directory(prep, tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    destination = tmp_path / "replay"
    prep.torch.save({"features": prep.torch.tensor([1])}, source / "postLinks.pt")
    with pytest.raises(ValueError, match="did not reproduce the archived SHA-256"):
        prep.prepare_cache(source, destination, {"postLinks.pt": "0" * 64})
    assert not destination.exists()
    assert list(tmp_path.iterdir()) == [source]
