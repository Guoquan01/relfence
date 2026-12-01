import hashlib
import json

import duckdb
import pytest

from relfence.cli import main


def pinned(path):
    return {"uri": path.name, "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


def write_rows(db, path, rows, columns):
    if path.suffix == ".parquet":
        db.sql(
            "SELECT unnest(from_json(?, ?), recursive := true)",
            params=[json.dumps(rows), json.dumps([columns])],
        ).write_parquet(str(path))
    else:
        path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    return pinned(path)


@pytest.fixture
def path_case(tmp_path):
    tables = []
    for name, csv, keys in (
        ("posts", "id,owner_id,editor_id,available_at\np1,u1,u2,2024-05-01\n",
         [("owner_id", "users"), ("editor_id", "users")]),
        ("users", "id,available_at\nu1,2024-05-01\nu2,2024-05-01\n", []),
        ("comments", "id,user_id,moderator_id,available_at\nc1,u1,u2,2024-06-02\n",
         [("user_id", "users"), ("moderator_id", "users")]),
    ):
        source = tmp_path / f"{name}.csv"
        source.write_text(csv, encoding="utf-8")
        tables.append({
            **pinned(source), "name": name, "primary_key": "id", "available_at_col": "available_at",
            "is_mutable": False, "foreign_keys": [
                {"column": column, "references_table": target, "references_column": "id"}
                for column, target in keys
            ],
        })
    items, paths = [], []
    for path_id, user_id, first_fk, second_fk in (
        ("owner-path", "u1", "owner_id", "user_id"),
        ("editor-path", "u2", "editor_id", "moderator_id"),
    ):
        key = {"prediction_id": "prediction", "item_id": path_id}
        items.append({**key, "entity_id": "p1", "cutoff": "2024-06-01T00:00:00Z",
                      "terminal_table": "comments", "terminal_pk": "c1"})
        paths.append({**key, "join_path": [
            {"table": "posts", "pk": "p1"},
            {"table": "users", "pk": user_id, "fk_column": first_fk, "fk_direction": "forward"},
            {"table": "comments", "pk": "c1", "fk_column": second_fk, "fk_direction": "reverse"},
        ]})
    return tables, items, paths


def audit(directory, formats, tables, items, paths, terminal_pk_type="VARCHAR"):
    ids = dict.fromkeys(("prediction_id", "item_id"), "VARCHAR")
    with duckdb.connect() as db:
        source = write_rows(db, directory / f"items.{formats[0]}", items, {
            **ids, "entity_id": "VARCHAR", "cutoff": "TIMESTAMPTZ",
            "terminal_table": "VARCHAR", "terminal_pk": terminal_pk_type,
        })
        lineage = write_rows(db, directory / f"lineage.{formats[1]}", paths, {
            **ids, "join_path": [dict.fromkeys(("table", "pk", "fk_column", "fk_direction"), "VARCHAR")],
        })
    manifest = directory / "manifest.json"
    manifest.write_text(json.dumps({
        "tables": tables, "task": {
            "task_id": "test/selected-relations", "task_type": "classification", "entity_table": "posts",
            "entity_pk": "id", "prediction_cutoff_col": "cutoff", "label_window_end_col": "label_end",
        },
        "model_inputs": {**source, "format": "graph_subgraph", "lineage_map_uri": lineage["uri"],
                         "lineage_map_sha256": lineage["sha256"]},
    }), encoding="utf-8")
    report = directory / "report.json"
    status = main(["check", "--manifest", str(manifest), "--out", str(report)])
    return status, json.loads(report.read_bytes())


@pytest.mark.parametrize("formats", [
    ("jsonl", "jsonl"), ("parquet", "parquet"), ("jsonl", "parquet"), ("parquet", "jsonl"),
])
def test_paths_to_shared_terminal_keep_distinct_relations(formats, path_case, tmp_path, monkeypatch):
    status, report = audit(tmp_path, formats, *path_case)
    assert (status, report["verdict"], report["input_count"], report["violation_count"]) == (
        1, "FAIL_LEAKAGE", 2, 2,
    )
    witness, = report["witnesses"]
    assert (witness["item_id"], witness["terminal_table"], witness["terminal_pk"]) == (
        "editor-path", "comments", "c1",
    )
    _, user, comment = witness["join_path"]
    assert (user["fk_column"], user["fk_direction"], user["via_fk"]) == (
        "editor_id", "forward", "posts.editor_id = users.id",
    )
    assert (comment["fk_column"], comment["fk_direction"], comment["via_fk"]) == (
        "moderator_id", "reverse", "users.id = comments.moderator_id",
    )
    monkeypatch.chdir(tmp_path)
    with duckdb.connect() as db:
        row, = db.execute(witness["repro_duckdb_sql"]).fetchall()
    assert row[:3] == ("p1", "u2", "c1")
    assert row[-1] == 86400


@pytest.mark.parametrize("extension", ["jsonl", "parquet"])
def test_legacy_and_selected_paths_can_share_a_batch(extension, path_case, tmp_path):
    tables, items, paths = path_case
    tables[0]["foreign_keys"].pop()
    tables[2]["foreign_keys"].pop()
    items[0].update(item_id="c1", terminal_table=None, terminal_pk=None)
    paths[0]["item_id"] = "c1"
    paths[0]["join_path"] = [{"table": hop["table"], "pk": hop["pk"]} for hop in paths[0]["join_path"]]
    paths[1]["join_path"] = [{**hop} for hop in paths[0]["join_path"]]
    paths[1]["join_path"][1].update(fk_column="owner_id", fk_direction="forward")

    status, report = audit(tmp_path, (extension, extension), tables, items, paths)
    assert (status, report["input_count"], report["violation_count"]) == (1, 2, 2)
    witness, = report["witnesses"]
    assert witness["item_id"] == "c1"
    assert "terminal_pk" not in witness


@pytest.mark.parametrize("extension", ["jsonl", "parquet"])
@pytest.mark.parametrize("invalid", [
    "ambiguous", "undeclared", "wrong_direction", "non_primary_reference", "wrong_row", "partial_selector",
    "root_selector", "wrong_terminal_table", "wrong_terminal_pk", "partial_terminal", "legacy_terminal",
])
def test_invalid_path_is_insufficient_evidence(extension, invalid, path_case, tmp_path):
    tables, items, paths = path_case
    item = items[0]
    root, user, _ = paths[0]["join_path"]
    if invalid == "ambiguous":
        user.update(fk_column=None, fk_direction=None)
    elif invalid == "undeclared":
        user["fk_column"] = "unknown"
    elif invalid == "wrong_direction":
        user["fk_direction"] = "reverse"
    elif invalid == "non_primary_reference":
        tables[0]["foreign_keys"][0]["references_column"] = "available_at"
    elif invalid == "wrong_row":
        user["pk"] = "u2"
    elif invalid == "partial_selector":
        user["fk_direction"] = None
    elif invalid == "root_selector":
        root.update(fk_column="owner_id", fk_direction="forward")
    elif invalid == "wrong_terminal_table":
        item["terminal_table"] = "users"
    elif invalid == "wrong_terminal_pk":
        item["terminal_pk"] = "c2"
    elif invalid == "partial_terminal":
        item["terminal_pk"] = None
    else:
        item.update(terminal_table=None, terminal_pk=None)
    status, report = audit(tmp_path, (extension, extension), tables, items, paths)
    assert (status, report["verdict"], report["witnesses"]) == (2, "INSUFFICIENT_EVIDENCE", [])


def test_parquet_terminal_keys_must_be_strings(path_case, tmp_path):
    tables, items, paths = path_case
    for item in items:
        item["terminal_pk"] = 1
    status, report = audit(tmp_path, ("parquet", "parquet"), tables, items, paths, terminal_pk_type="BIGINT")
    assert (status, report["verdict"]) == (2, "INSUFFICIENT_EVIDENCE")
    assert "fields to be strings" in report["reason"]
