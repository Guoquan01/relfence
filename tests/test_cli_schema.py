import json

import pytest

from relfence.cli import main
from relfence.report_schema import REPORT_ADAPTER
from relfence.schema import Manifest


@pytest.mark.parametrize(
    ("kind", "expected"),
    [("manifest", Manifest.model_json_schema()), ("report", REPORT_ADAPTER.json_schema())],
)
def test_schema_command(kind, expected, capsys):
    assert main(["schema", "--kind", kind]) == 0
    output = capsys.readouterr()
    assert json.loads(output.out) == expected
    assert output.err == ""


@pytest.mark.parametrize("args", [["schema", "--kind", "invalid"], ["schema"]])
def test_schema_rejects_invalid_kind(args, capsys):
    with pytest.raises(SystemExit) as error:
        main(args)
    assert error.value.code == 2
    output = capsys.readouterr()
    assert output.out == ""
    assert "--kind" in output.err
