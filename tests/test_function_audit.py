"""Exercise the audit as a source reader and report generator, without imports."""

import csv
import json
from pathlib import Path

from tools.audit_functions import main


def audit_source(tmp_path, source):
    (tmp_path / "sample.py").write_text(source)
    (tmp_path / "tags.toml").write_text('''paths = ["sample.py"]
[purpose]
"path.resolve" = "Resolve paths"
"config.read" = "Read configuration"
[effects]
pure = "No effects"
filesystem = "Read files"
[role]
internal = "Local implementation"
callback = "Indirect call"
''')
    return ["--root", str(tmp_path), "--tags", "tags.toml"]


def test_audit_inventory_pairs_matrix_and_change_tracking(tmp_path):
    args = audit_source(tmp_path, '''raise RuntimeError("The scanner must never execute this file")
generated = """
# audit: invalid-generated-tag
def not_a_real_function(): pass
"""
class Example:
    # audit: purpose=path.resolve,config.read; effects=pure; role=internal
    @(
        staticmethod
    )
    def one(value=1):
        return value

# audit: purpose=path.resolve; effects=filesystem; role=internal
def two(value=2):
    return value

# audit: purpose=config.read; effects=pure; role=internal
async def outer():
    # audit: purpose=config.read; effects=pure; role=callback
    def nested():
        return nested_only()
    delayed = lambda: lambda_only()
    return direct_call()
''')
    output = tmp_path / "output"
    assert main([*args, "--output", str(output)]) == 0
    inventory = json.loads((output / "functions.json").read_text())
    functions = {item["name"]: item for item in inventory["functions"]}
    assert set(functions) == {"Example.one", "two", "outer", "outer.nested"}
    assert functions["outer"]["calls"] == ["direct_call"]
    assert functions["outer.nested"]["calls"] == ["nested_only"]
    with (output / "pairs.csv").open(newline="") as stream:
        pairs = list(csv.DictReader(stream))
    pair = next(item for item in pairs if item["left"].endswith(":Example.one") and item["right"].endswith(":two"))
    assert pair["purpose_overlap"] == "0.5"
    assert pair["same_ast_body"] == "True"
    assert pair["same_signature"] == "False"
    assert pair["different_effects"] == "True"
    assert len(pairs) == 4  # Four overlapping pairs; the remaining two score zero.
    with (output / "matrix.csv").open(newline="") as stream:
        matrix = list(csv.reader(stream))
    for i in range(1, 5):
        assert float(matrix[i][i]) == 1
        for j in range(1, 5):
            assert matrix[i][j] == matrix[j][i]
    assert "Compared **6** unordered pairs" in (output / "report.md").read_text()
    source = tmp_path / "sample.py"
    source.write_text(source.read_text().replace("value=2", "value=3"))
    refreshed = tmp_path / "refreshed"
    assert main([*args, "--previous", str(output / "functions.json"), "--purpose", "path.resolve", "--output", str(refreshed)]) == 0
    assert json.loads((refreshed / "functions.json").read_text())["changes"] == {
        "added": [], "removed": [], "changed": ["sample.py:two"],
    }


def test_audit_reports_invalid_unknown_unattached_and_missing_tags(tmp_path, capsys):
    args = audit_source(tmp_path, '''# audit: purpose=path.resolve; effects=pure,filesystem; role=internal; extra=oops
def invalid(): pass
# audit: purpose=not.declared; purpose=path.resolve; effects=pure
def unknown(): pass
def missing(): pass
# audit: purpose=path.resolve; effects=pure; role=internal
value = 1
if True:# audit: purpose=path.resolve; effects=pure; role=internal
        def inline(): pass
''')
    assert main([*args, "--check"]) == 1
    output = capsys.readouterr().out
    for expected in ("unknown or malformed", "cannot be combined", "out-of-vocabulary", "duplicate tag category", "missing tag category: role", "missing audit comment", "not attached", "own line"):
        assert expected in output
    assert main([*args, "--purpose", "typo"]) == 2
    assert "unknown purpose" in capsys.readouterr().err
    (tmp_path / "sample.py").write_text("")
    assert main([*args, "--check"]) == 1
    assert "no functions found" in capsys.readouterr().out
    (tmp_path / "tags.toml").write_text((tmp_path / "tags.toml").read_text().replace('"sample.py"', json.dumps(str(Path(tmp_path).parent))))
    assert main([*args, "--check"]) == 1
    assert "outside selected root" in capsys.readouterr().out
