import argparse
import json
from pathlib import Path

import duckdb

from .oracle import check
from .report_schema import EXIT_CODES, REPORT_ADAPTER
from .schema import Manifest


def main(argv=None):
    parser = argparse.ArgumentParser(prog="relfence")
    subcommands = parser.add_subparsers(dest="command", required=True)
    audit = subcommands.add_parser("check", help="audit a pinned relational input manifest")
    audit.add_argument("--manifest", type=Path, required=True)
    audit.add_argument("--out", type=Path, default=Path("witnesses.json"))
    schema = subcommands.add_parser("schema", help="emit a JSON Schema")
    schema.add_argument("--kind", choices=("manifest", "report"), required=True)
    args = parser.parse_args(argv)
    if args.command == "schema":
        contract = Manifest.model_json_schema() if args.kind == "manifest" else REPORT_ADAPTER.json_schema()
        print(json.dumps(contract, indent=2, sort_keys=True))
        return 0
    try:
        report = check(args.manifest)
    except (ValueError, KeyError, OSError, duckdb.DataError, duckdb.IOException,
            duckdb.BinderException, duckdb.InvalidInputException) as error:
        report = {"verdict": "INSUFFICIENT_EVIDENCE", "reason": str(error), "witnesses": []}
    args.out.write_bytes((json.dumps(report, indent=2, sort_keys=True) + "\n").encode("utf-8"))
    verdict = report["verdict"]
    if verdict == "FAIL_LEAKAGE":
        codes = ", ".join(witness["violation_code"] for witness in report["witnesses"])
        print(f"[{verdict}] {report['violation_count']} violation(s) ({codes}) | witness -> {args.out}")
        return EXIT_CODES[verdict]
    if verdict == "INSUFFICIENT_EVIDENCE":
        print(f"[{verdict}] {report['reason']}")
        return EXIT_CODES[verdict]
    print(f"[{verdict}] {report['input_count']} input(s) checked")
    return EXIT_CODES[verdict]


if __name__ == "__main__":
    raise SystemExit(main())
