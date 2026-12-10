"""Machine-readable audit output contract."""
from typing import Annotated, Literal

from pydantic import Field, TypeAdapter, model_validator

from .schema import Digest, Name, Record


class WitnessHop(Record):
    hop: Annotated[int, Field(ge=0)]
    table: Name
    pk: Name
    via_fk: str | None
    fk_column: Name | None = None
    fk_direction: Literal["forward", "reverse"] | None = None
    valid_from: Name | None = None


class OffendingRow(Record):
    table: Name
    primary_key: dict[str, str]
    available_at: Name
    delta_seconds: Annotated[float, Field(ge=0, allow_inf_nan=False)]
    label_window_end: Name | None = None
    valid_from: Name | None = None
    valid_to: Name | None = None


class Witness(Record):
    schema_version: Literal["0.1.0"]
    verdict: Literal["FAIL_LEAKAGE"]
    violation_code: Literal["L1", "L2", "L3", "L4"]
    task_id: Name
    prediction_id: Name
    item_id: Name
    prediction_cutoff: Name
    offending_row: OffendingRow
    join_path: Annotated[list[WitnessHop], Field(min_length=1)]
    repro_duckdb_sql: Name
    manifest_sha256: Digest
    terminal_table: Name | None = None
    terminal_pk: Name | None = None


class MeasuredReport(Record):
    manifest_sha256: Digest
    strict_inequality: bool
    input_count: Annotated[int, Field(gt=0)]
    violation_count: Annotated[int, Field(ge=0)]


class PassReport(MeasuredReport):
    verdict: Literal["PASS"]
    violation_count: Literal[0]
    witnesses: Annotated[list[Witness], Field(max_length=0)]


class LeakageReport(MeasuredReport):
    verdict: Literal["FAIL_LEAKAGE"]
    violation_count: Annotated[int, Field(gt=0)]
    witnesses: Annotated[list[Witness], Field(min_length=1)]

    @model_validator(mode="after")
    def check_witnesses(self):
        codes = [w.violation_code for w in self.witnesses]
        if len(codes) != len(set(codes)):
            raise ValueError("Expected one witness per violation class")
        if any(w.manifest_sha256 != self.manifest_sha256 for w in self.witnesses):
            raise ValueError("Witness manifest digest differs from report")
        return self


class InsufficientReport(Record):
    verdict: Literal["INSUFFICIENT_EVIDENCE"]
    reason: Name
    witnesses: Annotated[list[Witness], Field(max_length=0)]


Report = Annotated[PassReport | LeakageReport | InsufficientReport, Field(discriminator="verdict")]
REPORT_ADAPTER = TypeAdapter(Report)
EXIT_CODES = {"PASS": 0, "FAIL_LEAKAGE": 1, "INSUFFICIENT_EVIDENCE": 2}
