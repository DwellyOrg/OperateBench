"""Verify original assignments and report already-reviewed offline evidence.

Inputs are JSON values. The caller supplies the independent roster/selection
contract and evidence projection; neither custody nor launch authority is checked.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import NotRequired, TypedDict, cast

_ID_FIELDS = ("campaign_id", "trial_id", "provider", "model", "flow", "scenario")
_SLOT_FIELDS = {*_ID_FIELDS, "repetition", "rerun_of"}
_IDENTIFIER = re.compile(r"[A-Za-z0-9][A-Za-z0-9._:/@+-]*")
_COST = re.compile(r"(?:0|[1-9][0-9]*)(?:\.[0-9]+)?")
_MAX_INPUT_BYTES = 8 * 1024 * 1024
_MAX_CAMPAIGN_ID_LENGTH = 200  # Matches CampaignBudget's public campaign ID bound.


class ReportError(ValueError):
    """The offline input is malformed or disagrees with the trusted contract."""


class Assignment(TypedDict):
    campaign_id: str
    trial_id: str
    provider: str
    model: str
    flow: str
    scenario: str
    repetition: int
    rerun_of: None
    series_id: NotRequired[str]


class Row(Assignment):
    status: str
    strict_success: bool | None
    measured_cost_usd: str | None
    paired_eligible: bool


class Report(TypedDict):
    schema_version: int
    summary: dict[str, int]
    rows: list[Row]


def _identifier(value: object) -> bool:
    return type(value) is str and _IDENTIFIER.fullmatch(value) is not None


def _slot(value: object, location: str) -> Assignment:
    if (
        type(value) is not dict
        or not _SLOT_FIELDS <= value.keys() <= _SLOT_FIELDS | {"series_id"}
        or type(value["campaign_id"]) is not str
        or not 1 <= len(value["campaign_id"]) <= _MAX_CAMPAIGN_ID_LENGTH
        or not all(_identifier(value[key]) for key in _ID_FIELDS[1:])
        or (
            "series_id" in value
            and not _identifier(value["series_id"])
            # The public Gemini roster derives series IDs from the campaign and model.
            and not (
                type(value["series_id"]) is str
                and value["series_id"] == f"{value['campaign_id']}-{value['model']}"
            )
        )
        or type(value["repetition"]) is not int
        or value["repetition"] < 1
        or value["rerun_of"] is not None
    ):
        raise ReportError(f"{location}: invalid original assignment")
    return cast(Assignment, value.copy())


def _slots(value: object, location: str) -> list[Assignment]:
    if type(value) is not list:
        raise ReportError(f"{location}: expected an ordered list")
    return [_slot(item, f"{location}[{i}]") for i, item in enumerate(value)]


def verify_assignments(contract: object, manifest: object) -> list[Assignment]:
    """Return detached selected originals in the independently pinned order."""
    if (
        type(contract) is not dict
        or contract.keys() != {"kind", "canonical_roster", "selected_trial_ids"}
        or contract["kind"] not in ("hosted_paid", "full_roster")
    ):
        raise ReportError("contract: expected hosted_paid or full_roster contract")

    canonical = _slots(contract["canonical_roster"], "contract.canonical_roster")
    by_id = {slot["trial_id"]: slot for slot in canonical}
    cells = {
        (s["provider"], s["model"], s["flow"], s["scenario"], s["repetition"])
        for s in canonical
    }
    if (
        len({s["campaign_id"] for s in canonical}) != 1
        or len(by_id) != len(canonical)
        or len(cells) != len(canonical)
    ):
        raise ReportError("contract: expected one campaign and unique original cells/IDs")
    ids = contract["selected_trial_ids"]
    if (
        type(ids) is not list
        or not ids
        or not all(_identifier(i) and i in by_id for i in ids)
        or len(set(ids)) != len(ids)
    ):
        raise ReportError("contract.selected_trial_ids: expected unique original IDs")
    selected = [by_id[i] for i in ids]

    if type(manifest) is not dict:
        raise ReportError("manifest: expected an object")
    expected_roster = selected if contract["kind"] == "hosted_paid" else canonical
    for field, expected in (
        ("all_initial_slots", expected_roster),
        ("selected", selected),
    ):
        # Compare only after validating exact scalar types (True == 1 in Python).
        if _slots(manifest.get(field), f"manifest.{field}") != expected:
            raise ReportError(f"manifest.{field}: differs from pinned ordered originals")
    return selected


def _rows(selected: list[Assignment], evidence: object) -> list[Row]:
    if type(evidence) is not list:
        raise ReportError("evidence: expected a list of reviewed records")
    rows: dict[str, Row] = {
        s["trial_id"]: {
            **s,
            "status": "no_evidence",
            "strict_success": None,
            "measured_cost_usd": None,
            "paired_eligible": False,
        }
        for s in selected
    }
    selected_by_id = {s["trial_id"]: s for s in selected}
    seen: set[str] = set()
    for i, record in enumerate(evidence):
        location = f"evidence[{i}]"
        if type(record) is not dict or record.keys() != {
            "assignment",
            "status",
            "strict_success",
            "measured_cost_usd",
        }:
            raise ReportError(f"{location}: invalid record fields")
        assignment = _slot(record["assignment"], location)
        trial_id = assignment["trial_id"]
        if trial_id in seen or selected_by_id.get(trial_id) != assignment:
            raise ReportError(f"{location}: duplicate or nonmatching selected assignment")
        seen.add(trial_id)
        status = record["status"]
        success = record["strict_success"]
        cost = record["measured_cost_usd"]
        if status not in ("scored", "technical_ungraded", "not_started"):
            raise ReportError(f"{location}: invalid evidence status")
        valid_success = type(success) is bool if status == "scored" else success is None
        if not valid_success:
            raise ReportError(f"{location}: strict_success disagrees with status")
        if cost is not None and (
            status == "not_started"
            or type(cost) is not str
            or _COST.fullmatch(cost) is None
        ):
            raise ReportError(f"{location}: invalid measured_cost_usd")
        row = rows[trial_id]
        row["status"] = status
        row["strict_success"] = success
        row["measured_cost_usd"] = cost
    return list(rows.values())


def _mark_paired(rows: list[Row]) -> None:
    cohorts = {(r["provider"], r["model"]) for r in rows}
    if len(cohorts) < 2:
        return
    scored: dict[tuple[str, str, int], list[Row]] = defaultdict(list)
    for row in rows:
        if row["status"] == "scored":
            scored[row["flow"], row["scenario"], row["repetition"]].append(row)
    for group in scored.values():
        # The contract already disallows duplicate cohort/case/repetition cells.
        if len(group) == len(cohorts):
            for row in group:
                row["paired_eligible"] = True


def build_report(contract: object, manifest: object, evidence: object) -> Report:
    """Verify, join, and summarize; missing evidence never shrinks the denominator."""
    rows = _rows(verify_assignments(contract, manifest), evidence)
    _mark_paired(rows)
    counts = Counter(row["status"] for row in rows)
    measured = sum(row["measured_cost_usd"] is not None for row in rows)
    return {
        "schema_version": 1,
        "summary": {
            "assigned": len(rows),
            "scored": counts["scored"],
            "strict_success": sum(row["strict_success"] is True for row in rows),
            "technical_ungraded": counts["technical_ungraded"],
            "not_started": counts["not_started"],
            "no_evidence": counts["no_evidence"],
            "measured_cost": measured,
            "unknown_cost": len(rows) - measured,
            "paired_eligible": sum(row["paired_eligible"] for row in rows),
        },
        "rows": rows,
    }


def _unique_object(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate member")
        result[key] = value
    return result


def _reject_constant(_value: str) -> None:
    raise ValueError("non-JSON constant")


def _read_json(path: Path, label: str) -> object:
    try:
        with path.open("rb") as stream:
            payload = stream.read(_MAX_INPUT_BYTES + 1)
        if len(payload) > _MAX_INPUT_BYTES:
            raise ReportError(f"{label}: JSON file exceeds 8 MiB")
        return json.loads(
            payload.decode("utf-8"),
            object_pairs_hook=_unique_object,
            parse_constant=_reject_constant,
        )
    except ReportError:
        raise
    except (OSError, ValueError, RecursionError):
        raise ReportError(f"{label}: expected a readable UTF-8 JSON file") from None


def _csv_label(value: str) -> str:
    # Start with known text rather than relying on CSV quoting or a spreadsheet
    # to retain an apostrophe. Reserve the prefix so the projection is reversible.
    prefix = "text: "
    first = value[0]
    if (
        first.isascii()
        and first.isalnum()
        and value.isprintable()
        and not value.startswith(prefix)
    ):
        return value
    return prefix + json.dumps(value)


def _write_csv(rows: list[Row]) -> None:
    columns: tuple[str, ...] = (
        *_ID_FIELDS,
        "repetition",
        "rerun_of",
        "series_id",
        "status",
        "strict_success",
        "measured_cost_usd",
        "paired_eligible",
    )
    writer: csv.DictWriter[str] = csv.DictWriter(
        sys.stdout, fieldnames=columns, lineterminator="\n"
    )
    writer.writeheader()
    for row in rows:
        values = {
            key: ("true" if value else "false") if type(value) is bool else value
            for key, value in row.items()
        }
        values["campaign_id"] = _csv_label(row["campaign_id"])
        if "series_id" in row:
            values["series_id"] = _csv_label(row["series_id"])
        writer.writerow(values)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--contract", required=True, type=Path)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--evidence", required=True, type=Path)
    parser.add_argument("--format", choices=("json", "csv"), default="json")
    args = parser.parse_args(argv)
    try:
        report = build_report(
            _read_json(args.contract, "contract"),
            _read_json(args.manifest, "manifest"),
            _read_json(args.evidence, "evidence"),
        )
    except ReportError as exc:
        parser.error(str(exc))
    if args.format == "csv":
        _write_csv(report["rows"])
    else:
        print(json.dumps(report, sort_keys=True, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
