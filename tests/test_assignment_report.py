"""Synthetic controls for the offline assignment report (no campaign execution)."""

import copy
import csv
import io
import json
import os
import subprocess
import sys

import pytest

from tools import assignment_report as report
from tools.three_flow_campaign import assignments
from tools.three_flow_profiles import GEMINI_ROSTER_PROFILE


def slot(trial_id, *, model="model-a", scenario="case-a"):
    return {
        "campaign_id": "example",
        "trial_id": trial_id,
        "provider": "example-provider",
        "model": model,
        "flow": "example-flow",
        "scenario": scenario,
        "repetition": 1,
        "rerun_of": None,
    }


def contract_and_manifest(kind):
    canonical = [
        slot("first"),
        slot("second", scenario="case-b"),
        slot("third", model="model-b"),
    ]
    selected = [canonical[2], canonical[0]]
    contract = {
        "kind": kind,
        "canonical_roster": canonical,
        "selected_trial_ids": ["third", "first"],
    }
    manifest = {
        "mode": "not-trusted",
        "all_initial_slots": selected if kind == "hosted_paid" else canonical,
        "selected": selected,
    }
    # Round-trip like the CLI: independent arrays even when their values agree.
    return contract, json.loads(json.dumps(manifest))


@pytest.mark.parametrize("kind", ["hosted_paid", "full_roster"])
def test_contract_selects_which_exact_ordered_roster_to_verify(kind):
    contract, manifest = contract_and_manifest(kind)
    selected = report.verify_assignments(contract, manifest)
    assert [row["trial_id"] for row in selected] == ["third", "first"]
    selected[0]["scenario"] = "edited"
    assert contract["canonical_roster"][2]["scenario"] == "case-a"


@pytest.mark.parametrize(
    ("campaign_id", "roster_profile"),
    [
        ("Quarterly baseline", "legacy-v1"),
        ("Quarterly baseline", GEMINI_ROSTER_PROFILE),
        ("四" * 200, GEMINI_ROSTER_PROFILE),
    ],
    ids=["legacy-spaces", "gemini-spaces", "gemini-200-unicode"],
)
def test_verifies_exact_campaign_ids_from_the_public_producer(
    campaign_id, roster_profile
):
    roster = assignments(campaign_id, roster_profile)
    selected = roster[:1]
    contract = {
        "kind": "full_roster",
        "canonical_roster": roster,
        "selected_trial_ids": [selected[0]["trial_id"]],
    }
    manifest = {
        "all_initial_slots": copy.deepcopy(roster),
        "selected": copy.deepcopy(selected),
    }
    assert report.verify_assignments(contract, manifest) == selected

    relabeled = assignments(campaign_id[:-1] + "!", roster_profile)
    manifest["selected"] = relabeled[:1]
    with pytest.raises(report.ReportError, match=r"manifest\.selected: differs"):
        report.verify_assignments(contract, manifest)


def test_rejects_campaign_id_over_producer_limit():
    original = slot("first")
    original["campaign_id"] = "a" * 201
    contract = {
        "kind": "full_roster",
        "canonical_roster": [original],
        "selected_trial_ids": ["first"],
    }
    manifest = {"all_initial_slots": [original], "selected": [original]}
    with pytest.raises(report.ReportError, match=r"contract\.canonical_roster"):
        report.verify_assignments(contract, manifest)


@pytest.mark.parametrize("kind", ["hosted_paid", "full_roster"])
def test_other_roster_shape_refused_even_when_manifest_claims_that_mode(kind):
    contract, manifest = contract_and_manifest(kind)
    other = "full_roster" if kind == "hosted_paid" else "hosted_paid"
    manifest.update(contract_and_manifest(other)[1])
    manifest["mode"] = other
    with pytest.raises(report.ReportError, match="all_initial_slots"):
        report.verify_assignments(contract, manifest)


@pytest.mark.parametrize("field", ["all_initial_slots", "selected"])
@pytest.mark.parametrize(
    "mutation",
    [
        "missing",
        "extra",
        "duplicate",
        "shuffled",
        "relabeled",
        "boolean",
        "float",
        "rerun",
    ],
)
def test_manifest_must_match_pinned_originals(field, mutation):
    contract, manifest = contract_and_manifest("hosted_paid")
    rows = manifest[field]
    if mutation == "missing":
        rows.pop()
    elif mutation == "extra":
        rows.append(contract["canonical_roster"][1])
    elif mutation == "duplicate":
        rows[1] = rows[0]
    elif mutation == "shuffled":
        rows.reverse()
    elif mutation == "relabeled":
        rows[0]["model"] = "other"
    elif mutation == "boolean":
        rows[0]["repetition"] = True
    elif mutation == "float":
        rows[0]["repetition"] = 1.0
    elif mutation == "rerun":
        rows[0]["rerun_of"] = "first"
    with pytest.raises(report.ReportError, match=field):
        report.verify_assignments(contract, manifest)


@pytest.mark.parametrize(
    "mutation",
    [
        "unknown",
        "duplicate_selection",
        "duplicate_trial",
        "duplicate_cell",
        "mode",
        "foreign_campaign",
    ],
)
def test_contract_must_be_consistent(mutation):
    contract, manifest = contract_and_manifest("full_roster")
    if mutation == "unknown":
        contract["selected_trial_ids"].append("foreign")
    elif mutation == "duplicate_selection":
        contract["selected_trial_ids"].append("first")
    elif mutation == "duplicate_trial":
        contract["canonical_roster"].append(slot("first", scenario="case-c"))
    elif mutation == "duplicate_cell":
        contract["canonical_roster"].append(slot("alias"))
    elif mutation == "foreign_campaign":
        contract["canonical_roster"][1]["campaign_id"] = "foreign"
    else:
        contract["kind"] = "unknown"
    with pytest.raises(report.ReportError, match="contract"):
        report.verify_assignments(contract, manifest)


def evidence(assignment, status, *, success=None, cost=None):
    return {
        "assignment": assignment,
        "status": status,
        "strict_success": success,
        "measured_cost_usd": cost,
    }


def reporting_inputs():
    trials = [
        slot("a"),
        slot("b", model="model-b"),
        slot("c", scenario="case-b"),
        slot("d", scenario="case-c"),
        slot("e", scenario="case-d"),
        slot("f", scenario="case-e"),
    ]
    contract = {
        "kind": "full_roster",
        "canonical_roster": trials,
        "selected_trial_ids": ["a", "b", "c", "d", "e", "f"],
    }
    manifest = {"all_initial_slots": trials, "selected": trials}
    receipts = [
        evidence(trials[5], "scored", success=True),
        evidence(trials[3], "technical_ungraded", cost="0.01"),
        evidence(trials[2], "not_started"),
        evidence(trials[1], "scored", success=False),
        evidence(trials[0], "scored", success=True, cost="0"),
    ]
    return contract, manifest, receipts


def test_report_counts_every_assignment_and_does_not_infer_absent_facts():
    contract, manifest, receipts = reporting_inputs()
    result = report.build_report(contract, manifest, receipts)
    rows = result["rows"]
    assert [r["trial_id"] for r in rows] == list("abcdef")
    assert [r["status"] for r in rows] == [
        "scored",
        "scored",
        "not_started",
        "technical_ungraded",
        "no_evidence",
        "scored",
    ]
    assert [r["strict_success"] for r in rows] == [True, False, None, None, None, True]
    assert [r["measured_cost_usd"] for r in rows] == ["0", None, None, "0.01", None, None]
    assert [r["paired_eligible"] for r in rows] == [
        True,
        True,
        False,
        False,
        False,
        False,
    ]
    assert result["summary"] == {
        "assigned": 6,
        "scored": 3,
        "strict_success": 2,
        "technical_ungraded": 1,
        "not_started": 1,
        "no_evidence": 1,
        "measured_cost": 2,
        "unknown_cost": 4,
        "paired_eligible": 2,
    }
    assert result == report.build_report(contract, manifest, receipts[::-1])


def test_empty_evidence_keeps_every_selected_row():
    contract, manifest = contract_and_manifest("full_roster")
    result = report.build_report(contract, manifest, [])
    assert result["summary"]["assigned"] == result["summary"]["no_evidence"] == 2
    assert [r["trial_id"] for r in result["rows"]] == ["third", "first"]


def test_ungraded_partner_excludes_both_rows_from_paired_analysis_only():
    contract, manifest, receipts = reporting_inputs()
    receipts[3]["status"] = "technical_ungraded"
    receipts[3]["strict_success"] = None
    summary = report.build_report(contract, manifest, receipts)["summary"]
    assert summary["assigned"] == 6
    assert summary["scored"] == 2
    assert summary["paired_eligible"] == 0


def test_optional_series_is_part_of_the_evidence_binding():
    contract, manifest, receipts = reporting_inputs()
    contract["canonical_roster"][0]["series_id"] = "example-series"
    row = report.build_report(contract, manifest, receipts)["rows"][0]
    assert row.get("series_id") == "example-series"
    receipts = copy.deepcopy(receipts)
    del receipts[-1]["assignment"]["series_id"]
    with pytest.raises(report.ReportError, match="nonmatching selected assignment"):
        report.build_report(contract, manifest, receipts)


@pytest.mark.parametrize(
    "mutation",
    [
        "unselected",
        "altered",
        "wrong_campaign",
        "duplicate",
        "non_bool",
        "ungraded_success",
        "fabricated_absence",
        "unstarted_cost",
        "numeric_cost",
        "negative_cost",
    ],
)
def test_report_refuses_inconsistent_evidence(mutation):
    contract, manifest, receipts = reporting_inputs()
    receipts = copy.deepcopy(receipts)
    if mutation == "unselected":
        contract["selected_trial_ids"].remove("f")
        manifest["selected"] = manifest["selected"][:-1]
    elif mutation == "altered":
        receipts[0]["assignment"]["model"] = "other"
    elif mutation == "wrong_campaign":
        receipts[0]["assignment"]["campaign_id"] = "other"
    elif mutation == "duplicate":
        receipts.append(receipts[0])
    elif mutation == "non_bool":
        receipts[0]["strict_success"] = 1
    elif mutation == "ungraded_success":
        receipts[1]["strict_success"] = False
    elif mutation == "fabricated_absence":
        receipts[2]["status"] = "no_evidence"
    elif mutation == "unstarted_cost":
        receipts[2]["measured_cost_usd"] = "0"
    elif mutation == "numeric_cost":
        receipts[0]["measured_cost_usd"] = 0
    elif mutation == "negative_cost":
        receipts[0]["measured_cost_usd"] = "-1"
    with pytest.raises(report.ReportError, match="evidence"):
        report.build_report(contract, manifest, receipts)


def run_cli(tmp_path, *, output_format):
    return subprocess.run(
        [
            sys.executable,
            "-m",
            "tools.assignment_report",
            "--contract",
            str(tmp_path / "contract.json"),
            "--manifest",
            str(tmp_path / "manifest.json"),
            "--evidence",
            str(tmp_path / "evidence.json"),
            "--format",
            output_format,
        ],
        capture_output=True,
        env={**os.environ, "PYTHONIOENCODING": "ascii"},
        text=True,
        check=False,
    )


def write_inputs(tmp_path):
    for name, value in zip(
        ("contract", "manifest", "evidence"), reporting_inputs(), strict=True
    ):
        (tmp_path / f"{name}.json").write_text(json.dumps(value), encoding="utf-8")


def test_cli_json_csv_agree_and_keep_zero_distinct_from_unknown(tmp_path):
    write_inputs(tmp_path)
    result = run_cli(tmp_path, output_format="json")
    table = run_cli(tmp_path, output_format="csv")
    assert result.returncode == table.returncode == 0
    assert result.stderr == table.stderr == ""
    assert result.stdout == run_cli(tmp_path, output_format="json").stdout
    assert table.stdout == run_cli(tmp_path, output_format="csv").stdout
    rows = list(csv.DictReader(io.StringIO(table.stdout)))
    payload = json.loads(result.stdout)
    assert [r["trial_id"] for r in rows] == [r["trial_id"] for r in payload["rows"]]
    assert [r["measured_cost_usd"] for r in rows] == ["0", "", "", "0.01", "", ""]
    assert [r["strict_success"] for r in rows] == ["true", "false", "", "", "", "true"]
    assert payload["summary"]["assigned"] == 6


@pytest.mark.parametrize(
    ("campaign_id", "escaped"),
    [
        ("Quarterly baseline", False),
        ("Quarterly, baseline", False),
        ("Baseline \u56db", True),
        ("+ Quarterly baseline", True),
        ("- Quarterly baseline", True),
        ("= Quarterly baseline", True),
        ("@ Quarterly baseline", True),
        (" \tQuarterly baseline", True),
        ("Quarterly\r\nbaseline", True),
        ("\uff1d Quarterly baseline", True),
        ("text: Quarterly baseline", True),
    ],
)
def test_cli_preserves_json_ids_but_escapes_unsafe_csv_labels(
    tmp_path, campaign_id, escaped
):
    original = slot("first")
    original["campaign_id"] = campaign_id
    original["series_id"] = f"{campaign_id}-{original['model']}"
    contract = {
        "kind": "full_roster",
        "canonical_roster": [original],
        "selected_trial_ids": ["first"],
    }
    manifest = {"all_initial_slots": [original], "selected": [original]}
    for name, value in (("contract", contract), ("manifest", manifest), ("evidence", [])):
        (tmp_path / f"{name}.json").write_text(json.dumps(value), encoding="utf-8")

    result = run_cli(tmp_path, output_format="json")
    table = run_cli(tmp_path, output_format="csv")
    assert result.returncode == table.returncode == 0
    assert result.stderr == table.stderr == ""
    [json_row] = json.loads(result.stdout)["rows"]
    [csv_row] = csv.DictReader(io.StringIO(table.stdout))
    for key in ("campaign_id", "series_id"):
        value = original[key]
        assert json_row[key] == value
        assert csv_row[key] == (f"text: {json.dumps(value)}" if escaped else value)
        if escaped:
            assert json.loads(csv_row[key].removeprefix("text: ")) == value
    assert csv_row["trial_id"] == "first"


@pytest.mark.parametrize("bad", ['{"ignored": 1, "ignored": 2}', '{"ignored": NaN}'])
def test_cli_rejects_bad_json_without_echoing_input_or_output(tmp_path, bad):
    write_inputs(tmp_path)
    (tmp_path / "manifest.json").write_text(bad, encoding="utf-8")
    result = run_cli(tmp_path, output_format="json")
    assert result.returncode == 2
    assert result.stdout == ""
    assert "manifest" in result.stderr
    assert "ignored" not in result.stderr
