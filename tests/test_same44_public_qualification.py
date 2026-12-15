"""Bounded Same44 pipeline proof. Generates only fresh SDK-mock evidence."""

from __future__ import annotations

import json
import socket
from collections import defaultdict
from decimal import Decimal
from hashlib import sha256
from pathlib import Path
from typing import Any

import pytest

from operatebench.agents.transport import content_digest
from tools.assignment_report import ReportError, build_report, verify_assignments
from tools.three_flow_campaign import assignments, run_offline
from tools.three_flow_mock import SDKMockTransport
from tools.three_flow_runtime import Trial, replay_trial

CAMPAIGN = "same44-synthetic-qualification"
CASES = (
    ("initial-011-00", "maintenance", "V1"),
    ("initial-011-03", "commerce", "UK_NORMAL"),
    ("initial-011-19", "compliance", "EN_normal"),
)
# Pin the public legacy-v1 roster for CAMPAIGN, independently of the manifest
# under test. SHA-256 of sorted-key compact JSON followed by one newline.
ROSTER_SHA256 = "1c31a2b4234dfc9ede29beaea14e332cbce2666d9d5253ad37c5b4e4fc57ef55"
ORIGIN = "SDK_MOCK_NOT_LLM"


def _json(path: Path) -> Any:
    return json.loads(path.read_bytes())


def _json_sha(value: Any) -> str:
    raw = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return sha256((raw + "\n").encode()).hexdigest()


def test_public_same44_slice(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def no_network(*args: object, **kwargs: object) -> None:
        pytest.fail("qualification must not open a network connection")

    monkeypatch.setattr(socket.socket, "connect", no_network)
    monkeypatch.setattr(socket.socket, "connect_ex", no_network)
    monkeypatch.setattr(socket, "getaddrinfo", no_network)
    calls = 0
    original_handle = SDKMockTransport.handle

    def counted_handle(self: SDKMockTransport, request: Any) -> Any:
        nonlocal calls
        calls += 1
        return original_handle(self, request)

    monkeypatch.setattr(SDKMockTransport, "handle", counted_handle)
    roster = assignments(CAMPAIGN)
    assert _json_sha(roster) == ROSTER_SHA256
    contract = {
        "kind": "full_roster",
        "canonical_roster": roster,
        "selected_trial_ids": [trial_id for trial_id, _, _ in CASES],
    }
    by_id = {slot["trial_id"]: slot for slot in roster}
    selection = [by_id[trial_id] for trial_id, _, _ in CASES]
    root = tmp_path.resolve() / "synthetic"
    run_offline(root, campaign_id=CAMPAIGN, slots=selection, workers=1)
    mock_calls = calls

    manifest = _json(root / "assignment.json")
    assert verify_assignments(contract, manifest) == selection
    with pytest.raises(ReportError, match=r"manifest\.selected: differs"):
        verify_assignments(contract, {**manifest, "selected": selection[::-1]})

    journal = (root / "campaign-budget.jsonl").read_bytes()
    terminal = _json(root / "terminal.json")
    assert terminal["complete"] is True and not terminal["pending_trial_ids"]
    assert terminal["journal_sha256"] == sha256(journal).hexdigest()
    entries: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_cell: dict[str, list[str]] = defaultdict(list)
    genesis, *rows = [json.loads(line) for line in journal.splitlines()]
    assert genesis["kind"] == "genesis" and genesis["namespace"] == CAMPAIGN
    for entry in rows:
        entries[entry["id"]].append(entry)
        if entry["kind"] == "reserve":
            by_cell[entry["cell"]].append(entry["id"])
    assert set(by_cell) == set(contract["selected_trial_ids"])
    assert len(entries) == sum(map(len, by_cell.values())) == mock_calls > 0

    cost_total = Decimal(0)
    evidence: list[dict[str, Any]] = []
    closures = []
    for (trial_id, flow, scenario), slot in zip(CASES, selection, strict=True):
        trial = Trial(**_json(root / f"{trial_id}.binding.json"))
        closure = _json(root / f"{trial_id}.closure.json")
        record = _json(root / trial_id / "record.json")
        assert (trial.campaign_id, trial.trial_id, trial.flow, trial.scenario) == (
            CAMPAIGN,
            trial_id,
            flow,
            scenario,
        )
        assert trial.model == slot["model"] == "gpt-6-astra"
        assert record["provider"]["provider"] == slot["provider"] == "openai"
        assert closure["classification"] == "scored"
        assert record["evidence_origin"] == closure["evidence_origin"] == ORIGIN
        assert closure["eligible_for_live_results"] is False
        replay = replay_trial(
            trial, record, expected_record_digest=closure["record_digest"]
        )
        assert replay["provider_calls"] == 0
        assert replay["evaluation"] == closure["evaluation"]
        assert replay["evaluation"]["reliable"] is True
        turns = record["provider_turns"]
        assert len(turns) == replay["decisions_consumed"] > 0

        if trial_id == CASES[0][0]:
            # Even with a new matching digest, the edited grade must not replay.
            edited = {k: v for k, v in record.items() if k != "record_digest"}
            edited["evaluation"] = {**record["evaluation"], "reliable": False}
            edited["record_digest"] = content_digest(edited)
            with pytest.raises(ValueError, match="original evaluator result differs"):
                replay_trial(
                    trial, edited, expected_record_digest=edited["record_digest"]
                )

        # Cost oracle: fixture rates, actual mock response usage, and an
        # independent read of the settled reservations. Never reopen the journal.
        cost = Decimal(0)
        for turn, ident in zip(turns, by_cell[trial_id], strict=True):
            reserve, dispatch, rpc, settlement = entries[ident]
            assert [e["kind"] for e in entries[ident]] == [
                "reserve",
                "dispatch",
                "raw_rpc",
                "settle",
            ]
            assert (reserve["ir"], reserve["or"]) == ("1", "2")
            wire = turn["wire"]
            assert type(rpc["ordinal"]) is int and rpc["ordinal"] == 1
            assert (
                rpc["request_sha256"]
                == wire["request_sha256"]
                == sha256(wire["request_utf8"].encode()).hexdigest()
            )
            assert dispatch["payload_sha256"] == _json_sha(
                json.loads(wire["request_utf8"])
            )
            usage = json.loads(wire["response_utf8"])["usage"]
            i, o = usage["input_tokens"], usage["output_tokens"]
            assert all(type(count) is int and count >= 0 for count in (i, o))
            assert (
                (i, o)
                == (turn["input_tokens"], turn["output_tokens"])
                == (settlement["input"], settlement["output"])
            )
            expected = Decimal(i + 2 * o) / 1_000_000
            assert Decimal(turn["measured_usd"]) == expected
            cost += expected
        assert cost > 0
        assert (
            cost
            == Decimal(closure["known_cost_usd"])
            == Decimal(closure["estimated_usd"])
        )
        assert Decimal(closure["unknown_liability_usd"]) == 0
        cost_total += cost
        closures.append(closure)
        evidence.append(
            {
                "assignment": slot,
                "status": "scored",
                "strict_success": replay["evaluation"]["reliable"],
                "measured_cost_usd": format(cost, "f"),
            }
        )

    assert calls == mock_calls  # No SDK mock calls during playback either.

    report = build_report(contract, manifest, evidence)
    assert report["summary"] == {
        "assigned": 3,
        "scored": 3,
        "strict_success": 3,
        "technical_ungraded": 0,
        "not_started": 0,
        "no_evidence": 0,
        "measured_cost": 3,
        "unknown_cost": 0,
        "paired_eligible": 0,
    }
    assert [row["trial_id"] for row in report["rows"]] == contract["selected_trial_ids"]
    for row, item in zip(report["rows"], evidence, strict=True):
        expected_row = {
            **item["assignment"],
            **{
                key: item[key]
                for key in ("status", "strict_success", "measured_cost_usd")
            },
            "paired_eligible": False,
        }
        assert _json_sha(row) == _json_sha(expected_row)
    scorecard = _json(root / "scorecard.json")
    assert scorecard["scope"] == "OFFLINE_SDK_MOCK_NOT_LLM_RESULTS"
    assert scorecard["rows"] == closures
    assert terminal["rows_sha256"] == content_digest(closures)
    budget = scorecard["global_budget"]
    assert cost_total == Decimal(budget["known"]) == Decimal(budget["exposure"])
    assert Decimal(budget["pending"]) == Decimal(budget["unknown"]) == 0
    print(
        json.dumps(
            {
                "scope": scorecard["scope"],
                "mock_sdk_calls": mock_calls,
                "provider_calls": 0,
                "synthetic_cost_usd": format(cost_total, "f"),
                **report,
            },
            sort_keys=True,
            indent=2,
        )
    )
