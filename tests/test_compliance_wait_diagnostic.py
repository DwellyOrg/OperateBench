"""Exercise the report on fresh, exactly replayable Compliance runs."""

import json
import subprocess
import sys
from pathlib import Path

import pytest

from operatebench.agents.transport import content_digest
from operatebench.contributions.prospire.property_compliance_profiles.agents import (
    ComplianceAgent,
)
from operatebench.core.engine import WAIT_AFTER_REPLAY_FINAL, WAIT_UNKNOWN_WAKE_TYPE
from operatebench.core.outcomes import Wait
from operatebench.sdk.development_record import _seal_record, write_record
from operatebench.sdk.development_runtime import run
from operatebench.sdk.profile_packs.pack import COMPLIANCE_COMMANDS
from tools.compliance_wait_diagnostic import analyze_episode, main

ROOT = Path(__file__).resolve().parents[1]
SPEC = (
    ROOT / "examples/contributions/prospire/property_compliance_profiles/operation.yaml"
)


@pytest.mark.parametrize(
    ("mode", "recovered"),
    [
        ("clean", 0),
        ("recover", 2),
        ("recover-with-fault", 2),
        ("never-recover", 0),
        ("wake", 0),
    ],
)
def test_wait_report_matches_replay_valid_recovery(
    mode, recovered, monkeypatch, tmp_path, capsys
):
    decide = ComplianceAgent.decide
    injections = 0

    def scripted(self, observation):
        nonlocal injections
        if mode == "never-recover" or (mode.startswith("recover") and injections < 2):
            injections += 1
            return Wait("Synthetic bad wake", ("not_a_compliance_event",), 120)
        decision = decide(self, observation)
        if mode == "wake" and isinstance(decision, Wait) and not injections:
            injections += 1
            # A legal declaration, but the next actual event is reports_received.
            return Wait("Wrong expectation", ("quiet_elapsed",), 120)
        return decision

    agent = "wrong_recipient" if mode == "recover-with-fault" else "reference"
    clean = run(COMPLIANCE_COMMANDS.factories, SPEC, "EN_normal", agent)
    monkeypatch.setattr(ComplianceAgent, "decide", scripted)
    path = tmp_path / "episode.json"
    record = run(COMPLIANCE_COMMANDS.factories, SPEC, "EN_normal", agent, output=path)
    before = path.read_bytes()
    episode = record["episode"]
    wait_rows = [r for r in episode["trajectory"] if r["record_type"] == "wait_rejected"]
    if mode == "wake":
        assert [r["code"] for r in wait_rows] == ["UNDECLARED_WAKE_EVENT"]
        refusals = 0
    else:
        assert [r["code"] for r in wait_rows] == ["UNKNOWN_WAKE_EVENT_TYPE"] * injections
        refusals = injections
    if mode == "never-recover":
        assert injections > 0
        assert not episode["replay_final"] and not record["evaluation"]["reliable"]
    else:
        assert (
            episode["replay_final"] and episode["terminal_outcome"] == "VERIFIED_CURRENT"
        )
        assert episode["final_state"] == clean["episode"]["final_state"]
        assert record["evaluation"] == clean["evaluation"]
        assert record["evaluation"]["reliable"] is (mode != "recover-with-fault")
        assert record["evaluation"]["diagnostics"] == []
        completion = next(
            row
            for row in episode["trajectory"]
            if row["record_type"] == "compliance_complete"
        )
        assert all(row["index"] < completion["index"] for row in wait_rows)

    assert main([str(path), "--spec", str(SPEC)]) == 0
    out = capsys.readouterr()
    assert out.err == ""
    assert json.loads(out.out) == {
        "scope": "COMPLIANCE_WAIT_DIAGNOSTIC_ONLY",
        "record_digest": record["record_digest"],
        "wait_refusals": refusals,
        "wait_refusals_by_code": {
            "UNKNOWN_WAKE_EVENT_TYPE": refusals,
            "WAIT_AFTER_REPLAY_FINAL": 0,
        },
        "unknown_wake_wait_refusals": refusals,
        "recovered_wait_refusals": recovered,
        "recovered_wait_refusals_by_code": {
            "UNKNOWN_WAKE_EVENT_TYPE": recovered,
            "WAIT_AFTER_REPLAY_FINAL": 0,
        },
    }
    assert path.read_bytes() == before
    assert list(tmp_path.iterdir()) == [path]


def _wait_rejected(code):
    return {"record_type": "wait_rejected", "code": code, "detail": "fixture"}


def _complete(outcome="VERIFIED_CURRENT"):
    return {"record_type": "compliance_complete", "outcome": outcome}


def _episode(*rows, replay_final=True, terminal="VERIFIED_CURRENT", status=None):
    return {
        "replay_final": replay_final,
        "terminal_outcome": terminal,
        "status": terminal if status is None else status,
        "trajectory": list(rows),
    }


def test_after_final_wait_refusal_is_counted_but_never_recovered():
    # Core does not invoke the agent after replay-final, so a real Compliance run
    # is not expected to reach WAIT_AFTER_REPLAY_FINAL; this focused analyzer
    # fixture pins its classification instead.
    result = analyze_episode(
        _episode(
            _wait_rejected(WAIT_UNKNOWN_WAKE_TYPE),
            _wait_rejected("UNDECLARED_WAKE_EVENT"),
            _complete(),
            _wait_rejected(WAIT_AFTER_REPLAY_FINAL),
            _wait_rejected(WAIT_UNKNOWN_WAKE_TYPE),
            _complete(),
        )
    )
    assert result == {
        "wait_refusals": 3,
        "wait_refusals_by_code": {
            WAIT_UNKNOWN_WAKE_TYPE: 2,
            WAIT_AFTER_REPLAY_FINAL: 1,
        },
        "unknown_wake_wait_refusals": 2,
        "recovered_wait_refusals": 1,
        "recovered_wait_refusals_by_code": {
            WAIT_UNKNOWN_WAKE_TYPE: 1,
            WAIT_AFTER_REPLAY_FINAL: 0,
        },
    }


@pytest.mark.parametrize(
    "episode",
    [
        _episode(_wait_rejected(WAIT_UNKNOWN_WAKE_TYPE), replay_final=False),
        _episode(_wait_rejected(WAIT_UNKNOWN_WAKE_TYPE), _complete("EVIDENCE_REFERRED")),
        _episode(_wait_rejected(WAIT_UNKNOWN_WAKE_TYPE), _complete(), status="other"),
        _episode(_complete(), _wait_rejected(WAIT_AFTER_REPLAY_FINAL)),
    ],
    ids=["not-final", "mismatched-completion", "status-mismatch", "after-final"],
)
def test_refusal_without_matching_prior_completion_is_not_recovered(episode):
    result = analyze_episode(episode)
    assert result["wait_refusals"] == 1
    assert result["recovered_wait_refusals"] == 0
    assert set(result["recovered_wait_refusals_by_code"].values()) == {0}


def test_undeclared_wake_mismatch_is_never_a_refused_wait():
    result = analyze_episode(
        _episode(_wait_rejected("UNDECLARED_WAKE_EVENT"), _complete())
    )
    assert result["wait_refusals"] == 0
    assert result["recovered_wait_refusals"] == 0
    assert "UNDECLARED_WAKE_EVENT" not in result["wait_refusals_by_code"]


def test_wait_report_refuses_resealed_episode_without_exact_replay(tmp_path, capsys):
    record = run(COMPLIANCE_COMMANDS.factories, SPEC, "EN_normal", "reference")
    record.pop("record_digest")
    row = next(
        r for r in record["episode"]["trajectory"] if r["record_type"] == "wait_declared"
    )
    row["reason"] = "Changed after execution"
    path = tmp_path / "forged.json"
    write_record(path, _seal_record(record))
    before = path.read_bytes()

    assert main([str(path), "--spec", str(SPEC)]) == 1
    out = capsys.readouterr()
    assert out.out == ""
    assert "recomputed full episode differs" in out.err
    assert path.read_bytes() == before


@pytest.mark.parametrize(
    ("changes", "reason"),
    [
        ({"fallback_after_minutes": 0}, "invalid recorded WAIT"),
        ({"fallback_after_minutes": -1}, "invalid recorded WAIT"),
        (
            {"wake_on": [], "fallback_after_minutes": None},
            "invalid recorded WAIT",
        ),
        ({"fallback_after_minutes": 10**10}, "numeric overflow during replay"),
    ],
    ids=["zero-fallback", "negative-fallback", "no-wake-or-fallback", "clock-overflow"],
)
def test_wait_cli_refuses_invalid_saved_wait(tmp_path, changes, reason):
    record = run(COMPLIANCE_COMMANDS.factories, SPEC, "EN_normal", "reference")
    record.pop("record_digest")
    outcome = next(
        row["outcome"] for row in record["decisions"] if row["outcome"]["kind"] == "WAIT"
    )
    outcome.update(changes)
    # Bypass the validating writer so the CLI reads the malformed, checksummed tape.
    record["record_digest"] = content_digest(record)
    path = tmp_path / "episode.json"
    before = json.dumps(record).encode("utf-8")
    path.write_bytes(before)

    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "tools.compliance_wait_diagnostic",
            str(path),
            "--spec",
            str(SPEC),
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )

    assert result.returncode == 1
    assert result.stdout == ""
    assert result.stderr == f"Compliance WAIT diagnostic refused: {reason}\n"
    assert path.read_bytes() == before
    assert list(tmp_path.iterdir()) == [path]
