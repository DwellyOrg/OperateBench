# SPDX-FileCopyrightText: 2026 OperateBench contributors
# SPDX-License-Identifier: Apache-2.0
"""Independent golden witnesses for the accepted-COMPLETE identity chain."""

from __future__ import annotations

import socket
from pathlib import Path

import pytest

from operatebench.core.engine import Engine
from operatebench.core.outcomes import Complete
from operatebench.core.protocol import AgentObservation
from operatebench.domains.lettings.maintenance import (
    stateful_time_removed_verifier as verifier,
)
from operatebench.domains.lettings.maintenance.agents import build_agent
from operatebench.domains.lettings.maintenance.operation import MaintenanceOperation
from operatebench.domains.lettings.maintenance.spec import load_spec

POINT, PROPOSAL, EFFECT, CLOSE = (character * 64 for character in "abcd")
OTHER_POINT, OTHER_CLOSE = "e" * 64, "f" * 64
BEFORE, FIRST, REOPEN, INTERVENING, SECOND, CUT = (
    character * 64 for character in "123456"
)
SPECS = {POINT: CLOSE, OTHER_POINT: OTHER_CLOSE}


def _complete(key: str, point: str = POINT) -> dict[str, str]:
    return {
        "transition_key": key,
        "kind": "accepted_complete",
        "common_point_key": point,
        "proposal_key": PROPOSAL,
        "accepted_effect_key": EFFECT,
    }


# The refused first proposal is ordinary non-activation evidence. Another ordinary
# transition between reopen and the second acceptance is its immediate predecessor.
TRANSITIONS = (
    {"transition_key": BEFORE, "kind": "ordinary"},
    _complete(FIRST),
    {"transition_key": REOPEN, "kind": "accepted_reopen"},
    {"transition_key": INTERVENING, "kind": "ordinary"},
    _complete(SECOND),
    {"transition_key": CUT, "kind": "finality_cut"},
)

# Frozen SHA-256 vectors for canonical JSON independently encoded from the RFC
# field names. v1 tags are spelled out in the increment note, not imported here.
FIRST_OCCURRENCE = "3be71c01fef05f8c77ddf90983d0d9d2d56bd5ec6df299f809733ca4848dad67"
FIRST_ACTIVATION = "89977516a453017b15bde8390b0e60b4ac09bc70ee19fd32d6090111d27313e6"
SECOND_OCCURRENCE = "fda1e2bed2b21a0216a5bfff61eb9b1f4695c67bd7851751ac36f9d19e2def02"
SECOND_ACTIVATION = "747f2e3c2a1756f56ad44603f96412238fc8b6edcad926c82723df8e4aa0f910"
OTHER_OCCURRENCE = "0d6c6410400a979c497cf8459a617ae2fb2443ad102ea90dc2c94ea468fb45b5"
OTHER_ACTIVATION = "5a323dc2b8573368aa35d58fec0e1a0cfc8b61d62c1e0bb6b322092d9a050ab2"


def _claim(kind: str, key: str, occurrence: str, activation: str) -> dict[str, str]:
    return {
        "kind": kind,
        "transition_key": key,
        "complete_occurrence_key": occurrence,
        "provisional_close_activation_id": activation,
    }


EXPECTED = (
    _claim("activated", FIRST, FIRST_OCCURRENCE, FIRST_ACTIVATION),
    _claim("cancelled", REOPEN, FIRST_OCCURRENCE, FIRST_ACTIVATION),
    _claim("activated", SECOND, SECOND_OCCURRENCE, SECOND_ACTIVATION),
    _claim("finalized", CUT, SECOND_OCCURRENCE, SECOND_ACTIVATION),
)


def test_equal_completion_content_creates_distinct_activations_after_reopen() -> None:
    verifier._verify_finality_activations(TRANSITIONS, SPECS, EXPECTED)
    # A prefix with a live activation is not already final or implicitly cancelled.
    verifier._verify_finality_activations(TRANSITIONS[:2], SPECS, EXPECTED[:1])
    verifier._verify_finality_activations(TRANSITIONS[:1], SPECS, ())
    verifier._verify_finality_activations((), {}, ())


def test_ordinal_is_per_common_point() -> None:
    other = (
        *EXPECTED[:2],
        _claim("activated", SECOND, OTHER_OCCURRENCE, OTHER_ACTIVATION),
        _claim("finalized", CUT, OTHER_OCCURRENCE, OTHER_ACTIVATION),
    )
    trace = (*TRANSITIONS[:4], _complete(SECOND, OTHER_POINT), TRANSITIONS[-1])
    verifier._verify_finality_activations(trace, SPECS, other)
    with pytest.raises(ValueError, match=r"^FINALITY_ACTIVATION_MISMATCH$"):
        verifier._verify_finality_activations(trace, SPECS, EXPECTED)


@pytest.mark.parametrize(
    "claims",
    (
        EXPECTED[1:],
        (*EXPECTED[:1], *EXPECTED),
        (EXPECTED[1], EXPECTED[0], *EXPECTED[2:]),
        (
            *EXPECTED[:2],
            _claim("activated", SECOND, FIRST_OCCURRENCE, FIRST_ACTIVATION),
            EXPECTED[3],
        ),
        (
            EXPECTED[0],
            _claim("cancelled", REOPEN, SECOND_OCCURRENCE, SECOND_ACTIVATION),
            *EXPECTED[2:],
        ),
        (*EXPECTED[:3], _claim("finalized", CUT, FIRST_OCCURRENCE, FIRST_ACTIVATION)),
        ({**EXPECTED[0], "timer_id": "runtime-timer"}, *EXPECTED[1:]),
    ),
    ids=(
        "omitted",
        "extra",
        "reordered",
        "reused_id",
        "wrong_cancel",
        "stale_cut",
        "extra_field",
    ),
)
def test_rejects_candidate_lifecycle_drift(claims: tuple[dict[str, str], ...]) -> None:
    with pytest.raises(ValueError, match=r"^FINALITY_ACTIVATION_MISMATCH$"):
        verifier._verify_finality_activations(TRANSITIONS, SPECS, claims)


@pytest.mark.parametrize(
    ("transitions", "specs"),
    (
        (TRANSITIONS[1:], SPECS),
        (TRANSITIONS, {OTHER_POINT: OTHER_CLOSE}),
        (TRANSITIONS, {POINT: "D" * 64}),
        (
            (
                *TRANSITIONS[:3],
                {**TRANSITIONS[3], "transition_key": BEFORE},
                *TRANSITIONS[4:],
            ),
            SPECS,
        ),
        ((*TRANSITIONS[:2], _complete(SECOND), *TRANSITIONS[2:]), SPECS),
        (TRANSITIONS[2:], SPECS),
        ((*TRANSITIONS[:3], TRANSITIONS[-1]), SPECS),
        ((*TRANSITIONS, {"transition_key": "7" * 64, "kind": "ordinary"}), SPECS),
        ((TRANSITIONS[0], {**TRANSITIONS[1], "kind": "rejected_complete"}), SPECS),
        (
            (
                TRANSITIONS[0],
                {**TRANSITIONS[1], "provisional_close_activation_id": FIRST_ACTIVATION},
            ),
            SPECS,
        ),
        ((TRANSITIONS[0], {**TRANSITIONS[1], "kind": "ordinary"}), SPECS),
        (
            (TRANSITIONS[0], {**TRANSITIONS[1], "accepted_effect_key": "bad-digest"}),
            SPECS,
        ),
    ),
    ids=(
        "no_predecessor",
        "no_spec",
        "noncanonical_digest",
        "duplicate_transition",
        "already_active",
        "orphan_reopen",
        "orphan_cut",
        "after_finality",
        "unknown_transition",
        "identity_cycle_field",
        "effect_fields_on_ordinary",
        "malformed_effect_key",
    ),
)
def test_rejects_inconsistent_or_open_ended_source_trace(
    transitions: tuple[dict[str, str], ...], specs: dict[str, str]
) -> None:
    with pytest.raises(ValueError, match=r"^FINALITY_ACTIVATION_UNCLASSIFIABLE$"):
        verifier._verify_finality_activations(transitions, specs, EXPECTED)


@pytest.mark.parametrize(
    ("field", "replacement"),
    (
        ("transition_key", "7" * 64),
        ("proposal_key", "8" * 64),
        ("accepted_effect_key", "9" * 64),
    ),
)
def test_each_predecessor_and_effect_input_is_load_bearing(
    field: str, replacement: str
) -> None:
    index = 3 if field == "transition_key" else 4
    changed = (
        *TRANSITIONS[:index],
        {**TRANSITIONS[index], field: replacement},
        *TRANSITIONS[index + 1 :],
    )
    with pytest.raises(ValueError, match=r"^FINALITY_ACTIVATION_MISMATCH$"):
        verifier._verify_finality_activations(changed, SPECS, EXPECTED)


def test_matching_cut_cause_is_load_bearing() -> None:
    with pytest.raises(ValueError, match=r"^FINALITY_ACTIVATION_MISMATCH$"):
        verifier._verify_finality_activations(
            TRANSITIONS, {**SPECS, POINT: "7" * 64}, EXPECTED
        )


def test_full_v1_reopen_cancels_the_first_activation_and_finalizes_the_second(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def forbid_network(*_args: object, **_kwargs: object) -> None:
        pytest.fail("deterministic Full witness must not connect")

    monkeypatch.setattr(socket.socket, "connect", forbid_network)
    monkeypatch.setattr(socket.socket, "connect_ex", forbid_network)
    monkeypatch.setattr(socket, "getaddrinfo", forbid_network)
    spec = load_spec(
        Path(__file__).resolve().parents[1]
        / "examples/operatebench/maintenance_v0_1.yaml"
    )
    agent = build_agent("reference")
    reference_decide = agent.decide

    def premature_once(_observation: AgentObservation) -> Complete:
        agent.decide = reference_decide
        return Complete(reason="premature completion probe")

    monkeypatch.setattr(agent, "decide", premature_once)
    outcome = Engine(
        MaintenanceOperation(spec, "V1"),
        agent,
        identity={"operation_instance_id": "opinst_" + "0" * 32},
    ).run()
    assert outcome.replay_final and outcome.status == "completed_successfully"
    rows = outcome.trajectory
    first_timer = "timer_provisional_close:work_cycle_2"
    second_timer = "timer_provisional_close:work_cycle_3"
    # Bind each hand-labelled lifecycle transition to Full causal evidence; a
    # request or terminal-looking row without its matching effect is not enough.
    indices = [
        i
        for i, row in enumerate(rows)
        if row["record_type"]
        in {"provisional_close_entered", "operation_reopened", "terminal_accepted"}
    ]
    first, reopen, second, cut = indices
    (refused,) = [
        i for i, row in enumerate(rows) if row["record_type"] == "terminal_rejected"
    ]
    assert rows[refused - 1]["record_type"] == "terminal_proposed"
    assert rows[refused]["code"] == "ACTION_WITHOUT_RETRIEVAL"
    assert refused < first
    for index, cycle, timer in (
        (first, "work_cycle_2", first_timer),
        (second, "work_cycle_3", second_timer),
    ):
        assert rows[index - 2]["record_type"] == "agent_outcome"
        assert rows[index - 2]["outcome"]["kind"] == "COMPLETE"
        assert rows[index - 1]["record_type"] == "terminal_proposed"
        assert rows[index]["record_type"] == "provisional_close_entered"
        assert rows[index]["cycle_id"] == cycle and rows[index]["replay_final"] is False
        assert rows[index + 1]["record_type"] == "timer_scheduled"
        assert rows[index + 1]["event_id"] == timer
    assert rows[reopen - 1]["record_type"] == "timer_cancelled"
    assert rows[reopen - 1]["event_id"] == first_timer
    assert rows[reopen]["record_type"] == "operation_reopened"
    assert rows[reopen]["reopened_cycle_id"] == "work_cycle_2"
    assert (
        rows[reopen + 1]["event_id"] == "v1_e13"
        and rows[reopen + 1]["code"] == "REOPENED"
    )
    assert rows[cut]["record_type"] == "terminal_accepted"
    assert rows[cut]["replay_final"] is True and rows[cut]["cycle_id"] == "work_cycle_3"
    assert (
        rows[cut + 1]["event_id"] == second_timer and rows[cut + 1]["code"] == "FINALIZED"
    )

    # Fixture identities stand in for the not-yet-built common evidence projector.
    # They are not hashes of Full timers, times, work-cycle IDs or ledger offsets.
    refused_transition = {"kind": "ordinary", "transition_key": "7" * 64}
    by_record = {
        "terminal_rejected": iter((refused_transition,)),
        "terminal_proposed": iter((TRANSITIONS[0], TRANSITIONS[3])),
        "provisional_close_entered": iter(
            (_complete(FIRST), _complete(SECOND, OTHER_POINT))
        ),
        "operation_reopened": iter((TRANSITIONS[2],)),
        "terminal_accepted": iter((TRANSITIONS[5],)),
    }
    trace = tuple(
        next(by_record[row["record_type"]])
        for i, row in enumerate(rows)
        if i != refused - 1 and row["record_type"] in by_record
    )
    claims = (
        *EXPECTED[:2],
        _claim("activated", SECOND, OTHER_OCCURRENCE, OTHER_ACTIVATION),
        _claim("finalized", CUT, OTHER_OCCURRENCE, OTHER_ACTIVATION),
    )
    verifier._verify_finality_activations(trace, SPECS, claims)
    with pytest.raises(ValueError, match=r"^FINALITY_ACTIVATION_MISMATCH$"):
        verifier._verify_finality_activations(
            trace,
            SPECS,
            (_claim("activated", "7" * 64, FIRST_OCCURRENCE, FIRST_ACTIVATION), *claims),
        )
    with pytest.raises(ValueError, match=r"^FINALITY_ACTIVATION_MISMATCH$"):
        verifier._verify_finality_activations(
            trace,
            SPECS,
            (*claims[:3], _claim("finalized", CUT, FIRST_OCCURRENCE, FIRST_ACTIVATION)),
        )
