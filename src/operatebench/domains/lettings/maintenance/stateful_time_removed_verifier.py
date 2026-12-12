# SPDX-FileCopyrightText: 2026 OperateBench contributors
# SPDX-License-Identifier: Apache-2.0
"""Offline checks for the No-Time protocol, independent of the transform.

These checks take an already materialized Full cut or independently supplied
common runtime evidence. They do not authenticate evidence, expand conditionals,
or admit any plan or run.
"""

from __future__ import annotations

import hashlib
import re
from datetime import datetime
from typing import Literal

from operatebench.core.events import Event
from operatebench.jsonsafe import canonical_json_bytes

_UTC_INSTANT = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}Z")
_DIGEST = re.compile(r"[0-9a-f]{64}")
_Side = Literal["pre_finality", "post_finality"]


def _full_order_key(event: Event) -> tuple[datetime, int, str]:
    # Implement the RFC comparator independently of Event.order_key, the runtime
    # queue, and any future transform. Same-instant sequence and ID ties matter.
    if (
        type(event) is not Event
        or type(event.at) is not str
        or _UTC_INSTANT.fullmatch(event.at) is None
        or type(event.sequence) is not int
        or type(event.event_id) is not str
        or not event.event_id
    ):
        raise ValueError("FINALITY_CUT_UNCLASSIFIABLE")
    try:
        instant = datetime.fromisoformat(event.at)
    except ValueError:
        raise ValueError("FINALITY_CUT_UNCLASSIFIABLE") from None
    return instant, event.sequence, event.event_id


def _verify_materialized_finality_partition(
    cut: Event,
    authored_events: tuple[Event, ...],
    claimed_relations: dict[str, str],
) -> None:
    """Check both sides for exactly the supplied materialized Full occurrences.

    The caller independently supplies the relevant Full events and a selected
    finalization timer (not a timer reconstructed from a candidate projection).
    Full event IDs index this local check only; they are not correspondence keys.
    """
    cut_key = _full_order_key(cut)
    # The Full timer can be marked triggering; the accepted reducer's
    # replay-final disposition prevents a subject invocation, not this flag.
    if cut.event_type != "provisional_close_expired" or cut.caused_by != "timer":
        raise ValueError("FINALITY_CUT_UNCLASSIFIABLE")
    relations: dict[str, _Side] = {}
    for event in authored_events:
        key = _full_order_key(event)
        if key == cut_key:
            raise ValueError("FINALITY_CUT_AMBIGUOUS")
        if event.event_id == cut.event_id or event.event_id in relations:
            raise ValueError("DUPLICATE_EVENT_ID")
        if event.caused_by == "timer":
            raise ValueError("FINALITY_CUT_UNCLASSIFIABLE")
        relations[event.event_id] = "pre_finality" if key < cut_key else "post_finality"
    if relations != claimed_relations:
        raise ValueError("FINALITY_PARTITION_MISMATCH")


def _common_digest(value: object) -> str:
    if type(value) is not str or _DIGEST.fullmatch(value) is None:
        raise ValueError("FINALITY_ACTIVATION_UNCLASSIFIABLE")
    return value


def _verify_finality_activations(
    transitions: tuple[dict[str, str], ...],
    cut_cause_by_point: dict[str, str],
    claimed_records: tuple[dict[str, str], ...],
) -> None:
    """Check activation, cancellation and finalization against a common prefix.

    The caller independently supplies ordered common transitions from run start
    through at most finality (no post-terminal audit here), and the applicable
    cut cause for each completion point. Proposal/effect keys and the fact of
    their acceptance are upstream evidence, not supplied by the claims. This
    check does not prove that the upstream projection is complete or authentic.
    """
    if type(transitions) is not tuple or type(cut_cause_by_point) is not dict:
        raise ValueError("FINALITY_ACTIVATION_UNCLASSIFIABLE")
    for point_key, cause_key in cut_cause_by_point.items():
        _common_digest(point_key)
        _common_digest(cause_key)

    base_fields = {"kind", "transition_key"}
    complete_fields = base_fields | {
        "common_point_key",
        "proposal_key",
        "accepted_effect_key",
    }
    expected: list[dict[str, str]] = []
    ordinals: dict[str, int] = {}
    seen: set[str] = set()
    predecessor: str | None = None
    active: tuple[str, str] | None = None
    finalized = False
    for row in transitions:
        if finalized or type(row) is not dict or any(type(key) is not str for key in row):
            raise ValueError("FINALITY_ACTIVATION_UNCLASSIFIABLE")
        transition_key = _common_digest(row.get("transition_key"))
        kind = row.get("kind")
        if type(kind) is not str or transition_key in seen:
            raise ValueError("FINALITY_ACTIVATION_UNCLASSIFIABLE")
        if row.keys() != (
            complete_fields if kind == "accepted_complete" else base_fields
        ):
            raise ValueError("FINALITY_ACTIVATION_UNCLASSIFIABLE")

        record: tuple[str, str, str] | None = None
        if kind == "accepted_complete":
            if active is not None or predecessor is None:
                raise ValueError("FINALITY_ACTIVATION_UNCLASSIFIABLE")
            point = _common_digest(row["common_point_key"])
            proposal = _common_digest(row["proposal_key"])
            effect = _common_digest(row["accepted_effect_key"])
            cause = _common_digest(cut_cause_by_point.get(point))
            ordinal = ordinals.get(point, 0) + 1
            ordinals[point] = ordinal
            occurrence_key = hashlib.sha256(
                canonical_json_bytes(
                    {
                        "domain": "operatebench.notime.complete_occurrence.v1",
                        "common_point_key": point,
                        "proposal_key": proposal,
                        "accepted_effect_key": effect,
                        "predecessor_common_transition_key": predecessor,
                        "accepted_complete_ordinal_at_common_point": ordinal,
                    },
                    "No-Time COMPLETE occurrence",
                )
            ).hexdigest()
            activation_id = hashlib.sha256(
                canonical_json_bytes(
                    {
                        "domain": "operatebench.notime.finality_activation.v1",
                        "complete_occurrence_key": occurrence_key,
                        "accepted_effect_key": effect,
                        "provisional_close_common_cause_key": cause,
                    },
                    "No-Time finality activation",
                )
            ).hexdigest()
            active = (occurrence_key, activation_id)
            record = ("activated", *active)
        elif kind in {"accepted_reopen", "finality_cut"}:
            if active is None:
                raise ValueError("FINALITY_ACTIVATION_UNCLASSIFIABLE")
            finalized = kind == "finality_cut"
            record = ("finalized" if finalized else "cancelled", *active)
            active = None
        elif kind != "ordinary":
            raise ValueError("FINALITY_ACTIVATION_UNCLASSIFIABLE")

        seen.add(transition_key)
        predecessor = transition_key
        if record is not None:
            status, occurrence_key, activation_id = record
            expected.append(
                {
                    "kind": status,
                    "transition_key": transition_key,
                    "complete_occurrence_key": occurrence_key,
                    "provisional_close_activation_id": activation_id,
                }
            )

    if (
        type(claimed_records) is not tuple
        or any(
            type(row) is not dict
            or any(
                type(key) is not str or type(value) is not str
                for key, value in row.items()
            )
            for row in claimed_records
        )
        or tuple(expected) != claimed_records
    ):
        raise ValueError("FINALITY_ACTIVATION_MISMATCH")
