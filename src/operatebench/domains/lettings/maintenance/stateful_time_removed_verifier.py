# SPDX-FileCopyrightText: 2026 OperateBench contributors
# SPDX-License-Identifier: Apache-2.0
"""Offline checks for the No-Time protocol, independent of the transform.

This increment checks one already materialized Full finality cut. It does not
select or authenticate the cut, expand conditionals, or admit any plan or run.
"""

from __future__ import annotations

import re
from datetime import datetime
from typing import Literal

from operatebench.core.events import Event

_UTC_INSTANT = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}Z")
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
