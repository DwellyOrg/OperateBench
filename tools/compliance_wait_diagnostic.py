"""Report recovered Compliance WAIT refusals without changing the saved grade."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from operatebench.core.engine import WAIT_AFTER_REPLAY_FINAL, WAIT_UNKNOWN_WAKE_TYPE
from operatebench.core.errors import SpecSchemaError, WaitContractError
from operatebench.sdk.development_record import read_record
from operatebench.sdk.development_runtime import DevelopmentRuntimeError, replay
from operatebench.sdk.profile_packs.pack import COMPLIANCE_COMMANDS

#: Core codes for a WAIT declaration Core actually refused. A wake mismatch
#: after an accepted WAIT (``UNDECLARED_WAKE_EVENT``) shares the ``wait_rejected``
#: record type but is not a refused declaration, so it is deliberately absent.
REFUSED_WAIT_CODES = (WAIT_UNKNOWN_WAKE_TYPE, WAIT_AFTER_REPLAY_FINAL)


def analyze_episode(episode: Mapping[str, Any]) -> dict[str, Any]:
    """Count refused WAIT declarations in ledger order.

    Pure projection over an episode mapping; it authenticates nothing. Only
    :func:`report` may apply it, after exact development replay.

    A refusal is recovered only if it precedes the first ``compliance_complete``
    receipt matching the terminal outcome of an episode that ended replay-final
    with status equal to that outcome. ``WAIT_AFTER_REPLAY_FINAL`` is by
    definition an after-final refusal and is never recovered.
    """
    terminal = episode["terminal_outcome"]
    completed = (
        episode["replay_final"]
        and terminal is not None
        and (episode["status"] == terminal)
    )
    by_code = dict.fromkeys(REFUSED_WAIT_CODES, 0)
    recovered_by_code = dict.fromkeys(REFUSED_WAIT_CODES, 0)
    pending = dict.fromkeys(REFUSED_WAIT_CODES, 0)
    finished = False
    for row in episode["trajectory"]:
        record_type = row["record_type"]
        if record_type == "wait_rejected":
            code = row.get("code")
            if code in by_code:
                by_code[code] += 1
                if not finished and code != WAIT_AFTER_REPLAY_FINAL:
                    pending[code] += 1
        elif (
            completed
            and not finished
            and record_type == "compliance_complete"
            and row.get("outcome") == terminal
        ):
            finished = True
            recovered_by_code = dict(pending)

    return {
        "wait_refusals": sum(by_code.values()),
        "wait_refusals_by_code": by_code,
        "unknown_wake_wait_refusals": by_code[WAIT_UNKNOWN_WAKE_TYPE],
        "recovered_wait_refusals": sum(recovered_by_code.values()),
        "recovered_wait_refusals_by_code": recovered_by_code,
    }


def report(record_path: Path, spec_path: Path) -> dict[str, Any]:
    """Project counts only after source-bound, zero-provider development replay."""
    try:
        record = read_record(record_path)
    except WaitContractError as exc:
        raise DevelopmentRuntimeError("invalid recorded WAIT") from exc
    try:
        replay(COMPLIANCE_COMMANDS.factories, spec_path, record)
    except OverflowError as exc:
        # A positive WAIT fallback can still exceed the simulated clock's
        # range. Do not infer the overflow's source or count an incomplete replay.
        raise DevelopmentRuntimeError("numeric overflow during replay") from exc
    # Replay proved exact equality of the saved episode and grade. Count the
    # original receipts in ledger order, not WAIT decisions or timestamps.
    return {
        "scope": "COMPLIANCE_WAIT_DIAGNOSTIC_ONLY",
        "record_digest": record["record_digest"],
        **analyze_episode(record["episode"]),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("record", type=Path, help="saved Compliance development-run JSON")
    parser.add_argument(
        "--spec", required=True, type=Path, help="matching Compliance spec"
    )
    args = parser.parse_args(argv)
    try:
        result = report(args.record, args.spec)
    except (DevelopmentRuntimeError, SpecSchemaError, OSError) as exc:
        print(f"Compliance WAIT diagnostic refused: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
