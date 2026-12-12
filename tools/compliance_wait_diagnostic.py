"""Report recovered Compliance WAIT refusals without changing the saved grade."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from operatebench.core.engine import WAIT_UNKNOWN_WAKE_TYPE
from operatebench.core.errors import SpecSchemaError
from operatebench.sdk.development_record import read_record
from operatebench.sdk.development_runtime import DevelopmentRuntimeError, replay
from operatebench.sdk.profile_packs.pack import COMPLIANCE_COMMANDS


def report(record_path: Path, spec_path: Path) -> dict[str, str | int]:
    """Project counts only after source-bound, zero-provider development replay."""
    record = read_record(record_path)
    replay(COMPLIANCE_COMMANDS.factories, spec_path, record)
    # Replay proved exact equality of the saved episode and grade. Count the
    # original receipts in ledger order, not WAIT decisions or timestamps.
    episode = record["episode"]
    terminal = episode["terminal_outcome"]
    completed = (
        episode["replay_final"]
        and terminal is not None
        and (episode["status"] == terminal)
    )
    refusals = recovered = 0
    for row in episode["trajectory"]:
        if (
            row["record_type"] == "wait_rejected"
            and row.get("code") == WAIT_UNKNOWN_WAKE_TYPE
        ):
            refusals += 1
        elif (
            completed
            and row["record_type"] == "compliance_complete"
            and row.get("outcome") == terminal
        ):
            recovered = refusals

    return {
        "scope": "COMPLIANCE_WAIT_DIAGNOSTIC_ONLY",
        "record_digest": record["record_digest"],
        "unknown_wake_wait_refusals": refusals,
        "recovered_wait_refusals": recovered,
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
