# Offline assignment verification and reporting

From the repository or source distribution root, use Python 3.11+ (standard
library only):

```sh
python -m tools.assignment_report --contract contract.json \
  --manifest assignment.json --evidence evidence.json --format json
python -m tools.assignment_report --contract contract.json \
  --manifest assignment.json --evidence evidence.json --format csv
```

The tool reads three local UTF-8 JSON files (up to 8 MiB each) and writes to
stdout. Invalid input exits with status 2 and no report. Python callers can use
`tools.assignment_report.verify_assignments(contract, manifest)` without evidence,
or `build_report(contract, manifest, evidence)` for the same report as the JSON CLI.

## Inputs and trust boundary

- **Contract:** Supply an independently pinned `kind`, ordered `canonical_roster`,
  and nonempty ordered `selected_trial_ids`. The canonical roster is a single
  campaign's original assignments. For `hosted_paid`, both manifest arrays
  (`all_initial_slots` and `selected`) must exactly equal the pinned selection
  in order. For `full_roster`, `all_initial_slots` must exactly equal the ordered
  canonical roster, and `selected` must exactly equal the pinned selection.
  Use `full_roster` for the public producer's full roster layout. Manifest
  `mode` and other outer metadata are not authority and do not select a layout.
  Do not derive the contract from the manifest being checked.
- **Assignments:** Each slot has exactly the fields shown below, plus optional
  `series_id`. `campaign_id` is a nonempty string of up to 200 characters, as in
  the public campaign budget. Other identifiers start with an ASCII letter or
  digit and may also contain `. _ : / @ + -` (no spaces). `series_id` may also
  be the exact `<campaign_id>-<model>` value emitted by the Gemini roster.
  IDs are compared exactly, without trimming or normalization. `repetition` is
  a positive JSON integer; `rerun_of` must be `null`. Correction and rerun slots
  are out of scope.
- **Evidence:** Supply an array of already-reviewed records with the four fields
  shown below and a complete copy of the selected assignment in each. Duplicate
  or nonmatching records are errors. Status is `scored`, `technical_ungraded`, or
  `not_started`. Only `scored` takes a boolean `strict_success`; otherwise use
  `null`. `measured_cost_usd` is an unsigned plain decimal string (e.g. `"0"` or
  `"0.01"`) or `null` for unknown/unreported. `not_started` must have null cost.
  Use `[]` if there is no evidence.

The tool checks consistency with the supplied contract. It does not verify
custody, replay or regrade evidence, establish provider or billing provenance,
or authorize launches. It does not perform episode or SDK retries. An accepted
new turn is not a retry; an unknown submission is not retried or replaced.

## Reproducible example

Save the following as `contract.json`:

```json
{
  "kind": "full_roster",
  "canonical_roster": [
    {"campaign_id":"demo","trial_id":"t1","provider":"example","model":"a","flow":"demo-flow","scenario":"case-a","repetition":1,"rerun_of":null}
  ],
  "selected_trial_ids": ["t1"]
}
```

Create `assignment.json` with `all_initial_slots` and `selected` each containing
that same one-slot array. Save the following as `evidence.json`:

```json
[
  {
    "assignment": {"campaign_id":"demo","trial_id":"t1","provider":"example","model":"a","flow":"demo-flow","scenario":"case-a","repetition":1,"rerun_of":null},
    "status": "scored",
    "strict_success": true,
    "measured_cost_usd": "0"
  }
]
```

Both formats keep one row per selected original, in pinned order. JSON also
reports counts for the assigned denominator, statuses, strict successes, and
measured versus unknown costs. Missing records produce `no_evidence`, not
`not_started`, and have null grade and cost (empty cells in CSV). A measured
zero stays `0`. `paired_eligible` is secondary: a flow/scenario/repetition is
eligible only when every selected provider/model cohort has a scored row for it
and there are at least two such cohorts. It never filters the primary report
or implies that runs are comparable.

JSON preserves the exact IDs. In comma-delimited CSV, `campaign_id` and
`series_id` are written unchanged if they start with an ASCII letter or digit,
contain only printable ASCII characters, and do not start with `text: `
(including its trailing space). Otherwise the cell contains `text: ` followed
by an ASCII-escaped JSON string literal. This keeps the CSV writable under
ASCII stdout and prevents these cells from starting with a spreadsheet formula
or control prefix. A CSV reader can recover the original ID by JSON-decoding
the suffix of a cell with that prefix.
