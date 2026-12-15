# Phase C offline increment: materialized finality ordering (#62)

The first increment establishes independent fixtures for the Full-side finality
boundary before adding a No-Time transformer. The private
`_verify_materialized_finality_partition` check derives both sides of one
materialized finalization timer from Full instants, sequences and event IDs. It
does not call `Event.order_key` or use compiler outputs to derive expectations.
The candidate partition must cover exactly the supplied authored occurrences.
These local Full event IDs are **not** cross-arm correspondence keys.

The hand-written test matrix covers both sides by instant, by sequence at the
same instant, and by event ID at the same instant and sequence. It rejects
individual cross-cut moves, missing or extra entries, duplicate IDs and ambiguous
Full comparator keys. A separate Engine witness uses the unchanged Maintenance
V1 reference: `v1_e13` reopens the operation and cancels the first timer; the
second timer establishes finality; `v1_e18` arrives afterwards as a non-mutating
`AFTER_REPLAY_FINAL` audit. Removing only `v1_e18` leaves final business state
and invocation count unchanged. The comparison uses deterministic agents and
blocks outbound connections during the witness.

Run the focused checks from the repository root with the locked development
environment already installed:

```sh
uv run --offline --locked --no-sync pytest tests/test_stateful_time_removed_independence.py
```

This component neither identifies nor authenticates a cut on its own. The caller
must supply the cut and relevant materialized Full occurrences independently of
any candidate projection. This is not a reachability or liveness proof: the
complete fixture matrix, independently reconstructed closures and activation
identities, full correspondence/allowlist verifier, and arm-neutral projection
and `CommonOutcomeV1` are still required. The No-Time transformer and runtime,
reference/alternate/negative parity, and split-identity replay and Artifact 9
gates remain open. No existing arm, runtime, grader, artifact version or
historical evidence is changed. No provider execution is enabled or authorized.
