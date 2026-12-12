# Phase C offline increment: finality activation identity (#62)

This increment follows the [materialized Full cut check](PHASE_C_OFFLINE_FINALITY_INCREMENT.md)
and implements the identity-ordering part of [No-Time protocol §2](STATEFUL_TIME_REMOVED_PROTOCOL.md#2-input-and-transformed-plan).
The private `_verify_finality_activations` accepts a common transition prefix and
cut-cause bindings supplied independently of the candidate. It derives the
immediate predecessor and one-based per-point accepted `COMPLETE` ordinal from
that prefix. It hashes the occurrence first and the activation second, then
checks the candidate's ordered activation/cancellation/finalization records
exactly. A refusal creates no activation; an accepted reopen cancels the exact
active ID; a finality cut must use the current ID. An incomplete prefix does
not imply cancellation or finality.

The offline golden vectors encode the RFC's symbolic digest domains as the
`domain` field in canonical JSON: `operatebench.notime.complete_occurrence.v1`
and `operatebench.notime.finality_activation.v1`. The private fixture records
are not a new wire schema. The verifier takes proposal/effect identities as
prior inputs. It does not derive or authenticate them, infer dispositions from
raw ledgers, or certify that the supplied prefix is complete. Full timestamps,
timer and event IDs, ledger offsets, compiler surrogates, and downstream
activation fields are not inputs to either preimage. This boundary cannot prove
that the upstream producer excluded them when constructing the input keys.

Frozen independent vectors cover repeated, equal proposal/effect identities at
one point and an accepted completion at a different point. The network-blocked
Engine witness runs V1 with one premature `COMPLETE`, verifies the refusal and
both accepted provisional completions, and checks that `v1_e13` cancels the
first Full timer while the second establishes finality. The witness labels those
transitions with fixture digests rather than claiming the production Full
ledger already emits common identities. It rejects a claim activating the
refused proposal or finalizing with the cancelled activation.

```sh
uv run --offline --locked --no-sync pytest \
  tests/test_stateful_time_removed_independence.py \
  tests/test_stateful_time_removed_activations.py
```

The next gate is to reconstruct the pre-cut conditional cause/predecessor
closure independently, starting with a finite Full fixture with a rejected
one-shot cause, an alternate live pre-cut cause, and a post-cut-only cause.
A materialized reference trace alone cannot provide that closure: e.g. V1's
`v1_e03` is scheduled relative to an accepted `request_supplier_visit` for
`work_cycle_1`, not at a fixed authored instant. The test trace sees what did
fire, not every statically admissible producer path. Neither this increment nor
the materialized cut check admits a No-Time plan, runs the No-Time arm, or
changes an existing runtime, grader, artifact version, or historical result.
