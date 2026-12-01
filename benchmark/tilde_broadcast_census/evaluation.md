# Executed sampling census, 2026-11-30

This is baseline evidence at ReactiveKernels 0.1.441 / ReactiveKernelsPPL
0.1.287 (repository tree `40ec212f815ce9306167387c5d8c1973f262b9f4`), Julia
1.10.12, and Distributions 0.25.136. It does not test the repair branches.
The earlier [212-case table](results.md) records lowering only. All 116
forms it accepted have now been attempted through kernel construction and
prior/likelihood evaluation. The current case list has 219 forms, including
four additional power controls and three supplied-observation controls.

| Original accepted forms | Count | Evidence and interpretation |
| --- | ---: | --- |
| Evaluated densities agree with Julia | 71 | 70 in `accepted_reference.tsv`, plus corrected A30 in `followup_reference.tsv`; no unequal evaluated totals in this group |
| Execute while the strict Julia/Distributions reference errors | 25 | `remaining_reference.tsv`; nine concern the law type's broadcastability, so the count is not 25 violations of the broadcast algorithm |
| Execute without a complete Julia reference | 5 | E13/E13b/E13c (`Ordered`), G01 (`@scan`), J03 (LKJ representation adapter missing) |
| Execution fails despite Julia-valid supplied inputs | 5 | D03/D04 scalar definition factors; P01/P02/P04 dotted literal powers |
| Observation was not supplied | 3 | A15/C04/C07; the original reference used hypothetical bindings, not a comparable model evaluation |
| Other build/evaluation failures | 7 | A13, F13b/F13c/F13d, F14c, H06, X02; these also error in the strict Julia reference, and must not be reported as successful execution of an invalid form |

The first 79-case execution omitted A30's required integer state. Its raw
log and table retain that failure. The harness now supplies `k = [1, 3, 2]`
to both `constrain` and the prepared queries; the targeted rerun agrees with
Julia at the emitted constrained `w` and `k`. Replace only the A30 outcome
when counting the final 71 agreements.

A15/C04/C07 lower as responses with absent observations. Their separate
controls A15c/C04b/C07b supply the observation explicitly and all agree with
Julia. The original cases remain unchanged. This establishes evaluation
under conditioning; it does not establish latent declaration inference.

D03/D04 declare scalar `a` and `b`, define `t2 = a + b`, then use
`t2 .~ Normal(m, s)` or `t2 .~ Normal.(m, s)`. Both fail with
`an authored plate requires at least one batched argument`. The undotted
density-factor control D01 agrees. These two execution failures were hidden
by the original admission-only census and belong with the scalar-law repair.

P01/P02/P04 reproduce lost literal-power semantics for integer `n .^ -1`.
P03/P05/P06, the scalar `k ^ -1` cases, agree with Julia. P07/P08 use a
dynamic negative integer exponent and error in both implementations, as
expected. The generic comparison labels these controls as execution
failures; their matching errors are not new defects.

The nine executed type-contract differences are E01/E03/E12c/E12d/E14,
H01/H02, and H04/H05. The agreed design gives RK-owned law objects scalar
`broadcastable` behavior, while caller-owned types retain their own Julia
behavior and `Ref` explicitly shares an object. H04/H05 use a caller-owned
type with no scalar broadcast definition; they cannot be excused by changing
that foreign type's contract. The other sixteen executed strict-reference
errors cover actual constructor/tilde differences, including implicit
per-element treatment of an undotted scalar constructor's vector arguments.

X02 defines `vecfun` in the caller module but fails with `vecfun not defined`
during evaluation. This run does not establish its intended density or the
cause of that name-resolution failure. J03 does evaluate, but its matrix
representation of an LKJ factor is not accepted directly by Distributions'
Cholesky-valued law. The reference deliberately stops as unavailable instead
of reporting that adapter failure as rejection of the joint response.

## Evidence files and rerunning

| Files | Cases | Purpose |
| --- | --- | --- |
| `accepted_evaluation.log`, `accepted_reference.tsv` | Original 79 accepted by both admission checks | Raw first run, including the original missing integer state |
| `remaining_evaluation.log`, `remaining_reference.tsv` | Other 37 accepted by RKPPL | Executed meanings and failures beyond the agreement subset |
| `followup_evaluation.log`, `followup_reference.tsv` | A30, A15c, C04b, C07b | Explicit integer state and supplied observations; all four agree |
| `power_evaluation.log`, `power_reference.tsv` | P01–P08 | Literal versus dynamic, scalar versus dotted powers |
| `joint_refusal_evaluation.log` | J01–J04, lowering only, at ReactiveKernelsPPL 0.1.299 | Later change, not baseline: a vector sampling target is refused |

From ReactiveKernelsPPL 0.1.299 a `~` or `.~` statement whose left-hand side
is a vector literal is refused at lowering. J01 and J03 are then refused for
that reason, which agrees with Julia's error for both. The baseline tables
are unchanged: at 0.1.287, J01 was refused for its data factor and J03
lowered. `joint_refusal_evaluation.log` records the four J cases at 0.1.299
with `CENSUS_CASES=J01,J02,J03,J04 CENSUS_LOWER_ONLY=1`, run in a session
that had loaded that source, so it carries no wrapper receipt. J02 lowers as
a general row density and J04 as the structural joint response.

The raw logs contain constrained values and separate prior/likelihood
totals. The TSVs contain complete errors and named hand-written-density
matches, where available. Logs retain their wrapper exit receipts; a probe
exit of zero means it finished recording cases, not that every case passed.
The 79-case kernel run took 218 seconds wall time; the 37-case run took
128 seconds, both under a one-CPU cap. All checks here are small relative to the user's approximately one-hour
heavy-compute threshold.

Use an environment with the recorded RK/RKPPL versions for reproduction,
or explicitly record a repair candidate's versions when checking a fix.
`RKPPL_ENV` and `DIST_ENV` below denote those prepared environments. On the
managed fleet, wrap kernel runs in the normal bounded compute-token runner.

```sh
# Select exact ids for a repair; omitting CENSUS_CASES runs every defined case.
CENSUS_CASES=D01,D03,D04 julia --startup-file=no --project="$RKPPL_ENV" probes.jl > probe.log
CENSUS_CASES=D01,D03,D04 CENSUS_CHECK=1 julia --startup-file=no --project="$DIST_ENV" julia_reference.jl probe.log reference.tsv

# This supplied-state subset is green at the recorded baseline.
CENSUS_CASES=A30,A15c,C04b,C07b CENSUS_CHECK=1 julia --startup-file=no --project="$DIST_ENV" julia_reference.jl followup_evaluation.log followup_reference.tsv
julia --startup-file=no test_probe_records.jl
```

The dependency-free evidence tests pass 46 checks. Real CLI checks also
verify a successful scalar-power subset, a failing dotted-power subset,
and a synthetic accepted record with a missing observation: the last must
exit 1 as `REFERENCE FAILED`, even when the old default observation would
have made its density agree. Evaluated records never borrow default
bindings. Missing, incomplete, lower-only, failed, and unavailable-reference
records cannot pass `CENSUS_CHECK=1`.

These are prior-plus-likelihood values at one constrained point per case,
without a coordinate-transform Jacobian. They do not establish derivatives,
compiled backend parity, empty/ragged-input coverage, or correctness of the
repair candidates. The remaining lowered refusals retain their historical
admission evidence. `Ordered`, scan, and LKJ/joint-response reference adapters
remain explicit coverage gaps for repair acceptance.
