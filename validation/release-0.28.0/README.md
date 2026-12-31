# Release record: core 0.28.0

Release date: 2026-09-02 (Australia/Sydney)

The release that measured this package against a published comparator and found
it behind. Nothing that ships changed; what changed is what this project claims.

## The artifact

| File | Bytes | SHA-256 |
|---|---:|---|
| `protein_audit-0.28.0-py3-none-any.whl` | 2,409,404 | `d7eebea7da558638eb09c62496563efa960f357bde4efa70e1f42d9a4485d11d` |

Built with `pip wheel --no-deps`, installed into a clean virtual environment,
and verified to import and report 0.28.0 with no dependencies pulled in. 2.4 MB
against the 150 MB budget in `STORAGE_POLICY.md`.

**That hash cannot be reproduced, and neither can the one in any earlier
release record.** A zip stores modification times, so two builds of identical
source differ as files while every member stays byte-identical. The hash above
identifies one distributed file; it is not a function of the source and a
rebuild will not match it. From 0.29.0 the records quote a content digest that
is, and the demonstration is in
[`validation/release-artifact-0.29`](../release-artifact-0.29/release-artifact.json).

## What this release is

0.27.0 added capability. 0.28.0 added evidence, and most of it is negative. No
model file, no ranking, no CLI surface and no public API changed in this release.
Every entry below is a measurement, a record, or the infrastructure to reproduce
one.

That is unusual enough to state plainly: **a release in which the headline
findings are about the package losing** is not a failed release. It is the point
at which the project's claims became defensible.

## The findings, in the order they matter

**A published untrained method beats this package in the campaign regime, on two
corpora.** DDGun reaches AUC 0.735 against this package's 0.610 on 27 held
FireProtDB campaigns, and the margin widens on S669 (+0.223 AUC
[+0.070, +0.383]). All eight held FireProtDB comparisons favour DDGun and four
clear zero.

**This package beats chance in that regime on one corpus, and the second could
not confirm it.** +0.089 [+0.038, +0.151] on FireProtDB; +0.032 spanning zero on
seven S669 campaigns. The S669 interval contains the FireProtDB estimate, so it
is a failure to confirm rather than a refutation - but the same seven campaigns
resolved DDGun's advantage comfortably.

**Structure adds nothing on top of sequence.** DDGun3D differs from DDGun by one
contact term; one of sixteen paired comparisons clears zero, on a scope
containing training parents.

**The campaign regime itself is measurable without a wet lab.** Regrouping
literature-curated substitutions into `(parent, publication)` campaigns recovers
the sparse, pre-filtered set a purchase plate is drawn from, which no deep
mutational scan reproduces.

## The corrections

**Tier 1 of the held-set accounting was not empty.** `held-set-accounting-0.27`
said "no selection on the held set". Every learned head's `ranking_eligible` is
computed from a `release_gate_passed` flag evaluated on its own untouched test
split, and two of twenty-seven heads failed and are excluded. A predeclared
binary gate is a far weaker exposure than a search, and the design is right, but
the description was wrong.

**The ΔTm head is misnamed, not useless.** An earlier draft of the campaign
record called it worthless. It clears chance on ΔΔG campaigns and fails only on
its own endpoint.

**Two bugs in DDGun3D, found and reported.** `extract_3Dscores` hands one-based
neighbour positions to `potential_str`, which indexes positionally, so the
structural term reads the row after each neighbour and raises on a C-terminal
neighbour. Both the published behaviour and a corrected version are scored,
because reporting only the degraded one would have flattered this package.

## What did not change

No shipped ranking. The one change this evidence appeared to justify - dropping
the ΔTm head from the blended stability score - was measured before being made
and is not supported: one of sixteen comparisons clears zero with inconsistent
signs. `_order_clause` is untouched, and so is `rank_and_select_campaign`.

## Scope of the new evidence

One endpoint family, two corpora. The validated score is a tiebreaker in two of
the ten `--rank-profile` options and one of the five first-plate goals.
**Solubility, expression and activity have no campaign-regime evidence at all**,
and that is the largest remaining hole in this line of work.

## Reproducing it

`python scripts/reproduce_0_24.py --list` names the stage that rebuilds each
figure. Six new stages were added in this release; four need development assets
that are not committed - Swiss-Prot, RCSB structures, the FireProtDB export - and
say so when skipped.

Two records are deliberately not byte-reproducible and say so: the ranking-parse
profile, because it is wall-clock timing, and anything reading it.

## Sources

`validation/campaign-retrospective-0.27`, `validation/s669-replication-0.28`,
`validation/held-set-accounting-0.27`, `validation/ranking-parse-profile-0.27`.
