# Release record: core 0.29.0

Release date: 2026-09-02 (Australia/Sydney)

Per-sequence characterisation, and the one ProtParam parameter this package never
had. **Unlike 0.28.0, this release changes what ships.**

## The artifact

**Content digest — this is the number to check.**

```
ae1db375b1882cbe37d15aaadbc438a973debae929f1c734d46ca72c7aa57ad2
```

SHA-256 over every member name and the SHA-256 of its contents, in sorted order.
It is a function of the source, so a rebuild from the same commit reproduces it.
`python scripts/verify_release_artifact.py --expect <digest>` rebuilds and checks.

**Wheel:** `protein_audit-0.29.0-py3-none-any.whl`, 2,411,894 bytes.

**The wheel's own SHA-256 is deliberately not quoted as verification.** A zip
stores modification times, so two builds of identical source produce different
files while every member stays byte-identical — demonstrated by building three
times: one size, one content digest, three file hashes. Every release record in
this project up to 0.28.0 quotes such a hash, and none of them can be checked by
anyone, including us. That is recorded in
[`validation/release-artifact-0.29`](../release-artifact-0.29/release-artifact.json)
rather than left for a reviewer to discover.

Built with `pip wheel --no-deps`, installed into a clean virtual environment, and
verified there to report 0.29.0, compute the instability index, and carry the
characterisation fields in the plate output — with no dependencies pulled in.
2.4 MB against the 150 MB budget in `STORAGE_POLICY.md`.

## Why this is a separate release from 0.28.0

0.28.0 was a release of evidence: no model file, no ranking, no CLI surface and
no public API changed, and its record says so. Work continued after it was cut,
and folding that work back into 0.28.0 would have made its record false — it
already was, briefly, along with a stale wheel hash, until this release
separated them.

The distinction is worth keeping. 0.28.0 is the release where measurement went
against this package and nothing shipped in response. 0.29.0 is a shipping
change.

## What changed

**Output schema.** `summary.csv`, `ranked.csv` and `plate-96.csv` each gain eight
columns: molecular weight, theoretical pI, net charge, GRAVY, aliphatic index,
instability index, and both extinction coefficients. Anything parsing these files
by column position rather than by name will need updating.

**Public surface.** `protein_audit.metrics.instability_index`,
`protein_audit.constants.DIPEPTIDE_INSTABILITY`, and a
`PHYSICOCHEMICAL_FIELDS` list in both `campaign` and `reporting`.
`protein_audit/__init__.py` is untouched.

**No new dependency, and no new computation on the screen path.** Seven of the
eight parameters were already being computed for every candidate and discarded
before the CSV was written. Only the instability index is new work, and it is a
sum over consecutive dipeptides.

## The instability index

It rests on Guruprasad's four hundred dipeptide weights, which is why it had been
left undone: `sequence_disorder` deliberately stopped short of it and the
aggregation scales for the same reason, because four hundred numbers written from
memory would be plausible and quietly wrong.

They were generated into `constants` from a published source rather than
transcribed. Copying them correctly and using them correctly are separate claims,
so the implementation was compared against an independent one across 6,786
sequences — worst absolute difference 3.1e-12. See
`validation/instability-index-0.28`.

One deliberate difference is asserted rather than tolerated: a one-residue
sequence has no dipeptide, and where the reference returns 0.0 — a value sitting
in the stable range, where there is none — this package returns nothing.

## A near-miss worth recording

Plate rows are built in two places, a helper for the diversity and uncertainty
roles and an inline dict for the ranked ones. Patching only the helper left five
of eight wells blank, and the check run at the time asked whether *any* row
carried a value, so it passed. The verification now requires every row to carry
every value, and a test counts the selection paths so a new one cannot be added
without the characterisation going missing.

## Sources

`validation/instability-index-0.28`, `validation/release-0.28.0`.
