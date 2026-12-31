# Model inventory: every head, its evidence, and its nearest published rival

Protein Audit 0.29.0 · 2026-09-02 (Australia/Sydney)

Twenty-eight trained heads ship across six model files. They predict different
things, are scored with different statistics, and are held against different test
sets.

A seventh file shipped until 0.26: `mutation_fitness_v1.json.gz`, a superseded
SGD model that no module loaded and no document described. It travelled in every
wheel because packaging globbed the model directory rather than listing it. The
count above went from twenty-nine to twenty-eight by deleting it, not by
retraining anything. This page covers the ones with published held-out evidence; the endpoint
variants of the mutation ensemble are represented by their global head.

**Numbers compare only within a section.** Each section states the endpoint, the
statistic and the held rows its entries share. A Spearman against a solubility
assay and a ROC AUC against purification success are different questions about
different proteins.

Every figure below is reproducible from this repository; `python
scripts/reproduce_0_24.py --list` names the stage that rebuilds each one.

## The mutation-effect stack

Mean per-assay Spearman · 38 held ProteinGym assays · 119,212 variants ·
identical rows for every entry.

| Ranker | Evidence | Spearman | ROC AUC |
|---|---|---:|---:|
| Protein-Sol | sequence solubility prior | −0.048 | — |
| BLOSUM62 | substitution matrix, 1992 | +0.235 | — |
| v0.21 | sequence only | +0.347 | 0.668 |
| v0.22 | sequence + structure | +0.427 | 0.727 |
| **v0.23 ensemble (shipped)** | sequence + structure + evolution | **+0.510** | **0.751** |

Protein-Sol is scored here because it was the prefilter's ranking score until
0.24. A near-zero result is the expected outcome for a solubility score on
activity assays, and it is the measurement that got it replaced.

Structure buys 0.059 of ROC AUC that does not survive to plate scale, which is
the clearest demonstration in this project that AUC and enrichment are different
questions.

## Against 97 published scorers

Mean per-assay Spearman · **38 held ProteinGym assays** · 119,212 variants ·
identical rows, no coverage gaps, all 97 scorers.

| # | Scorer | Spearman |
|---:|---|---:|
| **1** | **Protein Audit + ESM-2 (optional extra)** | **+0.5423** |
| 2 | VenusREM | +0.5359 |
| 3 | S3F_MSA | +0.5230 |
| 4 | ProSST-2048 | +0.5173 |
| 5 | S2F_MSA | +0.5141 |
| **6** | **Protein Audit v0.23, as shipped** | **+0.5102** |
| 7 | ESCOTT | +0.5069 |
| 8 | PoET | +0.5006 |
| 9 | RSALOR | +0.4986 |
| 10 | ESM3 | +0.4958 |

**Read the ranks as ranges, not places.** Resampling the 38 assays 4,000 times:
the ESM-2 variant holds first place in 65% of draws with a 90% range of 1–3, and
its margin over VenusREM is +0.0064 with a 95% interval of [−0.021, +0.034] —
not distinguishable from zero, and it wins on 20 of 38 assays. The shipped head
ranks 6th with a 90% range of 3–16.

**The supervision advantage is now measured, and it decides this.** The published
scorers are zero-shot; ours train on 148 other assays of the same corpus.
Refitting on k sibling assays and scoring on the same held rows gives a learning
curve from +0.372 at k=1 to +0.510 at k=148 — **supervision is worth +0.138,
which is 21.6 times the +0.0064 margin the ranking is won by.** A genuinely
zero-shot version of these features would sit below +0.37, near the bottom third
of the table.

So these places are **not** evidence that this method beats the published
scorers. The supportable claim is that it is competitive with them while holding
an advantage they do not have. Recorded in
`validation/supervision-ablation-0.25`.

Two further caveats. First place needs 2.5 GB of ESM-2 weights that are not
bundled. And that variant was selected from 21 on the validation split, where the
shipped head carries no such selection.

*Superseded 0.24, which ranked these 4th and 11th on 16 assays — whichever score
files finished downloading before the archive was truncated.*

## Developability heads

Mixed statistics, each head against its own published test set. **Not comparable
across rows.** Status is the finding from the 0.25 split audit: whether the
reported number survives removing proteins with a close relative in training.

| Head | Statistic | Held rows | Value | Status |
|---|---|---:|---:|---|
| eSOL soluble fraction | Spearman | 382 | 0.671 | verified |
| Meltome, human | Spearman | 1,941 | 0.609 | verified |
| Meltome, cross-species | Spearman | 3,127 | 0.493 | verified |
| NetSolP soluble expression | ROC AUC | 1,322 | 0.697 | verified |
| Purification usability | ROC AUC | 7,256 | 0.675 | exactly clean |
| SGC Toronto purification | ROC AUC | 597 | 0.742 | leaked, not inflated |
| SGC Stockholm production | ROC AUC | 225 | 0.696 | **inflated** |

**SGC Stockholm is the one number in this package that does not mean what it
says.** On held proteins with a training relative it reaches 0.764; on those
without, 0.461, which is indistinguishable from a coin flip. Its published 0.696
is carried entirely by the leaked half of a 225-protein test set. The head still
ships because its release gate also requires a forward test on 97 constructs
expressed afterwards, and that set is clean and holds at 0.751.

SGC Toronto leaks more — 72% of its test set has a training relative — and it
makes no difference: leaked rows score slightly worse than clean ones. Real in
count, immaterial to accuracy. Purification usability is the only split in the
entire audit where not one cluster spans a partition.

The eSOL head's nearest published rival is Protein-Sol, which reaches 0.655 on
the identical 382 held rows against our 0.671.

## The clean forward test

ROC AUC · 93 constructs expressed after the models were fitted · the 4 constructs
with a training relative removed · identical rows for every entry.

| System | Value |
|---|---:|
| RP3Net, published score | **0.804** |
| NetSolP soluble expression | 0.773 |
| SGC Stockholm production | 0.751 |
| SGC Toronto purification | 0.748 |

All three of ours clear the 0.60 release threshold with the entire confidence
interval above it. All three individual heads are behind the published baseline,
as they have been since 0.21, and that is recorded rather than quietly dropped.

**Read this table with [`rp3net-gap-0.27`](rp3net-gap-0.27/RP3NET_GAP.md), which
supersedes the conclusion drawn from it.** Three things it establishes that this
table does not show. The rows above are individual heads; the *production rank*
that combines them reaches 0.8050 against RP3Net's 0.8150, a difference of
+0.0099 with a 95% interval of [-0.0972, +0.1129] - ninety-three constructs
cannot separate them, so "behind" is not supportable for the shipped ranking.
In the top quartile, which is where a plate comes from, the ordering reverses:
0.870 against 0.696. And that record scores RP3Net at 0.8150 where this table
says 0.804, because the two use different label conventions - 46 positives of 97
against the shipped model file's 47 - so **absolute AUCs are not comparable
across the two records** and only the paired contrasts should be quoted.

## Stability heads

Spearman, each against its own held test set. Not comparable across rows.

| Head | Test set | Spearman |
|---|---|---:|
| Miniprotein stability | TAPE/Rocklin designed miniproteins | 0.564 |
| Mutation ΔΔG | FireProtDB single substitutions | 0.315 |
| Mutation ΔTm | FireProtDB single substitutions | 0.139 |

ΔTm is the weakest head in the package and is used as supporting evidence only.
FireProtDB's split is clean at 1.7%, so 0.139 is what the head is worth rather
than an artefact of the test set.

### The same heads inside a set somebody already chose to build

Spearman above is measured across a whole test split. A purchase plate is not a
test split: it is drawn from a set an expert already filtered, so the broken
variants that carry much of a split-wide ranking are absent. Regrouping the same
held FireProtDB rows into `(parent, publication)` campaigns - one protein, one
study, the variants that study decided were worth making - measures that regime
([`campaign-retrospective-0.27`](campaign-retrospective-0.27/CAMPAIGN_RETROSPECTIVE.md)).

| Head | Scored on | Campaigns | AUC | Enrichment over chance, parent-clustered |
|---|---|---:|---:|---|
| **DDGun3D, structure-aware** | ΔΔG campaigns | 27 | **0.743** | **+0.121 [+0.069, +0.188]** |
| **DDGun, published comparator** | ΔΔG campaigns | 27 | **0.735** | **+0.105 [+0.048, +0.160]** |
| Mutation ΔΔG | ΔΔG campaigns | 27 | 0.610 | +0.089 [+0.038, +0.151] |
| Mutation ΔTm | ΔΔG campaigns | 27 | 0.629 | +0.050 [-0.017, +0.120] |
| Mutation ΔTm | ΔTm campaigns | 25 | 0.459 | -0.032 [-0.100, +0.024] |

**DDGun beats this package's own head on every held scope**, clearly on four of
eight paired comparisons (AUC +0.125 [+0.017, +0.226] at ≥10 variants, +0.200
[+0.105, +0.293] at ≥20). On the scopes that include training parents the two are
indistinguishable, which says the advantage this package shows there is
familiarity with those parents rather than transferable skill.

**Scope.** One endpoint family, two corpora. On S669, DDGun's lead over this
package replicates and widens (+0.223 AUC, clear of zero) while this package
clearing chance does not replicate (+0.032, spanning zero on seven campaigns,
an interval that still contains the FireProtDB estimate). The validated score is a tiebreaker in two of
ten rank profiles and one of five first-plate goals; solubility, expression and
activity have no campaign-regime evidence.

Structure adds nothing measurable on top: DDGun3D differs from DDGun by one
contact term, and one of sixteen paired comparisons clears zero, on a scope
containing training parents. That is the first evidence here bearing on
whether structure features would be worth adding for campaign-regime
stability ranking, and it points against.

ΔΔG has a measured effect inside a pre-filtered set on both the mean and the
median. ΔTm carries stability signal too - on ΔΔG campaigns its AUC lift clears
zero on all four scopes - but **it does not predict its own endpoint**: on ΔTm
campaigns it is at or below chance, and its apparent +0.093 there comes only from
scopes that include training parents. Do not quote it as a ΔTm predictor.

Dropping ΔTm from the blended `stabilizing_score_0_to_1` was measured before
being made and is **not** supported: across four scopes and two endpoints, one of
sixteen comparisons clears zero, which is what multiplicity alone produces. The
ranking is unchanged.

The ProteinGym-trained `mutation_fitness` prior was scored on the same campaigns
as a clean transfer test - it has never seen a FireProtDB row - and does not
clear chance on either endpoint, so DMS fitness knowledge should not be sold as
stability prediction.

## What the plate actually buys

Share of the 96 purchased wells landing in the library's top decile. Selection is
outcome-blind: the plate is fixed before any measured value is joined.

| Library | Random picking | Protein Audit | Multiple |
|---|---:|---:|---:|
| trpB | 6.2% | 65.6% | 10.6× |
| amylase | 3.1% | 38.5% | 12.4× |
| GB1 | 4.2% | 36.5% | 8.7× |
| IRED | 11.5% | 14.6% | 1.3× |
| NucB | 25.0% | 19.8% | 0.8× |

Works well on three, marginal on one, a wash on one.

These five libraries carry no parent structure and no evolutionary profile, which
is the tool's weak configuration; there it merely ties BLOSUM62 at plate scale.
Given a real parent and a profile, across 38 public assays it lifts the measured
mean of the first 96 wells by +0.420 against BLOSUM62's +0.230.

## Three things to know before trusting any of it

- **One inflated number, now labelled in the model file.** SGC Stockholm's
  published 0.696 is chance-level on protein without a training relative. As of
  0.25.1 the head carries a `validation.split_integrity` block with the
  decomposition, and `official_test` is marked `homology_held: false`. The 0.696
  itself is kept, because it is a true statement about that test set and
  restating it would hide the finding rather than record it.
- **The plate is a set, not a ranking.** Which 96 wells get bought is supported by
  measurement. The order of those 96 is not: it correlates +0.015 with the
  outcome. Assay the whole plate rather than working down it and stopping early.
- **The one unverified path is now verified.** `protein_audit.esm2` shipped
  through 0.25.4 without its forward pass ever having been run, and said so in
  every result. Weights were obtained in 0.25.5 and the port reproduced all 38
  assays of the reference the original trial recorded with the real model, worst
  absolute difference 1.9e-05 against a 0.01 tolerance. That settles the
  tokenizer alignment, which no synthetic test could reach. It does not make
  these features part of any shipped model: nothing on the ranking path consumes
  them.

## Sources

`validation/spearman-comparison-0.24`, `validation/head-to-head-0.24`,
`validation/plate-policy-benchmark-0.24`,
`validation/cluster-disjoint-retrain-0.24`, `validation/within-plate-0.24`,
`validation/second-round-0.25`, `validation/release-0.25.3`.
