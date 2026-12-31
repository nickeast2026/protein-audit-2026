# Pre-registration: should DDGun go into the shipped ranking?

**Written and committed before the analysis was run.** The commit that adds this
file contains no result, and the commit that adds the result does not change this
file. That ordering is the whole point.

## Why this one is pre-registered

Two corpora now say DDGun outranks this package's ΔΔG head in the campaign
regime. The obvious next move is to put DDGun into the ranking, and I want it to
win — which is exactly when a decision rule should be fixed in advance.

The precedent is bad. The last blend question in this project produced **one
clearing interval out of sixteen with inconsistent signs**, and reading it as a
result would have changed shipped behaviour on noise. The RP3Net record left an
equal-weight blend open for the same reason and said it should be pre-registered
before anyone ran it.

## The three candidates

| | Score |
|---|---|
| **A. Status quo** | `stabilizing_score_0_to_1`, the package's blended stability head |
| **B. DDGun alone** | DDGun-seq |
| **C. Blend** | equal-weight average of the two, as normalised ranks within each campaign |

The blend is defined exactly: within one campaign, each arm's raw scores are
converted to tie-aware ranks, scaled to `[0, 1]` by `(rank - 1) / (n - 1)`, and
averaged with equal weight. No fitted weight, no tuning. A fitted weight would
need a training split this analysis does not have, and would reintroduce the
selection this pre-registration exists to prevent.

## Primary analysis

**Metric.** Top-quartile enrichment over chance — precision among the top 25% of
a campaign minus that campaign's base rate. This is the metric a purchase plate
is judged on. AUC is reported as secondary and is *not* the decision metric,
because five times in this project a whole-ranking summary has moved against the
plate metric.

**Scope.** FireProtDB held ΔΔG campaigns, minimum 10 variants — 27 campaigns, 17
parents. The best-powered leakage-clean scope available.

**Interval.** Paired, bootstrapped over parents, 4,000 draws, 95%. Parent-
clustered because campaigns share parents.

**Replication scope.** S669 clean, 7 campaigns. Underpowered by construction and
used only for sign agreement, not for significance.

## The decision rule

**Ship the blend (C) only if both hold:**

1. C − B on the primary metric and primary scope has a 95% interval clear of
   zero and positive; **and**
2. C − B on the replication scope is positive in sign, whatever its interval.

**Otherwise, do not change the ranking.** Specifically:

- If C − B spans zero, the blend is not supported and the status quo stands,
  even if C − A is large. Beating the current head is not the question; beating
  the better of the two available options is.
- If C beats B on AUC but not on enrichment, that is **not** a pass. The metric
  was chosen in advance for a reason.
- A single clearing interval among the twelve computed below is not a pass on
  its own; rule 1 names which one counts.

## Multiplicity, declared

Twelve comparisons will be computed: 2 contrasts (C−B, C−A) × 2 metrics
(enrichment, AUC) × 3 scopes (FireProtDB held ≥10, FireProtDB held ≥20, S669
clean). **Only C−B on enrichment at FireProtDB held ≥10 decides anything.** The
other eleven are reported for completeness and to show the pattern, exactly as
the earlier blend question reported all sixteen of its own.

## What would falsify the case for DDGun entirely

If C − B and A − B both span zero on the primary scope, then this corpus cannot
separate any of the three, and the honest conclusion is that the campaign-regime
evidence does not support a ranking change in either direction.

## A constraint that applies whatever the result

**DDGun needs an MSA profile for every parent.** This package treats evolutionary
profiles as optional and abstains when one is absent. Shipping DDGun into the
default ranking would turn an optional input into a hard requirement for the
stability profiles, which is a product decision beyond what this analysis can
settle. So a pass here means "the evidence supports carrying DDGun", not "merge
it on Monday".

## Analysis code

`scripts/blend_decision_0_28.py`, added in the same commit as this file, before
the payload existed. It reads the committed DDGun and campaign score tables and
writes `blend-decision.json`.
