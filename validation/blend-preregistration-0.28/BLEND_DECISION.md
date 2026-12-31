# The blend is not supported. Nothing in the ranking changes.

`scripts/blend_decision_0_28.py`, run against the rule fixed in
[`PREREGISTRATION.md`](PREREGISTRATION.md), which was committed in `7bc8bf0`
before this analysis produced anything.

## The pre-registered answer

**Rule 1** — the blend beats DDGun alone on top-quartile enrichment, FireProtDB
held ΔΔG campaigns at ≥10 variants, parent-clustered interval clear of zero:

> **−0.0375 [−0.1111, +0.0243]** — fails. It is not clear of zero, and the point
> estimate is *negative*.

**Rule 2** — positive in sign on S669: **−0.0372** — fails.

**Decision: do not change the ranking.**

## The blend is worse than DDGun alone everywhere

| Scope | Blend − DDGun, enrichment | Blend − DDGun, AUC |
|---|---|---|
| FireProtDB held ≥10 (27 campaigns) | −0.0375 [−0.1111, +0.0243] | −0.0305 [−0.0890, +0.0225] |
| FireProtDB held ≥20 (15 campaigns) | −0.0119 [−0.0476, +0.0224] | −0.0525 [−0.1205, +0.0016] |
| S669 clean (7 campaigns) | −0.0372 [−0.1621, +0.0783] | **−0.0693 [−0.1248, −0.0164]** |

All six point estimates are negative, and the S669 AUC contrast clears zero
*against* the blend. Averaging this package's score into DDGun's dilutes it.
That is the opposite of the result this analysis was set up hoping to find,
which is why the rule was written down first.

## What the blend does beat

| Scope | Blend − package, enrichment | Blend − package, AUC |
|---|---|---|
| FireProtDB held ≥10 | +0.0035 [−0.0437, +0.0437] | +0.0518 [−0.0068, +0.1109] |
| FireProtDB held ≥20 | +0.0452 [+0.0000, +0.0976] | **+0.0960 [+0.0406, +0.1599]** |
| S669 clean | **+0.1059 [+0.0144, +0.2059]** | **+0.1535 [+0.0451, +0.2657]** |

The blend is better than what ships today. **The pre-registration ruled this out
as a basis for changing anything**, in those words: beating the current head is
not the question, beating the better of the available options is. A blend that
improves on the status quo only by importing DDGun, while being worse than DDGun
by itself, is a worse way of shipping DDGun.

## The falsification clause, partly triggered

The pre-registration said that if both `C − B` and `A − B` span zero on the
primary metric and scope, this corpus cannot separate the three candidates.
On top-quartile enrichment at held ≥10, that is what happened: `C − B` is
−0.0375 spanning zero and `A − B` is +0.0159 spanning zero (from
`campaign-retrospective-0.27`).

So on the plate metric, at the looser threshold, **this corpus cannot tell the
three apart.** The separation that does exist is on AUC, and at the stricter
≥20 threshold where DDGun leads the package on enrichment by +0.068 with the
interval clear. Both are reported; neither was the pre-registered decision
metric, and neither changes the answer.

## The question this analysis raises and was not asked

DDGun alone beats both the package and the blend, consistently, on two corpora.
That is an argument for **replacing** the stability score with DDGun rather than
blending it — and it was not pre-registered.

Acting on it now would be exactly the post-hoc move this whole exercise exists to
prevent: a rule was fixed for one comparison, that comparison failed, and a
different comparison that happens to look good is not a licence. If replacement
is worth pursuing it needs its own pre-registration, on its own scopes, ideally
with a corpus neither of these.

There is also a product constraint that no amount of statistics settles.
**DDGun needs an MSA profile for every parent.** This package treats evolutionary
profiles as optional and abstains without one. Shipping DDGun as the stability
score would make a profile mandatory for that score, which is a decision about
what the tool requires of its user, not about which number is larger.

## What changed in the package

Nothing. `_order_clause` is untouched, `stabilizing_score_0_to_1` is unchanged,
and `rank_and_select_campaign` was not opened.

## Reproduce with

```bash
PYTHONPATH=src python scripts/blend_decision_0_28.py
```
