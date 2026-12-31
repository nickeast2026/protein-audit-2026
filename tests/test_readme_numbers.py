"""The README's headline figures must come from the payloads, not from memory.

Numbers copied into prose are the part of an audit trail most likely to drift:
the payload gets rewritten by a longer run, the prose keeps the old figure, and
nothing fails. That already happened once in this project, where a truncated
download's ranking survived in documentation after the complete archive had
replaced it.

Every figure quoted in the README's results section is reconstructed here from
the file that produced it and searched for as a literal string. A rerun that
moves a number therefore breaks the suite until the prose is updated with it.
"""

import gzip
import json
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
README = ROOT / "README.md"
VALIDATION = ROOT / "validation"
AUTHORING_CHECKOUT = (ROOT / "paper" / "MANUSCRIPT.md").is_file()
MODEL = ROOT / "src" / "protein_audit" / "model_data" / "developability_prescreen_v1.json.gz"

NETSOLP = "soluble_expression_ecoli_netsolp"
TORONTO = "ecoli_large_scale_purification_sgc_toronto"
STOCKHOLM = "ecoli_small_scale_production_sgc_stockholm"


def _payload(*parts):
    path = VALIDATION.joinpath(*parts)
    if not path.is_file():
        raise unittest.SkipTest(f"{path.name} is not present in this checkout")
    return json.loads(path.read_text(encoding="utf-8"))


def _split_integrity(head):
    with gzip.open(MODEL, "rt", encoding="utf-8") as handle:
        model = json.load(handle)
    return model["heads"][head]["validation"]["split_integrity"]


@unittest.skipUnless(AUTHORING_CHECKOUT, "These assertions use the authoring README")
class ReadmeFigureTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.readme = README.read_text(encoding="ascii")

    def assertQuoted(self, text, source):
        self.assertIn(text, self.readme, f"{source} moved; the README still says otherwise")

    def test_the_results_section_exists(self):
        self.assertIn("## How well it works, and what the numbers mean", self.readme)

    def test_the_head_to_head_ranks(self):
        ranking = _payload("head-to-head-0.25", "head-to-head.json")["ranking"]
        local = [(i, e) for i, e in enumerate(ranking, 1) if e["is_local"]]
        self.assertEqual(len(local), 2)
        for place, entry in local:
            self.assertQuoted(
                f"| +{entry['mean_spearman']:.4f} | {place} of 97 |", entry["scorer"]
            )
        best = next(e for e in ranking if not e["is_local"])
        self.assertQuoted(f"| +{best['mean_spearman']:.4f} | 2 |", best["scorer"])

    def test_both_summaries_are_ranked_in_the_readme(self):
        """A rank quoted from the mean alone is a choice presented as a fact."""

        ranking = _payload("head-to-head-0.25", "head-to-head.json")
        for entry in ranking["ranking"]:
            if not entry["is_local"]:
                continue
            self.assertQuoted(
                f"| +{entry['mean_spearman']:.4f} | {entry['rank']} of 97 | "
                f"+{entry['median_spearman']:.4f} | {entry['median_rank']} of 97 |",
                entry["scorer"],
            )
        disagreement = ranking["mean_median_disagreement"]
        self.assertQuoted(
            f"{disagreement['scorers_whose_rank_changes']} of "
            f"{disagreement['of']} scorers change",
            "the mean/median disagreement count",
        )

    def test_the_median_margin_is_quoted_too(self):
        margin = _payload(
            "head-to-head-0.25", "rank-stability.json"
        )["top_of_table_margin_by_median"]
        low, high = margin["interval_95"]
        self.assertQuoted(
            f"the median the margin is +{margin['median_difference']:.4f}",
            "the median margin",
        )
        self.assertQuoted(f"[{low:+.4f}, {high:+.4f}]", "the median margin interval")
        self.assertFalse(margin["distinguishable_from_zero"])

    def test_the_margin_is_quoted_with_its_interval(self):
        """The lead is only reportable alongside the interval that contains zero."""

        margin = _payload("head-to-head-0.25", "rank-stability.json")["top_of_table_margin"]
        low, high = margin["interval_95"]
        self.assertQuoted(
            f"+{margin['mean_difference']:.4f} with a 95% interval of "
            f"[{low:+.4f}, {high:+.4f}]",
            "the top-of-table margin",
        )
        self.assertQuoted(
            f"leads on {margin['assays_where_top_wins']} of {margin['of_assays']} assays",
            "the per-assay win count",
        )
        self.assertFalse(margin["distinguishable_from_zero"])
        self.assertIn("First place is not a win", self.readme)

    def test_the_supervision_advantage_is_quoted(self):
        ablation = _payload("supervision-ablation-0.25", "supervision-ablation.json")
        self.assertQuoted(
            f"+{ablation['supervision_advantage_1_to_all']:.4f}", "the supervision advantage"
        )
        self.assertTrue(ablation["supervision_dwarfs_the_margin"])

    def test_the_zero_shot_rule_is_quoted_as_the_like_for_like_figure(self):
        developed = _payload("zero-shot-blend-0.25", "zero-shot-developed.json")
        placement = developed["placement_among_published_zero_shot"]
        self.assertQuoted(f"+{developed['test_spearman']:.4f}", "the zero-shot rule")
        self.assertQuoted(
            f"{placement['rank_among_published']} of {placement['published_scorers']}",
            "the zero-shot placement",
        )

    def test_the_campaign_regime_table(self):
        """The one regime measured on plate-shaped rather than scan-shaped data."""

        held = _payload(
            "campaign-retrospective-0.27", "campaign-retrospective.json"
        )["endpoints"]["delta_delta_g"]["held_min10"]
        self.assertQuoted(
            f"{held['campaigns']} held delta-delta-G campaigns, "
            f"{held['parents']} parents, {held['variants']:,} variants",
            "campaign-retrospective scope",
        )
        for arm, label in (
            ("ddgun", "**DDGun (published, untrained)**"),
            ("mutation_stability", "Mutation delta-delta-G head"),
            ("mutation_fitness", "ProteinGym fitness prior (clean transfer)"),
            ("blosum62", "BLOSUM62"),
            ("hydrophobicity_shift", "Hydrophobicity conservatism"),
        ):
            values = held["arms"][arm]
            clustered = values["enrichment_over_chance_by_parent"]
            low, high = clustered["interval_95"]
            emphasis = "**" if arm == "ddgun" else ""
            self.assertQuoted(
                f"| {label} | {emphasis}{values['auc']['mean']:.3f}{emphasis} | "
                f"{emphasis}{clustered['mean']:+.3f} "
                f"[{low:+.3f}, {high:+.3f}]{emphasis} |",
                f"campaign-retrospective {arm}",
            )

    def test_the_campaign_regime_caveats(self):
        held = _payload(
            "campaign-retrospective-0.27", "campaign-retrospective.json"
        )["endpoints"]["delta_delta_g"]["held_min10"]
        arm = held["arms"]["mutation_stability"]
        self.assertQuoted(
            f"from a {held['base_rate']['mean']:.3f} base rate to "
            f"{arm['precision_at_top']['mean']:.3f}",
            "campaign-retrospective base rate",
        )
        self.assertQuoted(
            f"Only {arm['campaigns_beating_chance_p05']} of {held['campaigns']} "
            "campaigns beat chance individually",
            "campaign-retrospective per-campaign detection",
        )

    def test_the_readme_records_losing_to_the_published_comparator(self):
        """The uncomfortable finding must survive into the front-page prose."""

        held = _payload(
            "campaign-retrospective-0.27", "campaign-retrospective.json"
        )["endpoints"]["delta_delta_g"]["held_min10"]
        ddgun = held["arms"]["ddgun"]["enrichment_over_chance_by_parent"]["mean"]
        ours = held["arms"]["mutation_stability"][
            "enrichment_over_chance_by_parent"
        ]["mean"]
        self.assertGreater(ddgun, ours)
        self.assertIn("loses to", self.readme)
        self.assertIn("not the best available", self.readme)

    def test_the_readme_states_the_scope_of_the_campaign_evidence(self):
        """One corpus, one endpoint family, a minority of the orderings."""

        for phrase in (
            "does not replicate",
            "campaign-regime evidence at all",
            "mutation-improvement",
        ):
            self.assertQuoted(phrase, "the campaign scope statement")

    def test_the_readme_reports_both_halves_of_the_replication(self):
        """DDGun's lead reproduced on S669; this package clearing chance did not."""

        payload = _payload("s669-replication-0.28", "s669-replication.json")
        clean = payload["scopes"]["clean"]
        lead = clean["ddgun_versus_package"]["auc_over_chance"]
        self.assertTrue(lead["distinguishable_from_zero"])
        self.assertQuoted("DDGun's lead replicates and widens", "the S669 summary")
        self.assertFalse(
            clean["arms"]["mutation_stability"][
                "enrichment_over_chance_by_structure"
            ]["distinguishable_from_zero"]
        )

    def test_the_delta_tm_head_is_recorded_as_below_chance(self):
        held = _payload(
            "campaign-retrospective-0.27", "campaign-retrospective.json"
        )["endpoints"]["delta_tm"]["held_min10"]
        auc = held["arms"]["delta_tm_only"]["auc"]["mean"]
        self.assertLess(auc, 0.5)
        # The surrounding sentence wraps in the README, so match the figure.
        self.assertQuoted(f"below chance ({auc:.3f})", "delta-Tm campaign AUC")

    def test_the_delta_tm_head_is_recorded_as_useful_on_the_other_endpoint(self):
        """The correction: this head is misnamed, not useless."""

        cross = _payload(
            "campaign-retrospective-0.27", "campaign-retrospective.json"
        )["endpoints"]["delta_delta_g"]["held_min10"]["arms"]["delta_tm_only"]
        self.assertGreater(cross["auc"]["mean"], 0.5)
        # The sentence wraps around this phrase; match the figure alone.
        self.assertQuoted(
            f"(AUC {cross['auc']['mean']:.3f})", "delta-Tm cross-endpoint AUC"
        )

    def test_the_second_round_distribution(self):
        corpus = _payload("second-round-0.25", "second-round-full-corpus.json")
        low, high = corpus["central_80pct_achieved"]
        self.assertQuoted(f"+{corpus['median_achieved']:.4f}", "the median achieved Spearman")
        self.assertQuoted(f"[+{low:.3f}, +{high:.3f}]", "the central 80%")
        self.assertQuoted(f"{corpus['worst_achieved']:.3f}", "the worst ordering")
        self.assertQuoted(
            f"{corpus['positive_orderings']} of {corpus['orderings_offered']}",
            "the positive-ordering count",
        )
        self.assertQuoted(
            f"{corpus['assays_used']} assays and {corpus['orderings_offered']} orderings",
            "the corpus size",
        )

    def test_the_recalibration_advantage_and_abstention(self):
        corpus = _payload("second-round-0.25", "second-round-full-corpus.json")
        advantage = _payload(
            "second-round-0.25", "calibration-analysis-full-corpus.json"
        )["advantage_over_a_constant"]
        self.assertQuoted(
            f"+{advantage['mean_advantage']:.4f}, 95% "
            f"[+{advantage['p2_5']:.4f}, +{advantage['p97_5']:.4f}]",
            "the recalibration advantage",
        )
        self.assertQuoted(
            f"{corpus['shuffled_abstention_rate'] * 100:.2f}% (offers "
            f"{corpus['shuffled_controls_offered_an_ordering']} of "
            f"{corpus['shuffled_controls']:,})",
            "the shuffled-control abstention",
        )

    def test_the_esm2_port_verification(self):
        port = _payload("esm2-port-0.25", "port-verification.json")
        self.assertQuoted(
            f"{port['assays_agreeing']} of {port['assays_scored']} assays agree",
            "the port agreement count",
        )
        self.assertQuoted(f"{port['worst_absolute_difference']:.2e}", "the worst difference")
        self.assertTrue(port["port_verified"])


@unittest.skipUnless(AUTHORING_CHECKOUT, "These assertions use the authoring README")
class SplitIntegrityProseTests(unittest.TestCase):
    """The clean figures are the ones a reader must not have to go looking for."""

    @classmethod
    def setUpClass(cls):
        if not MODEL.is_file():
            raise unittest.SkipTest("the shipped model file is not present")
        cls.readme = README.read_text(encoding="ascii")

    def test_each_audited_head_quotes_its_homology_held_figure(self):
        for head in (NETSOLP, TORONTO, STOCKHOLM):
            record = _split_integrity(head)
            self.assertIn(
                f"{record['roc_auc_on_rows_without_a_relative']:.4f}", self.readme, head
            )
            prospective = record["prospective_97_clean"]
            self.assertIn(f"{prospective['roc_auc']:.4f}", self.readme, head)
            low, high = prospective["interval_95"]
            self.assertIn(f"[{low:.3f}, {high:.3f}]", self.readme, head)

    def test_the_published_comparator_is_quoted_as_ahead(self):
        prospective = _split_integrity(NETSOLP)["prospective_97_clean"]
        score = prospective["published_rp3net_score_on_the_same_rows"]
        self.assertIn(f"{score:.4f}", self.readme)
        self.assertIn("ahead of all three", self.readme)
        for head in (NETSOLP, TORONTO, STOCKHOLM):
            self.assertLess(
                _split_integrity(head)["prospective_97_clean"]["roc_auc"], score, head
            )

    def test_the_stockholm_figure_is_marked_as_chance_not_merely_lower(self):
        record = _split_integrity(STOCKHOLM)
        self.assertTrue(record["difference_distinguishable_from_zero"])
        self.assertIn("| **chance** |", self.readme)
        self.assertIn("must not be quoted as a homology-held result", self.readme)
        self.assertIn(f"{record['leaked_fraction'] * 100:.1f}%", self.readme)

    def test_the_toronto_leak_rate_is_quoted_where_it_is_the_counterexample(self):
        """More leakage, better clean score: the rate alone proves nothing."""

        record = _split_integrity(TORONTO)
        self.assertIn(f"{record['leaked_fraction'] * 100:.1f}%", self.readme)
        self.assertGreater(
            record["roc_auc_on_rows_without_a_relative"],
            record["roc_auc_on_rows_with_a_relative"],
        )


@unittest.skipUnless(AUTHORING_CHECKOUT, "These assertions use the authoring README")
class ReadmeConventionTests(unittest.TestCase):
    def test_the_readme_stays_ascii_and_crlf(self):
        raw = README.read_bytes()
        raw.decode("ascii")
        self.assertEqual(raw.count(b"\n"), raw.count(b"\r\n"))


if __name__ == "__main__":
    unittest.main()
