"""Guards on the manuscript, run by the ordinary test suite.

The manuscript is the one document in this repository whose errors leave it.
Three of them are cheap to prevent and expensive to ship.

**A figure that disagrees with its payload.** The audit rebuilds every number
from the record behind it; this runs that audit.

**A supplementary table left behind by a rerun.** The tables are generated, so
the check is whether the file on disk is what the generator produces.

**A DOI nobody verified.** The drafting was done offline. A DOI that looks
checkable and sends a reader to the wrong paper is worse than a citation with no
DOI at all, so only DOIs already carried by this project's own records may appear
without a verification marker beside them.
"""

import re
import subprocess
import sys
import unittest
import zipfile
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
PAPER = ROOT / "paper"
MANUSCRIPT = PAPER / "MANUSCRIPT.md"
SUPPLEMENTARY = PAPER / "SUPPLEMENTARY.md"
SUBMISSION = PAPER / "SUBMISSION.md"

# DOIs this project already asserts in its own committed payloads or in the
# citation table the package emits in user-facing output, and has done since
# before the manuscript was drafted. Anything else needs checking by a human
# against the publisher record before it may be stated bare.
VERIFIED_DOIS = {
    "10.1186/s12859-019-2923-1",       # DDGun
    "10.1093/bib/bbab555",             # S669
    "10.1093/protein/4.2.155",         # instability index
    "10.1093/bioinformatics/bti537",   # FoldIndex
    "10.1093/bioinformatics/btx345",   # Protein-Sol
    "10.1093/bioinformatics/btab801",  # NetSolP
    "10.1073/pnas.0811922106",         # eSOL
    "10.1038/s41592-020-0801-4",       # Meltome atlas
    "10.1093/bioinformatics/btag003",  # RP3Net
    "10.1126/science.aan0693",         # Rocklin miniproteins
    "10.1093/nar/gkaf1211",            # FireProtDB
}


def _run(*arguments: str) -> subprocess.CompletedProcess:
    environment = {
        **__import__("os").environ,
        "PYTHONPATH": str(ROOT / "src"),
        "PYTHONIOENCODING": "utf-8",
    }
    return subprocess.run(
        [sys.executable, *arguments], cwd=ROOT, capture_output=True, text=True,
        env=environment,
    )


class PresenceTests(unittest.TestCase):
    def test_the_paper_is_present(self):
        study = ROOT / "study"
        if not PAPER.is_dir() and study.is_dir():
            for name, part in (
                ("Protein_Audit_Supporting_Information.docx", "word/document.xml"),
                ("Protein_Audit_Figure_Data.xlsx", "xl/workbook.xml"),
            ):
                with self.subTest(name=name), zipfile.ZipFile(study / name) as artifact:
                    self.assertIsNone(artifact.testzip())
                    self.assertIn(part, artifact.namelist())
            return
        for path in (MANUSCRIPT, SUPPLEMENTARY, SUBMISSION):
            self.assertTrue(path.is_file(), f"{path.name} is missing")


class NumberTests(unittest.TestCase):
    def test_every_figure_matches_its_payload(self):
        if not MANUSCRIPT.is_file():
            raise unittest.SkipTest("the manuscript is not present")
        result = _run("scripts/audit_manuscript_numbers.py")
        self.assertEqual(
            result.returncode, 0,
            "a figure in the manuscript disagrees with its payload:\n"
            + result.stdout[-4000:] + result.stderr[-2000:],
        )

    def test_the_supplementary_tables_are_current(self):
        if not SUPPLEMENTARY.is_file():
            raise unittest.SkipTest("the supplementary is not present")
        result = _run("scripts/build_supplementary_tables.py", "--check")
        self.assertEqual(
            result.returncode, 0,
            "SUPPLEMENTARY.md is out of date; run "
            "scripts/build_supplementary_tables.py\n" + result.stdout[-2000:],
        )


class SupplementaryTests(unittest.TestCase):
    """The supplementary is a second document that can drift from the first.

    It did: after the merge it still named the pre-merge paper in its own first
    sentence and pointed two references at a section that had been renumbered
    away. Nothing checked either, because the only check on it was that its
    generated tables matched their payloads.
    """

    @classmethod
    def setUpClass(cls):
        if not (MANUSCRIPT.is_file() and SUPPLEMENTARY.is_file()):
            raise unittest.SkipTest("the paper is not present")
        cls.manuscript = MANUSCRIPT.read_text(encoding="utf-8")
        cls.supplementary = SUPPLEMENTARY.read_text(encoding="utf-8")
        cls.flat = " ".join(cls.supplementary.split())

    def test_it_names_the_current_paper(self):
        title = re.match(r"# (.+)", self.manuscript).group(1)
        head, _, tail = title.partition(": ")
        self.assertIn(head, self.flat, "the supplementary names a different paper")
        self.assertIn(tail.rstrip("."), self.flat)

    def test_its_section_references_resolve(self):
        defined = set(re.findall(r"^### (\d+\.\d+) ", self.manuscript, re.M))
        referenced = set(re.findall(r"(?:Section|Sections|Methods)\s+(\d+\.\d+)",
                                    self.supplementary))
        dangling = sorted(referenced - defined)
        self.assertEqual(dangling, [], f"references to missing sections: {dangling}")

    def test_the_index_matches_the_sections(self):
        listed = set(re.findall(r"\*\*(S\d+ (?:Text|Table))\.\*\*",
                                self.manuscript))
        present = set(re.findall(r"^## (S\d+ (?:Text|Table))\.",
                                 self.supplementary, re.M))
        self.assertEqual(
            listed, present,
            f"listed but absent: {sorted(listed - present)}; "
            f"present but unlisted: {sorted(present - listed)}",
        )

    def test_the_runtime_claim_is_qualified(self):
        """The figure builder needs matplotlib; the claim has to survive that."""
        self.assertIn("Every *analysis* in this paper runs on the Python standard "
                      "library", self.flat)
        self.assertIn("matplotlib", self.flat)


class WordDocumentTests(unittest.TestCase):
    """The .docx are generated, so they can silently fall behind the Markdown."""

    def test_they_are_current(self):
        for name in ("MANUSCRIPT", "SUPPLEMENTARY"):
            if not (PAPER / f"{name}.docx").is_file():
                raise unittest.SkipTest("the Word documents have not been built")
        result = _run("scripts/build_word_documents.py", "--check")
        self.assertEqual(
            result.returncode, 0,
            "a Word document is out of date; run "
            "scripts/build_word_documents.py\n" + result.stdout[-2000:]
            + result.stderr[-1000:],
        )

    def test_the_manuscript_carries_its_figures(self):
        import zipfile

        path = PAPER / "MANUSCRIPT.docx"
        if not path.is_file():
            raise unittest.SkipTest("the Word documents have not been built")
        with zipfile.ZipFile(path) as archive:
            self.assertIsNone(archive.testzip(), "the .docx is a corrupt zip")
            media = [n for n in archive.namelist() if n.startswith("word/media/")]
            document = archive.read("word/document.xml").decode("utf-8")
            relationships = archive.read(
                "word/_rels/document.xml.rels").decode("utf-8")
        captioned = set(re.findall(r"^\*\*Figure (\d+)\.",
                                   MANUSCRIPT.read_text(encoding="utf-8"), re.M))
        self.assertEqual(
            len(media), len(captioned),
            f"{len(captioned)} figures are captioned but {len(media)} are "
            f"embedded: {media}",
        )
        for identifier in re.findall(r'r:embed="([^"]+)"', document):
            self.assertIn(
                f'Id="{identifier}"', relationships,
                f"{identifier} is referenced but has no relationship",
            )


class CitationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not MANUSCRIPT.is_file():
            raise unittest.SkipTest("the manuscript is not present")
        cls.text = MANUSCRIPT.read_text(encoding="utf-8")

    def test_no_unverified_doi_is_stated(self):
        found = set(re.findall(r"doi:(\S+?)(?=[\s)\],]|$)", self.text))
        unverified = found - VERIFIED_DOIS
        self.assertEqual(
            unverified, set(),
            "these DOIs are not in the project's verified set and must either be "
            f"checked against the publisher record or removed: {sorted(unverified)}",
        )

    def test_unverified_references_are_marked(self):
        """Every reference without a DOI carries a marker asking for a check."""
        section = self.text[self.text.index("## 6. References"):]
        entries = [
            line for line in section.splitlines()
            if re.match(r"^\d+\. ", line.strip()) or re.match(r"^\d+\.\s", line)
        ]
        self.assertGreaterEqual(len(entries), 10)
        for entry in entries:
            index = int(entry.strip().split(".", 1)[0])
            body = section.split(f"\n{index}. ", 1)[1].split("\n\n")[0] \
                if f"\n{index}. " in section else entry
            has_doi = any(doi in body for doi in VERIFIED_DOIS)
            marked = "*[verify" in body
            self.assertTrue(
                has_doi or marked,
                f"reference {index} has neither a verified DOI nor a verify marker",
            )


class HonestyTests(unittest.TestCase):
    """The claims the manuscript must not quietly lose in an edit."""

    @classmethod
    def setUpClass(cls):
        if not MANUSCRIPT.is_file():
            raise unittest.SkipTest("the manuscript is not present")
        cls.text = MANUSCRIPT.read_text(encoding="utf-8")
        cls.flat = " ".join(cls.text.split())

    def test_the_conflict_is_declared(self):
        self.assertIn("A declared conflict", self.text)
        self.assertIn("We evaluate our own tool throughout", self.flat)
        self.assertIn(
            "Where it loses we say so at the same length as where it wins",
            self.flat,
        )

    def test_the_comparator_gap_is_stated(self):
        self.assertIn("The comparator set in the campaign regime is small", self.text)
        for absent in ("FoldX", "Rosetta", "ThermoMPNN", "RaSP", "ACDC-NN"):
            self.assertIn(absent, self.text, f"{absent} is not named as absent")

    def test_the_failed_replication_is_stated(self):
        self.assertIn("did not confirm", self.flat)
        self.assertIn("failure to confirm, not a refutation", self.flat)

    def test_the_scan_is_disclosed(self):
        self.assertIn("does not rest on the one scan", self.flat)

    def test_the_blend_failure_is_stated(self):
        self.assertIn("failed both conditions", self.flat.lower())

    def test_the_out_of_regime_context_is_present_and_caveated(self):
        """The paper must not read as a global verdict, or as an advertisement.

        Section 2.10 exists so that a reader does not take the campaign result as
        a verdict on the models. It has to carry its own caveats or it becomes
        the opposite problem.
        """
        self.assertIn("Where the tool stands against published methods", self.flat)
        self.assertIn("competitiveness, not superiority", self.flat)
        self.assertIn("cannot be read as evidence that this method beats", self.flat)
        self.assertIn("Where the tool loses, we report it in the same detail",
                      self.flat)

    def test_the_thesis_is_stated_and_disclaimed(self):
        """The size argument is the paper's spine and its easiest overreach."""
        self.assertIn("The constraint is what produced the measurements", self.flat)
        self.assertIn("not arguing that small models are better than large ones",
                      self.flat)
        self.assertIn("a project that never removes anything has not measured "
                      "anything", self.flat)

    def test_the_negative_attributions_are_present(self):
        """Four components were built, measured and could not be justified."""
        self.assertIn("Four components we built, measured, and could not justify",
                      self.flat)
        for absent in ("FoldIndex", "PROPKA"):
            self.assertIn(absent, self.flat)
        self.assertIn("bounds", self.flat)

    def test_figures_exist_and_are_numbered_once_each(self):
        """Figures are generated, so the file and the caption can diverge."""
        import collections

        numbers = re.findall(r"^\*\*Figure (\d+)\.", self.text, re.M)
        duplicates = [n for n, c in collections.Counter(numbers).items() if c > 1]
        self.assertEqual(duplicates, [], f"duplicate figure numbers: {duplicates}")
        self.assertEqual(numbers, [str(i) for i in range(1, len(numbers) + 1)])
        figures = PAPER / "figures"
        if not figures.is_dir():
            raise unittest.SkipTest("figures have not been generated")
        for number in numbers:
            matches = list(figures.glob(f"figure-{number}-*.pdf"))
            self.assertTrue(
                matches, f"Figure {number} is captioned but no PDF was generated"
            )

    def test_tables_are_numbered_once_each(self):
        """The merge created two Table 1s and two Table 2s.

        Two halves drafted separately each started their numbering at one, and
        nothing noticed until the captions were listed in order.
        """
        import collections

        numbers = re.findall(r"^\*\*Table (\d+)\.", self.text, re.M)
        duplicates = [n for n, c in collections.Counter(numbers).items() if c > 1]
        self.assertEqual(duplicates, [], f"duplicate table numbers: {duplicates}")
        self.assertEqual(
            numbers, [str(i) for i in range(1, len(numbers) + 1)],
            f"table numbers are not sequential in order of appearance: {numbers}",
        )

    def test_every_cross_reference_resolves(self):
        """Sections were renumbered twice by the merge."""
        defined = set(re.findall(r"^### (\d+\.\d+) ", self.text, re.M))
        referenced = set(re.findall(r"(?:Section|Sections|Methods)\s+(\d+\.\d+)",
                                    self.text))
        dangling = sorted(referenced - defined)
        self.assertEqual(dangling, [], f"cross-references to missing sections: {dangling}")

        tables = set(re.findall(r"^\*\*Table (\d+)\.", self.text, re.M))
        cited = set(re.findall(r"(?<!\*\*)Table (\d+)", self.text))
        self.assertEqual(sorted(cited - tables), [], "reference to an undefined table")

    def test_load_bearing_references_point_at_the_right_section(self):
        """A reference can resolve and still be wrong.

        The merge renumbered sections twice, and four references survived
        pointing at a section that exists but is not the one meant - which a
        structural check cannot see. These pin the sections the argument leans
        on to a keyword from their own titles.
        """
        titles = dict(re.findall(r"^### (\d+\.\d+) (.+)$", self.text, re.M))
        for number, keyword in (
            ("2.2", "stands against published"),
            ("2.3", "Size against score"),
            ("2.5", "could not justify"),
            ("2.10", "2019"),
            ("2.11", "1994"),
            ("2.12", "Structure"),
            ("2.13", "pre-registered combination"),
            ("2.15", "one scan"),
            ("2.16", "generalise"),
        ):
            self.assertIn(
                keyword.lower(), titles.get(number, "").lower(),
                f"Section {number} is '{titles.get(number)}', not the section the "
                f"text referring to it means ({keyword})",
            )

    def test_the_rule_is_a_draw_not_a_win(self):
        """The paper's most quotable claim, and the one it got wrong once.

        An earlier draft said the 362-byte rule "beats" the language model on
        two point estimates and no interval. The paired contrast spans zero and
        the median runs the other way, so the supportable word is "draws".
        """
        self.assertIn("draws with", self.flat)
        for forbidden in (
            "rule beats it too",
            "outscores that language model",
            "scores higher than the gigabyte-scale language model",
        ):
            self.assertNotIn(forbidden, self.flat)

    def test_no_claim_that_the_tool_is_best(self):
        for forbidden in ("state of the art", "state-of-the-art", "outperforms all"):
            self.assertNotIn(forbidden, self.flat.lower())


if __name__ == "__main__":
    unittest.main()
