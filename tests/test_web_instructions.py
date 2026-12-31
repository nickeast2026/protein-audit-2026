"""The instructions page must stay reachable, self-contained, and honest.

The limits this package documents are worth little if the only people who read
them are the people who already know them. Putting them on the page a first-time
user lands on is the point of the page, so these tests pin the limits being
present rather than merely the page rendering.

They also hold the property the whole interface depends on: no external asset.
A single CDN stylesheet would make the tool phone out on every page load and
break it on an offline workstation, which is most of why it exists.
"""

import re
import unittest
from pathlib import Path

from protein_audit.web import render_home, render_instructions


ROOT = Path(__file__).resolve().parents[1]
EXTERNAL = re.compile(r'(?:src|href)="https?://', re.IGNORECASE)


class ReachabilityTests(unittest.TestCase):
    def test_the_home_page_links_to_the_instructions(self):
        """A page nobody can find is a page nobody reads."""

        self.assertIn('href="/instructions"', render_home())

    def test_the_instructions_link_back(self):
        self.assertIn('href="/"', render_instructions())

    def test_the_route_is_served(self):
        source = (ROOT / "src" / "protein_audit" / "web.py").read_text(encoding="utf-8")
        self.assertIn('path == "/instructions"', source)
        self.assertIn("render_instructions()", source)

    def test_it_is_titled_as_a_page_not_a_fragment(self):
        self.assertIn("<title>Instructions", render_instructions())


class SelfContainedTests(unittest.TestCase):
    """Offline is the feature; one CDN reference would remove it."""

    def test_neither_page_references_an_external_asset(self):
        for name, page in (("home", render_home()), ("instructions", render_instructions())):
            with self.subTest(page=name):
                self.assertIsNone(EXTERNAL.search(page), f"{name} loads something remote")

    def test_neither_page_pulls_in_a_script_tag(self):
        for name, page in (("home", render_home()), ("instructions", render_instructions())):
            with self.subTest(page=name):
                self.assertNotIn("<script", page.lower())


class HonestyTests(unittest.TestCase):
    """The caveats are the reason the page exists; they are not decoration."""

    @classmethod
    def setUpClass(cls):
        cls.page = render_instructions()

    def test_it_says_the_plate_is_a_set_not_a_ranking(self):
        self.assertIn("set, not a ranking", self.page)
        self.assertIn("Assay the whole plate", self.page)

    def test_it_says_the_selection_enriches_rather_than_predicts(self):
        self.assertIn("Enrichment, not prediction", self.page)

    def test_it_states_the_scope_of_the_models(self):
        lowered = self.page.lower()
        self.assertIn("know nothing about catalysis", lowered)

    def test_it_says_findings_are_review_flags(self):
        self.assertIn("prompts to look, not defects", self.page)

    def test_it_disclaims_experimental_measurement(self):
        self.assertIn("not claim to predict", self.page)

    def test_it_states_what_leaves_the_machine(self):
        self.assertIn("binds to localhost", self.page)
        self.assertIn("development server", self.page)

    def test_it_points_large_libraries_at_the_command_line(self):
        self.assertIn("protein-audit screen", self.page)


class DocumentationTests(unittest.TestCase):
    def test_the_web_readme_exists_and_names_every_route(self):
        readme = ROOT / "WEB_INTERFACE.md"
        self.assertTrue(readme.is_file())
        text = readme.read_text(encoding="utf-8")
        for route in ("/instructions", "/health", "/analyze", "/validate", "/benchmark"):
            self.assertIn(route, text, route)

    def test_the_readme_states_the_production_server_caveat(self):
        text = (ROOT / "WEB_INTERFACE.md").read_text(encoding="utf-8")
        self.assertIn("development server", text)


if __name__ == "__main__":
    unittest.main()
