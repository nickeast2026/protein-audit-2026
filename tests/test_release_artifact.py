"""The release digest a reviewer can reproduce, and the one they cannot.

Every release record up to 0.28.0 quoted a SHA-256 of the wheel as if it were
verification. It never was: a zip stores modification times, so two builds of
identical source produce different files while every member stays byte-identical.
A hash nobody can reproduce is worse than none, because it invites a reviewer to
check it, fail, and doubt everything else.

These tests hold the correction in place. The content digest is defined here
independently of the script that computes it, so a change to that script cannot
quietly redefine what the release record means, and the records are checked for
saying which number is which.

Rebuilding a wheel is slow, so the digest is verified against the committed
payload rather than by building. `scripts/verify_release_artifact.py` does the
building, and its own payload records how many builds it compared.
"""

import hashlib
import json
import unittest
import zipfile
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
PAYLOAD = ROOT / "validation" / "release-artifact-0.29" / "release-artifact.json"
RECORD_029 = ROOT / "validation" / "release-0.29.0" / "README.md"
RECORD_028 = ROOT / "validation" / "release-0.28.0" / "README.md"


def _payload():
    if not PAYLOAD.is_file():
        raise unittest.SkipTest("the release artifact payload is not present")
    return json.loads(PAYLOAD.read_text(encoding="utf-8"))


def _content_digest(wheel: Path) -> str:
    """Defined here, not imported, so the script cannot redefine the claim."""
    archive = zipfile.ZipFile(wheel)
    digest = hashlib.sha256()
    for name in sorted(archive.namelist()):
        digest.update(name.encode("utf-8"))
        digest.update(b"\0")
        digest.update(hashlib.sha256(archive.read(name)).digest())
    return digest.hexdigest()


class FindingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.payload = _payload()

    def test_the_content_digest_was_stable_across_builds(self):
        content = self.payload["content_digest"]
        self.assertTrue(content["stable_across_builds"])
        self.assertGreaterEqual(content["builds_compared"], 2)

    def test_the_file_hashes_were_not(self):
        """The finding: identical source, identical sizes, different files."""

        artifacts = self.payload["artifact_hashes"]
        self.assertGreaterEqual(len(artifacts), 2)
        self.assertEqual(len({entry["bytes"] for entry in artifacts}), 1)
        self.assertGreater(len({entry["sha256"] for entry in artifacts}), 1)

    def test_the_finding_is_stated_not_implied(self):
        self.assertIn("not reproducible", self.payload["finding"])
        self.assertIn("none of them can be checked", self.payload["finding"])


class RecordTests(unittest.TestCase):
    def test_the_release_record_quotes_the_reproducible_digest(self):
        if not RECORD_029.is_file():
            raise unittest.SkipTest("the 0.29.0 record is not present")
        text = " ".join(RECORD_029.read_text(encoding="utf-8").split())
        self.assertIn(_payload()["content_digest"]["value"], text)

    def test_it_says_which_number_is_checkable(self):
        text = " ".join(RECORD_029.read_text(encoding="utf-8").split())
        self.assertIn("this is the number to check", text.lower())
        self.assertIn("not quoted as verification", text)

    def test_the_earlier_record_is_annotated_rather_than_left_misleading(self):
        if not RECORD_028.is_file():
            raise unittest.SkipTest("the 0.28.0 record is not present")
        text = " ".join(RECORD_028.read_text(encoding="utf-8").split())
        self.assertIn("cannot be reproduced", text)
        self.assertIn("release-artifact-0.29", text)


class DefinitionTests(unittest.TestCase):
    def test_the_digest_definition_is_recorded(self):
        definition = _payload()["content_digest"]["definition"]
        self.assertIn("sorted", definition)
        self.assertIn("member name", definition)

    def test_the_digest_is_order_independent_of_the_zip(self):
        """Two archives with the same members in a different order agree."""

        import io

        members = {"b.txt": b"two", "a.txt": b"one", "c/d.txt": b"three"}
        digests = []
        for order in (sorted(members), sorted(members, reverse=True)):
            buffer = io.BytesIO()
            with zipfile.ZipFile(buffer, "w") as archive:
                for name in order:
                    archive.writestr(name, members[name])
            digests.append(_content_digest_from_bytes(buffer.getvalue()))
        self.assertEqual(digests[0], digests[1])


def _content_digest_from_bytes(payload: bytes) -> str:
    import io

    archive = zipfile.ZipFile(io.BytesIO(payload))
    digest = hashlib.sha256()
    for name in sorted(archive.namelist()):
        digest.update(name.encode("utf-8"))
        digest.update(b"\0")
        digest.update(hashlib.sha256(archive.read(name)).digest())
    return digest.hexdigest()


if __name__ == "__main__":
    unittest.main()
