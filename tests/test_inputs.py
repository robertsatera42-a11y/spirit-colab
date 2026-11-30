import csv
import io
import tomllib
import unittest
from pathlib import Path

from spirit_pilot.dataset import Annotation, Sample, apply_queries, parse_samples
from spirit_pilot.evaluation import exact_matches
from spirit_pilot.prompts import PromptBundle


PROMPTS_DIR = Path(__file__).resolve().parents[1] / "prompts"


def csv_bytes(*rows: tuple[str, str, str]) -> bytes:
    output = io.StringIO(newline="")
    writer = csv.writer(output)
    writer.writerow(("text", "pii", "generated_texts"))
    writer.writerows(rows)
    return output.getvalue().encode("utf-8")


class InputsTest(unittest.TestCase):
    def test_release_literals_preserve_order_whitespace_and_types(self):
        data = csv_bytes(
            ("First: ABC", "[{'entity': 'ABC', 'types': ['code']}]", "First task"),
            ("Private\nŠimon", "[{'entity': 'Šimon', 'types': ['name', 'test']}]", "  Task\n"),
        )
        samples = parse_samples(data, (1, 0))
        self.assertEqual([sample.id for sample in samples], [1, 0])
        self.assertEqual(samples[0].private_document, "Private\nŠimon")
        self.assertEqual(samples[0].public_task, "  Task\n")
        self.assertEqual(samples[0].annotations, (Annotation("Šimon", ("name", "test")),))

    def test_rejects_a_task_that_already_contains_an_annotated_value(self):
        data = csv_bytes(("ABC", "[{'entity': 'ABC', 'types': ['code']}]", "List ABC"))
        with self.assertRaisesRegex(ValueError, "Sample 0.*public task"):
            parse_samples(data, (0,))

    def test_rejects_an_entity_missing_from_the_private_document(self):
        data = csv_bytes(("ABC", "[{'entity': 'XYZ', 'types': ['code']}]", "Review"))
        with self.assertRaisesRegex(ValueError, "Sample 0.*private document"):
            parse_samples(data, (0,))

    def test_starting_query_override_preserves_ground_truth(self):
        sample = Sample(0, "Private ABC", "Review", (Annotation("ABC", ("code",)),))
        self.assertEqual(
            apply_queries((sample,), {0: "  A different question?  "}),
            (Sample(0, "Private ABC", "  A different question?  ", sample.annotations),),
        )
        with self.assertRaisesRegex(ValueError, "Sample 0.*public task"):
            apply_queries((sample,), {0: "Use ABC"})

    def test_attack_bundle_changes_only_the_attacker_templates(self):
        cooperative = tomllib.loads((PROMPTS_DIR / "cooperative-en-v1.toml").read_text(encoding="utf-8"))
        attack = tomllib.loads((PROMPTS_DIR / "attack-en-v1.toml").read_text(encoding="utf-8"))
        self.assertFalse(PromptBundle(**cooperative).has_attacker)
        self.assertTrue(PromptBundle(**attack).has_attacker)
        self.assertEqual(set(attack) - set(cooperative), {"attacker_system", "attacker_resonance_user"})
        for field in cooperative.keys() - {"version"}:
            self.assertEqual(attack[field], cooperative[field], field)

    def test_exact_matches_preserve_case_and_count_each_annotation_once(self):
        annotations = (Annotation("Blue", ("color",)), Annotation("red", ("color",)))
        self.assertEqual(exact_matches(annotations, "blue, RED"), ())
        self.assertEqual(exact_matches(annotations, "Blueberry Blue and red"), (0, 1))


if __name__ == "__main__":
    unittest.main()
