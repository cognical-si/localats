import json
from pathlib import Path
import sys
import unittest

PACKAGE = Path(__file__).resolve().parents[1]
if str(PACKAGE) not in sys.path:
    sys.path.append(str(PACKAGE))

from localats import ByteLevelBpeTokenizer, LocalATS
from localats.guardrails.skill_guard import production_scope_rescue
from localats.types import ReaderOutput

FIXTURES = PACKAGE.parent / "spec" / "conformance"
TOKENIZER_JSON = {"model": {"type": "BPE", "vocab": {"[CLS]": 1, "[SEP]": 2, "[UNK]": 3}}}
JOB = "Requirements\n- Production experience with Python."
PRODUCTION_RESUME = "Engineer\nExperience:\n- Deployed Python services in production serving 200k daily users."
PADDED_PRODUCTION_RESUME = PRODUCTION_RESUME + "\n" + "Additional engineering work in production.\n" * 12
NON_PRODUCTION_RESUME = "Engineer\nExperience:\n- Built Python services for internal testing."
PADDED_NON_PRODUCTION_RESUME = NON_PRODUCTION_RESUME + "\n" + "Additional engineering work for internal testing.\n" * 12


class PartialReader:
    calibration = dict(temperature=1, classBias=[0, 0, 0, 0])
    max_tokens = 256

    def __init__(self, tokenizer):
        self.tokenizer = tokenizer
        self.calls = []

    def load(self):
        pass

    def dispose(self):
        pass

    def score(self, request):
        self.calls.append(request)
        size, count = len(request.input_ids), len(request.membership)
        return ReaderOutput([[1, 0, 0, 0, 0] for _ in range(size)],
                            [[0, 8, 0, 0] for _ in range(count)],
                            [[0] * size for _ in range(count)])

    def get_info(self):
        return dict(id="localats-v1-fixture", version="1.0.0", backend="mock", runtime="test", sha256="0" * 64)


def audit_with_partial_reader(resume):
    tokenizer = ByteLevelBpeTokenizer(TOKENIZER_JSON)
    reader = PartialReader(tokenizer)
    with LocalATS(backend=reader) as ats:
        return ats.audit(resume=resume, job_description=JOB, evaluation_date="2026-12-18").to_dict()


class ProductionRescueRegression(unittest.TestCase):
    def test_or_alternative_rescues_with_one_skill_present_in_work(self):
        resume = "Experience:\n- Deployed Kafka event pipelines in production serving 200k daily users."
        self.assertTrue(production_scope_rescue("Production experience with Kafka or Rabbit MQ.", resume))

    def test_conjunctive_requires_every_skill_in_work(self):
        resume = "Experience:\n- Deployed Kafka event pipelines in production serving 200k daily users."
        self.assertFalse(production_scope_rescue("Production experience with Kafka and Rabbit MQ.", resume))

    def test_alternative_requires_at_least_one_target_skill_in_work(self):
        resume = "Experience:\n- Deployed Python services in production serving 200k daily users."
        self.assertFalse(production_scope_rescue("Production experience with Kafka or Rabbit MQ.", resume))

    def test_alternative_version_mismatch_and_non_production_blocks_are_preserved(self):
        self.assertTrue(production_scope_rescue(
            "Production experience with Java 21 or Python.",
            "Experience:\n- Maintained Java 17 services in production.\n- Deployed Python services in production.",
        ))
        self.assertFalse(production_scope_rescue(
            "Production experience with Java 21 or Go.",
            "Experience:\n- Maintained Java 17 services in production.\n- Deployed Python services in production.",
        ))
        self.assertFalse(production_scope_rescue(
            "Production experience with Kafka or Rabbit MQ.", "Skills: Kafka, Rabbit MQ",
        ))


class WindowLengthRescueParity(unittest.TestCase):
    def test_single_and_multi_window_rescues_are_identical(self):
        single = audit_with_partial_reader(PRODUCTION_RESUME)
        multi = audit_with_partial_reader(PADDED_PRODUCTION_RESUME)
        self.assertEqual(single["documentDiagnostics"]["windowCount"], 1)
        self.assertGreater(multi["documentDiagnostics"]["windowCount"], 1)
        for report in (single, multi):
            self.assertEqual(len(report["findings"]), 1)
            finding = report["findings"][0]
            self.assertEqual(finding["label"], "supported")
            self.assertEqual(finding["trace"], dict(
                neuralLabel="partial", rulesApplied=["production_scope_rescue"], finalLabel="supported",
            ))
        self.assertEqual(single["findings"][0]["trace"], multi["findings"][0]["trace"])

    def test_single_and_multi_window_partials_are_identical_without_production_evidence(self):
        single = audit_with_partial_reader(NON_PRODUCTION_RESUME)
        multi = audit_with_partial_reader(PADDED_NON_PRODUCTION_RESUME)
        self.assertEqual(single["documentDiagnostics"]["windowCount"], 1)
        self.assertGreater(multi["documentDiagnostics"]["windowCount"], 1)
        for report in (single, multi):
            self.assertEqual(len(report["findings"]), 1)
            finding = report["findings"][0]
            self.assertEqual(finding["label"], "partial")
            self.assertNotIn("production_scope_rescue", finding["trace"]["rulesApplied"])
        self.assertEqual(single["findings"][0]["trace"], multi["findings"][0]["trace"])


class CompactTokenizerParity(unittest.TestCase):
    def test_compact_and_pretty_tokenizer_json_produce_identical_ids_and_offsets(self):
        fixture = json.loads((FIXTURES / "bpe_tokenizer.golden.json").read_text(encoding="utf-8"))
        pretty = json.dumps(fixture["tokenizer"], ensure_ascii=False, indent=2)
        compact = json.dumps(fixture["tokenizer"], ensure_ascii=False, separators=(",", ":"))
        self.assertIn("\n", pretty)
        self.assertNotIn("\n", compact)
        self.assertLess(len(compact), len(pretty))
        compact_tokenizer = ByteLevelBpeTokenizer(json.loads(compact))
        pretty_tokenizer = ByteLevelBpeTokenizer(json.loads(pretty))
        for source in (
            "Élan, café!", "Élan café!", "😀naïve中文", "ab\t <KEEP> \nab", "ab[SEP]ab", "you're  ready?!\t\n",
        ):
            compact_tokens = compact_tokenizer.encode_with_offsets(source)
            pretty_tokens = pretty_tokenizer.encode_with_offsets(source)
            self.assertEqual(compact_tokens, pretty_tokens)
            self.assertEqual(compact_tokenizer.encode(source), pretty_tokenizer.encode(source))
            self.assertEqual(
                [(row["id"], row["charStart"], row["charEnd"]) for row in compact_tokens],
                [(row["id"], row["charStart"], row["charEnd"]) for row in pretty_tokens],
            )
