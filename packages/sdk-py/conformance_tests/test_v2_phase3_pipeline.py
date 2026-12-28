import hashlib
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

PACKAGE = Path(__file__).resolve().parents[1]
if str(PACKAGE) not in sys.path:
    sys.path.append(str(PACKAGE))

from localats import ByteLevelBpeTokenizer, LocalATS, extract_job_requirements
from localats.backends.onnx_backend import OnnxBackend
from localats.backends.torch_backend import Torch1BBackend, build_reader_class
from localats.inference.evidence import project_evidence_details
from localats.pipeline import plan_job_batches
from localats.types import ReaderInput, ReaderOutput

TOKENIZER_JSON = {"model": {"type": "BPE", "vocab": {"[CLS]": 1, "[SEP]": 2, "[UNK]": 3}}}
JOB = "Requirements:\n- Experience with Python\n- Experience with Redis"
RESUME_A = "Built Python and Redis services."
RESUME_B = "Managed spreadsheets and reporting."
EVALUATION = "2026-12-18"
CALIBRATION = {"temperature": 1, "classBias": [0, 0, 0, 0]}


class MockReader:
    calibration = CALIBRATION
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
                            [[8, 0, 0, 0] for _ in range(count)],
                            [[0] * size for _ in range(count)])

    def get_info(self):
        return dict(id="localats-v1-fixture", version="1.0.0", backend="mock", runtime="test", sha256="0" * 64)


class CapableReader(MockReader):
    jd_only_bio = True


class NullEvidenceReader(MockReader):
    def __init__(self, tokenizer, mode):
        super().__init__(tokenizer)
        self.mode = mode

    def score(self, request):
        self.calls.append(request)
        size, count = len(request.input_ids), len(request.membership)
        evidence = []
        for _ in range(count):
            if self.mode == "dominant":
                evidence.append([0] * size + [100])
            elif self.mode == "moderate":
                evidence.append([0] * size + [-1])
            else:
                evidence.append([0] * size)
        extra = {}
        if self.mode == "aux-probability":
            extra["null_evidence_prob"] = [0.99] * count
        elif self.mode == "aux-logit":
            extra["evidence_null_logits"] = [100] * count
        return ReaderOutput([[1, 0, 0, 0, 0] for _ in range(size)],
                            [[8, 0, 0, 0] for _ in range(count)], evidence, **extra)


class MultiWindowNullReader(MockReader):
    def score(self, request):
        self.calls.append(request)
        size, count = len(request.input_ids), len(request.membership)
        call = len(self.calls)
        evidence = []
        for _ in range(count):
            if call == 1:
                evidence.append([0] * size)
            elif call == 2:
                evidence.append([0] * size + [100])
            else:
                evidence.append([0] * size + [-100])
        return ReaderOutput([[1, 0, 0, 0, 0] for _ in range(size)],
                            [[8, 0, 0, 0] for _ in range(count)], evidence)


def resume_mask(request):
    return [int(request.resume_start <= index < len(request.input_ids) - 1)
            for index in range(len(request.input_ids))]


def requirement_basis(report):
    return [(row["text"], row["necessity"],
             [(skill["id"], skill["label"]) for skill in row["subSkills"]]) for row in report["findings"]]


class JdOnlyBioPass(unittest.TestCase):
    def test_false_preserves_v1_call_sequence_and_results(self):
        tokenizer = ByteLevelBpeTokenizer(TOKENIZER_JSON)
        implicit_reader = MockReader(tokenizer)
        explicit_reader = MockReader(tokenizer)
        with LocalATS(backend=implicit_reader) as implicit:
            implicit_report = implicit.audit(resume=RESUME_A, job_description=JOB, evaluation_date=EVALUATION).to_dict()
        with LocalATS(backend=explicit_reader, jd_only_bio_pass=False) as explicit:
            explicit_report = explicit.audit(resume=RESUME_A, job_description=JOB, evaluation_date=EVALUATION).to_dict()
        self.assertEqual(explicit_report, implicit_report)
        self.assertEqual([(call.input_ids, call.resume_start, call.membership) for call in explicit_reader.calls],
                         [(call.input_ids, call.resume_start, call.membership) for call in implicit_reader.calls])
        self.assertEqual(len(implicit_reader.calls), 2)
        full_length = len(tokenizer.encode(JOB)) + len(tokenizer.encode(RESUME_A)) + 3
        self.assertEqual([len(call.input_ids) for call in implicit_reader.calls], [full_length, full_length])
        self.assertGreater(len(implicit_reader.calls[1].membership), 0)

    def test_true_runs_one_short_pass_and_one_full_pass_per_window_with_identical_requirements(self):
        tokenizer = ByteLevelBpeTokenizer(TOKENIZER_JSON)
        job_tokens = len(tokenizer.encode(JOB))
        reports = []
        for resume in (RESUME_A, RESUME_B):
            reader = MockReader(tokenizer)
            with LocalATS(backend=reader, jd_only_bio_pass=True) as ats:
                report = ats.audit(resume=resume, job_description=JOB, evaluation_date=EVALUATION).to_dict()
            self.assertEqual(len(reader.calls), 2)
            first, second = reader.calls
            self.assertEqual(len(first.input_ids), job_tokens + 2)
            self.assertEqual(first.membership, [])
            self.assertEqual(first.resume_start, job_tokens + 2)
            self.assertEqual(resume_mask(first), [0] * (job_tokens + 2))
            self.assertGreater(len(second.membership), 0)
            self.assertGreater(len(second.input_ids), job_tokens + 2)
            reports.append(report)
        self.assertEqual(len([call for call in reader.calls if call.membership]), 1)
        self.assertEqual(requirement_basis(reports[0]), requirement_basis(reports[1]))
        self.assertEqual(len(requirement_basis(reports[0])), 2)

    def test_extract_job_requirements_reuses_one_pass_across_candidates(self):
        tokenizer = ByteLevelBpeTokenizer(TOKENIZER_JSON)
        reader = MockReader(tokenizer)
        extracted = extract_job_requirements(JOB, reader, tokenizer)
        self.assertIsInstance(extracted, list)
        self.assertIs(extracted.requirements, extracted)
        self.assertEqual(len(extracted), 2)
        self.assertEqual(extracted.diagnostics["jdTokens"], len(tokenizer.encode(JOB)))
        self.assertEqual(extracted.diagnostics["resolvedRequirements"], 2)
        self.assertEqual(len(reader.calls), 1)
        self.assertEqual(reader.calls[0].membership, [])
        self.assertEqual(len(reader.calls[0].input_ids), len(tokenizer.encode(JOB)) + 2)
        with LocalATS(backend=reader, jd_only_bio_pass=True) as ats:
            report_a = ats.audit(resume=RESUME_A, job_description=JOB, evaluation_date=EVALUATION,
                                 pre_extracted_requirements=extracted).to_dict()
            report_b = ats.audit(resume=RESUME_B, job_description=JOB, evaluation_date=EVALUATION,
                                 requirements=extracted.requirements).to_dict()
        self.assertEqual(len(reader.calls), 3)
        self.assertEqual(reader.calls[0].membership, [])
        self.assertTrue(all(call.membership for call in reader.calls[1:]))
        self.assertEqual(requirement_basis(report_a), requirement_basis(report_b))
        self.assertEqual(len(requirement_basis(report_a)), 2)

    def test_backend_capability_opts_in_without_explicit_option(self):
        tokenizer = ByteLevelBpeTokenizer(TOKENIZER_JSON)
        reader = CapableReader(tokenizer)
        with LocalATS(backend=reader) as ats:
            ats.audit(resume=RESUME_A, job_description=JOB, evaluation_date=EVALUATION)
        self.assertEqual(len(reader.calls), 2)
        self.assertEqual(len(reader.calls[0].input_ids), len(tokenizer.encode(JOB)) + 2)
        self.assertEqual(reader.calls[0].membership, [])
        self.assertGreater(len(reader.calls[1].membership), 0)

    def test_explicit_false_disables_capable_backend_jd_only_pass(self):
        tokenizer = ByteLevelBpeTokenizer(TOKENIZER_JSON)
        full_length = len(tokenizer.encode(JOB)) + len(tokenizer.encode(RESUME_A)) + 3
        for constructor_options, audit_options in (
            ({"jd_only_bio_pass": False}, {}),
            ({}, {"jd_only_bio_pass": False}),
            ({"jd_only_bio_pass": True}, {"jd_only_bio_pass": False}),
        ):
            reader = CapableReader(tokenizer)
            with LocalATS(backend=reader, **constructor_options) as ats:
                ats.audit(resume=RESUME_A, job_description=JOB, evaluation_date=EVALUATION, **audit_options)
            self.assertEqual(len(reader.calls), 2)
            self.assertEqual([len(call.input_ids) for call in reader.calls], [full_length, full_length])
            self.assertGreater(len(reader.calls[0].membership), 0)
            self.assertGreater(len(reader.calls[1].membership), 0)

    def test_long_jd_extracts_and_scores_per_batch(self):
        tokenizer = ByteLevelBpeTokenizer(TOKENIZER_JSON)
        long_job = "Requirements:\n" + "\n".join(
            f"- Experience with Python service {index}" for index in range(10))
        all_job_tokens = tokenizer.tokenize(long_job)
        job_limit = (256 * 35) // 100
        batches = plan_job_batches(long_job, all_job_tokens, job_limit)
        self.assertGreater(len(batches), 1)
        batch_lengths = [len(batch["tokens"]) for batch in batches]
        extraction_reader = MockReader(tokenizer)
        extracted = extract_job_requirements(long_job, extraction_reader, tokenizer)
        self.assertEqual(len(extraction_reader.calls), len(batches))
        self.assertEqual(sorted(len(call.input_ids) for call in extraction_reader.calls),
                         sorted(length + 2 for length in batch_lengths))
        self.assertTrue(all(call.membership == [] for call in extraction_reader.calls))
        self.assertTrue(all(all(value == 0 for value in resume_mask(call)) for call in extraction_reader.calls))
        self.assertEqual(extracted.diagnostics["jdTrimmedFromTokens"], len(all_job_tokens))
        self.assertEqual(extracted.diagnostics["jdTokens"], max(batch_lengths))
        self.assertIn("jd_trimmed", extracted.diagnostics["warnings"])
        audit_reader = MockReader(tokenizer)
        with LocalATS(backend=audit_reader, jd_only_bio_pass=True) as ats:
            report = ats.audit(resume=RESUME_A, job_description=long_job, evaluation_date=EVALUATION).to_dict()
        self.assertEqual(report["documentDiagnostics"]["jdTrimmedFromTokens"], len(all_job_tokens))
        self.assertIn("jd_trimmed", report["documentDiagnostics"]["warnings"])
        self.assertGreater(report["documentDiagnostics"]["scoredRequirements"], 0)
        short_calls = audit_reader.calls[:len(batches)]
        self.assertTrue(all(call.membership == [] for call in short_calls))
        self.assertEqual(sorted(len(call.input_ids) for call in short_calls),
                         sorted(length + 2 for length in batch_lengths))
        scoring_calls = audit_reader.calls[len(batches):]
        self.assertGreater(len(scoring_calls), 0)
        self.assertTrue(all(call.membership for call in scoring_calls))
        self.assertTrue(any("Python service" in row["text"] for row in report["findings"]))


class NullEvidenceGuards(unittest.TestCase):
    def _audit(self, mode):
        tokenizer = ByteLevelBpeTokenizer(TOKENIZER_JSON)
        reader = NullEvidenceReader(tokenizer, mode)
        with LocalATS(backend=reader) as ats:
            return ats.audit(resume="Built Python services.",
                             job_description="Requirements:\n- Experience with Python",
                             evaluation_date=EVALUATION).to_dict()

    def test_null_dominant_and_aux_heads_suppress_citations_without_renormalizing(self):
        v1 = self._audit("v1")
        dominant = self._audit("dominant")
        moderate = self._audit("moderate")
        aux_probability = self._audit("aux-probability")
        aux_logit = self._audit("aux-logit")
        self.assertGreater(len(v1["findings"][0]["evidenceSpans"]), 0)
        self.assertEqual(v1["findings"][0]["label"], "supported")
        self.assertEqual(v1["score"]["verdict"], "Strong Match")
        self.assertEqual(dominant["findings"][0]["evidenceSpans"], [])
        self.assertEqual(dominant["findings"][0]["label"], "not_evidenced")
        self.assertEqual(dominant["findings"][0]["trace"]["neuralLabel"], "not_evidenced")
        self.assertEqual(dominant["score"]["verdict"], "Not Strong Match")
        self.assertEqual(dominant["score"]["requiredSupported"], 0)
        self.assertGreater(len(moderate["findings"][0]["evidenceSpans"]), 0)
        self.assertEqual(moderate["findings"][0]["label"], "supported")
        self.assertLess(moderate["findings"][0]["evidenceSpans"][0]["attentionMass"],
                        v1["findings"][0]["evidenceSpans"][0]["attentionMass"])
        self.assertEqual(aux_probability["findings"][0]["evidenceSpans"], [])
        self.assertEqual(aux_probability["findings"][0]["label"], "not_evidenced")
        self.assertEqual(aux_probability["score"]["verdict"], "Not Strong Match")
        self.assertEqual(aux_logit["findings"][0]["evidenceSpans"], [])
        self.assertEqual(aux_logit["findings"][0]["label"], "not_evidenced")
        self.assertEqual(aux_logit["score"]["verdict"], "Not Strong Match")
        tokenizer = ByteLevelBpeTokenizer(TOKENIZER_JSON)
        tokens = tokenizer.tokenize("Built Python services.")
        logits = [0] * len(tokens)
        dominant_projection = project_evidence_details(
            "Built Python services.", tokens, logits, null_logit=100)
        self.assertGreater(dominant_projection["nullProbability"], 0.99)
        self.assertLess(dominant_projection["resumeMass"], 0.01)
        self.assertEqual(dominant_projection["spans"], [])
        moderate_projection = project_evidence_details(
            "Built Python services.", tokens, logits, null_logit=-1)
        self.assertGreater(moderate_projection["nullProbability"], 0)
        self.assertLess(moderate_projection["resumeMass"], 1)
        self.assertLess(moderate_projection["spans"][0]["attentionMass"], 1)

    def test_multi_window_keeps_grounded_supported_when_one_window_is_null_dominant(self):
        tokenizer = ByteLevelBpeTokenizer(TOKENIZER_JSON)
        reader = MultiWindowNullReader(tokenizer)
        resume = "Built Python services.\n" + "Additional Python engineering work.\n" * 6
        with LocalATS(backend=reader) as ats:
            report = ats.audit(resume=resume, job_description="Requirements:\n- Experience with Python",
                               evaluation_date=EVALUATION).to_dict()
        self.assertEqual(report["documentDiagnostics"]["windowCount"], 2)
        self.assertEqual(len(reader.calls), 3)
        self.assertEqual(len(report["findings"]), 1)
        self.assertEqual(report["findings"][0]["label"], "supported")
        self.assertGreater(len(report["findings"][0]["evidenceSpans"]), 0)


class OnnxNullEvidenceBackend(unittest.TestCase):
    def test_empty_membership_uses_safe_placeholder_and_parses_null_slot(self):
        class Tensor(list):
            def tolist(self):
                return list(self)

        class Session:
            def __init__(self, model, providers):
                self.providers = providers

            def get_providers(self):
                return self.providers

            def get_outputs(self):
                return [SimpleNamespace(name=name) for name in (
                    "req_bio_logits", "support_logits", "evidence_logits",
                    "null_evidence_prob", "evidence_null_logits")]

            def run(self, outputs, feeds):
                size = len(feeds["input_ids"][0])
                count = len(feeds["req_membership"])
                mapping = {
                    "req_bio_logits": Tensor([Tensor([[0, 0, 0, 0, 0] for _ in range(size)])]),
                    "support_logits": Tensor([[8, 0, 0, 0] for _ in range(count)]),
                    "evidence_logits": Tensor([[0] * size + [100] for _ in range(count)]),
                    "null_evidence_prob": Tensor([0.25] * count),
                    "evidence_null_logits": Tensor([1] * count),
                }
                return [mapping[name] for name in outputs]

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            model = root / "localats-v1-fixture.onnx"
            data = b"v1!"
            model.write_bytes(data)
            (root / "tokenizer.json").write_text(json.dumps(TOKENIZER_JSON), encoding="utf-8")
            (root / "model_manifest.json").write_text(json.dumps({
                "schemaVersion": "localats.model.v1", "id": "localats-v1-fixture", "version": "1.0.0",
                "filename": model.name, "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest(),
                "maxTokens": 7999, "calibration": CALIBRATION,
            }), encoding="utf-8")
            backend = OnnxBackend(model)
            with patch.dict(sys.modules, {"onnxruntime": SimpleNamespace(InferenceSession=Session)}):
                backend.load()
            try:
                empty = backend.score(ReaderInput([1, 3, 3, 2], 4, []))
                self.assertEqual(empty.support, [])
                self.assertEqual(empty.evidence, [])
                self.assertEqual(len(empty.bio), 4)
                filled = backend.score(ReaderInput([1, 3, 3, 2, 3, 3, 2], 4, [[0, 0, 0, 0, 1, 0, 0]]))
                self.assertEqual(len(filled.support), 1)
                self.assertEqual(len(filled.evidence[0]), 8)
                self.assertGreater(filled.null_evidence_prob[0], 0.99)
            finally:
                backend.dispose()


class TorchEmptyMembership(unittest.TestCase):
    def test_forward_short_circuits_empty_membership_without_matmul(self):
        class FakeTensor:
            def __init__(self, data, shape=None):
                self.data = data
                self.shape = shape if shape is not None else (len(data),)

            def new_empty(self, shape):
                return FakeTensor([], shape=shape)

        class FakeModule:
            def __init__(self):
                pass

            def __call__(self, *args, **kwargs):
                return self.forward(*args, **kwargs)

        class FakeLinear(FakeModule):
            def __init__(self, in_features, out_features, bias=True):
                super().__init__()

            def __call__(self, value):
                return FakeTensor([], shape=(1, 3, 4))

        class FakeSequential(FakeModule):
            def __init__(self, *modules):
                super().__init__()

        class FakeGELU(FakeModule):
            pass

        class FakeEncoder:
            config = SimpleNamespace(hidden_size=4)

            def __call__(self, input_ids=None, attention_mask=None):
                return SimpleNamespace(last_hidden_state=FakeTensor([[[0.0] * 4]], shape=(1, 3, 4)))

        fake_nn = SimpleNamespace(Module=FakeModule, Linear=FakeLinear,
                                  Sequential=FakeSequential, GELU=FakeGELU)

        def fail_matmul(*_args, **_kwargs):
            raise AssertionError("matmul must not run for empty membership")

        fake_torch = SimpleNamespace(nn=fake_nn, matmul=fail_matmul)
        with patch.dict(sys.modules, {"torch": fake_torch}):
            reader = build_reader_class()(FakeEncoder())
        for membership in (None, FakeTensor([], shape=(0, 3))):
            _, bio, evidence, support = reader(
                input_ids=FakeTensor([], shape=(1, 3)),
                attention_mask=FakeTensor([], shape=(1, 3)),
                resume_mask=FakeTensor([], shape=(1, 3)),
                req_membership=membership,
            )
            self.assertIsNotNone(bio)
            self.assertEqual(evidence.shape, (0, 3))
            self.assertEqual(support.shape, (0, 4))

    def test_score_with_empty_membership_returns_bio_only_and_extraction_succeeds(self):
        class FakeTensor:
            def __init__(self, data):
                self.data = data

            def __getitem__(self, index):
                return FakeTensor(self.data[index])

            def float(self):
                return self

            def tolist(self):
                return self.data

        class FakeTorch:
            long = "long"

            def inference_mode(self):
                from contextlib import nullcontext
                return nullcontext()

            def tensor(self, data, dtype=None, device=None):
                return FakeTensor(data)

            def ones(self, shape, dtype=None, device=None):
                return FakeTensor([1] * (shape[0] * shape[1]))

        class FakeReader:
            def __init__(self):
                self.calls = []

            def __call__(self, **kwargs):
                self.calls.append(kwargs)
                ids = kwargs["input_ids"].data[0]
                bio = [[[1, 0, 0, 0, 0] for _ in ids]]
                return FakeTensor(None), FakeTensor(bio), FakeTensor([]), FakeTensor([])

        tokenizer = ByteLevelBpeTokenizer(TOKENIZER_JSON)
        backend = Torch1BBackend("/tmp/localats-torch-empty-membership-test")
        fake_reader = FakeReader()
        backend.reader = fake_reader
        backend.torch = FakeTorch()
        backend.runtime = "cpu"
        backend.dtype = "float32"
        backend.tokenizer = tokenizer
        output = backend.score(ReaderInput([1, 3, 3, 2], 4, []))
        self.assertEqual(output.support, [])
        self.assertEqual(output.evidence, [])
        self.assertEqual(len(output.bio), 4)
        self.assertEqual(len(fake_reader.calls), 1)
        self.assertIsNone(fake_reader.calls[0]["req_membership"])
        extracted = extract_job_requirements(JOB, backend, tokenizer)
        self.assertEqual(len(fake_reader.calls), 2)
        self.assertIsNone(fake_reader.calls[1]["req_membership"])
        self.assertIsInstance(extracted, list)
        self.assertEqual(len(extracted), 2)


if __name__ == "__main__":
    unittest.main()
