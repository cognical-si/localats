"""Cross-SDK parity tests verifying the canonical PyO3 native Rust core."""
from pathlib import Path
import sys
import unittest

PACKAGE = Path(__file__).resolve().parents[1]
if str(PACKAGE) not in sys.path:
    sys.path.append(str(PACKAGE))

from localats import ByteLevelBpeTokenizer, LocalATS, audit_preview, extract_job_requirements
from localats.guardrails.skill_guard import production_scope_rescue, skill_guard
from localats.normalize import normalize_with_offsets
from localats.structure.tech_skills import match_tech_skills
from localats.structure.timeline import parse_timeline
from localats.types import ReaderOutput

TOKENIZER_JSON = {"model": {"type": "BPE", "vocab": {"[CLS]": 1, "[SEP]": 2, "[UNK]": 3}}}


class _MockReader:
    calibration = {"temperature": 1.0, "classBias": [0.0, 0.0, 0.0, 0.0]}
    max_tokens = 512

    def __init__(self, tokenizer):
        self.tokenizer = tokenizer
        self.calls = []

    def load(self):
        pass

    def dispose(self):
        pass

    def get_info(self):
        return {
            "id": "localats-v2-mock",
            "version": "2.0.0",
            "backend": "mock",
            "runtime": "test",
            "sha256": "0" * 64,
        }

    def score(self, request):
        self.calls.append(request)
        n = len(request.input_ids)
        r = len(request.membership)
        return ReaderOutput(
            [[1.0, 0.0, 0.0, 0.0, 0.0] for _ in range(n)],
            [[8.0, 0.0, 0.0, 0.0] for _ in range(r)],
            [[0.0] * n for _ in range(r)],
        )


class TestUnifiedCoreParity(unittest.TestCase):
    def test_unicode_codepoint_offsets_across_emoji_and_ligatures(self):
        resume = "🚀 Built Python and Kubernetes services in production (Jan 2021 - Present)."
        hits = {h["id"]: h for h in match_tech_skills(resume)}
        self.assertEqual(resume[hits["lang:python"]["start"]:hits["lang:python"]["end"]], "Python")
        self.assertEqual(resume[hits["devops:kubernetes"]["start"]:hits["devops:kubernetes"]["end"]], "Kubernetes")

        tl = parse_timeline(resume, "2026-12-18")
        self.assertEqual(len(tl["intervals"]), 1)
        iv = tl["intervals"][0]
        self.assertEqual(resume[iv["charStart"]:iv["charEnd"]], "Jan 2021 - Present")

        norm, offsets = normalize_with_offsets("🚀 ﬁle\r\n")
        self.assertEqual(norm, "🚀 file\n")
        self.assertEqual(len(offsets), len(norm))

    def test_hardened_guardrail_semantics_match_rust(self):
        self.assertTrue(production_scope_rescue(
            "Production experience with Java 21 or Python.",
            "Experience:\n- Maintained Java 17 services in production.\n- Deployed Python services in production.",
        ))
        self.assertFalse(production_scope_rescue(
            "Production experience with Java 21 or Go.",
            "Experience:\n- Maintained Java 17 services in production.\n- Deployed Python services in production.",
        ))
        self.assertFalse(production_scope_rescue(
            "Production experience with Kubernetes.",
            "Experience:\n- Worked alongside the platform team that managed Kubernetes clusters in production.",
        ))
        sg = skill_guard("Experience with Rust", "Experience:\n- No production experience with Rust.")
        self.assertTrue(sg["denials"])
        self.assertEqual(sg["denials"][0]["source"], "explicit_denial")

    def test_prepared_job_preserves_coverage_and_plain_list_fails_closed(self):
        tokenizer = ByteLevelBpeTokenizer(TOKENIZER_JSON)
        reader = _MockReader(tokenizer)
        job = "Requirements:\n- Experience with Python\n- Experience with Redis"
        resume = "Experience:\n- Built Python and Redis services in production (2020 - Present)."
        extracted = extract_job_requirements(job, reader, tokenizer)
        self.assertIsNotNone(extracted.prepared_job)
        self.assertEqual(len(extracted.prepared_job.normalized_jd_sha256), 64)

        with LocalATS(backend=reader, jd_only_bio_pass=True) as ats:
            bound = ats.audit(
                resume=resume,
                job_description=job,
                evaluation_date="2026-12-18",
                prepared_job=extracted.prepared_job,
            )
            self.assertTrue(bound.document_diagnostics["coverageComplete"])
            self.assertNotIn("caller_supplied_requirements", bound.document_diagnostics["warnings"])

            untrusted = ats.audit(
                resume=resume,
                job_description=job,
                evaluation_date="2026-12-18",
                pre_extracted_requirements=list(extracted),
            )
            self.assertIn("caller_supplied_requirements", untrusted.document_diagnostics["warnings"])
            self.assertFalse(untrusted.document_diagnostics["coverageComplete"])

    def test_audit_preview_returns_grounded_findings(self):
        job = "Requirements:\n- Production experience with Python\n- Active TS/SCI clearance"
        resume = "🚀 Experience:\n- Built and operated Python services in production (2021 - Present)."
        preview = audit_preview(resume, job, "2026-12-18")
        self.assertEqual(preview["schemaVersion"], "localats.preview.v1")
        self.assertEqual(preview["model"]["backend"], "preview")
        py_finding = next(f for f in preview["findings"] if "Python" in f["text"])
        self.assertEqual(py_finding["label"], "supported")

    def test_in_place_mutation_non_finite_bio_and_limit_exceeded(self):
        from localats import _localats_core as _core
        from localats.structure.jd_resolver import decode_bio
        from localats.backends.onnx_backend import OnnxBackend
        from localats.types import ReaderInput

        tokenizer = ByteLevelBpeTokenizer(TOKENIZER_JSON)
        reader = _MockReader(tokenizer)
        job = "Requirements:\n- Experience with Python\n- Experience with Redis"
        resume = "Experience:\n- Built Python and Redis services in production (2020 - Present)."
        extracted = extract_job_requirements(job, reader, tokenizer)
        extracted.pop()
        self.assertIsNone(extracted.prepared_job)
        with LocalATS(backend=reader, jd_only_bio_pass=True) as ats:
            mutated = ats.audit(
                resume=resume,
                job_description=job,
                evaluation_date="2026-12-18",
                pre_extracted_requirements=extracted,
            )
            self.assertEqual(len(mutated.findings), 1)
            self.assertIn("caller_supplied_requirements", mutated.document_diagnostics["warnings"])
            self.assertFalse(mutated.document_diagnostics["coverageComplete"])

        with self.assertRaises(ValueError):
            decode_bio("Python", tokenizer.tokenize("Python"), [[float("nan"), 0.0, 0.0, 0.0, 0.0]])

        huge_jd = "Requirements:\n" + "\n".join(f"- Build service module {i} with Python" for i in range(260))
        with self.assertRaises(_core.LimitExceededError):
            audit_preview(resume, huge_jd, "2026-12-18")

        class _FakeSession:
            def run(self, _names, _feeds):
                return {
                    "req_bio_logits": [[[1.0, 0.0, 0.0, 0.0, 0.0] for _ in range(8)]],
                    "support_logits": [[8.0, 0.0, 0.0, 0.0]],
                    "evidence_logits": [[0.0] * 8],
                }

        onnx_b = OnnxBackend("/tmp/unused")
        onnx_b.session = _FakeSession()
        onnx_b.manifest = {"includeNullSlot": True}
        with self.assertRaisesRegex(ValueError, "omitted required null evidence signal"):
            onnx_b.score(ReaderInput([1, 3, 3, 2, 3, 3, 3, 2], 4, [[0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]]))

        # Malformed auxiliary null_evidence_prob must still be rejected even when evidence has width N+1.
        class _BadAuxNullSession:
            def run(self, _names, _feeds):
                return {
                    "req_bio_logits": [[[1.0, 0.0, 0.0, 0.0, 0.0] for _ in range(8)]],
                    "support_logits": [[8.0, 0.0, 0.0, 0.0]],
                    "evidence_logits": [[0.0] * 9],
                    "null_evidence_prob": [0.2, float("nan")],
                }

        onnx_b.session = _BadAuxNullSession()
        with self.assertRaisesRegex(ValueError, "Unexpected ONNX null_evidence_prob dimensions"):
            onnx_b.score(ReaderInput([1, 3, 3, 2, 3, 3, 3, 2], 4, [[0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]]))

        # Public CancellationToken is re-exported, callable, and cancels audits immediately.
        import json
        import localats
        token = localats.CancellationToken()
        self.assertFalse(token())
        token.cancel()
        self.assertTrue(token())
        with LocalATS(backend=reader, jd_only_bio_pass=True) as sdk_cancel:
            with self.assertRaises(InterruptedError):
                sdk_cancel.audit(
                    resume=resume,
                    job_description=job,
                    evaluation_date="2026-12-18",
                    cancellation=token,
                )

        # Reversed token spans must be rejected across PyO3 helpers.
        with self.assertRaisesRegex(ValueError, "must not exceed end"):
            _core.plan_windows_json("abcd", json.dumps([{"id": 1, "start": 3, "end": 1}]), 10, 2)

        # Reserved catalog manifest pinning rejects version spoofing and altered inference flags from disk.
        from localats.backends.pack import verify_reserved_catalog_manifest
        from localats.router import V2_PACK_CATALOG
        avail_pack = next(p for p in V2_PACK_CATALOG if p["status"] == "available")
        spoofed_ver = {**avail_pack["manifest"], "version": "2.0.1"}
        with self.assertRaisesRegex(ValueError, "Unrecognized or unpinned version"):
            verify_reserved_catalog_manifest(spoofed_ver, from_disk=True)
        altered_flag = {**avail_pack["manifest"], "includeNullSlot": not avail_pack["manifest"].get("includeNullSlot", False)}
        with self.assertRaisesRegex(ValueError, "does not match pinned catalog manifest"):
            verify_reserved_catalog_manifest(altered_flag, from_disk=True)
        self.assertIsNotNone(verify_reserved_catalog_manifest(avail_pack["manifest"], from_disk=True))

        # Mutating exported V2_PACK_CATALOG cannot weaken canonical catalog integrity checks.
        original_sha = V2_PACK_CATALOG[0]["manifest"]["sha256"]
        try:
            V2_PACK_CATALOG[0]["manifest"]["sha256"] = "0" * 64
            with self.assertRaisesRegex(ValueError, "does not match pinned catalog manifest"):
                verify_reserved_catalog_manifest(V2_PACK_CATALOG[0]["manifest"], from_disk=True)
        finally:
            V2_PACK_CATALOG[0]["manifest"]["sha256"] = original_sha

        # PyO3 flagged_copy_has_independent_evidence_json accepts omitted kind and rejects reversed spans.
        self.assertFalse(_core.flagged_copy_has_independent_evidence_json(
            json.dumps([{"quote": "one two three COPY", "charStart": 0, "charEnd": 18}]),
            json.dumps([{"quote": "COPY", "charStart": 14, "charEnd": 18}]),
        ))
        with self.assertRaisesRegex(ValueError, "must not exceed end"):
            _core.flagged_copy_has_independent_evidence_json(
                json.dumps([{"quote": "abc", "charStart": 3, "charEnd": 1}]),
                json.dumps([]),
            )

        # Custom camelCase backend window settings (windowMaxTokens / windowOverlapTokens) are honored.
        class _CamelWindowReader(_MockReader):
            max_tokens = 2048
            windowMaxTokens = 64
            windowOverlapTokens = 8

        long_resume = "Experience\n" + " ".join(f"Python service module{i}" for i in range(80))
        with LocalATS(backend=_CamelWindowReader(tokenizer), jd_only_bio_pass=True) as camel_ats:
            camel_report = camel_ats.audit(
                resume=long_resume,
                job_description="Required\n- Python",
                evaluation_date="2026-12-18",
            )
            self.assertGreater(camel_report.document_diagnostics["windowCount"], 1)


if __name__ == "__main__":
    unittest.main()
