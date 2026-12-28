import re
from types import SimpleNamespace
import unittest

from localats.guardrails.copy_guard import audit_copy
from localats.guardrails.credential_guard import credential_guard
from localats.guardrails.skill_guard import analyze_skill
from localats.guardrails.tenure_guard import tenure_guard
from localats.inference.evidence import merge_predictions
from localats.inference.windowing import plan_windows
from localats.pipeline import audit, plan_job_batches
from localats.backends.pack import validate_manifest
from localats.bpe_tokenizer import ByteLevelBpeTokenizer
from localats.router import DEFAULT_PACK_CATALOG, V1_PACK_CATALOG, resolve_model_pack
from localats.types import ReaderOutput
from localats.structure.date_parser import parse_date_ranges
from localats.structure.timeline import parse_timeline


def _synthetic_tokens(text):
    tokens = []
    for idx, match in enumerate(re.finditer(r"\S+", text), 10):
        tokens.append(SimpleNamespace(id=idx, text=match[0], start=match.start(), end=match.end()))
    return tokens


class TestReliabilityParity(unittest.TestCase):
    def test_window_planner_advances_monotonically(self):
        text = "word. " + " ".join(f"tok{i}" for i in range(60))
        tokens = _synthetic_tokens(text)
        windows = plan_windows(text, tokens, 10, 4)
        self.assertLess(len(windows), 15)
        for i in range(1, len(windows)):
            self.assertGreater(windows[i]["tokenEnd"], windows[i - 1]["tokenEnd"])
            self.assertLessEqual(windows[i]["tokenStart"], windows[i - 1]["tokenEnd"])
            self.assertLessEqual(windows[i]["tokenEnd"] - windows[i]["tokenStart"], 10)
        self.assertEqual(windows[-1]["tokenEnd"], len(tokens))

    def test_ungrounded_supported_cannot_borrow_partial_evidence(self):
        result = merge_predictions([
            {
                "label": "supported",
                "probabilities": {"supported": 0.56, "partial": 0.24, "not_evidenced": 0.15, "contradicted": 0.05},
                "entropy": 0.6, "confidence": "medium", "evidence": [], "nullEvidenceProbability": 0.99,
            },
            {
                "label": "partial",
                "probabilities": {"supported": 0.2, "partial": 0.72, "not_evidenced": 0.05, "contradicted": 0.03},
                "entropy": 0.4, "confidence": "high",
                "evidence": [{"quote": "Used Python in coursework", "charStart": 0, "charEnd": 25,
                              "lineNumber": 1, "attentionMass": 0.8, "source": "neural"}],
                "nullEvidenceProbability": 0.12,
            },
        ], ["lang:python"])
        self.assertEqual(result["label"], "partial")
        self.assertEqual(len(result["evidenceSpans"]), 1)

    def test_quarter_end_advances_full_quarter(self):
        parsed = parse_date_ranges("Platform Engineer, Q1 2023 - Q4 2023", "2026-12-27")
        self.assertEqual(len(parsed["intervals"]), 1)
        self.assertEqual(parsed["intervals"][0]["endMonth"] - parsed["intervals"][0]["startMonth"], 12)

    def test_education_with_at_and_concurrent_internship_union(self):
        resume = "\n".join([
            "Education",
            "BSc Computer Science at Example University, 2018-2022",
            "Experience",
            "Software Engineer, Acme Corp, Jan 2023 - Dec 2024",
            "Software Engineering Intern, Beta Labs, Jan 2023 - Dec 2024",
        ])
        timeline = parse_timeline(resume, "2026-12-27")
        self.assertTrue(any(row["reason"] == "education" for row in timeline["excludedIntervals"]))
        self.assertAlmostEqual(timeline["careerYears"], 2.0, places=2)
        guard = tenure_guard("partial", "5+ years of backend engineering experience", timeline, {"denied": True})
        self.assertEqual(guard["label"], "contradicted")
        self.assertEqual(guard["rule"], "tenure_contradiction")

    def test_zero_years_and_postfix_denial(self):
        timeline = parse_timeline("Engineer, Acme, 2024-2025", "2026-12-27")
        guard = tenure_guard("contradicted", "0 years of Rust experience required", timeline, {
            "resume": "Engineer, Acme, 2024-2025\nBuilt Python tools.",
        })
        self.assertEqual(guard["label"], "contradicted")
        self.assertNotIn("rule", guard)

        postfix = analyze_skill("Production Kubernetes experience", "Experience\nKubernetes: 0 years\nPython: 5 years")
        self.assertTrue(len(postfix["denials"]) > 0)
        including = analyze_skill("Python experience including Kubernetes", "Experience\nNo Kubernetes experience.\nBuilt Python APIs at Acme (2020-2025).")
        self.assertTrue(len(including["denials"]) > 0)

    def test_pending_clearance_parenthetical(self):
        result = credential_guard("supported", "Active Top Secret clearance required", "Security: Top Secret clearance (pending)")
        self.assertEqual(result["label"], "partial")
        self.assertEqual(result["rule"], "clearance_tier_pending")

    def test_partial_copy_stuffing_flagged(self):
        line = "Design and operate distributed backend services with PostgreSQL and Kubernetes in production"
        copy = audit_copy(
            line,
            f"Required:\n- {line}",
            [{"reqId": "req_1", "quote": line, "necessity": "required", "charStart": 12, "charEnd": 12 + len(line)}],
            [{"reqId": "req_1", "label": "partial", "evidenceSpans": [{"quote": line, "charStart": 0, "charEnd": len(line)}]}],
        )
        self.assertIn("req_1", copy["flaggedRequirementIds"])

    def test_plan_job_batches_preserves_all_blocks(self):
        job = "\n".join([
            "About the role",
            "We need someone who ships reliable distributed systems at scale daily.",
            "Required",
            "- Python experience",
            "Additional context",
            "Candidates must hold active security certification and pass background review.",
        ])
        tokens = _synthetic_tokens(job)
        batches = plan_job_batches(job, tokens, 12)
        covered = {tok.start for batch in batches for tok in batch["tokens"]}
        for tok in tokens:
            self.assertIn(tok.start, covered)

    def test_three_window_ungrounded_supported_cannot_borrow_partial_evidence(self):
        result = merge_predictions([
            {
                "label": "supported",
                "probabilities": {"supported": 0.99, "partial": 0.005, "not_evidenced": 0.004, "contradicted": 0.001},
                "entropy": 0.05, "confidence": "high", "evidence": [], "nullEvidenceProbability": 0.95,
            },
            {
                "label": "supported",
                "probabilities": {"supported": 0.40, "partial": 0.38, "not_evidenced": 0.15, "contradicted": 0.07},
                "entropy": 0.9, "confidence": "low",
                "evidence": [{"quote": "Used Python once", "charStart": 0, "charEnd": 16,
                              "lineNumber": 1, "attentionMass": 0.12, "source": "neural"}],
                "nullEvidenceProbability": 0.10,
            },
            {
                "label": "partial",
                "probabilities": {"supported": 0.04, "partial": 0.92, "not_evidenced": 0.03, "contradicted": 0.01},
                "entropy": 0.2, "confidence": "high",
                "evidence": [{"quote": "Python coursework project", "charStart": 20, "charEnd": 45,
                              "lineNumber": 2, "attentionMass": 0.90, "source": "neural"}],
                "nullEvidenceProbability": 0.05,
            },
        ], ["lang:python"])
        self.assertEqual(result["label"], "partial")
        self.assertLess(result["probabilities"]["supported"], 0.5)

    def test_supported_retains_supported_evidence_first(self):
        result = merge_predictions([
            {
                "label": "supported",
                "probabilities": {"supported": 0.85, "partial": 0.10, "not_evidenced": 0.03, "contradicted": 0.02},
                "entropy": 0.3, "confidence": "high",
                "evidence": [{"quote": "Built Python backend", "charStart": 0, "charEnd": 20,
                              "lineNumber": 1, "attentionMass": 0.15, "source": "neural"}],
                "nullEvidenceProbability": 0.10,
            },
            {
                "label": "partial",
                "probabilities": {"supported": 0.10, "partial": 0.80, "not_evidenced": 0.08, "contradicted": 0.02},
                "entropy": 0.4, "confidence": "high",
                "evidence": [{"quote": "Python lab homework", "charStart": 30, "charEnd": 49,
                              "lineNumber": 2, "attentionMass": 0.95, "source": "neural"}],
                "nullEvidenceProbability": 0.05,
            },
        ], ["lang:python"])
        self.assertEqual(result["label"], "supported")
        self.assertEqual(result["evidenceSpans"][0]["quote"], "Built Python backend")

    def test_decimal_tenure_major_version_cap_empty_coverage_and_joint_batches(self):
        self.assertEqual(analyze_skill("Python experience", "Experience\n1.0 years of Python development.")["denials"], [])
        self.assertTrue(len(analyze_skill("Python experience", "Experience\n0.0 years of Python development.")["denials"]) > 0)

        vocab = {"[CLS]": 1, "[SEP]": 2, "[UNK]": 3}
        for idx, ch in enumerate("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789 .-\n:", 4):
            vocab[ch] = idx
        tokenizer = ByteLevelBpeTokenizer({"model": {"type": "BPE", "vocab": vocab}})

        class _MockBackend:
            max_tokens = 120
            window_max_tokens = 120
            window_overlap_tokens = 16
            calibration = {"temperature": 1.0, "classBias": [0.0, 0.0, 0.0, 0.0]}

            def __init__(self):
                self.tokenizer = tokenizer
                self.bio_batches = 0

            def score(self, req):
                bio = [[10.0, 0.0, 0.0, 0.0, 0.0] for _ in req.input_ids]
                self.bio_batches += 1
                return ReaderOutput(
                    bio,
                    [[5.0, 0.0, 0.0, 0.0] for _ in req.membership],
                    [[1.0 if i >= req.resume_start else 0.0 for i in range(len(req.input_ids))] for _ in req.membership],
                )

            def get_info(self):
                return {"id": "localats-v2-24m-tech-en", "version": "2.0.0", "backend": "mock",
                        "runtime": "python-onnx", "sha256": "0" * 64}

        backend = _MockBackend()
        rep = audit(backend, "Experience\nDeveloped applications with Java 8.",
                    "Required\n- Experience with Java 17", "2026-12-28", "strict", lambda: False)
        self.assertEqual(len(rep.findings), 1)
        self.assertEqual(rep.findings[0].label, "partial")
        self.assertIn("major_version_mismatch:lang:java", rep.findings[0].trace["rulesApplied"])

        empty_rep = audit(backend, "General software engineer.", "General overview.",
                          "2026-12-28", "strict", lambda: False, pre_extracted_requirements=[])
        self.assertEqual(empty_rep.document_diagnostics["scoredRequirements"], 0)
        self.assertFalse(empty_rep.document_diagnostics["coverageComplete"])

        job = "\n".join([
            "Required",
            "- Python experience for backend services",
            "Additional background paragraph with context words to exceed one job batch window cleanly.",
            "Required",
            "- Rust systems programming experience",
        ])
        backend.bio_batches = 0
        joint_rep = audit(backend, "Built Python services.", job, "2026-12-28", "strict", lambda: False, jd_only_bio_pass=False)
        self.assertGreaterEqual(backend.bio_batches, 2)
        self.assertTrue(any("Rust" in f.text for f in joint_rep.findings))

    def test_default_router_v2_and_strict_manifest_validation(self):
        jd = "We are looking for a software engineer who will build Python and AWS services for our team."
        res = "I am a software engineer who has built Python and AWS services for our engineering team."
        auto_route = resolve_model_pack({"jdText": jd, "resumeText": res, "runtime": "python-onnx"})
        self.assertTrue(auto_route["ok"])
        self.assertEqual(auto_route["pack"]["id"], "localats-v2-24m-tech-en")
        legacy_route = resolve_model_pack({"jdText": jd, "resumeText": res, "runtime": "python-onnx", "catalog": V1_PACK_CATALOG})
        self.assertTrue(legacy_route["ok"])
        self.assertEqual(legacy_route["pack"]["id"], "localats-v1-32m-tech-en")

        base = dict(next(p for p in DEFAULT_PACK_CATALOG if p["status"] == "available" and p["id"] == "localats-v2-24m-tech-en")["manifest"])
        validate_manifest(base)
        validate_manifest({**base, "jdOnlyBioPass": True})
        with self.assertRaises(ValueError):
            validate_manifest({**base, "extraField": 123})
        with self.assertRaises(ValueError):
            validate_manifest({**base, "calibration": {"temperature": 1.0, "classBias": [0.8, 0.0, 0.0, 0.0]}})
        with self.assertRaises(ValueError):
            validate_manifest({**base, "supportHeadType": ["flat"]})
        with self.assertRaises(ValueError):
            validate_manifest({**base, "windowMaxTokens": None})
        with self.assertRaises(ValueError):
            validate_manifest({**base, "windowOverlapTokens": None})

    def test_torch_1b_rejects_tampered_config_json(self):
        import hashlib
        import json
        import tempfile
        from pathlib import Path
        from localats.backends.torch_backend import Torch1BBackend

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            weights = b"fake-safetensors-bytes"
            tok = b'{"model":{"type":"BPE","vocab":{"[CLS]":1,"[SEP]":2,"[UNK]":3}}}'
            manifest = {
                "schemaVersion": "localats.model.v1",
                "id": "localats-v2-1b-tech-en",
                "version": "2.0.0",
                "filename": "localats-v2-1b-tech-en.safetensors",
                "bytes": len(weights),
                "sha256": hashlib.sha256(weights).hexdigest(),
                "tokenizerSha256": hashlib.sha256(tok).hexdigest(),
                "maxTokens": 7999,
                "calibration": {"temperature": 1.0, "classBias": [0.0, 0.0, 0.0, 0.0]},
            }
            (root / "model_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
            (root / "tokenizer.json").write_bytes(tok)
            (root / manifest["filename"]).write_bytes(weights)
            (root / "config.json").write_text('{"tampered": true}', encoding="utf-8")
            backend = Torch1BBackend(
                root,
                manifest=manifest,
                config_sha256="f407a00298188ba3ca4ba86cc31fd20d8264197930a6266d7ef948b88b793b6f",
                config_bytes=2290,
            )
            with self.assertRaises(ValueError):
                backend.load()


if __name__ == "__main__":
    unittest.main()
