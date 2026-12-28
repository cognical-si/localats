"""surgical guardrail precision fixes: copy-overlap gating, long-line evidence
projection, production-scope gating and implied-skill rescue punctuation/key fixes."""
from pathlib import Path
import sys
import unittest

PACKAGE = Path(__file__).resolve().parents[1]
if str(PACKAGE) not in sys.path:
    sys.path.append(str(PACKAGE))

from localats.guardrails.copy_guard import audit_copy, flagged_copy_has_independent_evidence
from localats.guardrails.credential_guard import credential_guard
from localats.guardrails.skill_guard import implied_skill_work_rescue, production_scope_rescue
from localats.inference.evidence import _line_segments, _project_spans


class _Tok:
    __slots__ = ("start", "end")

    def __init__(self, start, end):
        self.start = start
        self.end = end


def _char_tokens(text):
    trimmed = text.rstrip()
    tokens = [_Tok(i, i + 1) for i in range(len(trimmed))]
    weights = [1.0 / len(tokens)] * len(tokens)
    return tokens, weights


JD_PHRASE = "build reliable distributed systems across multiple cloud regions"


class CopyOverlapGating(unittest.TestCase):
    def test_single_line_resume_with_incidental_jd_phrase_is_not_flagged(self):
        job = "Requirements\n- " + JD_PHRASE + " and much more"
        resume = ("Senior engineer with broad delivery experience across many teams " * 30
                  + JD_PHRASE
                  + " plus numerous additional accomplishments spanning several organizations " * 10)
        self.assertNotIn("\n", resume)
        self.assertGreater(len(resume), 2000)
        requirements = [dict(reqId="r1", quote=JD_PHRASE, charStart=0, charEnd=len(JD_PHRASE),
                             necessity="required", subSkills=[])]
        evidence = [dict(quote=resume, charStart=0, charEnd=len(resume), attentionMass=1)]
        findings = [dict(reqId="r1", label="supported", evidenceSpans=evidence)]
        result = audit_copy(resume, job, requirements, findings)
        # The verbatim detector still fires, but the tiny overlap must not nuke the finding.
        self.assertTrue(result["copiedSpans"])
        self.assertNotIn("r1", result["flaggedRequirementIds"])
        self.assertTrue(flagged_copy_has_independent_evidence(evidence, result["copiedSpans"]))

    def test_pure_verbatim_copy_is_still_flagged_and_collapses(self):
        phrase = "Three or more years of hands-on Python delivery"
        job = ("Software Engineer\n\nRequired Qualifications:\n- " + phrase + ".\n")
        resume = ("Engineer\n\nExperience:\n- " + phrase + ". " + phrase + ". " + phrase + ".\n")
        requirements = [dict(reqId="r1", quote=phrase + ".", charStart=job.index(phrase),
                             charEnd=job.index(phrase) + len(phrase) + 1, necessity="required", subSkills=[])]
        start = resume.index(phrase)
        evidence = [dict(quote=phrase, charStart=start, charEnd=start + len(phrase), attentionMass=1)]
        findings = [dict(reqId="r1", label="supported", evidenceSpans=evidence)]
        result = audit_copy(resume, job, requirements, findings)
        self.assertIn("r1", result["flaggedRequirementIds"])
        # Every cited span is fully copied, so the finding collapses to not_evidenced.
        self.assertFalse(flagged_copy_has_independent_evidence(evidence, result["copiedSpans"]))

    def test_short_independent_span_survives_copy_cap(self):
        copied = dict(quote=JD_PHRASE, charStart=0, charEnd=len(JD_PHRASE), kind="verbatim")
        independent = dict(quote="Separate live project.", charStart=100, charEnd=122)
        self.assertTrue(flagged_copy_has_independent_evidence([independent], [copied]))


class LongLineEvidenceProjection(unittest.TestCase):
    def test_short_line_stays_a_single_span(self):
        short = "Deployed services across regions. Shipped another release here."
        self.assertEqual(_line_segments(short, 0, len(short)), [(0, len(short))])
        tokens, weights = _char_tokens(short)
        self.assertEqual(len(_project_spans(short, tokens, weights)), 1)

    def test_long_unwrapped_line_splits_into_sentence_segments(self):
        sentence = "Deployed resilient services across many cloud regions. "
        long = sentence * 12
        self.assertGreater(len(long.strip()), 320)
        segments = _line_segments(long, 0, len(long.rstrip()))
        self.assertGreater(len(segments), 1)
        tokens, weights = _char_tokens(long)
        spans = _project_spans(long, tokens, weights)
        self.assertGreater(len(spans), 1)
        for span in spans:
            self.assertEqual(span["lineNumber"], 1)
            self.assertEqual(span["quote"], long[span["charStart"]:span["charEnd"]])


class ProductionScopeGating(unittest.TestCase):
    PROD = "Experience:\n- Deployed Python services in production serving customers."

    def test_clean_production_requirement_still_rescues(self):
        self.assertTrue(production_scope_rescue("Production experience with Python", self.PROD))

    def test_tenure_requirement_blocks_rescue(self):
        self.assertFalse(production_scope_rescue("5 years of production Python", self.PROD))

    def test_seniority_scope_blocks_rescue(self):
        self.assertFalse(production_scope_rescue("Lead production Python", self.PROD))

    def test_comma_clause_does_not_leak_production_across_skills(self):
        resume = "Used Python in staging, ran Kafka in production"
        self.assertFalse(production_scope_rescue("Production experience with Python", resume))
        self.assertTrue(production_scope_rescue("Production experience with Kafka", resume))


class ImpliedSkillRescue(unittest.TestCase):
    def test_trailing_period_requirement_rescued_via_children(self):
        spans = implied_skill_work_rescue("Experience with React.",
                                          "Experience:\n- Built Next.js and Redux dashboards.")
        self.assertTrue(spans)

    def test_production_requirement_rescued_via_production_child(self):
        spans = implied_skill_work_rescue("Production experience with Kubernetes.",
                                          "Experience:\n- Operated EKS clusters in production.")
        self.assertTrue(spans)

    def test_cross_platform_child_does_not_rescue_parent(self):
        self.assertEqual(implied_skill_work_rescue("Experience with React",
                                                   "Experience:\n- Built React Native apps."), [])

    def test_third_party_actor_blocks_rescue(self):
        self.assertEqual(implied_skill_work_rescue("Production experience with Kubernetes.",
                                                   "Experience:\n- Another team ran EKS in production."), [])

    def test_non_production_child_blocks_production_requirement(self):
        # EKS is affirmative work but not in a production clause, so a production-scoped
        # requirement cannot be rescued by it.
        self.assertEqual(implied_skill_work_rescue("Production experience with Kubernetes.",
                                                   "Experience:\n- Operated EKS clusters for an internal dashboard."), [])
        # Same EKS work does rescue a non-production Kubernetes requirement.
        self.assertTrue(implied_skill_work_rescue("Experience with Kubernetes",
                                                  "Experience:\n- Operated EKS clusters for an internal dashboard."))


class TestCredentialGuard(unittest.TestCase):
    def test_clearance_lower_tier_demotes_to_contradicted(self):
        out = credential_guard("supported", "Active DoD Top Secret clearance.",
                               "Clearance: Active DoD Secret clearance.")
        self.assertEqual(out["label"], "contradicted")
        self.assertEqual(out["rule"], "clearance_tier_below_required")

    def test_clearance_disjunction_accepts_lower_named_branch(self):
        out = credential_guard("supported", "Active Secret or Top Secret security clearance.",
                               "Clearance: Active DoD Secret clearance.")
        self.assertEqual(out, {"label": "supported"})

    def test_clearance_ability_to_obtain_passes(self):
        out = credential_guard("supported", "Ability to obtain a TS/SCI Security Clearance.",
                               "U.S. Citizen; eligible for TS/SCI.")
        self.assertEqual(out, {"label": "supported"})

    def test_clearance_pending_demotes_to_partial(self):
        out = credential_guard("supported", "Active TS/SCI security clearance.",
                               "Clearance: Active Secret clearance (TS/SCI pending).")
        self.assertEqual(out["label"], "partial")
        self.assertEqual(out["rule"], "clearance_tier_pending")

    def test_clearance_polygraph_mismatch_demotes_to_contradicted(self):
        out = credential_guard("supported", "Active TS/SCI with Full Scope Polygraph.",
                               "Active TS/SCI with CI Polygraph.")
        self.assertEqual(out["label"], "contradicted")
        self.assertEqual(out["rule"], "clearance_polygraph_mismatch")

    def test_clearance_absent_demotes_to_not_evidenced(self):
        out = credential_guard("supported", "Must hold an active Secret clearance.",
                               "Backend engineer working on Kubernetes and Go.")
        self.assertEqual(out["label"], "not_evidenced")
        self.assertEqual(out["rule"], "clearance_absent")

    def test_aws_pro_vs_associate_demotes_to_partial(self):
        out = credential_guard("supported", "AWS Certified Solutions Architect - Professional certification.",
                               "Certifications: AWS Certified Solutions Architect - Associate (Active).")
        self.assertEqual(out["label"], "partial")
        self.assertEqual(out["rule"], "certification_lower_tier_or_in_progress")

    def test_aws_different_track_demotes_to_not_evidenced(self):
        out = credential_guard("supported", "Active AWS Certified Database - Specialty certification.",
                               "Certifications: AWS Certified Solutions Architect - Associate (Active).")
        self.assertEqual(out["label"], "not_evidenced")
        self.assertEqual(out["rule"], "certification_absent")

    def test_aws_associate_or_higher_accepts_pro(self):
        out = credential_guard("supported", "AWS Certified Solutions Architect - Associate or higher.",
                               "Certifications: AWS Certified Solutions Architect - Professional.")
        self.assertEqual(out, {"label": "supported"})

    def test_named_cert_disjunction_and_degree_or_cert_bailout(self):
        self.assertEqual(
            credential_guard("supported", "CISSP or CISA certification.", "Certifications: CISA (2024)."),
            {"label": "supported"},
        )
        self.assertEqual(
            credential_guard("supported", "Bachelor's degree in Computer Science or active AWS Certified Solutions Architect.",
                             "Education: B.S. in Computer Science."),
            {"label": "supported"},
        )

    def test_giac_specific_code_required(self):
        out = credential_guard("supported", "Active GIAC Certified Detection Analyst (GCDA) certification.",
                               "Certifications: CompTIA Security+, CISSP.")
        self.assertEqual(out["label"], "not_evidenced")
        self.assertEqual(out["rule"], "certification_absent")

    def test_expired_cert_demotes_to_contradicted(self):
        out = credential_guard("supported", "Active CISSP certification.",
                               "Certifications: CISSP (Expired 2022).")
        self.assertEqual(out["label"], "contradicted")
        self.assertEqual(out["rule"], "certification_expired")

    def test_v24_expired_clearance_and_secret_rotation_and_conjunction(self):
        # Parenthetical expired must never leak as active
        out1 = credential_guard("supported", "Active Secret clearance.",
                                "Clearance: Secret clearance (expired 2023).")
        self.assertEqual(out1["label"], "contradicted")
        # Non-clearance phrase "secret rotation" must never satisfy Secret clearance
        out2 = credential_guard("supported", "Active Secret clearance.",
                                "Implemented secret rotation for Vault and KMS.")
        self.assertEqual(out2["label"], "not_evidenced")
        # Conjunction of clearance + cert must not short-circuit when clearance passes
        out3 = credential_guard("supported", "Active Secret clearance and AWS Certified Solutions Architect - Professional.",
                                "Clearance: Active DoD Secret clearance.\nCertifications: AWS Certified Cloud Practitioner.")
        self.assertEqual(out3["label"], "not_evidenced")

    def test_v24_non_production_regex_and_null_window_merge(self):
        from localats.inference.evidence import merge_predictions
        from localats.guardrails.skill_guard import skill_guard
        # "non-production" must NOT trigger production_scope_rescue
        self.assertFalse(production_scope_rescue(
            "Production experience with Kubernetes.",
            "Experience:\n- Ran Kubernetes in non-production clusters.",
        ))
        # Third-party actor must not enter work set
        sg = skill_guard("Experience with Kafka.", "Experience:\n- Another team ran Kafka in production.")
        self.assertFalse(sg["subSkills"][0]["presentInWork"])
        # Null-dominant Supported window must not be saved by unrelated Not Evidenced window
        merged = merge_predictions([
            {"label": "supported", "confidence": "high",
             "probabilities": {"supported": 0.9, "partial": 0.05, "not_evidenced": 0.03, "contradicted": 0.02},
             "evidence": [], "nullEvidenceProbability": 0.99},
            {"label": "not_evidenced", "confidence": "high",
             "probabilities": {"supported": 0.05, "partial": 0.05, "not_evidenced": 0.85, "contradicted": 0.05},
             "evidence": [], "nullEvidenceProbability": 0.01},
        ], [])
        self.assertEqual(merged["label"], "not_evidenced")

    def test_v24_denial_blocks_production_rescue_and_dpo_survives_resolver(self):
        from localats.structure.jd_resolver import resolve_requirements
        # Explicit denial on the skill must block production_scope_rescue even if another line mentions production
        self.assertFalse(production_scope_rescue(
            "Production experience with Rust.",
            "Experience:\n- Never used Rust in production.\n- Built Rust CLI in production.",
        ))
        # Legal/EU Data Protection Officer & GDPR regulation requirements must NOT be dropped as admin footers
        reqs = resolve_requirements(
            "Requirements:\n"
            "- 5+ years experience as a Data Protection Officer (DPO) leading GDPR compliance.\n"
            "- Strong working knowledge of EU data protection regulation and impact assessments.\n"
            "Contact our data protection officer for our candidate privacy notice.\n"
        )
        quotes = [r["quote"] for r in reqs]
        self.assertTrue(any("Data Protection Officer" in q for q in quotes), quotes)
        self.assertTrue(any("data protection regulation" in q for q in quotes), quotes)
        self.assertFalse(any("privacy notice" in q for q in quotes), quotes)

    def test_v25_cross_skill_and_production_and_unrelated_slash_cert(self):
        # Cross-skill conjunction must NOT leak Kafka's production cue onto Python
        self.assertFalse(production_scope_rescue(
            "Production experience with Python.",
            "Experience:\n- Used Python in staging and ran Kafka in production.",
        ))
        # Unrelated CI/CD slash must NOT turn "CISSP and PMP" into a disjunction
        out = credential_guard(
            "supported",
            "Experience with CI/CD pipelines; CISSP and PMP certifications required.",
            "Certifications: CISSP (Active).",
        )
        self.assertEqual(out["label"], "not_evidenced")
        # True cert slash disjunction still works
        out_or = credential_guard(
            "supported",
            "CISSP/CISA certification required.",
            "Certifications: CISA (Active).",
        )
        self.assertEqual(out_or["label"], "supported")

    def test_v25_zero_years_and_zero_experience_denial(self):
        from localats.guardrails.skill_guard import skill_guard
        # Exact user-reported adversarial case: "zero years making custom docker scripts"
        sg = skill_guard(
            "Need an experienced docker developer",
            "Am an Experienced Docker developer with zero years making custom docker scripts, distribution and maintenance",
        )
        self.assertTrue(len(sg["denials"]) >= 1, sg)
        # Positive decimal tenure ("0.5 years") and "zero-trust" must NEVER trigger false denial
        sg_dec = skill_guard("Experience with Docker.", "Experience:\n- 0.5 years building Docker containers.")
        self.assertEqual(sg_dec["denials"], [])
        sg_zt = skill_guard("Experience with Kubernetes.", "Experience:\n- 5 years of zero-trust Kubernetes security.")
        self.assertEqual(sg_zt["denials"], [])


if __name__ == "__main__":
    unittest.main()
