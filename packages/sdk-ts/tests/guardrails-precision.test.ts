import { describe, expect, it } from "vitest";
import { auditCopy, flaggedCopyHasIndependentEvidence } from "../src/guardrails/copy-guard.js";
import { credentialGuard } from "../src/guardrails/credential-guard.js";
import { impliedSkillWorkRescue, productionScopeRescue } from "../src/guardrails/skill-guard.js";
import { projectEvidence } from "../src/inference/evidence.js";
import type { BpeToken } from "../src/tokenizer/bpe-tokenizer.js";

const JD_PHRASE = "build reliable distributed systems across multiple cloud regions";

function charTokens(text: string): { tokens: BpeToken[]; logits: number[] } {
  const trimmed = text.trimEnd();
  const tokens: BpeToken[] = [];
  for (let i = 0; i < trimmed.length; i++) {
    tokens.push({ id: 1, text: trimmed[i], charStart: i, charEnd: i + 1, byteStart: i, byteEnd: i + 1 });
  }
  return { tokens, logits: tokens.map(() => 0) };
}

describe("copy-overlap gating", () => {
  it("does not flag a long single-line resume that only echoes a short JD phrase", () => {
    const job = `Requirements\n- ${JD_PHRASE} and much more`;
    const resume = "Senior engineer with broad delivery experience across many teams ".repeat(30)
      + JD_PHRASE
      + " plus numerous additional accomplishments spanning several organizations ".repeat(10);
    expect(resume.includes("\n")).toBe(false);
    expect(resume.length).toBeGreaterThan(2000);
    const requirements = [{ reqId: "r1", quote: JD_PHRASE, charStart: 0, charEnd: JD_PHRASE.length,
      necessity: "required" as const, subSkills: [] }];
    const evidence = [{ quote: resume, charStart: 0, charEnd: resume.length, attentionMass: 1 }];
    const findings = [{ reqId: "r1", label: "supported" as const, evidenceSpans: evidence }];
    const result = auditCopy(resume, job, requirements, findings);
    expect(result.copiedSpans.length).toBeGreaterThan(0);
    expect(result.flaggedRequirementIds).not.toContain("r1");
    expect(flaggedCopyHasIndependentEvidence(evidence, result.copiedSpans)).toBe(true);
  });

  it("still flags and collapses a pure verbatim copy", () => {
    const phrase = "Three or more years of hands-on Python delivery";
    const job = `Software Engineer\n\nRequired Qualifications:\n- ${phrase}.\n`;
    const resume = `Engineer\n\nExperience:\n- ${phrase}. ${phrase}. ${phrase}.\n`;
    const requirements = [{ reqId: "r1", quote: `${phrase}.`, charStart: job.indexOf(phrase),
      charEnd: job.indexOf(phrase) + phrase.length + 1, necessity: "required" as const, subSkills: [] }];
    const start = resume.indexOf(phrase);
    const evidence = [{ quote: phrase, charStart: start, charEnd: start + phrase.length, attentionMass: 1 }];
    const findings = [{ reqId: "r1", label: "supported" as const, evidenceSpans: evidence }];
    const result = auditCopy(resume, job, requirements, findings);
    expect(result.flaggedRequirementIds).toContain("r1");
    expect(flaggedCopyHasIndependentEvidence(evidence, result.copiedSpans)).toBe(false);
  });

  it("keeps a short fully-independent span above the cap", () => {
    const copied = [{ quote: JD_PHRASE, charStart: 0, charEnd: JD_PHRASE.length, kind: "verbatim" as const }];
    const independent = [{ quote: "Separate live project.", charStart: 100, charEnd: 122 }];
    expect(flaggedCopyHasIndependentEvidence(independent, copied)).toBe(true);
  });
});

describe("long-line evidence projection", () => {
  it("keeps a short line as a single span", () => {
    const short = "Deployed services across regions. Shipped another release here.";
    const { tokens, logits } = charTokens(short);
    expect(projectEvidence(short, tokens, logits)).toHaveLength(1);
  });

  it("splits an over-long unwrapped line into sentence segments", () => {
    const long = "Deployed resilient services across many cloud regions. ".repeat(12);
    expect(long.trim().length).toBeGreaterThan(320);
    const { tokens, logits } = charTokens(long);
    const spans = projectEvidence(long, tokens, logits);
    expect(spans.length).toBeGreaterThan(1);
    for (const span of spans) {
      expect(span.lineNumber).toBe(1);
      expect(long.slice(span.charStart, span.charEnd)).toBe(span.quote);
    }
  });
});

describe("production-scope gating", () => {
  const prod = "Experience:\n- Deployed Python services in production serving customers.";

  it("still rescues a clean production requirement", () => {
    expect(productionScopeRescue("Production experience with Python", prod)).toBe(true);
  });

  it("blocks a tenure-scoped production requirement", () => {
    expect(productionScopeRescue("5 years of production Python", prod)).toBe(false);
  });

  it("blocks a seniority-scoped production requirement", () => {
    expect(productionScopeRescue("Lead production Python", prod)).toBe(false);
  });

  it("does not leak production across a comma-joined sandbox/production clause", () => {
    const resume = "Used Python in staging, ran Kafka in production";
    expect(productionScopeRescue("Production experience with Python", resume)).toBe(false);
    expect(productionScopeRescue("Production experience with Kafka", resume)).toBe(true);
  });
});

describe("implied-skill rescue punctuation and gating", () => {
  it("rescues a trailing-period requirement via child skills", () => {
    expect(impliedSkillWorkRescue("Experience with React.",
      "Experience:\n- Built Next.js and Redux dashboards.").length).toBeGreaterThan(0);
  });

  it("rescues a production requirement via a production child", () => {
    expect(impliedSkillWorkRescue("Production experience with Kubernetes.",
      "Experience:\n- Operated EKS clusters in production.").length).toBeGreaterThan(0);
  });

  it("does not rescue a parent via a weak cross-platform child", () => {
    expect(impliedSkillWorkRescue("Experience with React",
      "Experience:\n- Built React Native apps.")).toEqual([]);
  });

  it("blocks a third-party actor's production work", () => {
    expect(impliedSkillWorkRescue("Production experience with Kubernetes.",
      "Experience:\n- Another team ran EKS in production.")).toEqual([]);
  });

  it("requires a production clause for a production requirement rescue", () => {
    expect(impliedSkillWorkRescue("Production experience with Kubernetes.",
      "Experience:\n- Operated EKS clusters for an internal dashboard.")).toEqual([]);
    expect(impliedSkillWorkRescue("Experience with Kubernetes",
      "Experience:\n- Operated EKS clusters for an internal dashboard.").length).toBeGreaterThan(0);
  });
});

describe("credential guard (clearances & certifications)", () => {
  it("demotes lower-tier clearance to contradicted", () => {
    expect(credentialGuard("supported", "Active DoD Top Secret clearance.", "Clearance: Active DoD Secret clearance."))
      .toEqual({ label: "contradicted", rule: "clearance_tier_below_required" });
  });

  it("accepts lower named branch of clearance disjunction", () => {
    expect(credentialGuard("supported", "Active Secret or Top Secret security clearance.", "Clearance: Active DoD Secret clearance."))
      .toEqual({ label: "supported" });
  });

  it("does not block ability-to-obtain clearance requirements", () => {
    expect(credentialGuard("supported", "Ability to obtain a TS/SCI Security Clearance.", "U.S. Citizen; eligible for TS/SCI."))
      .toEqual({ label: "supported" });
  });

  it("demotes pending clearance tier to partial", () => {
    expect(credentialGuard("supported", "Active TS/SCI security clearance.", "Clearance: Active Secret clearance (TS/SCI pending)."))
      .toEqual({ label: "partial", rule: "clearance_tier_pending" });
  });

  it("demotes lower polygraph tier to contradicted", () => {
    expect(credentialGuard("supported", "Active TS/SCI with Full Scope Polygraph.", "Active TS/SCI with CI Polygraph."))
      .toEqual({ label: "contradicted", rule: "clearance_polygraph_mismatch" });
  });

  it("demotes absent clearance to not_evidenced", () => {
    expect(credentialGuard("supported", "Must hold an active Secret clearance.", "Backend engineer working on Kubernetes and Go."))
      .toEqual({ label: "not_evidenced", rule: "clearance_absent" });
  });

  it("demotes AWS Associate when Professional is required", () => {
    expect(credentialGuard("supported", "AWS Certified Solutions Architect - Professional certification.",
      "Certifications: AWS Certified Solutions Architect - Associate (Active)."))
      .toEqual({ label: "partial", rule: "certification_lower_tier_or_in_progress" });
  });

  it("demotes mismatched AWS certification track to not_evidenced", () => {
    expect(credentialGuard("supported", "Active AWS Certified Database - Specialty certification.",
      "Certifications: AWS Certified Solutions Architect - Associate (Active)."))
      .toEqual({ label: "not_evidenced", rule: "certification_absent" });
  });

  it("accepts AWS Professional for Associate or higher", () => {
    expect(credentialGuard("supported", "AWS Certified Solutions Architect - Associate or higher.",
      "Certifications: AWS Certified Solutions Architect - Professional."))
      .toEqual({ label: "supported" });
  });

  it("handles named cert disjunction and degree-or-cert bailout", () => {
    expect(credentialGuard("supported", "CISSP or CISA certification.", "Certifications: CISA (2024)."))
      .toEqual({ label: "supported" });
    expect(credentialGuard("supported", "Bachelor's degree in Computer Science or active AWS Certified Solutions Architect.",
      "Education: B.S. in Computer Science.")).toEqual({ label: "supported" });
  });

  it("requires exact GIAC certification code", () => {
    expect(credentialGuard("supported", "Active GIAC Certified Detection Analyst (GCDA) certification.",
      "Certifications: CompTIA Security+, CISSP."))
      .toEqual({ label: "not_evidenced", rule: "certification_absent" });
  });

  it("demotes expired certification to contradicted", () => {
    expect(credentialGuard("supported", "Active CISSP certification.", "Certifications: CISSP (Expired 2022)."))
      .toEqual({ label: "contradicted", rule: "certification_expired" });
  });

  it("v2.4 binds parenthetical expiration, ignores secret rotation, and checks clearance+cert conjunction", () => {
    expect(credentialGuard("supported", "Active Secret clearance.", "Clearance: Secret clearance (expired 2023).").label)
      .toBe("contradicted");
    expect(credentialGuard("supported", "Active Secret clearance.", "Implemented secret rotation for Vault and KMS.").label)
      .toBe("not_evidenced");
    expect(credentialGuard("supported", "Active Secret clearance and AWS Certified Solutions Architect - Professional.",
      "Clearance: Active DoD Secret clearance.\nCertifications: AWS Certified Cloud Practitioner.").label)
      .toBe("not_evidenced");
  });

  it("v2.4 blocks non-production regex collision and cross-window null-slot leakage", async () => {
    const { mergePredictions } = await import("../src/inference/evidence.js");
    const { skillGuard } = await import("../src/guardrails/skill-guard.js");
    expect(productionScopeRescue("Production experience with Kubernetes.",
      "Experience:\n- Ran Kubernetes in non-production clusters.")).toBe(false);
    expect(skillGuard("Experience with Kafka.", "Experience:\n- Another team ran Kafka in production.")
      .subSkills[0].presentInWork).toBe(false);
    const merged = mergePredictions([
      { label: "supported", confidence: "high",
        probabilities: { supported: 0.9, partial: 0.05, not_evidenced: 0.03, contradicted: 0.02 },
        evidence: [], nullEvidenceProbability: 0.99 },
      { label: "not_evidenced", confidence: "high",
        probabilities: { supported: 0.05, partial: 0.05, not_evidenced: 0.85, contradicted: 0.05 },
        evidence: [], nullEvidenceProbability: 0.01 },
    ], []);
    expect(merged.label).toBe("not_evidenced");
  });

  it("v2.4 blocks production_scope_rescue on denied skills and preserves DPO/GDPR requirements", async () => {
    const { resolveRequirements } = await import("../src/structure/jd-resolver.js");
    expect(productionScopeRescue(
      "Production experience with Rust.",
      "Experience:\n- Never used Rust in production.\n- Built Rust CLI in production.",
    )).toBe(false);
    const reqs = resolveRequirements(
      "Requirements:\n" +
      "- 5+ years experience as a Data Protection Officer (DPO) leading GDPR compliance.\n" +
      "- Strong working knowledge of EU data protection regulation and impact assessments.\n" +
      "Contact our data protection officer for our candidate privacy notice.\n",
    );
    const quotes = reqs.map((r) => r.quote);
    expect(quotes.some((q) => q.includes("Data Protection Officer"))).toBe(true);
    expect(quotes.some((q) => q.includes("data protection regulation"))).toBe(true);
    expect(quotes.some((q) => q.includes("privacy notice"))).toBe(false);
  });

  it("v2.5 blocks cross-skill and-production leakage and unrelated CI/CD slash disjunction", () => {
    expect(productionScopeRescue(
      "Production experience with Python.",
      "Experience:\n- Used Python in staging and ran Kafka in production.",
    )).toBe(false);
    expect(credentialGuard(
      "supported",
      "Experience with CI/CD pipelines; CISSP and PMP certifications required.",
      "Certifications: CISSP (Active).",
    ).label).toBe("not_evidenced");
    expect(credentialGuard(
      "supported",
      "CISSP/CISA certification required.",
      "Certifications: CISA (Active).",
    ).label).toBe("supported");
  });

  it("v2.5 catches spelled-out zero years / zero experience denial without false-firing on 0.5 years or zero-trust", async () => {
    const { skillGuard } = await import("../src/guardrails/skill-guard.js");
    const sg = skillGuard(
      "Need an experienced docker developer",
      "Am an Experienced Docker developer with zero years making custom docker scripts, distribution and maintenance",
    );
    expect(sg.denials.length).toBeGreaterThanOrEqual(1);
    expect(skillGuard("Experience with Docker.", "Experience:\n- 0.5 years building Docker containers.").denials).toEqual([]);
    expect(skillGuard("Experience with Kubernetes.", "Experience:\n- 5 years of zero-trust Kubernetes security.").denials).toEqual([]);
  });
});
