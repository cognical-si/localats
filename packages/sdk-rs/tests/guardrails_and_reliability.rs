//! Guardrail precision, reliability parity, and v2 release contract tests.

use serde_json::json;

use localats::guardrails::copy_guard::{
    audit_copy, flagged_copy_has_independent_evidence, CopyFindingInput,
};
use localats::guardrails::credential_guard::credential_guard;
use localats::guardrails::skill_guard::{
    analyze_skill, implied_skill_work_rescue, production_scope_rescue, skill_guard,
};
use localats::guardrails::tenure_guard::{tenure_guard, TenureContext};
use localats::inference::evidence::{
    line_segments, merge_predictions, project_spans, RankedEvidenceSpan, WindowPrediction,
};
use localats::inference::windowing::plan_windows;
use localats::pack::{validate_manifest, validate_manifest_value, ModelManifest};
use localats::pipeline::{audit_resume, plan_job_batches, AuditOptions};
use localats::router::{
    default_desktop_pack, default_pack_catalog, localats_v1_execution_profile,
    resolve_desktop_pack, resolve_model_pack, v1_pack_catalog, v2_pack_catalog,
    validate_pack_catalog, validate_pack_catalog_value, AvailablePack, LanguagePair,
    PackCapabilities, PackDescriptor, PipelineBinding, RouteRequest, RouteResolution,
    V2_BROWSER_24M_PACK_ID, V2_PRO_68M_PACK_ID,
};
use localats::structure::date_parser::parse_date_ranges;
use localats::structure::jd_resolver::resolve_requirements;
use localats::structure::timeline::parse_timeline;
use localats::text::TextIndex;
use localats::tokenizer::{ByteLevelBpeTokenizer, Token};
use localats::types::{
    Calibration, Confidence, EvidenceSource, EvidenceSpan, ExclusionReason, Label, ModelInfo,
    Necessity, Policy, Probabilities, ReaderBackend, ReaderInput, ReaderOutput, RequirementSpec,
};

const JD_PHRASE: &str = "build reliable distributed systems across multiple cloud regions";
const EN_JD: &str = "We are hiring a senior backend software engineer who has built production APIs with Python, \
    PostgreSQL, Docker, and Kubernetes. You will design distributed services, maintain CI/CD pipelines, \
    write automated tests, and collaborate with product and infrastructure engineers on our platform.";
const EN_CV: &str = "Senior software engineer with six years of experience building distributed backend services and \
    production APIs in Python, PostgreSQL, Docker, and Kubernetes. Maintained CI/CD pipelines, wrote \
    comprehensive automated tests, and led platform reliability initiatives for engineering teams.";

#[test]
fn copy_overlap_gating_and_collapse() {
    let job = format!("Requirements\n- {JD_PHRASE} and much more");
    let resume = format!(
        "{}{}{}",
        "Senior engineer with broad delivery experience across many teams ".repeat(30),
        JD_PHRASE,
        " plus numerous additional accomplishments spanning several organizations ".repeat(10),
    );
    assert!(!resume.contains('\n'));
    assert!(resume.len() > 2000);
    let requirements = vec![RequirementSpec {
        req_id: "r1".into(),
        quote: JD_PHRASE.into(),
        char_start: 0,
        char_end: JD_PHRASE.len(),
        necessity: Necessity::Required,
        sub_skills: Vec::new(),
    }];
    let evidence = vec![EvidenceSpan {
        quote: resume.clone(),
        char_start: 0,
        char_end: resume.chars().count(),
        line_number: 1,
        attention_mass: 1.0,
        source: EvidenceSource::Neural,
    }];
    let findings = vec![CopyFindingInput {
        req_id: "r1",
        label: Label::Supported,
        evidence_spans: &evidence,
    }];
    let result = audit_copy(&resume, &job, &requirements, &findings);
    assert!(!result.copied_spans.is_empty());
    assert!(!result.flagged_requirement_ids.contains(&"r1".to_string()));
    assert!(flagged_copy_has_independent_evidence(
        &evidence,
        &result.copied_spans
    ));

    let phrase = "Three or more years of hands-on Python delivery";
    let job2 = format!("Software Engineer\n\nRequired Qualifications:\n- {phrase}.\n");
    let resume2 = format!("Engineer\n\nExperience:\n- {phrase}. {phrase}. {phrase}.\n");
    let j_start = job2.find(phrase).unwrap();
    let r_start = resume2.find(phrase).unwrap();
    let reqs2 = vec![RequirementSpec {
        req_id: "r1".into(),
        quote: format!("{phrase}."),
        char_start: j_start,
        char_end: j_start + phrase.len() + 1,
        necessity: Necessity::Required,
        sub_skills: Vec::new(),
    }];
    let ev2 = vec![EvidenceSpan {
        quote: phrase.into(),
        char_start: r_start,
        char_end: r_start + phrase.len(),
        line_number: 3,
        attention_mass: 1.0,
        source: EvidenceSource::Neural,
    }];
    let find2 = vec![CopyFindingInput {
        req_id: "r1",
        label: Label::Supported,
        evidence_spans: &ev2,
    }];
    let res2 = audit_copy(&resume2, &job2, &reqs2, &find2);
    assert!(res2.flagged_requirement_ids.contains(&"r1".to_string()));
    assert!(!flagged_copy_has_independent_evidence(
        &ev2,
        &res2.copied_spans
    ));
}

#[test]
fn long_line_evidence_projection() {
    let short = "Deployed services across regions. Shipped another release here.";
    let sidx = TextIndex::new(short);
    assert_eq!(
        line_segments(short, &sidx, 0, short.len()),
        vec![(0, short.len())]
    );

    let sentence = "Deployed resilient services across many cloud regions. ";
    let long = sentence.repeat(12);
    let trimmed_len = long.trim_end().len();
    assert!(trimmed_len > 320);
    let lidx = TextIndex::new(&long);
    let segments = line_segments(&long, &lidx, 0, trimmed_len);
    assert!(segments.len() > 1);
    let tokens: Vec<Token> = (0..trimmed_len).map(|i| Token::new(1, i, i + 1)).collect();
    let weights = vec![1.0 / (tokens.len() as f64); tokens.len()];
    let spans = project_spans(&long, &tokens, &weights);
    assert!(spans.len() > 1);
    for s in spans {
        assert_eq!(s.span.line_number, 1);
        assert_eq!(s.span.quote, long[s.span.char_start..s.span.char_end]);
    }
}

#[test]
fn production_and_implied_skill_rescues() {
    let prod = "Experience:\n- Deployed Python services in production serving customers.";
    assert!(production_scope_rescue(
        "Production experience with Python",
        prod
    ));
    assert!(!production_scope_rescue(
        "5 years of production Python",
        prod
    ));
    assert!(!production_scope_rescue("Lead production Python", prod));

    let mixed = "Used Python in staging, ran Kafka in production";
    assert!(!production_scope_rescue(
        "Production experience with Python",
        mixed
    ));
    assert!(production_scope_rescue(
        "Production experience with Kafka",
        mixed
    ));

    assert!(!production_scope_rescue(
        "Production experience with Python.",
        "Experience:\n- Used Python in staging and ran Kafka in production.",
    ));
    assert!(!production_scope_rescue(
        "Production experience with Kubernetes.",
        "Experience:\n- Ran Kubernetes in non-production clusters.",
    ));
    assert!(!production_scope_rescue(
        "Production experience with Rust.",
        "Experience:\n- Never used Rust in production.\n- Built Rust CLI in production.",
    ));

    assert!(!implied_skill_work_rescue(
        "Experience with React.",
        "Experience:\n- Built Next.js and Redux dashboards.",
    )
    .is_empty());
    assert!(!implied_skill_work_rescue(
        "Production experience with Kubernetes.",
        "Experience:\n- Operated EKS clusters in production.",
    )
    .is_empty());
    assert!(implied_skill_work_rescue(
        "Experience with React",
        "Experience:\n- Built React Native apps.",
    )
    .is_empty());
    assert!(implied_skill_work_rescue(
        "Production experience with Kubernetes.",
        "Experience:\n- Another team ran EKS in production.",
    )
    .is_empty());
    assert!(implied_skill_work_rescue(
        "Production experience with Kubernetes.",
        "Experience:\n- Operated EKS clusters for an internal dashboard.",
    )
    .is_empty());
    assert!(!implied_skill_work_rescue(
        "Experience with Kubernetes",
        "Experience:\n- Operated EKS clusters for an internal dashboard.",
    )
    .is_empty());
}

#[test]
fn credential_guard_precision() {
    let r = credential_guard(
        Label::Supported,
        "Active DoD Top Secret clearance.",
        "Clearance: Active DoD Secret clearance.",
    );
    assert_eq!(r.label, Label::Contradicted);
    assert_eq!(r.rule.as_deref(), Some("clearance_tier_below_required"));

    let r = credential_guard(
        Label::Supported,
        "Active Secret or Top Secret security clearance.",
        "Clearance: Active DoD Secret clearance.",
    );
    assert_eq!(r.label, Label::Supported);
    assert!(r.rule.is_none());

    let r = credential_guard(
        Label::Supported,
        "Ability to obtain a TS/SCI Security Clearance.",
        "U.S. Citizen; eligible for TS/SCI.",
    );
    assert_eq!(r.label, Label::Supported);

    let r = credential_guard(
        Label::Supported,
        "Active TS/SCI security clearance.",
        "Clearance: Active Secret clearance (TS/SCI pending).",
    );
    assert_eq!(r.label, Label::Partial);
    assert_eq!(r.rule.as_deref(), Some("clearance_tier_pending"));

    let r = credential_guard(
        Label::Supported,
        "Active TS/SCI with Full Scope Polygraph.",
        "Active TS/SCI with CI Polygraph.",
    );
    assert_eq!(r.label, Label::Contradicted);
    assert_eq!(r.rule.as_deref(), Some("clearance_polygraph_mismatch"));

    let r = credential_guard(
        Label::Supported,
        "Active Secret clearance.",
        "Clearance: Secret clearance (expired 2023).",
    );
    assert_eq!(r.label, Label::Contradicted);

    let r = credential_guard(
        Label::Supported,
        "Active Secret clearance.",
        "Implemented secret rotation for Vault and KMS.",
    );
    assert_eq!(r.label, Label::NotEvidenced);

    let r = credential_guard(
        Label::Supported,
        "Active Secret clearance and AWS Certified Solutions Architect - Professional.",
        "Clearance: Active DoD Secret clearance.\nCertifications: AWS Certified Cloud Practitioner.",
    );
    assert_eq!(r.label, Label::NotEvidenced);

    let r = credential_guard(
        Label::Supported,
        "Experience with CI/CD pipelines; CISSP and PMP certifications required.",
        "Certifications: CISSP (Active).",
    );
    assert_eq!(r.label, Label::NotEvidenced);

    let r = credential_guard(
        Label::Supported,
        "CISSP/CISA certification required.",
        "Certifications: CISA (Active).",
    );
    assert_eq!(r.label, Label::Supported);

    let r = credential_guard(
        Label::Supported,
        "Active Top Secret clearance required",
        "Security: Top Secret clearance (pending)",
    );
    assert_eq!(r.label, Label::Partial);
    assert_eq!(r.rule.as_deref(), Some("clearance_tier_pending"));
}

#[test]
fn reliability_parity_checks() {
    // 1. Window planner advances monotonically
    let text = format!(
        "word. {}",
        (0..60)
            .map(|i| format!("tok{i}"))
            .collect::<Vec<_>>()
            .join(" ")
    );
    let mut tokens = Vec::new();
    let mut offset = 0usize;
    for (idx, part) in text.split(' ').enumerate() {
        let end = offset + part.len();
        tokens.push(Token::new((10 + idx) as u32, offset, end));
        offset = end + 1;
    }
    let windows = plan_windows(&text, &tokens, 10, 4).unwrap();
    assert!(windows.len() < 15);
    for pair in windows.windows(2) {
        assert!(pair[1].token_end > pair[0].token_end);
        assert!(pair[1].token_start <= pair[0].token_end);
        assert!(pair[1].token_end - pair[1].token_start <= 10);
    }
    assert_eq!(windows.last().unwrap().token_end, tokens.len());

    // 2. Quarter end advances full quarter
    let parsed = parse_date_ranges("Platform Engineer, Q1 2023 - Q4 2023", "2026-12-27").unwrap();
    assert_eq!(parsed.intervals.len(), 1);
    assert_eq!(
        parsed.intervals[0].end_month - parsed.intervals[0].start_month,
        12
    );

    // 3. Education with "at" and concurrent internship union
    let resume = [
        "Education",
        "BSc Computer Science at Example University, 2018-2022",
        "Experience",
        "Software Engineer, Acme Corp, Jan 2023 - Dec 2024",
        "Software Engineering Intern, Beta Labs, Jan 2023 - Dec 2024",
    ]
    .join("\n");
    let timeline = parse_timeline(&resume, "2026-12-27", false).unwrap();
    assert!(timeline
        .excluded_intervals
        .iter()
        .any(|row| row.reason == ExclusionReason::Education));
    assert!((timeline.career_years - 2.0).abs() < 1e-2);
    let guard = tenure_guard(
        Label::Partial,
        "5+ years of backend engineering experience",
        &timeline,
        &TenureContext {
            resume: None,
            required_skill_ids: None,
            denied: true,
        },
    );
    assert_eq!(guard.label, Label::Contradicted);
    assert_eq!(guard.rule.as_deref(), Some("tenure_contradiction"));

    // 4. Zero-years, postfix denial, decimal tenure, and zero-trust
    let sg_zero = skill_guard(
        "Need an experienced docker developer",
        "Am an Experienced Docker developer with zero years making custom docker scripts, distribution and maintenance",
    );
    assert!(!sg_zero.denials.is_empty());
    assert!(skill_guard(
        "Experience with Docker.",
        "Experience:\n- 0.5 years building Docker containers.",
    )
    .denials
    .is_empty());
    assert!(skill_guard(
        "Experience with Kubernetes.",
        "Experience:\n- 5 years of zero-trust Kubernetes security.",
    )
    .denials
    .is_empty());
    assert!(!analyze_skill(
        "Production Kubernetes experience",
        "Experience\nKubernetes: 0 years\nPython: 5 years",
    )
    .denials
    .is_empty());
    assert!(analyze_skill(
        "Python experience",
        "Experience\n1.0 years of Python development.",
    )
    .denials
    .is_empty());
    assert!(!analyze_skill(
        "Python experience",
        "Experience\n0.0 years of Python development.",
    )
    .denials
    .is_empty());

    // 5. DPO requirements survive resolver while privacy notice footer is dropped
    let dpo_reqs = resolve_requirements(
        "Requirements:\n\
         - 5+ years experience as a Data Protection Officer (DPO) leading GDPR compliance.\n\
         - Strong working knowledge of EU data protection regulation and impact assessments.\n\
         Contact our data protection officer for our candidate privacy notice.\n",
        &[],
    );
    assert!(dpo_reqs
        .iter()
        .any(|r| r.quote.contains("Data Protection Officer")));
    assert!(dpo_reqs
        .iter()
        .any(|r| r.quote.contains("data protection regulation")));
    assert!(!dpo_reqs.iter().any(|r| r.quote.contains("privacy notice")));

    // 6. Null-window merge does not let ungrounded Supported borrow Partial evidence
    let merged = merge_predictions(
        &[
            WindowPrediction {
                label: Label::Supported,
                probabilities: Probabilities {
                    supported: 0.56,
                    partial: 0.24,
                    not_evidenced: 0.15,
                    contradicted: 0.05,
                },
                entropy: 0.6,
                confidence: Confidence::Medium,
                evidence: Vec::new(),
                null_evidence_probability: Some(0.99),
            },
            WindowPrediction {
                label: Label::Partial,
                probabilities: Probabilities {
                    supported: 0.2,
                    partial: 0.72,
                    not_evidenced: 0.05,
                    contradicted: 0.03,
                },
                entropy: 0.4,
                confidence: Confidence::High,
                evidence: vec![RankedEvidenceSpan {
                    span: EvidenceSpan {
                        quote: "Used Python in coursework".into(),
                        char_start: 0,
                        char_end: 25,
                        line_number: 1,
                        attention_mass: 0.8,
                        source: EvidenceSource::Neural,
                    },
                    neural_rank: 0.8,
                }],
                null_evidence_probability: Some(0.12),
            },
        ],
        &["lang:python".into()],
    )
    .unwrap();
    assert_eq!(merged.label, Label::Partial);
    assert_eq!(merged.evidence_spans.len(), 1);

    // 7. plan_job_batches preserves all blocks
    let job = [
        "About the role",
        "We need someone who ships reliable distributed systems at scale daily.",
        "Required",
        "- Python experience",
        "Additional context",
        "Candidates must hold active security certification and pass background review.",
    ]
    .join("\n");
    let mut jtoks = Vec::new();
    let mut byte_pos = 0usize;
    for (idx, line) in job.split('\n').enumerate() {
        for word in line.split(' ') {
            let start = byte_pos;
            let end = start + word.len();
            jtoks.push(Token::new((10 + idx) as u32, start, end));
            byte_pos = end + 1;
        }
    }
    let batches = plan_job_batches(&job, &jtoks, 12);
    let covered: std::collections::HashSet<usize> = batches
        .iter()
        .flat_map(|b| b.tokens.iter().map(|t| t.start))
        .collect();
    for tok in &jtoks {
        assert!(covered.contains(&tok.start));
    }
}

#[test]
fn v2_catalog_and_manifest_contracts() {
    let default_cat = default_pack_catalog();
    validate_pack_catalog(&default_cat).unwrap();
    validate_pack_catalog(&v2_pack_catalog()).unwrap();
    validate_pack_catalog(&v1_pack_catalog()).unwrap();

    // Default desktop pack is 68M (150M removed)
    let desktop = default_desktop_pack();
    assert_eq!(desktop.id, V2_PRO_68M_PACK_ID);
    assert!(!default_cat.iter().any(|p| p.id().contains("150m")));

    // Browser routes to 24M (<40 MB combined)
    let res_browser =
        resolve_model_pack(&RouteRequest::new(EN_JD, Some(EN_CV), "browser-wasm")).unwrap();
    match res_browser {
        RouteResolution::Ok { pack, .. } => {
            assert_eq!(pack.id, "localats-v2-24m-tech-en");
            assert!(pack.manifest.bytes + pack.tokenizer_bytes < 40_000_000);
        }
        RouteResolution::Err(e) => panic!("Expected browser pack, got {e:?}"),
    }

    // Explicit 68M desktop/CPU routing
    let mut req68 = RouteRequest::new(EN_JD, Some(EN_CV), "python-onnx");
    req68.model = "localats-v2-68m-tech-en";
    match resolve_model_pack(&req68).unwrap() {
        RouteResolution::Ok { pack, .. } => assert_eq!(pack.id, "localats-v2-68m-tech-en"),
        RouteResolution::Err(e) => panic!("Expected 68m pack, got {e:?}"),
    }

    // Torch server routes to 1B
    match resolve_model_pack(&RouteRequest::new(EN_JD, Some(EN_CV), "python-torch")).unwrap() {
        RouteResolution::Ok { pack, .. } => assert_eq!(pack.id, "localats-v2-1b-tech-en"),
        RouteResolution::Err(e) => panic!("Expected 1b pack, got {e:?}"),
    }

    // 1B rejected on browser-wasm
    let mut req_bad = RouteRequest::new(EN_JD, Some(EN_CV), "browser-wasm");
    req_bad.model = "localats-v2-1b-tech-en";
    match resolve_model_pack(&req_bad).unwrap() {
        RouteResolution::Err(e) => assert_eq!(e.code, "UNSUPPORTED_MODEL"),
        RouteResolution::Ok { .. } => panic!("1B must be rejected on browser-wasm"),
    }

    // Strict manifest validation rejects unknown fields, out-of-range bias, invalid types
    let base_manifest: ModelManifest = desktop.manifest.clone();
    validate_manifest(&base_manifest).unwrap();
    let mut bad_extra = serde_json::to_value(&base_manifest).unwrap();
    bad_extra
        .as_object_mut()
        .unwrap()
        .insert("extraField".into(), json!(123));
    assert!(validate_manifest_value(&bad_extra).is_err());

    let mut bad_bias = serde_json::to_value(&base_manifest).unwrap();
    bad_bias["calibration"]["classBias"] = json!([0.8, 0.0, 0.0, 0.0]);
    assert!(validate_manifest_value(&bad_bias).is_err());

    let mut bad_head = serde_json::to_value(&base_manifest).unwrap();
    bad_head
        .as_object_mut()
        .unwrap()
        .insert("supportHeadType".into(), json!("unknown"));
    assert!(validate_manifest_value(&bad_head).is_err());

    let mut bad_null_win = serde_json::to_value(&base_manifest).unwrap();
    bad_null_win
        .as_object_mut()
        .unwrap()
        .insert("windowMaxTokens".into(), serde_json::Value::Null);
    assert!(validate_manifest_value(&bad_null_win).is_err());

    // Custom catalog validation check
    let custom_cat = vec![PackDescriptor::Available(Box::new(AvailablePack {
        id: "localats-v2-24m-tech-en".into(),
        version: "2.0.0".into(),
        languages: vec!["en".into()],
        segments: vec!["tech".into()],
        tier: "browser-24m".into(),
        priority: 120,
        manifest: ModelManifest {
            schema_version: "localats.model.v1".into(),
            id: "localats-v2-24m-tech-en".into(),
            version: "2.0.0".into(),
            filename: "localats-v2-24m-tech-en.onnx".into(),
            bytes: 38_000_000,
            sha256: "a".repeat(64),
            tokenizer_sha256: Some("b".repeat(64)),
            max_tokens: 7999,
            window_max_tokens: Some(4096),
            window_overlap_tokens: Some(256),
            reduce_range: None,
            jd_only_bio: Some(true),
            jd_only_bio_pass: None,
            include_null_slot: Some(true),
            support_head_type: None,
            calibration: Calibration::default(),
        },
        tokenizer_bytes: 1_570_000,
        config_sha256: None,
        config_bytes: None,
        execution_profile: localats_v1_execution_profile(),
        capabilities: PackCapabilities {
            runtimes: vec![
                "browser-wasm".into(),
                "node-cpu".into(),
                "python-onnx".into(),
            ],
            language_pairs: vec![LanguagePair {
                job: "en".into(),
                resume: "en".into(),
            }],
            pipeline: PipelineBinding {
                pipeline_id: "tech-en-v2".into(),
                ruleset_version: "2.0.0".into(),
            },
        },
        download_base_url: Some("https://models.localats.com".into()),
    }))];
    validate_pack_catalog(&custom_cat).unwrap();
}

#[test]
fn major_version_mismatch_empty_coverage_and_joint_batches() {
    let mut vocab = serde_json::Map::new();
    vocab.insert("[CLS]".into(), json!(1));
    vocab.insert("[SEP]".into(), json!(2));
    vocab.insert("[UNK]".into(), json!(3));
    for (idx, ch) in "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789 .-\n:"
        .chars()
        .enumerate()
    {
        vocab.insert(ch.to_string(), json!(idx + 4));
    }
    let tokenizer =
        ByteLevelBpeTokenizer::from_json_value(&json!({"model": {"type": "BPE", "vocab": vocab}}))
            .unwrap();

    struct SmallMock {
        tokenizer: ByteLevelBpeTokenizer,
        calibration: Calibration,
        bio_batches: usize,
    }
    impl ReaderBackend for SmallMock {
        fn tokenizer(&self) -> localats::Result<&ByteLevelBpeTokenizer> {
            Ok(&self.tokenizer)
        }
        fn max_tokens(&self) -> usize {
            120
        }
        fn window_max_tokens(&self) -> Option<usize> {
            Some(120)
        }
        fn window_overlap_tokens(&self) -> Option<usize> {
            Some(16)
        }
        fn calibration(&self) -> &Calibration {
            &self.calibration
        }
        fn load(&mut self) -> localats::Result<()> {
            Ok(())
        }
        fn score(&mut self, req: &ReaderInput) -> localats::Result<ReaderOutput> {
            self.bio_batches += 1;
            let n = req.input_ids.len();
            let r = req.membership.len();
            let bio = vec![[10.0, 0.0, 0.0, 0.0, 0.0]; n];
            let support = vec![[5.0, 0.0, 0.0, 0.0]; r];
            let ev_row: Vec<f64> = (0..n)
                .map(|i| if i >= req.resume_start { 1.0 } else { 0.0 })
                .collect();
            Ok(ReaderOutput {
                bio,
                support,
                evidence: vec![ev_row; r],
                null_evidence_prob: None,
                evidence_null_logits: None,
            })
        }
        fn dispose(&mut self) {}
        fn get_info(&self) -> localats::Result<ModelInfo> {
            Ok(ModelInfo {
                id: "localats-v2-24m-tech-en".into(),
                version: "2.0.0".into(),
                backend: "mock".into(),
                runtime: "python-onnx".into(),
                sha256: "0".repeat(64),
                fallback_reason: None,
            })
        }
    }

    let mut backend = SmallMock {
        tokenizer,
        calibration: Calibration::default(),
        bio_batches: 0,
    };

    let rep = audit_resume(
        &mut backend,
        "Experience\nDeveloped applications with Java 8.",
        "Required\n- Experience with Java 17",
        "2026-12-28",
        Policy::Strict,
        AuditOptions::default(),
    )
    .unwrap();
    assert_eq!(rep.findings.len(), 1);
    assert_eq!(rep.findings[0].label, Label::Partial);
    assert!(rep.findings[0]
        .trace
        .rules_applied
        .contains(&"major_version_mismatch:lang:java".to_string()));

    let empty_rep = audit_resume(
        &mut backend,
        "General software engineer.",
        "General overview.",
        "2026-12-28",
        Policy::Strict,
        AuditOptions {
            pre_extracted_requirements: Some(&[]),
            ..AuditOptions::default()
        },
    )
    .unwrap();
    assert_eq!(empty_rep.document_diagnostics.scored_requirements, Some(0));
    assert_eq!(
        empty_rep.document_diagnostics.coverage_complete,
        Some(false)
    );

    let job = [
        "Required",
        "- Python experience for backend services",
        "Additional background paragraph with context words to exceed one job batch window cleanly.",
        "Required",
        "- Rust systems programming experience",
    ]
    .join("\n");
    backend.bio_batches = 0;
    let joint_rep = audit_resume(
        &mut backend,
        "Built Python services.",
        &job,
        "2026-12-28",
        Policy::Strict,
        AuditOptions {
            jd_only_bio_pass: Some(false),
            ..AuditOptions::default()
        },
    )
    .unwrap();
    assert!(backend.bio_batches >= 2);
    assert!(joint_rep.findings.iter().any(|f| f.text.contains("Rust")));
}

#[test]
fn regression_suite_01_guardrail_and_catalog_regressions() {
    // H11: React Native 6-year role must NOT rescue React or production React Native without production cue
    let rn_resume =
        "Experience\nMobile Engineer at Acme, Jan 2020 - Dec 2025\nBuilt React Native apps.";
    let rn_timeline = parse_timeline(rn_resume, "2026-12-27", false).unwrap();
    let g_react = tenure_guard(
        Label::Contradicted,
        "5 years of experience with React",
        &rn_timeline,
        &TenureContext {
            resume: Some(rn_resume),
            required_skill_ids: None,
            denied: false,
        },
    );
    assert_eq!(g_react.label, Label::Contradicted);
    assert!(g_react.rule.is_none());

    let g_prod_rn = tenure_guard(
        Label::Contradicted,
        "5 years of production experience with React Native",
        &rn_timeline,
        &TenureContext {
            resume: Some(rn_resume),
            required_skill_ids: None,
            denied: false,
        },
    );
    assert_eq!(g_prod_rn.label, Label::Contradicted);
    assert!(g_prod_rn.rule.is_none());

    // H12: All 4 reproduced credential_guard cases
    let c1 = credential_guard(Label::Supported, "Secret clearance", "No Secret clearance.");
    assert_eq!(c1.label, Label::Contradicted);

    let c2 = credential_guard(Label::Supported, "CISSP", "I have no CISSP certification.");
    assert_eq!(c2.label, Label::Contradicted);

    let c3 = credential_guard(
        Label::Supported,
        "Active TS clearance",
        "Active TS clearance.",
    );
    assert_eq!(c3.label, Label::Supported);

    let c4 = credential_guard(
        Label::Supported,
        "CISSP and either PMP or CISM",
        "Certifications: PMP (Active).",
    );
    assert_eq!(c4.label, Label::NotEvidenced);

    let c5 = credential_guard(
        Label::Supported,
        "CISSP and either PMP or CISM",
        "Certifications: CISSP (Active), CISM (Active).",
    );
    assert_eq!(c5.label, Label::Supported);

    // M6: Overflowing duration quantity (e.g. 1e400 years) is ignored, never becomes Infinity/null
    let huge = format!("{} years of Python experience", "9".repeat(400));
    let g_huge = tenure_guard(
        Label::Supported,
        &huge,
        &rn_timeline,
        &TenureContext::default(),
    );
    assert_eq!(g_huge.label, Label::Supported);
    assert!(g_huge.duration.is_none());

    // M1: i64::MIN priority does not panic; empty catalog, invalid tier, extra fields on planned pack rejected
    assert!(validate_pack_catalog(&[]).is_err());
    let min_prio_cat = vec![PackDescriptor::Planned(localats::PlannedPack {
        id: "test-pack".into(),
        languages: vec!["en".into()],
        segments: vec!["tech".into()],
        tier: "browser-24m".into(),
        priority: i64::MIN,
    })];
    assert!(validate_pack_catalog(&min_prio_cat).is_err());

    let planned_with_extra = json!([{
        "status": "planned",
        "id": "tech-eu",
        "languages": ["de"],
        "segments": ["tech"],
        "tier": "browser-32m",
        "priority": 0,
        "manifest": {"evil": true}
    }]);
    assert!(validate_pack_catalog_value(&planned_with_extra).is_err());

    // M9: resolve_desktop_pack routes to 68M by default and 24M when requested
    match resolve_desktop_pack(EN_JD, Some(EN_CV), false, false).unwrap() {
        RouteResolution::Ok { pack, .. } => assert_eq!(pack.id, V2_PRO_68M_PACK_ID),
        RouteResolution::Err(e) => panic!("Expected 68M desktop pack, got {e:?}"),
    }
    match resolve_desktop_pack(EN_JD, Some(EN_CV), true, false).unwrap() {
        RouteResolution::Ok { pack, .. } => assert_eq!(pack.id, V2_BROWSER_24M_PACK_ID),
        RouteResolution::Err(e) => panic!("Expected 24M desktop pack, got {e:?}"),
    }
}

#[test]
fn regression_suite_02_guardrail_performance_and_graph_regressions() {
    use std::time::{Duration, Instant};

    // H-R2-8: React Native work evidence must NOT populate React or suppress explicit React denial
    let rn_denial = "Experience\nBuilt React Native apps. Never used React.";
    let analyzed = analyze_skill("Experience with React", rn_denial);
    assert!(
        analyzed
            .sub_skills
            .iter()
            .all(|s| s.id != "frontend:react" || !s.present_in_work),
        "React Native must not mark React as present in work"
    );
    assert!(
        !analyzed.denials.is_empty(),
        "Explicit React denial must not be suppressed by React Native"
    );

    // H-R2-8: Transitive React Native testing must NOT rescue 5yr React tenure
    let rn_test_resume =
        "Experience\nQA Engineer at Acme, Jan 2020 - Dec 2025\nBuilt React Native testing suites.";
    let rn_test_timeline = parse_timeline(rn_test_resume, "2026-12-27", false).unwrap();
    let g_rn_test = tenure_guard(
        Label::Contradicted,
        "5 years of experience with React",
        &rn_test_timeline,
        &TenureContext {
            resume: Some(rn_test_resume),
            required_skill_ids: None,
            denied: false,
        },
    );
    assert_eq!(g_rn_test.label, Label::Contradicted);
    assert!(g_rn_test.rule.is_none());

    // H-R2-9 (1): "non-prod" must NOT trigger production_scope_rescue
    assert!(!production_scope_rescue(
        "Production experience with Python",
        "Experience\nDeployed Python in non-prod.",
    ));
    assert!(!production_scope_rescue(
        "Production experience with Python",
        "Experience\nDeployed Python in pre-prod.",
    ));

    // H-R2-9 (2): "Python testing and Kafka in production" must NOT rescue 5yr production Python
    let mixed_prod_resume =
        "Experience\nBackend Engineer at Acme, Jan 2020 - Dec 2025\nPython testing and Kafka in production.";
    let mixed_timeline = parse_timeline(mixed_prod_resume, "2026-12-27", false).unwrap();
    let g_mixed = tenure_guard(
        Label::Contradicted,
        "5 years of production Python",
        &mixed_timeline,
        &TenureContext {
            resume: Some(mixed_prod_resume),
            required_skill_ids: None,
            denied: false,
        },
    );
    assert_eq!(g_mixed.label, Label::Contradicted);
    assert!(g_mixed.rule.is_none());

    // H-R2-9 (3): 6-year unrelated role followed by 2-year Python role with title above dates
    // must NOT attribute Python title to the 6-year unrelated role
    let adj_roles = [
        "Experience",
        "Marketing Manager at OldCorp",
        "Jan 2018 - Dec 2023",
        "Managed social campaigns and press releases.",
        "Python Engineer at NewCorp",
        "Jan 2024 - Dec 2025",
        "Built backend services in Python.",
    ]
    .join("\n");
    let adj_timeline = parse_timeline(&adj_roles, "2026-12-27", false).unwrap();
    let g_adj = tenure_guard(
        Label::Contradicted,
        "5 years of Python",
        &adj_timeline,
        &TenureContext {
            resume: Some(&adj_roles),
            required_skill_ids: None,
            denied: false,
        },
    );
    assert_eq!(g_adj.label, Label::Contradicted);
    assert!(g_adj.rule.is_none());

    // H-R2-10: All 4 Round 2 credential guard variations
    let r1 = credential_guard(
        Label::Supported,
        "Active TS clearance",
        "No active TS clearance.",
    );
    assert_eq!(r1.label, Label::Contradicted);

    let r2 = credential_guard(Label::Supported, "TS clearance required", "Nothing.");
    assert_eq!(r2.label, Label::NotEvidenced);

    let r3 = credential_guard(Label::Supported, "CISSP", "No CISSP.");
    assert_eq!(r3.label, Label::Contradicted);

    let r4 = credential_guard(
        Label::Supported,
        "CISSP and ability to obtain a Secret clearance",
        "Nothing.",
    );
    assert_eq!(r4.label, Label::NotEvidenced);

    // H-R2-5 / H-R3-3 / M-R4-2: 1,000 repeated tokens with 6 nested matching phrases of length 2..8
    // (strictly below 8-gram verbatim length!) triggers genuine CopyKind::Stuffing fast.
    let rep_resume = "a ".repeat(1_000);
    let nested_reqs: Vec<RequirementSpec> = (2..8)
        .map(|len| {
            let quote = vec!["a"; len].join(" ");
            RequirementSpec {
                req_id: format!("r{len}"),
                quote,
                char_start: 0,
                char_end: len * 2 - 1,
                necessity: Necessity::Required,
                sub_skills: Vec::new(),
            }
        })
        .collect();
    let start = Instant::now();
    let copy_res = audit_copy(&rep_resume, "Required: a a", &nested_reqs, &[]);
    assert!(
        copy_res
            .copied_spans
            .iter()
            .any(|c| c.kind == localats::CopyKind::Stuffing),
        "Expected genuine CopyKind::Stuffing detection across 6 nested matching phrases"
    );
    assert!(
        start.elapsed() < Duration::from_millis(250),
        "copy_guard took too long on 1,000 tokens x 6 nested phrases: {:?}",
        start.elapsed()
    );

    // M-R4-2: An oversized inadmissible left-hand hit (> 500 UTF-16 units) must NOT extend the stuffing span
    let gap = " ".repeat(600);
    let gap_resume = format!("w1 w2 w3 w4 w5{gap}w6");
    let gap_reqs: Vec<RequirementSpec> = [
        "w1 w2 w3 w4 w5 w6", // oversized across 600-space gap
        "w1 w2",
        "w2 w3",
        "w3 w4",
        "w4 w5",
        "w1 w2 w3",
        "w2 w3 w4",
    ]
    .iter()
    .enumerate()
    .map(|(idx, q)| RequirementSpec {
        req_id: format!("g{idx}"),
        quote: (*q).to_string(),
        char_start: 0,
        char_end: q.len(),
        necessity: Necessity::Required,
        sub_skills: Vec::new(),
    })
    .collect();
    let gap_copy = audit_copy(&gap_resume, "Required: w1 w2", &gap_reqs, &[]);
    assert_eq!(gap_copy.copied_spans.len(), 1);
    assert_eq!(gap_copy.copied_spans[0].kind, localats::CopyKind::Stuffing);
    assert!(
        !gap_copy.copied_spans[0].quote.contains("w6"),
        "Oversized hit must not extend stuffing span past gap: {:?}",
        gap_copy.copied_spans[0]
    );
    assert!((gap_copy.copied_ratio - (5.0 / 6.0)).abs() < 1e-6);

    // M-R3-4 / M-R4-3: Direct cancellation inside audit_copy_cancellable returns Cancelled
    let tok_cancel = localats::CancellationToken::new();
    tok_cancel.cancel();
    assert!(matches!(
        localats::guardrails::copy_guard::audit_copy_cancellable(
            &rep_resume,
            "Required: a a",
            &nested_reqs,
            &[],
            Some(&tok_cancel)
        ),
        Err(localats::LocalAtsError::Cancelled)
    ));

    // L-R2-1 / L-R3-1 / L-R4-1: Malformed and fractional duration fragments must NOT parse as integer years
    for frag in [
        ".5 years of Python",
        "1,005 years of Python",
        "1/2 years of Python",
        "1 / 2 years of Python",
        "1\u{2044}2 years of Python",
    ] {
        let g = tenure_guard(
            Label::Supported,
            frag,
            &rn_test_timeline,
            &TenureContext::default(),
        );
        assert!(
            g.duration.is_none(),
            "Fragment `{frag}` should not parse as a valid duration: {:?}",
            g.duration
        );
    }

    // L-R2-2: Deep 5,000-node implication graph must validate iteratively without stack overflow
    let deep: Vec<localats::structure::tech_skills::TechSkillDef> = (0..5_000)
        .map(|i| localats::structure::tech_skills::TechSkillDef {
            id: format!("skill:{i}"),
            canonical: format!("Skill {i}"),
            aliases: Vec::new(),
            case_sensitive_aliases: Vec::new(),
            implies: if i + 1 < 5_000 {
                vec![format!("skill:{}", i + 1)]
            } else {
                Vec::new()
            },
            block_parent_false_matches: Vec::new(),
            version_pattern: None,
        })
        .collect();
    let stats = localats::structure::tech_skills::validate_implication_graph(&deep).unwrap();
    assert_eq!(stats.skills, 5_000);
    assert_eq!(stats.edges, 4_999);
}

#[test]
fn regression_suite_03_guardrail_and_timeline_regressions() {
    // H-R3-6: Contraction base-form denial ("didn't use Python in production"), nonbreaking hyphen,
    // mixed testing/production clauses, and third-party clause scoping
    let didn_t_use =
        "Experience\nEngineer at Acme, Jan 2020 - Dec 2025\nI didn't use Python in production.";
    let sg_didnt = analyze_skill("Production experience with Python", didn_t_use);
    assert!(
        !sg_didnt.denials.is_empty(),
        "didn't use Python in production must produce an explicit denial"
    );
    assert!(!sg_didnt.production_affirmative);

    assert!(!production_scope_rescue(
        "Production experience with Python",
        "Experience\nUsed Python only for tests and ran Kafka in production.",
    ));
    assert!(!production_scope_rescue(
        "Production experience with Python",
        "Experience\nPython testing and Kafka in production.",
    ));
    assert!(!production_scope_rescue(
        "Production experience with Python",
        "Experience\nDeployed Python in non\u{2011}prod.",
    ));
    assert!(!production_scope_rescue(
        "Production experience with Kafka",
        "Experience\nAnother team ran Python in staging and Kafka in production.",
    ));
    // Positive control: shared production scope across skills in one verb phrase still works
    assert!(production_scope_rescue(
        "Production experience with Python",
        "Experience\nBuilt Python and Go services in production.",
    ));

    // H-R3-7 (1): Volunteer with "at" must stay excluded as NonWork (career_years == 0)
    let vol_resume = "Volunteer at Acme | Jan 2020 - Dec 2025\nBuilt Python tools.";
    let vol_tl = parse_timeline(vol_resume, "2026-12-27", false).unwrap();
    assert_eq!(vol_tl.career_years, 0.0);
    assert!(vol_tl
        .excluded_intervals
        .iter()
        .any(|e| e.reason == ExclusionReason::NonWork));

    // H-R3-7 (2): Same-line adjacent roles must NOT cross-contaminate titles, and skill-specific
    // dated tenure shortfall caps Supported -> Partial
    let same_line_roles =
        "Marketing Manager at OldCorp (Jan 2018 - Dec 2023); Python Engineer at NewCorp (Jan 2024 - Dec 2025)";
    let sl_tl = parse_timeline(same_line_roles, "2026-12-27", false).unwrap();
    let g_sl_rescue = tenure_guard(
        Label::Contradicted,
        "5 years of Python",
        &sl_tl,
        &TenureContext {
            resume: Some(same_line_roles),
            required_skill_ids: None,
            denied: false,
        },
    );
    assert_eq!(g_sl_rescue.label, Label::Contradicted);
    assert!(g_sl_rescue.rule.is_none());

    let g_sl_cap = tenure_guard(
        Label::Supported,
        "5 years of Python",
        &sl_tl,
        &TenureContext {
            resume: Some(same_line_roles),
            required_skill_ids: None,
            denied: false,
        },
    );
    assert_eq!(g_sl_cap.label, Label::Partial);
    assert_eq!(g_sl_cap.rule.as_deref(), Some("skill_tenure_shortfall"));

    // H-R3-8: Security+ denial, TS/SCI without trailing "clearance", "obtain and maintain",
    // and comma-separated per-credential status ("CISSP (active), PMP (expired)")
    let sec_plus = credential_guard(
        Label::Supported,
        "Security+",
        "Certifications\nNo Security+.",
    );
    assert_eq!(sec_plus.label, Label::Contradicted);

    let ts_sci = credential_guard(
        Label::Supported,
        "Active TS/SCI clearance",
        "No active TS/SCI.",
    );
    assert_eq!(ts_sci.label, Label::Contradicted);

    let obtain_maint = credential_guard(
        Label::Supported,
        "Ability to obtain and maintain a Secret clearance",
        "U.S. citizen.",
    );
    assert_eq!(obtain_maint.label, Label::Supported);

    let cissp_ok = credential_guard(
        Label::Supported,
        "CISSP",
        "Certifications: CISSP (active), PMP (expired)",
    );
    assert_eq!(cissp_ok.label, Label::Supported);

    let pmp_exp = credential_guard(
        Label::Supported,
        "PMP",
        "Certifications: CISSP (active), PMP (expired)",
    );
    assert_eq!(pmp_exp.label, Label::Contradicted);
}

#[test]
fn regression_suite_04_guardrail_timeline_and_batch_regressions() {
    // H-R4-5: Ordinary-language production denials, mixed scopes, shared negation, and `or more`
    assert!(!analyze_skill(
        "Production experience with Python",
        "Experience\nI didn't work with Python in production.",
    )
    .denials
    .is_empty());
    assert!(!analyze_skill(
        "Production experience with Python",
        "Experience\nNever ran Python in production.",
    )
    .denials
    .is_empty());
    assert!(!production_scope_rescue(
        "Production experience with Python",
        "Experience\nUsed Python for tests and Kafka in production.",
    ));
    let shared_neg = analyze_skill(
        "Production experience with Kafka",
        "Experience\nNever used Python in staging and Kafka in production.",
    );
    assert!(!shared_neg.denials.is_empty());
    assert!(!shared_neg.production_affirmative);
    let or_more_denial = analyze_skill(
        "5 or more years of production Python",
        "Experience\nNever used Python in production.",
    );
    assert!(
        !or_more_denial.denials.is_empty(),
        "`5 or more years` must not trigger alternative-skill denial suppression"
    );

    // H-R4-6: Date-first same-line roles must not bleed into next role; Volunteering section excluded
    let date_first_same_line =
        "Jan 2018 - Dec 2019: Python Engineer at OldCorp; Jan 2020 - Dec 2025: Marketing Manager at NewCorp";
    let df_tl = parse_timeline(date_first_same_line, "2026-12-27", false).unwrap();
    let g_df = tenure_guard(
        Label::Contradicted,
        "5 years of Python",
        &df_tl,
        &TenureContext {
            resume: Some(date_first_same_line),
            required_skill_ids: None,
            denied: false,
        },
    );
    assert_eq!(g_df.label, Label::Contradicted);
    assert!(g_df.rule.is_none());

    let vol_section =
        "Volunteering\nPython Engineer at Acme, Jan 2020 - Dec 2025\nBuilt Python tools.";
    let vs_tl = parse_timeline(vol_section, "2026-12-27", false).unwrap();
    assert_eq!(vs_tl.career_years, 0.0);
    assert!(vs_tl
        .excluded_intervals
        .iter()
        .any(|e| e.reason == ExclusionReason::NonWork));

    // M-R4-7: Alternative-skill tenure requirement ("5 years of experience with Python or Rust")
    // with 3yr Python + 3yr Rust = 6yr combined MUST remain Supported
    let alt_skills_cv = [
        "Experience",
        "Backend Engineer at Alpha, Jan 2020 - Dec 2022",
        "Built services in Python.",
        "Systems Engineer at Beta, Jan 2023 - Dec 2025",
        "Built services in Rust.",
    ]
    .join("\n");
    let alt_tl = parse_timeline(&alt_skills_cv, "2026-12-27", false).unwrap();
    let g_alt = tenure_guard(
        Label::Supported,
        "5 years of experience with Python or Rust",
        &alt_tl,
        &TenureContext {
            resume: Some(&alt_skills_cv),
            required_skill_ids: None,
            denied: false,
        },
    );
    assert_eq!(g_alt.label, Label::Supported);
    assert!(g_alt.rule.is_none());

    // H-R4-7: All 6 Round 4 credential cases
    assert_eq!(
        credential_guard(Label::Supported, "Active TS clearance", "No active TS.").label,
        Label::Contradicted
    );
    assert_eq!(
        credential_guard(
            Label::Supported,
            "Active Secret clearance",
            "No active Secret."
        )
        .label,
        Label::Contradicted
    );
    assert_eq!(
        credential_guard(
            Label::Supported,
            "Active TS/SCI clearance",
            "TS/SCI clearance denied."
        )
        .label,
        Label::Contradicted
    );
    assert_eq!(
        credential_guard(Label::Supported, "Security+", "No CompTIA Security+.").label,
        Label::Contradicted
    );
    assert_eq!(
        credential_guard(
            Label::Supported,
            "Active Secret clearance",
            "Active Secret clearance (TS/SCI pending)."
        )
        .label,
        Label::Supported
    );
    assert_eq!(
        credential_guard(
            Label::Supported,
            "Active TS/SCI clearance",
            "Active Secret clearance (TS/SCI pending)."
        )
        .label,
        Label::Partial
    );
    for cert in ["CISSP", "PMP", "CISM"] {
        assert_eq!(
            credential_guard(Label::Supported, cert, "I don't hold CISSP, PMP, or CISM.").label,
            Label::Contradicted,
            "Shared denial must cover `{cert}`"
        );
    }

    // L-R4-2 & Round 5 LOW 1: plan_job_batches_bounded(..., Some(0)) rejects non-empty and returns empty for empty
    let one_tok = vec![Token::new(1, 0, 4)];
    assert!(matches!(
        localats::pipeline::plan_job_batches_bounded("Rust", &one_tok, 10, Some(0)),
        Err(localats::LocalAtsError::LimitExceeded(_))
    ));
    assert!(
        localats::pipeline::plan_job_batches_bounded("", &[], 100, Some(0))
            .unwrap()
            .is_empty()
    );
}

#[test]
fn regression_suite_05_guardrail_timeline_and_copy_regressions() {
    use std::time::{Duration, Instant};

    // H-R5-2: Shared production denial must NOT be rescued by tenure_guard even with alternative skill
    let shared_denial_cv =
        "Experience\nEngineer at Acme, Jan 2020 - Dec 2025\nNever used Python in staging and Kafka in production.";
    let sd_tl = parse_timeline(shared_denial_cv, "2026-12-27", false).unwrap();
    let g_sd = tenure_guard(
        Label::Contradicted,
        "5 years of production experience with Kafka or Rust",
        &sd_tl,
        &TenureContext {
            resume: Some(shared_denial_cv),
            required_skill_ids: None,
            denied: false,
        },
    );
    assert_eq!(g_sd.label, Label::Contradicted);
    assert!(g_sd.rule.is_none());

    // H-R5-3: Trailing "never in production", "have never run", and independent comma-predicate reset
    let sg_dev_never_prod = analyze_skill(
        "Production experience with Python",
        "Experience\nUsed Python in development, never in production.",
    );
    assert!(!sg_dev_never_prod.denials.is_empty());
    assert!(!sg_dev_never_prod.production_affirmative);

    let sg_never_run = analyze_skill(
        "Production experience with Python",
        "Experience\nI have never run Python in production.",
    );
    assert!(!sg_never_run.denials.is_empty());
    assert!(!sg_never_run.production_affirmative);

    let sg_indep_pred = analyze_skill(
        "Production experience with Kafka",
        "Experience\nNever used Python in staging, deployed Kafka in production.",
    );
    assert!(sg_indep_pred.denials.is_empty());
    assert!(sg_indep_pred.production_affirmative);

    // H-R5-4: Period-separated date-first roles, "Volunteer Experience" heading, and Volunteering section cutoff
    let period_roles =
        "Jan 2018 - Dec 2019: Python Engineer at OldCorp. Jan 2020 - Dec 2025: Marketing Manager at NewCorp.";
    let pr_tl = parse_timeline(period_roles, "2026-12-27", false).unwrap();
    let g_pr = tenure_guard(
        Label::Supported,
        "5 years of Python",
        &pr_tl,
        &TenureContext {
            resume: Some(period_roles),
            required_skill_ids: None,
            denied: false,
        },
    );
    assert_eq!(g_pr.label, Label::Partial);
    assert_eq!(g_pr.rule.as_deref(), Some("skill_tenure_shortfall"));

    let vol_exp =
        "Volunteer Experience\nPython Engineer at Acme, Jan 2020 - Dec 2025\nBuilt Python tools.";
    let ve_tl = parse_timeline(vol_exp, "2026-12-27", false).unwrap();
    assert_eq!(ve_tl.career_years, 0.0);

    let mkt_then_vol = [
        "Experience",
        "Marketing Manager at OldCorp, Jan 2020 - Dec 2025",
        "Managed campaigns.",
        "Volunteering",
        "- Built Python charity website.",
    ]
    .join("\n");
    let mv_tl = parse_timeline(&mkt_then_vol, "2026-12-27", false).unwrap();
    let g_mv = tenure_guard(
        Label::Contradicted,
        "5 years of Python",
        &mv_tl,
        &TenureContext {
            resume: Some(&mkt_then_vol),
            required_skill_ids: None,
            denied: false,
        },
    );
    assert_eq!(g_mv.label, Label::Contradicted);
    assert!(g_mv.rule.is_none());

    // H-R5-5: Twelve or more years & compound "Python and either Rust or Go" must NOT rescue from Python-only
    let py_only_12 =
        "Experience\nSenior Engineer at Acme, Jan 2013 - Dec 2025\nBuilt Python backend services.";
    let py_tl = parse_timeline(py_only_12, "2026-12-27", false).unwrap();
    for req in [
        "Twelve or more years of experience with Python and Rust",
        "5 years of experience with Python and either Rust or Go",
    ] {
        let g = tenure_guard(
            Label::Contradicted,
            req,
            &py_tl,
            &TenureContext {
                resume: Some(py_only_12),
                required_skill_ids: None,
                denied: false,
            },
        );
        assert_eq!(
            g.label,
            Label::Contradicted,
            "Python-only role must not rescue `{req}`"
        );
    }

    // H-R5-6: Order-independent credential status, bulleted shared denial, and polygraph isolation
    for cert in ["CISSP", "PMP", "CISM"] {
        assert_eq!(
            credential_guard(
                Label::Supported,
                cert,
                "- I don’t hold CISSP, PMP, or CISM."
            )
            .label,
            Label::Contradicted
        );
    }
    assert_eq!(
        credential_guard(Label::Supported, "CISSP", "CISSP (active). PMP (expired).").label,
        Label::Supported
    );
    assert_eq!(
        credential_guard(Label::Supported, "PMP", "CISSP (active). PMP (expired).").label,
        Label::Contradicted
    );
    assert_eq!(
        credential_guard(
            Label::Supported,
            "Active Secret clearance",
            "Active Secret clearance. TS/SCI clearance (expired 2023)."
        )
        .label,
        Label::Supported
    );
    assert_eq!(
        credential_guard(
            Label::Supported,
            "Active Secret clearance",
            "TS/SCI clearance (expired 2023). Active Secret clearance."
        )
        .label,
        Label::Supported
    );
    assert_ne!(
        credential_guard(
            Label::Supported,
            "Active TS/SCI with Full Scope Polygraph",
            "TS/SCI with full-scope polygraph (expired 2022). Active TS/SCI clearance."
        )
        .label,
        Label::Supported
    );

    // M-R5-3: Long preceding non-role line + 1,000 dated entries on one line completes fast (linear)
    let long_prev = "summary word ".repeat(500);
    let dense_line = "Analyst at Acme (2020-2021); ".repeat(1_000);
    let perf_cv = format!("{long_prev}\n{dense_line}");
    let t0 = Instant::now();
    let _ = parse_timeline(&perf_cv, "2026-12-27", false).unwrap();
    assert!(
        t0.elapsed() < Duration::from_secs(2),
        "parse_timeline took too long with long preceding line: {:?}",
        t0.elapsed()
    );
}

#[test]
fn regression_suite_06_guardrail_timeline_and_copy_regressions() {
    // H-R6-2: Shared predicate denial recognition between skill_guard and tenure_guard
    // ("never written" in production must NOT rescue "5 years of production experience with Python or Rust")
    let denied_alt_cv =
        "Experience\nEngineer at Acme, Jan 2020 - Dec 2025\nI have never written Python in production.";
    let denied_alt_tl = parse_timeline(denied_alt_cv, "2026-12-28", false).unwrap();
    let denied_alt_req = "5 years of production experience with Python or Rust";
    let denied_alt_skill = analyze_skill(denied_alt_req, denied_alt_cv);
    let denied_alt_ids: Vec<String> = denied_alt_skill
        .sub_skills
        .iter()
        .map(|s| s.id.clone())
        .collect();
    let denied_alt_ten = tenure_guard(
        Label::Contradicted,
        denied_alt_req,
        &denied_alt_tl,
        &TenureContext {
            resume: Some(denied_alt_cv),
            required_skill_ids: Some(&denied_alt_ids),
            denied: !denied_alt_skill.denials.is_empty(),
        },
    );
    assert_eq!(denied_alt_ten.label, Label::Contradicted);

    // H-R6-3: "not in production" contradicts production Python; "never in production" keeps
    // affirmative general Python experience intact for generic requirements.
    let not_prod_cv =
        "Experience\nEngineer at Acme, Jan 2020 - Dec 2025\nUsed Python in development, not in production.";
    let not_prod_prod = analyze_skill("Production experience with Python", not_prod_cv);
    assert!(!not_prod_prod.denials.is_empty());
    assert!(!not_prod_prod.production_affirmative);

    let never_prod_cv =
        "Experience\nEngineer at Acme, Jan 2020 - Dec 2025\nUsed Python in development, never in production.";
    let never_prod_generic = analyze_skill("Experience with Python", never_prod_cv);
    assert!(
        never_prod_generic.denials.is_empty(),
        "Production-only denial must not contradict generic Python experience"
    );
    assert!(never_prod_generic
        .sub_skills
        .iter()
        .any(|s| s.id == "lang:python" && s.present_in_work));
    let never_prod_prod = analyze_skill("Production experience with Python", never_prod_cv);
    assert!(!never_prod_prod.denials.is_empty());
    assert!(!never_prod_prod.production_affirmative);

    // H-R6-4: Direct & implied production rescue MUST enforce CNF required_skill_groups
    let alt_prod_cv =
        "Experience\nEngineer at Acme, Jan 2020 - Dec 2025\nDeployed Python in production.";
    let alt_prod = analyze_skill(
        "Production experience with Python and either Rust or Go",
        alt_prod_cv,
    );
    assert!(!alt_prod.production_affirmative);
    assert!(alt_prod.implied_work_rescue.is_empty());

    // H-R6-5: Volunteer-only experience excluded from work skills AND caps duration requirement
    let vol_only_cv =
        "Volunteer Experience\nPython Engineer at Acme, Jan 2020 - Dec 2025\nBuilt Python tools.";
    let vol_only_tl = parse_timeline(vol_only_cv, "2026-12-28", false).unwrap();
    assert_eq!(vol_only_tl.career_years, 0.0);
    assert!(!vol_only_tl.excluded_intervals.is_empty());
    let vol_skill = analyze_skill("5 years of experience with Python", vol_only_cv);
    assert!(
        vol_skill.sub_skills.iter().all(|s| !s.present_in_work),
        "Volunteer-only Python must not count as present_in_work"
    );
    let vol_ten = tenure_guard(
        Label::Supported,
        "5 years of experience with Python",
        &vol_only_tl,
        &TenureContext {
            resume: Some(vol_only_cv),
            required_skill_ids: None,
            denied: false,
        },
    );
    assert_eq!(vol_ten.label, Label::Partial);
    assert_eq!(vol_ten.rule.as_deref(), Some("tenure_non_work_only"));

    // Undated resume with zero excluded intervals must remain distinct from excluded non-work
    let undated_cv = "Experience\nSenior Python Engineer\nBuilt Python backend systems.";
    let undated_tl = parse_timeline(undated_cv, "2026-12-28", false).unwrap();
    assert!(undated_tl.excluded_intervals.is_empty());
    let undated_ten = tenure_guard(
        Label::Supported,
        "5 years of experience with Python",
        &undated_tl,
        &TenureContext {
            resume: Some(undated_cv),
            required_skill_ids: None,
            denied: false,
        },
    );
    assert_eq!(undated_ten.label, Label::Supported);

    // H-R6-6: Square bullet `▪`, "Volunteer Service", and markdown "## Volunteering" cut role blocks
    let bullet_cv = "Jan 2018 - Dec 2019: Python Engineer at OldCorp ▪ Jan 2020 - Dec 2025: Marketing Manager at NewCorp.";
    let bullet_tl = parse_timeline(bullet_cv, "2026-12-28", false).unwrap();
    let bullet_ten = tenure_guard(
        Label::Supported,
        "5 years of Python",
        &bullet_tl,
        &TenureContext {
            resume: Some(bullet_cv),
            required_skill_ids: None,
            denied: false,
        },
    );
    assert_eq!(bullet_ten.label, Label::Partial);
    assert_eq!(bullet_ten.rule.as_deref(), Some("skill_tenure_shortfall"));

    for heading in ["Volunteer Service", "## Volunteering"] {
        let vol_cut_cv = format!(
            "Experience\nMarketing Manager at Acme, Jan 2020 - Dec 2025\nManaged brand campaigns.\n{heading}\n- Built Python charity website."
        );
        let vol_cut_tl = parse_timeline(&vol_cut_cv, "2026-12-28", false).unwrap();
        let vol_cut_ten = tenure_guard(
            Label::Contradicted,
            "5 years of experience with Python",
            &vol_cut_tl,
            &TenureContext {
                resume: Some(&vol_cut_cv),
                required_skill_ids: None,
                denied: false,
            },
        );
        assert_eq!(
            vol_cut_ten.label,
            Label::Contradicted,
            "Section heading `{heading}` must terminate preceding role block"
        );
    }

    // M-R6-1: Independent affirmative predicate reconciliation flag
    let indep_cv = "Experience\nEngineer at Acme, Jan 2020 - Dec 2025\nNever used Python in staging, deployed Kafka in production.";
    let indep_skill = analyze_skill("Production experience with Kafka", indep_cv);
    assert!(indep_skill.denials.is_empty());
    assert!(indep_skill.production_affirmative);
    assert!(indep_skill.independent_affirmative_reconcile);

    // M-R6-2: Comma-separated clearance clauses, "have no" shared denial, and absent polygraph
    assert_eq!(
        credential_guard(
            Label::Supported,
            "Active Secret clearance",
            "Active Secret clearance, TS/SCI pending."
        )
        .label,
        Label::Supported
    );
    assert_eq!(
        credential_guard(
            Label::Supported,
            "Active TS/SCI clearance",
            "Active Secret clearance, TS/SCI pending."
        )
        .label,
        Label::Partial
    );
    for cert in ["CISSP", "PMP", "CISM"] {
        assert_eq!(
            credential_guard(Label::Supported, cert, "I have no CISSP, PMP, or CISM.").label,
            Label::Contradicted
        );
    }
    let no_poly = credential_guard(
        Label::Supported,
        "Active TS/SCI with Full Scope Polygraph",
        "Active TS/SCI clearance without a full scope polygraph.",
    );
    assert_eq!(no_poly.label, Label::Contradicted);
    assert_eq!(no_poly.rule.as_deref(), Some("clearance_polygraph_denied"));
    assert_eq!(
        credential_guard(
            Label::Supported,
            "Active TS/SCI clearance",
            "Active TS/SCI clearance without a full scope polygraph."
        )
        .label,
        Label::Supported
    );

    // M-R6-3: Span-first CNF skill grouping preserves C++ and CI/CD punctuation
    let cpp_groups = localats::guardrails::skill_guard::required_skill_groups("C++ or Rust");
    assert_eq!(cpp_groups.len(), 1);
    assert!(cpp_groups[0].contains(&"lang:cpp".to_string()));
    assert!(cpp_groups[0].contains(&"lang:rust".to_string()));

    let cicd_groups = localats::guardrails::skill_guard::required_skill_groups(
        "5 years of experience with Python in CI/CD",
    );
    assert_eq!(
        cicd_groups.len(),
        2,
        "Slash inside CI/CD must not merge Python and CI/CD into an OR group"
    );
    let py_only_cv =
        "Experience\nEngineer at Acme, Jan 2020 - Dec 2025\nBuilt Python backend services.";
    let py_only_tl = parse_timeline(py_only_cv, "2026-12-28", false).unwrap();
    let cicd_ten = tenure_guard(
        Label::Contradicted,
        "5 years of experience with Python in CI/CD",
        &py_only_tl,
        &TenureContext {
            resume: Some(py_only_cv),
            required_skill_ids: None,
            denied: false,
        },
    );
    assert_eq!(cicd_ten.label, Label::Contradicted);

    // M-R5-1 / L-R6-1: Copy guard fails closed with LimitExceeded above 500,000 hits
    let huge_cv = "a ".repeat(84_000);
    let mut cap_specs = Vec::new();
    let mut cap_findings = Vec::new();
    let mut job_lines = vec!["Required".to_string()];
    for len in 2..=8 {
        let phrase = vec!["a"; len].join(" ");
        job_lines.push(format!("- {phrase}"));
        cap_specs.push(RequirementSpec {
            req_id: format!("r{len}"),
            quote: phrase,
            char_start: 0,
            char_end: len * 2 - 1,
            necessity: Necessity::Required,
            sub_skills: Vec::new(),
        });
    }
    let huge_jd = job_lines.join("\n");
    let empty_spans: Vec<EvidenceSpan> = Vec::new();
    for spec in &cap_specs {
        cap_findings.push(CopyFindingInput {
            req_id: &spec.req_id,
            label: Label::Supported,
            evidence_spans: &empty_spans,
        });
    }
    let bounded_err = localats::guardrails::copy_guard::audit_copy_cancellable(
        &huge_cv,
        &huge_jd,
        &cap_specs,
        &cap_findings,
        None,
    );
    assert!(
        matches!(bounded_err, Err(localats::LocalAtsError::LimitExceeded(_))),
        "Bounded copy guard must fail closed with LimitExceeded above 500,000 hits"
    );
}

#[test]
fn regression_suite_07_guardrail_date_jd_and_credential_regressions() {
    // H-R7-1: "never had any", "never actually used", and trailing pronoun "never used/deployed it in/to production"
    for sentence in [
        "I have never had any production experience with Python.",
        "I have never actually used Python in production.",
    ] {
        let cv = format!("Experience\nEngineer at Acme, Jan 2020 - Dec 2025\n{sentence}");
        let tl = parse_timeline(&cv, "2026-12-28", false).unwrap();
        let req = "5 years of production experience with Python or Rust";
        let sk = analyze_skill(req, &cv);
        let ids: Vec<String> = sk.sub_skills.iter().map(|s| s.id.clone()).collect();
        let ten = tenure_guard(
            Label::Contradicted,
            req,
            &tl,
            &TenureContext {
                resume: Some(&cv),
                required_skill_ids: Some(&ids),
                denied: !sk.denials.is_empty(),
            },
        );
        assert_eq!(
            ten.label,
            Label::Contradicted,
            "Denial sentence must not rescue tenure: {sentence}"
        );
    }

    for sentence in [
        "Used Python in development only, never used it in production.",
        "Used Python in development only, never deployed it to production.",
    ] {
        let cv = format!("Experience\nEngineer at Acme, Jan 2020 - Dec 2025\n{sentence}");
        let prod_sk = analyze_skill("Production experience with Python", &cv);
        assert!(
            !prod_sk.denials.is_empty(),
            "Trailing pronoun prod denial must contradict production req: {sentence}"
        );
        assert!(!prod_sk.production_affirmative);

        let gen_sk = analyze_skill("Experience with Python", &cv);
        assert!(
            gen_sk.denials.is_empty(),
            "Trailing pronoun prod denial must NOT contradict generic req: {sentence}"
        );
    }

    // H-R7-2: Explicit sandbox/staging/coursework overrides weak "enterprise" or "customer" cues
    let ent_sandbox =
        "Experience\nEngineer at Acme, Jan 2020 - Dec 2025\nPython coursework in an enterprise sandbox.";
    let ent_sk = analyze_skill("Production experience with Python", ent_sandbox);
    assert!(!ent_sk.production_affirmative);
    assert!(ent_sk.rules.iter().any(|r| r == "non_production_scope_cap"));

    let cust_staging = "Experience\nEngineer at Acme, Jan 2020 - Dec 2025\nBuilt a Python prototype for a customer in staging only.";
    let cust_sk = analyze_skill("Production experience with Python", cust_staging);
    assert!(!cust_sk.production_affirmative);
    assert!(cust_sk
        .rules
        .iter()
        .any(|r| r == "non_production_scope_cap"));

    // H-R7-3: ISO YYYY-MM-DD date ranges parse as 13 inclusive months (not 6 years!) and invalid standalone dates are rejected
    let iso_cv = "Experience\nPython Developer at Acme 2020-01-25 - 2021-01-25";
    let iso_tl = parse_timeline(iso_cv, "2026-12-28", false).unwrap();
    assert_eq!(iso_tl.intervals.len(), 1);
    assert!(
        (iso_tl.career_years - (13.0 / 12.0)).abs() < 1e-6,
        "2020-01-25 - 2021-01-25 must be 13 inclusive months, got {}",
        iso_tl.career_years
    );
    let bad_iso_tl = parse_timeline(
        "Experience\nPython Developer at Acme 2020-02-30",
        "2026-12-28",
        false,
    )
    .unwrap();
    assert!(
        bad_iso_tl.intervals.is_empty(),
        "Invalid standalone ISO date must not turn day 30 into end year 2030"
    );

    // H-R7-4: Paid marketing role + Volunteer Python role must NOT satisfy 5 years of Python
    let plusvol_cv = "Experience\nMarketing Manager at Acme, Jan 2020 - Dec 2025\nVolunteer Experience\nPython Engineer at Club, Jan 2020 - Dec 2025\nBuilt Python tools.";
    let plusvol_tl = parse_timeline(plusvol_cv, "2026-12-28", false).unwrap();
    assert!(plusvol_tl.career_years >= 5.0);
    assert_eq!(plusvol_tl.excluded_intervals.len(), 1);
    let plusvol_ten = tenure_guard(
        Label::Supported,
        "5 years of experience with Python",
        &plusvol_tl,
        &TenureContext {
            resume: Some(plusvol_cv),
            required_skill_ids: None,
            denied: false,
        },
    );
    assert_eq!(plusvol_ten.label, Label::Partial);
    assert_eq!(
        plusvol_ten.rule.as_deref(),
        Some("skill_tenure_non_work_only")
    );

    // H-R7-5: Plural "Extracurriculars" and inline "Volunteering:" heading agree across timeline, skill, and tenure
    let ex_cv = "Extracurriculars\nPython Developer at Club 2018-2023";
    let ex_tl = parse_timeline(ex_cv, "2026-12-28", false).unwrap();
    assert_eq!(ex_tl.career_years, 0.0);
    assert_eq!(ex_tl.excluded_intervals.len(), 1);
    let inline_vol_cv = "Experience\nMarketing Manager at Acme, Jan 2020 - Dec 2025\nVolunteering: Built Python services for a charity.";
    let inline_vol_tl = parse_timeline(inline_vol_cv, "2026-12-28", false).unwrap();
    let inline_vol_ten = tenure_guard(
        Label::Contradicted,
        "5 years of experience with Python",
        &inline_vol_tl,
        &TenureContext {
            resume: Some(inline_vol_cv),
            required_skill_ids: None,
            denied: false,
        },
    );
    assert_eq!(inline_vol_ten.label, Label::Contradicted);

    // H-R7-6: "using either" / "with either" creates a separate mandatory group before the disjunction
    let pref_groups = localats::guardrails::skill_guard::required_skill_groups(
        "Production experience with Python using either AWS or Azure",
    );
    assert_eq!(pref_groups.len(), 2);
    assert_eq!(pref_groups[0], vec!["lang:python".to_string()]);
    assert!(pref_groups[1].contains(&"cloud:aws".to_string()));
    assert!(pref_groups[1].contains(&"cloud:azure".to_string()));
    let aws_only_sk = analyze_skill(
        "Production experience with Python using either AWS or Azure",
        "Experience\nEngineer at Acme, Jan 2020 - Dec 2025\nDeployed AWS in production.",
    );
    assert!(!aws_only_sk.production_affirmative);
    assert!(aws_only_sk.missing_mandatory_skill_group);

    // H-R7-7: Alternative durations stay ONE requirement row & evaluate best branch;
    // "Bachelor's degree and 5 years with Python or Rust" is NOT a degree alternative!
    let du_jd = "Software Engineer\nRequired\n- 3 years of Python or 5 years of Rust";
    let du_reqs = localats::structure::jd_resolver::resolve_requirements(du_jd, &[]);
    assert_eq!(
        du_reqs.len(),
        1,
        "Disjunctive duration requirement must remain a single requirement row"
    );
    let py6_cv = "Experience\nPython Engineer at Acme, Jan 2020 - Dec 2025\nDeveloped and deployed Python software for six years.";
    let py6_tl = parse_timeline(py6_cv, "2026-12-28", false).unwrap();
    let du_ten = tenure_guard(
        Label::Supported,
        "3 years of Python or 5 years of Rust",
        &py6_tl,
        &TenureContext {
            resume: Some(py6_cv),
            required_skill_ids: None,
            denied: false,
        },
    );
    assert_eq!(du_ten.label, Label::Supported);
    assert!(
        !localats::guardrails::tenure_guard::alternative(
            "Bachelor's degree and 5 years of experience with Python or Rust"
        ),
        "Skill-level `or` must not waive duration requirement as a degree alternative"
    );
    assert!(localats::guardrails::tenure_guard::alternative(
        "Bachelor's degree or 5 years of experience with Python"
    ));

    // H-R7-8 & M-R7-4: Credential equivalence scoped per clause, list-level OR, best OR alternative, Partial denial
    assert_eq!(
        credential_guard(
            Label::Supported,
            "PMP and either CISSP or equivalent",
            "Active CISSP."
        )
        .label,
        Label::NotEvidenced
    );
    assert_eq!(
        credential_guard(Label::Supported, "CISSP, CISM, or CISA", "Active CISA.").label,
        Label::Supported
    );
    assert_eq!(
        credential_guard(
            Label::Supported,
            "CISSP or CISM",
            "CISSP expired, CISM in progress."
        )
        .label,
        Label::Partial
    );
    assert_eq!(
        credential_guard(
            Label::Partial,
            "Active TS/SCI with Full Scope Polygraph",
            "Active TS/SCI clearance without a full scope polygraph."
        )
        .label,
        Label::Contradicted
    );

    // M-R7-2: "No production outages while maintaining Python services." must NOT deny Python
    let outages_cv = "Experience\nEngineer at Acme, Jan 2020 - Dec 2025\nNo production outages while maintaining Python services.";
    let outages_prod = analyze_skill("Production experience with Python", outages_cv);
    assert!(outages_prod.denials.is_empty());
    let outages_gen = analyze_skill("Experience with Python", outages_cv);
    assert!(outages_gen.denials.is_empty());

    // M-R7-3: Major version mismatch on one OR branch must NOT cap when another OR branch satisfies version
    let ver_cv = "Experience\nEngineer at Acme, Jan 2020 - Dec 2025\nBuilt Python 3 and Java 8 services in production.";
    let ver_sk = analyze_skill("Production experience with Python 3 or Java 17", ver_cv);
    assert!(
        !ver_sk
            .rules
            .iter()
            .any(|r| r.starts_with("major_version_mismatch:")),
        "Satisfied Python 3 OR branch must not emit major_version_mismatch: {:?}",
        ver_sk.rules
    );
}

#[test]
fn regression_suite_08_guardrail_date_version_and_credential_regressions() {
    // H-R8-1: Shared denial modifiers and predicates across all grammatical forms
    let denied_req = "5 years of production experience with Python or Rust";
    for sentence in [
        "I have not formally used Python in production.",
        "I haven't professionally used Python in production.",
        "I haven't gained any production experience with Python.",
        "I haven't acquired any production experience with Python.",
        "I have never done any production work with Python.",
    ] {
        let cv = format!("Experience\nEngineer at Acme, Jan 2020 - Dec 2025\n{sentence}");
        let tl = parse_timeline(&cv, "2026-12-28", false).unwrap();
        let sk = analyze_skill(denied_req, &cv);
        let ids: Vec<String> = sk.sub_skills.iter().map(|s| s.id.clone()).collect();
        let ten = tenure_guard(
            Label::Contradicted,
            denied_req,
            &tl,
            &TenureContext {
                resume: Some(&cv),
                required_skill_ids: Some(&ids),
                denied: !sk.denials.is_empty(),
            },
        );
        assert_eq!(
            ten.label,
            Label::Contradicted,
            "H-R8-1: Denial form must not rescue tenure: {sentence}"
        );
    }

    // H-R8-2: Valid standalone ISO calendar date must NOT emit `invalid_date_range` or disable tenure enforcement
    let iso_standalone_cv =
        "Experience\nPython Developer at Acme 2020-01-25 - 2021-01-25\nLast updated 2025-12-21";
    let iso_tl = parse_timeline(iso_standalone_cv, "2026-12-28", false).unwrap();
    assert_eq!(iso_tl.confidence, localats::TimelineConfidence::Complete);
    assert!(iso_tl.diagnostics.is_empty());
    let iso_ten = tenure_guard(
        Label::Supported,
        "5 years of experience with Python",
        &iso_tl,
        &TenureContext {
            resume: Some(iso_standalone_cv),
            required_skill_ids: None,
            denied: false,
        },
    );
    assert_eq!(iso_ten.label, Label::Partial);

    // H-R8-3: Disjunctive duration resolves neural Partial -> Supported on satisfied branch (both orders!)
    let py6_cv = "Experience\nPython Engineer at Acme, Jan 2020 - Dec 2025\nDeveloped and deployed Python software for six years.";
    let py6_tl = parse_timeline(py6_cv, "2026-12-28", false).unwrap();
    for req in [
        "3 years of Python or 5 years of Rust",
        "3 years of Python, or 5 years of Rust",
    ] {
        let res = tenure_guard(
            Label::Partial,
            req,
            &py6_tl,
            &TenureContext {
                resume: Some(py6_cv),
                required_skill_ids: None,
                denied: false,
            },
        );
        assert_eq!(
            res.label,
            Label::Supported,
            "Expected Supported for `{req}`"
        );
        assert_eq!(res.duration.unwrap().required, 3.0);
    }
    let rust6_cv = "Experience\nRust Engineer at Acme, Jan 2020 - Dec 2025\nBuilt Rust services for six years.";
    let rust6_tl = parse_timeline(rust6_cv, "2026-12-28", false).unwrap();
    let rust_res = tenure_guard(
        Label::Partial,
        "3 years of Python or 5 years of Rust",
        &rust6_tl,
        &TenureContext {
            resume: Some(rust6_cv),
            required_skill_ids: None,
            denied: false,
        },
    );
    assert_eq!(rust_res.label, Label::Supported);
    assert_eq!(rust_res.duration.unwrap().required, 5.0);

    // H-R8-4: Reversed "only in staging" & per-group non_production_scope_cap
    for sentence in [
        "Used Python only in staging.",
        "Built Python tools for a customer only in staging.",
    ] {
        let cv = format!("Experience\nEngineer at Acme, Jan 2020 - Dec 2025\n{sentence}");
        let sk = analyze_skill("Production experience with Python", &cv);
        assert!(
            sk.rules.iter().any(|r| r == "non_production_scope_cap"),
            "Expected non_production_scope_cap for: {sentence}"
        );
        assert!(!sk.production_affirmative);
    }
    let mixed_mand_cv =
        "Experience\nEngineer at Acme, Jan 2020 - Dec 2025\nBuilt Python in production. Used Java only in a sandbox.";
    let mixed_mand_sk = analyze_skill("Production experience with Python and Java", mixed_mand_cv);
    assert!(mixed_mand_sk
        .rules
        .iter()
        .any(|r| r == "non_production_scope_cap"));

    // H-R8-5: Relational boundaries ("using", "with", "on") split mandatory prefix even without "either"
    let aws_only = "Experience\nEngineer at Acme, Jan 2020 - Dec 2025\nDeployed AWS in production.";
    for req in [
        "Production experience with Python using AWS or Azure",
        "Production experience with Python with AWS or Azure",
        "Production experience with Python on AWS or Azure",
    ] {
        let sk = analyze_skill(req, aws_only);
        assert!(
            sk.missing_mandatory_skill_group,
            "H-R8-5: Missing Python must flag missing_mandatory_skill_group for `{req}`"
        );
        assert!(!sk.production_affirmative);
    }

    // H-R8-6: Order-independent version alternatives AND coupled version+production check per alternative
    let java11_cv =
        "Experience\nEngineer at Acme, Jan 2020 - Dec 2025\nBuilt Java 11 services in production.";
    for req in [
        "Production experience with Java 11 or Java 17",
        "Production experience with Java 17 or Java 11",
    ] {
        let sk = analyze_skill(req, java11_cv);
        assert!(
            !sk.rules
                .iter()
                .any(|r| r.starts_with("major_version_mismatch:")),
            "H-R8-6: Java 11 must satisfy `{req}` in either order: {:?}",
            sk.rules
        );
    }
    let split_ver_cv = "Experience\nEngineer at Acme, Jan 2020 - Dec 2025\nUsed Python 3 in development only, never used it in production. Ran Java 8 in production.";
    let split_ver_sk = analyze_skill(
        "Production experience with Python 3 or Java 17",
        split_ver_cv,
    );
    assert!(
        split_ver_sk
            .rules
            .iter()
            .any(|r| r == "major_version_mismatch:lang:java"),
        "H-R8-6: Non-prod Python 3 + prod Java 8 must emit major_version_mismatch:lang:java: {:?}",
        split_ver_sk.rules
    );

    // H-R8-7: Conjunction-joined resume credentials preserve individual statuses
    assert_eq!(
        credential_guard(
            Label::Supported,
            "CISSP or CISM",
            "CISSP expired and CISM active."
        )
        .label,
        Label::Supported
    );

    // M-R8-1: "Bachelor's degree or equivalent education and 5 years of Python" keeps duration mandatory
    assert!(!localats::guardrails::tenure_guard::alternative(
        "Bachelor's degree or equivalent education and 5 years of Python"
    ));

    // M-R8-2: Volunteer role under `Experience` & skills under `Education` are NOT affirmative employment work
    let vol_in_exp = "Experience\nVolunteer Python Engineer at Club, Jan 2020 - Dec 2025\nBuilt Python services in production.";
    let vol_in_exp_sk = analyze_skill("Production experience with Python", vol_in_exp);
    assert!(vol_in_exp_sk.sub_skills.iter().all(|s| !s.present_in_work));
    assert!(!vol_in_exp_sk.production_affirmative);

    let edu_prod = "Education\nBuilt Python services in production.";
    let edu_prod_sk = analyze_skill("Production experience with Python", edu_prod);
    assert!(edu_prod_sk.sub_skills.iter().all(|s| !s.present_in_work));
    assert!(!edu_prod_sk.production_affirmative);
}

#[test]
fn regression_suite_09_guardrail_pipeline_and_credential_regressions() {
    use localats::{AuditOptions, LocalAts, Policy, ReaderBackend, ReaderInput, ReaderOutput};

    struct FixedReader {
        logits: [f64; 4],
        calibration: Calibration,
    }

    impl FixedReader {
        fn new(logits: [f64; 4]) -> Self {
            Self {
                logits,
                calibration: Calibration::default(),
            }
        }
    }

    impl ReaderBackend for FixedReader {
        fn tokenizer(&self) -> localats::Result<&ByteLevelBpeTokenizer> {
            static TOK: std::sync::OnceLock<ByteLevelBpeTokenizer> = std::sync::OnceLock::new();
            Ok(TOK.get_or_init(|| {
                let raw = r#"{
                  "version": "1.0",
                  "model": {
                    "type": "BPE",
                    "vocab": {
                      "<s>": 0, "<pad>": 1, "</s>": 2, "<unk>": 3,
                      "a": 4, "b": 5, "c": 6, "d": 7, "e": 8, "f": 9, "g": 10, "h": 11,
                      "i": 12, "j": 13, "k": 14, "l": 15, "m": 16, "n": 17, "o": 18, "p": 19,
                      "q": 20, "r": 21, "s": 22, "t": 23, "u": 24, "v": 25, "w": 26, "x": 27,
                      "y": 28, "z": 29, "Ġ": 30, "Ċ": 31, ".": 32, ",": 33, "-": 34, "'": 35,
                      "0": 36, "1": 37, "2": 38, "3": 39, "4": 40, "5": 41, "6": 42, "7": 43,
                      "8": 44, "9": 45, "A": 46, "B": 47, "C": 48, "D": 49, "E": 50, "F": 51,
                      "G": 52, "H": 53, "I": 54, "J": 55, "K": 56, "L": 57, "M": 58, "N": 59,
                      "O": 60, "P": 61, "Q": 62, "R": 63, "S": 64, "T": 65, "U": 66, "V": 67,
                      "W": 68, "X": 69, "Y": 70, "Z": 71, "/": 72, "+": 73, ":": 74, "(": 75, ")": 76
                    },
                    "merges": []
                  },
                  "added_tokens": [
                    {"id": 0, "content": "<s>", "special": true},
                    {"id": 1, "content": "<pad>", "special": true},
                    {"id": 2, "content": "</s>", "special": true},
                    {"id": 3, "content": "<unk>", "special": true}
                  ]
                }"#;
                ByteLevelBpeTokenizer::from_json_str(raw).unwrap()
            }))
        }
        fn max_tokens(&self) -> usize {
            2048
        }
        fn calibration(&self) -> &Calibration {
            &self.calibration
        }
        fn load(&mut self) -> localats::Result<()> {
            Ok(())
        }
        fn score(&mut self, request: &ReaderInput) -> localats::Result<ReaderOutput> {
            let n_reqs = request.membership.len();
            let seq_len = request.input_ids.len();
            Ok(ReaderOutput {
                bio: vec![[5.0, -5.0, -5.0, -5.0, -5.0]; seq_len],
                support: vec![self.logits; n_reqs],
                evidence: vec![vec![0.0; seq_len]; n_reqs],
                null_evidence_prob: None,
                evidence_null_logits: None,
            })
        }
        fn dispose(&mut self) {}
        fn get_info(&self) -> localats::Result<ModelInfo> {
            Ok(ModelInfo {
                id: "mock-r9".to_string(),
                version: "2.0.0".to_string(),
                backend: "mock".to_string(),
                runtime: "mock".to_string(),
                sha256: "0000000000000000000000000000000000000000000000000000000000000000"
                    .to_string(),
                fallback_reason: None,
            })
        }
    }

    // H-R9-1: "not yet" / "haven't yet" denials must NEVER split on "yet" or trigger tenure rescue;
    // adversative "yet" between independent clauses still splits cleanly.
    for sentence in [
        "I have not yet used Python in production.",
        "I haven't yet used Python in production.",
    ] {
        let cv = format!("Experience\nEngineer at Acme, Jan 2020 - Dec 2025\n{sentence}");
        let tl = parse_timeline(&cv, "2026-12-28", false).unwrap();
        for req in [
            "5 years of production experience with Python or Rust",
            "5 years of production experience with Python",
        ] {
            let sk = analyze_skill(req, &cv);
            assert!(
                sk.sub_skills.iter().all(|s| !s.present_in_work),
                "H-R9-1: negated yet must not mark skill present in work: {sentence}"
            );
            let ids: Vec<String> = sk.sub_skills.iter().map(|s| s.id.clone()).collect();
            let ten = tenure_guard(
                Label::Contradicted,
                req,
                &tl,
                &TenureContext {
                    resume: Some(&cv),
                    required_skill_ids: Some(&ids),
                    denied: !sk.denials.is_empty(),
                },
            );
            assert_eq!(
                ten.label,
                Label::Contradicted,
                "H-R9-1: negated yet must not rescue `{req}`: {sentence}"
            );
        }
    }
    let adv_yet_cv =
        "Experience\nEngineer at Acme, Jan 2020 - Dec 2025\nNever used Rust in production, yet deployed Python in production.";
    let adv_yet_sk = analyze_skill("Production experience with Python", adv_yet_cv);
    assert!(adv_yet_sk.denials.is_empty());
    assert!(adv_yet_sk.production_affirmative);

    // H-R9-2: Shared plural certification status ("CISSP and CISM are both expired/pending")
    // AND contrast-scoped leading denial ("I don't hold PMP but I hold CISSP.").
    assert_eq!(
        credential_guard(
            Label::Supported,
            "CISSP or CISM",
            "CISSP and CISM are both expired."
        )
        .label,
        Label::Contradicted
    );
    assert_eq!(
        credential_guard(
            Label::Supported,
            "CISSP",
            "CISSP and CISM are both expired."
        )
        .label,
        Label::Contradicted
    );
    assert_eq!(
        credential_guard(
            Label::Supported,
            "CISSP or CISM",
            "CISSP and CISM are both pending."
        )
        .label,
        Label::Partial
    );
    assert_eq!(
        credential_guard(
            Label::Supported,
            "CISSP",
            "I don't hold PMP but I hold CISSP."
        )
        .label,
        Label::Supported
    );
    assert_eq!(
        credential_guard(
            Label::Supported,
            "PMP",
            "I don't hold PMP but I hold CISSP."
        )
        .label,
        Label::Contradicted
    );
    assert_eq!(
        credential_guard(
            Label::Supported,
            "CISSP or CISM",
            "CISSP expired and CISM active."
        )
        .label,
        Label::Supported
    );

    // H-R9-3: Java 8 years must NOT count toward Java 17 tenure; Java 8 control still passes.
    let verity_cv =
        "Experience\nJava 8 Engineer at Acme, Jan 2018 - Dec 2023\nJava 17 Engineer at Beta, Jan 2024 - Dec 2024";
    let verity_tl = parse_timeline(verity_cv, "2026-12-28", false).unwrap();
    let verity_partial = tenure_guard(
        Label::Partial,
        "5 years of Java 17 or 3 years of Rust",
        &verity_tl,
        &TenureContext {
            resume: Some(verity_cv),
            required_skill_ids: None,
            denied: false,
        },
    );
    assert_eq!(
        verity_partial.label,
        Label::Partial,
        "H-R9-3: 6yr Java 8 + 1yr Java 17 must not rescue 5yr Java 17"
    );
    let verity_sup = tenure_guard(
        Label::Supported,
        "5 years of Java 17 or 3 years of Rust",
        &verity_tl,
        &TenureContext {
            resume: Some(verity_cv),
            required_skill_ids: None,
            denied: false,
        },
    );
    assert_eq!(verity_sup.label, Label::Partial);
    let verity2_cv = "Experience\nEngineer at Acme, Jan 2018 - Dec 2023\nBuilt Java 8 services.\nEngineer at Beta, Jan 2024 - Dec 2024\nBuilt Java 17 services.";
    let verity2_tl = parse_timeline(verity2_cv, "2026-12-28", false).unwrap();
    assert_eq!(
        tenure_guard(
            Label::Partial,
            "5 years of Java 17 or 3 years of Rust",
            &verity2_tl,
            &TenureContext {
                resume: Some(verity2_cv),
                required_skill_ids: None,
                denied: false,
            },
        )
        .label,
        Label::Partial
    );
    let vcontrol = tenure_guard(
        Label::Partial,
        "5 years of Java 8 or 3 years of Rust",
        &verity_tl,
        &TenureContext {
            resume: Some(verity_cv),
            required_skill_ids: None,
            denied: false,
        },
    );
    assert_eq!(vcontrol.label, Label::Supported);

    // H-R9-4: Per-alternative eligibility coupling version + production scope, plus test-only cues.
    for cv in [
        "Experience\nEngineer at Acme, Jan 2020 - Dec 2025\nUsed Python 3 for unit tests only. Deployed Java 8 in production.",
        "Experience\nEngineer at Acme, Jan 2020 - Dec 2025\nDeployed Java 8 in production. Used Python 3 for unit tests only.",
    ] {
        let sk = analyze_skill("Production experience with Python 3 or Java 17", cv);
        assert!(
            !sk.production_affirmative,
            "H-R9-4: non-prod Python 3 + prod Java 8 must not trigger production_scope_rescue"
        );
    }
    let testonly_sk = analyze_skill(
        "Production experience with Python",
        "Experience\nEngineer at Acme, Jan 2020 - Dec 2025\nUsed Python for tests only.",
    );
    assert!(testonly_sk
        .rules
        .iter()
        .any(|r| r == "non_production_scope_cap"));
    assert!(!testonly_sk.production_affirmative);
    let mandatory_testonly_sk = analyze_skill(
        "Production experience with Python and Java",
        "Experience\nEngineer at Acme, Jan 2020 - Dec 2025\nBuilt Python in production. Used Java for tests only.",
    );
    assert!(mandatory_testonly_sk
        .rules
        .iter()
        .any(|r| r == "non_production_scope_cap"));
    assert!(!mandatory_testonly_sk.production_affirmative);
    let verpos_sk = analyze_skill(
        "Production experience with Python 3 or Java 17",
        "Experience\nEngineer at Acme, Jan 2020 - Dec 2025\nUsed Python 3 for unit tests only. Deployed Java 17 in production.",
    );
    assert!(verpos_sk.production_affirmative);
    assert!(!verpos_sk
        .rules
        .iter()
        .any(|r| r.starts_with("major_version_mismatch:") || r == "non_production_scope_cap"));

    // H-R9-5: Explicit duration alternatives with "of experience with" stay disjunctive (end-to-end).
    let orlong_req = "3 years of experience with Python or 5 years of experience with Rust";
    let orlong_groups = localats::guardrails::skill_guard::required_skill_groups(orlong_req);
    assert_eq!(orlong_groups.len(), 1);
    let mut partial_client = LocalAts::new(
        FixedReader::new([0.0, 6.0, -4.0, -4.0]), // Partial
        Policy::Strict,
    )
    .unwrap();
    let orlong_report = partial_client
        .audit(
            "Experience\nPython Engineer at Acme, Jan 2020 - Dec 2025\nDeveloped and deployed Python software for six years.",
            &format!("Software Engineer\nRequired\n- {orlong_req}"),
            "2026-12-28",
            AuditOptions::default(),
        )
        .unwrap();
    assert_eq!(orlong_report.findings[0].label, Label::Supported);
    assert_eq!(orlong_report.score.match_score, 100);

    // H-R9-6: Volunteer-only and education-only evidence cap already-Supported paid/duration claims
    // end-to-end, including when volunteer title and dates are on separate lines.
    let mut supported_client = LocalAts::new(
        FixedReader::new([6.0, 0.0, -4.0, -4.0]), // Supported
        Policy::Strict,
    )
    .unwrap();
    for (cv, req) in [
        (
            "Experience\nVolunteer Python Engineer at Club, Jan 2020 - Dec 2025\nBuilt Python services in production.",
            "Paid professional production experience with Python",
        ),
        (
            "Experience\nVolunteer Python Engineer at Club\nJan 2020 - Dec 2025\nBuilt Python services in production.",
            "Paid professional production experience with Python",
        ),
        (
            "Education\nBuilt Python services in production.",
            "Paid professional production experience with Python",
        ),
        (
            "Education\nBuilt Python services in production.",
            "5 years of production experience with Python",
        ),
    ] {
        let rep = supported_client
            .audit(
                cv,
                &format!("Software Engineer\nRequired\n- {req}"),
                "2026-12-28",
                AuditOptions::default(),
            )
            .unwrap();
        assert_eq!(
            rep.findings[0].label,
            Label::Partial,
            "H-R9-6: Non-work-only evidence must cap `{req}` on `{cv}`"
        );
        assert!(
            rep.findings[0].sub_skills.iter().all(|s| !s.present_in_work),
            "H-R9-6: Non-work-only evidence must keep present_in_work=false on `{cv}`"
        );
    }

    // H-R9-7: "Active Secret clearance and TS/SCI expired/pending." keeps Secret active.
    assert_eq!(
        credential_guard(
            Label::Supported,
            "Active Secret clearance",
            "Active Secret clearance and TS/SCI expired."
        )
        .label,
        Label::Supported
    );
    assert_eq!(
        credential_guard(
            Label::Supported,
            "Active Secret clearance",
            "Active Secret clearance and TS/SCI pending."
        )
        .label,
        Label::Supported
    );
    assert_eq!(
        credential_guard(
            Label::Supported,
            "Active TS/SCI clearance",
            "Active Secret clearance and TS/SCI pending."
        )
        .label,
        Label::Partial
    );
    assert_eq!(
        credential_guard(
            Label::Supported,
            "Active Secret clearance",
            "Secret clearance and TS/SCI are both expired."
        )
        .label,
        Label::Contradicted
    );

    // M-R9-1: Absent duration OR branch must NOT outrank a proven shortfall (either order).
    let pyshort_cv = "Experience\nMarketing Manager at Acme, Jan 2020 - Dec 2024\nPython Engineer at Beta, Jan 2025 - Dec 2025";
    let pyshort_tl = parse_timeline(pyshort_cv, "2026-12-28", false).unwrap();
    for req in [
        "3 years of Python or 5 years of Rust",
        "5 years of Rust or 3 years of Python",
    ] {
        let g = tenure_guard(
            Label::Supported,
            req,
            &pyshort_tl,
            &TenureContext {
                resume: Some(pyshort_cv),
                required_skill_ids: None,
                denied: false,
            },
        );
        assert_eq!(
            g.label,
            Label::Partial,
            "M-R9-1: Absent Rust branch must not outrank 1yr Python shortfall for `{req}`"
        );
        assert_eq!(g.duration.unwrap().required, 3.0);
    }

    // M-R9-2: ", and deployed Kafka in production." starts an independent affirmative predicate.
    let indep_and_cv = "Experience\nEngineer at Acme, Jan 2020 - Dec 2025\nNever used Python in staging, and deployed Kafka in production.";
    let indep_and_sk = analyze_skill("Production experience with Kafka", indep_and_cv);
    assert!(indep_and_sk.denials.is_empty());
    assert!(indep_and_sk.production_affirmative);
    assert!(indep_and_sk
        .sub_skills
        .iter()
        .any(|s| s.id == "data:kafka" && s.present_in_work));

    // Additional edge controls: paid role after multi-line volunteer role stays affirmative work,
    // and "I hold CISSP, not PMP." / "I don't hold PMP and I hold CISSP." isolate each cert.
    let vol_then_paid = "Experience\nVolunteer Python Engineer at Club\nJan 2020 - Dec 2021\nBuilt Python charity tools.\nSenior Engineer at Acme\nJan 2022 - Dec 2025\nBuilt Rust services in production.";
    let paid_rust = analyze_skill(
        "Paid professional production experience with Rust",
        vol_then_paid,
    );
    assert!(paid_rust
        .sub_skills
        .iter()
        .any(|s| s.id == "lang:rust" && s.present_in_work));
    assert!(!paid_rust
        .rules
        .iter()
        .any(|r| r == "non_work_only_scope_cap"));
    assert_eq!(
        credential_guard(Label::Supported, "CISSP", "I hold CISSP, not PMP.").label,
        Label::Supported
    );
    assert_eq!(
        credential_guard(Label::Supported, "PMP", "I hold CISSP, not PMP.").label,
        Label::Contradicted
    );
    assert_eq!(
        credential_guard(
            Label::Supported,
            "CISSP",
            "I don't hold PMP and I hold CISSP."
        )
        .label,
        Label::Supported
    );
}

#[test]
fn regression_suite_10_guardrail_pipeline_and_credential_regressions() {
    use localats::{AuditOptions, LocalAts, Policy};

    struct FixedReader {
        logits: [f64; 4],
        calibration: Calibration,
    }
    impl FixedReader {
        fn new(logits: [f64; 4]) -> Self {
            Self {
                logits,
                calibration: Calibration::default(),
            }
        }
    }
    impl ReaderBackend for FixedReader {
        fn tokenizer(&self) -> localats::Result<&ByteLevelBpeTokenizer> {
            static TOK: std::sync::OnceLock<ByteLevelBpeTokenizer> = std::sync::OnceLock::new();
            Ok(TOK.get_or_init(|| {
                let raw = r#"{
                  "version": "1.0",
                  "model": {
                    "type": "BPE",
                    "vocab": {
                      "<s>": 0, "<pad>": 1, "</s>": 2, "<unk>": 3,
                      "a": 4, "b": 5, "c": 6, "d": 7, "e": 8, "f": 9, "g": 10, "h": 11,
                      "i": 12, "j": 13, "k": 14, "l": 15, "m": 16, "n": 17, "o": 18, "p": 19,
                      "q": 20, "r": 21, "s": 22, "t": 23, "u": 24, "v": 25, "w": 26, "x": 27,
                      "y": 28, "z": 29, "Ġ": 30, "Ċ": 31, ".": 32, ",": 33, "-": 34, "'": 35,
                      "0": 36, "1": 37, "2": 38, "3": 39, "4": 40, "5": 41, "6": 42, "7": 43,
                      "8": 44, "9": 45, "A": 46, "B": 47, "C": 48, "D": 49, "E": 50, "F": 51,
                      "G": 52, "H": 53, "I": 54, "J": 55, "K": 56, "L": 57, "M": 58, "N": 59,
                      "O": 60, "P": 61, "Q": 62, "R": 63, "S": 64, "T": 65, "U": 66, "V": 67,
                      "W": 68, "X": 69, "Y": 70, "Z": 71, "/": 72, "+": 73, ":": 74, "(": 75, ")": 76
                    },
                    "merges": []
                  },
                  "added_tokens": [
                    {"id": 0, "content": "<s>", "special": true},
                    {"id": 1, "content": "<pad>", "special": true},
                    {"id": 2, "content": "</s>", "special": true},
                    {"id": 3, "content": "<unk>", "special": true}
                  ]
                }"#;
                ByteLevelBpeTokenizer::from_json_str(raw).unwrap()
            }))
        }
        fn max_tokens(&self) -> usize {
            2048
        }
        fn calibration(&self) -> &Calibration {
            &self.calibration
        }
        fn load(&mut self) -> localats::Result<()> {
            Ok(())
        }
        fn score(&mut self, request: &ReaderInput) -> localats::Result<ReaderOutput> {
            let n_reqs = request.membership.len();
            let seq_len = request.input_ids.len();
            Ok(ReaderOutput {
                bio: vec![[5.0, -5.0, -5.0, -5.0, -5.0]; seq_len],
                support: vec![self.logits; n_reqs],
                evidence: vec![vec![0.0; seq_len]; n_reqs],
                null_evidence_prob: None,
                evidence_null_logits: None,
            })
        }
        fn dispose(&mut self) {}
        fn get_info(&self) -> localats::Result<ModelInfo> {
            Ok(ModelInfo {
                id: "mock-r10".to_string(),
                version: "2.0.0".to_string(),
                backend: "mock".to_string(),
                runtime: "mock".to_string(),
                sha256: "0000000000000000000000000000000000000000000000000000000000000000"
                    .to_string(),
                fallback_reason: None,
            })
        }
    }

    let mut supported_client =
        LocalAts::new(FixedReader::new([6.0, 0.0, -4.0, -4.0]), Policy::Strict).unwrap();
    let mut partial_client =
        LocalAts::new(FixedReader::new([0.0, 6.0, -4.0, -4.0]), Policy::Strict).unwrap();
    let mut contradicted_client =
        LocalAts::new(FixedReader::new([-4.0, -4.0, -4.0, 6.0]), Policy::Strict).unwrap();

    // H-R10-1: Coordinated negated verb series and "not as yet" stay negated across both guards.
    for sentence in [
        "I have not yet deployed, operated, or maintained Python in production.",
        "I have never built, deployed, or maintained Python in production.",
        "I have not as yet used Python in production.",
    ] {
        let cv = format!("Experience\nEngineer at Acme, Jan 2020 - Dec 2025\n{sentence}");
        let rep = contradicted_client
            .audit(
                &cv,
                "Software Engineer\nRequired\n- 5 years of production experience with Python or Rust",
                "2026-12-28",
                AuditOptions::default(),
            )
            .unwrap();
        assert_eq!(
            rep.findings[0].label,
            Label::Contradicted,
            "H-R10-1: `{sentence}` must remain Contradicted"
        );
        assert_eq!(rep.score.match_score, 0);
    }

    // H-R10-2: Inline contrastive "not Java" excludes Java while preserving Python.
    let not_java_cv =
        "Experience\nEngineer at Acme, Jan 2020 - Dec 2025\nI deployed Python, not Java, in production.";
    let nj_rep = contradicted_client
        .audit(
            not_java_cv,
            "Software Engineer\nRequired\n- 5 years of production experience with Java",
            "2026-12-28",
            AuditOptions::default(),
        )
        .unwrap();
    assert_eq!(nj_rep.findings[0].label, Label::Contradicted);
    assert_eq!(nj_rep.score.match_score, 0);
    let nj_py = contradicted_client
        .audit(
            not_java_cv,
            "Software Engineer\nRequired\n- 5 years of production experience with Python",
            "2026-12-28",
            AuditOptions::default(),
        )
        .unwrap();
    assert_eq!(nj_py.findings[0].label, Label::Supported);
    let nj_py_sup = supported_client
        .audit(
            not_java_cv,
            "Software Engineer\nRequired\n- 5 years of production experience with Python",
            "2026-12-28",
            AuditOptions::default(),
        )
        .unwrap();
    assert_eq!(nj_py_sup.findings[0].label, Label::Supported);

    // H-R10-3: Test-only/staging/inventory version cannot satisfy or repair work/production version.
    for cv in [
        "Experience\nEngineer at Acme, Jan 2020 - Dec 2025\nUsed Java 17 for tests only. Deployed Java in production.",
        "Experience\nEngineer at Acme, Jan 2020 - Dec 2025\nDeployed Java in production. Used Java 17 for tests only.",
        "Experience\nEngineer at Acme, Jan 2020 - Dec 2025\nUsed Java 17 in staging. Deployed Java in production.",
    ] {
        let rep_p = partial_client
            .audit(
                cv,
                "Software Engineer\nRequired\n- Production experience with Java 17",
                "2026-12-28",
                AuditOptions::default(),
            )
            .unwrap();
        assert_eq!(
            rep_p.findings[0].label,
            Label::Partial,
            "H-R10-3: `{cv}` must not rescue Partial to Supported"
        );
        let rep_s = supported_client
            .audit(
                cv,
                "Software Engineer\nRequired\n- Production experience with Java 17",
                "2026-12-28",
                AuditOptions::default(),
            )
            .unwrap();
        assert_eq!(
            rep_s.findings[0].label,
            Label::Partial,
            "H-R10-3: `{cv}` must cap Supported to Partial"
        );
    }
    let inv_ver_cv = "Skills: Java 17\nExperience\nEngineer at Acme, Jan 2018 - Dec 2023\nBuilt Java 8 services in production.";
    let inv_ver_rep = supported_client
        .audit(
            inv_ver_cv,
            "Software Engineer\nRequired\n- Production experience with Java 17",
            "2026-12-28",
            AuditOptions::default(),
        )
        .unwrap();
    assert_eq!(inv_ver_rep.findings[0].label, Label::Partial);

    // H-R10-4: Trailing `+` minimum-version suffix ("Java 17+") retains Java as mandatory skill.
    let py_only_cv =
        "Experience\nPython Engineer at Acme, Jan 2020 - Dec 2025\nBuilt Python services in production.";
    let plus_or = partial_client
        .audit(
            py_only_cv,
            "Software Engineer\nRequired\n- 5 years of experience with Java 17+ and Python or 3 years of Rust",
            "2026-12-28",
            AuditOptions::default(),
        )
        .unwrap();
    assert_eq!(plus_or.findings[0].label, Label::Partial);
    assert_eq!(plus_or.score.match_score, 0);
    let plus_prod = supported_client
        .audit(
            py_only_cv,
            "Software Engineer\nRequired\n- Production experience with Java 17+ and Python",
            "2026-12-28",
            AuditOptions::default(),
        )
        .unwrap();
    assert_eq!(plus_prod.findings[0].label, Label::Partial);
    let java21_cv =
        "Experience\nEngineer at Acme, Jan 2020 - Dec 2025\nBuilt Java 21 and Python services in production.";
    let plus_ok = partial_client
        .audit(
            java21_cv,
            "Software Engineer\nRequired\n- 5 years of experience with Java 17+ and Python or 3 years of Rust",
            "2026-12-28",
            AuditOptions::default(),
        )
        .unwrap();
    assert_eq!(plus_ok.findings[0].label, Label::Supported);

    // H-R10-5: "Active TS/SCI clearance." must NOT count as TypeScript experience.
    let ts_cv = "Experience\nEngineer at Acme, Jan 2020 - Dec 2025\nActive TS/SCI clearance.";
    let ts_rep = partial_client
        .audit(
            ts_cv,
            "Software Engineer\nRequired\n- 5 years of TypeScript or 3 years of Rust",
            "2026-12-28",
            AuditOptions::default(),
        )
        .unwrap();
    assert_eq!(ts_rep.findings[0].label, Label::Partial);
    assert!(ts_rep.findings[0]
        .sub_skills
        .iter()
        .all(|s| !s.present_in_work));

    // H-R10-6: Tutorial mention under a non-technical role must NOT earn professional tenure.
    let course_cv =
        "Experience\nMarketing Manager at Acme, Jan 2020 - Dec 2025\nCompleted a Python tutorial.";
    let course_rep = partial_client
        .audit(
            course_cv,
            "Software Engineer\nRequired\n- 5 years of professional experience with Python or 3 years of Rust",
            "2026-12-28",
            AuditOptions::default(),
        )
        .unwrap();
    assert_eq!(course_rep.findings[0].label, Label::Partial);

    // H-R10-7: Prepending `Skills: Python` must NOT defeat the paid-work cap on volunteer/education.
    for cv in [
        "Skills: Python\nExperience\nVolunteer Python Engineer at Club, Jan 2020 - Dec 2025\nBuilt Python services in production.",
        "Skills: Python\nEducation\nBuilt Python services in production.",
    ] {
        let rep = supported_client
            .audit(
                cv,
                "Software Engineer\nRequired\n- Paid professional production experience with Python",
                "2026-12-28",
                AuditOptions::default(),
            )
            .unwrap();
        assert_eq!(
            rep.findings[0].label,
            Label::Partial,
            "H-R10-7: Skills line must not defeat non_work_only_scope_cap on `{cv}`"
        );
    }

    // H-R10-8: Explicitly unpaid role is excluded from paid employment and paid tenure.
    for cv in [
        "Experience\nUnpaid Python Engineer at Acme, Jan 2020 - Dec 2025\nBuilt Python services in production.",
        "Experience\nUnpaid Python Engineer at Club\nJan 2020 - Dec 2025\nBuilt Python services in production.",
    ] {
        let rep = supported_client
            .audit(
                cv,
                "Software Engineer\nRequired\n- Paid professional production experience with Python",
                "2026-12-28",
                AuditOptions::default(),
            )
            .unwrap();
        assert_eq!(rep.findings[0].label, Label::Partial);
        assert_eq!(rep.timeline.career_years, 0.0);
    }

    // H-R10-9: Valid winning duration branch is NOT reversed by `missing_required_skill_group`.
    let rust6_cv =
        "Experience\nRust Engineer at Acme, Jan 2020 - Dec 2025\nBuilt Rust services for six years.";
    let mixed1 = partial_client
        .audit(
            rust6_cv,
            "Software Engineer\nRequired\n- 3 years of Python and Java or 5 years of Rust",
            "2026-12-28",
            AuditOptions::default(),
        )
        .unwrap();
    assert_eq!(mixed1.findings[0].label, Label::Supported);
    assert_eq!(mixed1.score.match_score, 100);
    let mixed2 = partial_client
        .audit(
            py_only_cv,
            "Software Engineer\nRequired\n- 3 years of Python or 5 years of Rust and Java",
            "2026-12-28",
            AuditOptions::default(),
        )
        .unwrap();
    assert_eq!(mixed2.findings[0].label, Label::Supported);
    assert_eq!(mixed2.score.match_score, 100);

    // H-R10-10, H-R10-11, H-R10-12, H-R10-13, H-R10-14, M-R10-4: Credential & clearance precision.
    assert_eq!(
        credential_guard(Label::Supported, "CISSP", "CISSP and CISM have expired.").label,
        Label::Contradicted
    );
    assert_eq!(
        credential_guard(
            Label::Supported,
            "Active Secret clearance",
            "Secret clearance and TS/SCI have expired."
        )
        .label,
        Label::Contradicted
    );
    assert_eq!(
        credential_guard(Label::Supported, "CISM", "Previously held CISSP and CISM.").label,
        Label::Contradicted
    );
    assert_eq!(
        credential_guard(
            Label::Supported,
            "CISM",
            "Currently studying for CISSP and CISM."
        )
        .label,
        Label::Partial
    );
    assert_eq!(
        credential_guard(
            Label::Supported,
            "Active TS/SCI clearance",
            "Expired security clearance (TS/SCI)."
        )
        .label,
        Label::Contradicted
    );
    assert_eq!(
        credential_guard(
            Label::Supported,
            "Active TS/SCI clearance",
            "Pending security clearance (TS/SCI)."
        )
        .label,
        Label::Partial
    );
    assert_eq!(
        credential_guard(
            Label::Supported,
            "Active TS/SCI clearance",
            "Active security clearance (TS/SCI)."
        )
        .label,
        Label::Supported
    );
    assert_eq!(
        credential_guard(
            Label::Supported,
            "Active Secret clearance",
            "Active Secret clearance and PMP expired."
        )
        .label,
        Label::Supported
    );
    assert_eq!(
        credential_guard(
            Label::Supported,
            "CISSP",
            "CISSP active and TS/SCI expired."
        )
        .label,
        Label::Supported
    );
    assert_eq!(
        credential_guard(
            Label::Supported,
            "PMP required, plus either CISSP or CISM required.",
            "Active CISSP."
        )
        .label,
        Label::NotEvidenced
    );
    assert_eq!(
        credential_guard(
            Label::Supported,
            "CISSP",
            "I don't hold PMP and my CISSP is active."
        )
        .label,
        Label::Supported
    );
    let subord_rep = supported_client
        .audit(
            "Experience\nEngineer at Acme, Jan 2020 - Dec 2025\nAlthough I don't hold PMP, I hold CISSP.",
            "Software Engineer\nRequired\n- CISSP",
            "2026-12-28",
            AuditOptions::default(),
        )
        .unwrap();
    assert_eq!(subord_rep.findings[0].label, Label::Supported);
    assert_eq!(subord_rep.score.match_score, 100);
    assert_eq!(
        credential_guard(
            Label::Supported,
            "Active TS/SCI clearance and CISSP required.",
            "TS/SCI pending. No CISSP."
        )
        .label,
        Label::Contradicted
    );

    // M-R10-1: Zero-year alternative NEVER emits `duration.required == 0` and NEVER rescues absent skill.
    let zero_alt = partial_client
        .audit(
            py_only_cv,
            "Software Engineer\nRequired\n- 8 years of Rust or 0 years of Python",
            "2026-12-28",
            AuditOptions::default(),
        )
        .unwrap();
    assert!(
        zero_alt.findings[0]
            .duration
            .as_ref()
            .is_none_or(|d| d.required > 0.0),
        "M-R10-1: duration.required must never be 0.0: {:?}",
        zero_alt.findings[0].duration
    );
    let zero_absent = partial_client
        .audit(
            py_only_cv,
            "Software Engineer\nRequired\n- 8 years of Rust or 0 years of Java",
            "2026-12-28",
            AuditOptions::default(),
        )
        .unwrap();
    assert_eq!(zero_absent.findings[0].label, Label::Partial);

    // M-R10-2: Hyphenated test-only / dev-only / exclusively-in-staging trigger non_production_scope_cap.
    for sentence in [
        "Used Python in a test-only environment.",
        "Used Python in a dev-only environment.",
        "Used Python exclusively in staging.",
    ] {
        let cv = format!("Experience\nEngineer at Acme, Jan 2020 - Dec 2025\n{sentence}");
        let sk = analyze_skill("Production experience with Python", &cv);
        assert!(
            sk.rules.iter().any(|r| r == "non_production_scope_cap"),
            "M-R10-2: Expected non_production_scope_cap for `{sentence}`"
        );
        assert!(!sk.production_affirmative);
    }

    // M-R10-3: Java 8 denial must NOT contradict Java 17 or block Java 17 production rescue.
    let vdeny2_rep = supported_client
        .audit(
            "Experience\nEngineer at Acme, Jan 2020 - Dec 2025\nNever used Java 8 in production.",
            "Software Engineer\nRequired\n- Production experience with Java 17",
            "2026-12-28",
            AuditOptions::default(),
        )
        .unwrap();
    assert_eq!(vdeny2_rep.findings[0].label, Label::Supported);
    let vdeny_rep = partial_client
        .audit(
            "Experience\nEngineer at Acme, Jan 2020 - Dec 2025\nNever used Java 8 in production. Deployed Java 17 in production.",
            "Software Engineer\nRequired\n- Production experience with Java 17",
            "2026-12-28",
            AuditOptions::default(),
        )
        .unwrap();
    assert_eq!(vdeny_rep.findings[0].label, Label::Supported);
}

#[test]
fn regression_suite_11_guardrail_pipeline_and_credential_regressions() {
    use localats::{AuditOptions, LocalAts, Policy, ReaderBackend, ReaderInput, ReaderOutput};

    struct FixedReader {
        logits: [f64; 4],
        calibration: Calibration,
    }

    impl FixedReader {
        fn new(logits: [f64; 4]) -> Self {
            Self {
                logits,
                calibration: Calibration::default(),
            }
        }
    }

    impl ReaderBackend for FixedReader {
        fn tokenizer(&self) -> localats::Result<&ByteLevelBpeTokenizer> {
            static TOK: std::sync::OnceLock<ByteLevelBpeTokenizer> = std::sync::OnceLock::new();
            Ok(TOK.get_or_init(|| {
                let raw = r#"{
                  "version": "1.0",
                  "model": {
                    "type": "BPE",
                    "vocab": {
                      "<s>": 0, "<pad>": 1, "</s>": 2, "<unk>": 3,
                      "a": 4, "b": 5, "c": 6, "d": 7, "e": 8, "f": 9, "g": 10, "h": 11,
                      "i": 12, "j": 13, "k": 14, "l": 15, "m": 16, "n": 17, "o": 18, "p": 19,
                      "q": 20, "r": 21, "s": 22, "t": 23, "u": 24, "v": 25, "w": 26, "x": 27,
                      "y": 28, "z": 29, "Ġ": 30, "Ċ": 31, ".": 32, ",": 33, "-": 34, "'": 35,
                      "0": 36, "1": 37, "2": 38, "3": 39, "4": 40, "5": 41, "6": 42, "7": 43,
                      "8": 44, "9": 45, "A": 46, "B": 47, "C": 48, "D": 49, "E": 50, "F": 51,
                      "G": 52, "H": 53, "I": 54, "J": 55, "K": 56, "L": 57, "M": 58, "N": 59,
                      "O": 60, "P": 61, "Q": 62, "R": 63, "S": 64, "T": 65, "U": 66, "V": 67,
                      "W": 68, "X": 69, "Y": 70, "Z": 71, "/": 72, "+": 73, ":": 74, "(": 75, ")": 76
                    },
                    "merges": []
                  },
                  "added_tokens": [
                    {"id": 0, "content": "<s>", "special": true},
                    {"id": 1, "content": "<pad>", "special": true},
                    {"id": 2, "content": "</s>", "special": true},
                    {"id": 3, "content": "<unk>", "special": true}
                  ]
                }"#;
                ByteLevelBpeTokenizer::from_json_str(raw).unwrap()
            }))
        }

        fn max_tokens(&self) -> usize {
            2048
        }

        fn calibration(&self) -> &Calibration {
            &self.calibration
        }

        fn load(&mut self) -> localats::Result<()> {
            Ok(())
        }

        fn score(&mut self, request: &ReaderInput) -> localats::Result<ReaderOutput> {
            let n_reqs = request.membership.len();
            let seq_len = request.input_ids.len();
            Ok(ReaderOutput {
                bio: vec![[5.0, -5.0, -5.0, -5.0, -5.0]; seq_len],
                support: vec![self.logits; n_reqs],
                evidence: vec![vec![0.0; seq_len]; n_reqs],
                null_evidence_prob: None,
                evidence_null_logits: None,
            })
        }

        fn dispose(&mut self) {}

        fn get_info(&self) -> localats::Result<ModelInfo> {
            Ok(ModelInfo {
                id: "mock-r11".to_string(),
                version: "2.0.0".to_string(),
                backend: "mock".to_string(),
                runtime: "mock".to_string(),
                sha256: "0000000000000000000000000000000000000000000000000000000000000000"
                    .to_string(),
                fallback_reason: None,
            })
        }
    }

    let mut supported_client =
        LocalAts::new(FixedReader::new([6.0, 0.0, -4.0, -4.0]), Policy::Strict).unwrap();
    let mut partial_client =
        LocalAts::new(FixedReader::new([0.0, 6.0, -4.0, -4.0]), Policy::Strict).unwrap();
    let mut contradicted_client =
        LocalAts::new(FixedReader::new([-4.0, -4.0, -4.0, 6.0]), Policy::Strict).unwrap();

    // H-R11-1: Denied verb series containing `tested` NEVER becomes verified work
    for sentence in [
        "I have never tested, deployed, or maintained Python in production.",
        "I never tested Python in production.",
    ] {
        let cv = format!("Experience\nEngineer at Acme, Jan 2020 - Dec 2025\n{sentence}");
        let rep = contradicted_client
            .audit(
                &cv,
                "Software Engineer\nRequired\n- 5 years of production experience with Python",
                "2026-12-28",
                AuditOptions::default(),
            )
            .unwrap();
        assert_eq!(
            rep.findings[0].label,
            Label::Contradicted,
            "H-R11-1: `{sentence}` must remain Contradicted"
        );
        assert_eq!(rep.score.match_score, 0);
    }

    // H-R11-2: Multi-skill contrastive exclusion (`not Java or Rust`) denies BOTH Java and Rust
    let list_cv = "Experience\nEngineer at Acme, Jan 2020 - Dec 2025\nI deployed Python, not Java or Rust, in production.";
    for denied_req in [
        "Software Engineer\nRequired\n- 5 years of production experience with Rust",
        "Software Engineer\nRequired\n- 5 years of production experience with Java",
    ] {
        let rep = contradicted_client
            .audit(list_cv, denied_req, "2026-12-28", AuditOptions::default())
            .unwrap();
        assert_eq!(rep.findings[0].label, Label::Contradicted);
        assert_eq!(rep.score.match_score, 0);
    }
    let list_py = supported_client
        .audit(
            list_cv,
            "Software Engineer\nRequired\n- 5 years of production experience with Python",
            "2026-12-28",
            AuditOptions::default(),
        )
        .unwrap();
    assert_eq!(list_py.findings[0].label, Label::Supported);

    // H-R11-3: Implied child skill NEVER repairs explicit denial of parent skill in skill OR tenure
    for (cv_sent, req) in [
        (
            "Deployed GraphQL in production. Never used REST in production.",
            "5 years of production experience with REST",
        ),
        (
            "Built C# services in production. Never used C in production.",
            "5 years of production experience with C",
        ),
        (
            "Shipped Spring Boot services in production. Never used Java in production.",
            "5 years of production experience with Java",
        ),
    ] {
        let cv = format!("Experience\nEngineer at Acme, Jan 2020 - Dec 2025\n{cv_sent}");
        let jd = format!("Software Engineer\nRequired\n- {req}");
        let rep = contradicted_client
            .audit(&cv, &jd, "2026-12-28", AuditOptions::default())
            .unwrap();
        assert_eq!(
            rep.findings[0].label,
            Label::Contradicted,
            "H-R11-3: Implied child must not repair direct denial for `{req}`"
        );
        assert_eq!(rep.score.match_score, 0);

        let tl = parse_timeline(&cv, "2026-12-28", false).unwrap();
        let ten = tenure_guard(
            Label::Contradicted,
            &format!("{req} or Go"),
            &tl,
            &TenureContext {
                resume: Some(&cv),
                required_skill_ids: None,
                denied: false,
            },
        );
        assert_eq!(
            ten.label,
            Label::Contradicted,
            "H-R11-3: Denied implied parent must not earn tenure credit in OR clause for `{req}`"
        );
    }

    // H-R11-4: "Paid professional experience with Python" (without "production") caps unpaid/volunteer/education + inventory
    for cv in [
        "Experience\nUnpaid Python Developer at Charity, Jan 2020 - Dec 2025\nBuilt Python tools.",
        "Volunteer Experience\nPython Developer at Charity, Jan 2020 - Dec 2025\nBuilt Python tools.\nSkills: Python",
        "Education\nB.S. Computer Science, Jan 2020 - Dec 2025\nBuilt Python projects.\nSkills: Python",
    ] {
        let rep = supported_client
            .audit(
                cv,
                "Software Engineer\nRequired\n- Paid professional experience with Python",
                "2026-12-28",
                AuditOptions::default(),
            )
            .unwrap();
        assert_eq!(
            rep.findings[0].label,
            Label::Partial,
            "H-R11-4: Non-work/unpaid CV must not score Supported for paid requirement"
        );
        assert_eq!(rep.score.match_score, 50);
    }
    let paid_ok = supported_client
        .audit(
            "Experience\nSoftware Engineer at Acme, Jan 2020 - Dec 2025\nBuilt Python backend systems.",
            "Software Engineer\nRequired\n- Paid professional experience with Python",
            "2026-12-28",
            AuditOptions::default(),
        )
        .unwrap();
    assert_eq!(paid_ok.findings[0].label, Label::Supported);

    // H-R11-5: Student under Education and Personal Projects stay excluded (0 career years);
    // genuinely employed university staff remain Work.
    let student_cv =
        "Education\nStudent at Example University, Jan 2020 - Dec 2025\nBuilt a Python service.";
    let student_tl = parse_timeline(student_cv, "2026-12-28", false).unwrap();
    assert_eq!(student_tl.career_years, 0.0);
    assert_eq!(student_tl.excluded_intervals.len(), 1);
    let proj_cv =
        "Personal Projects\nDistributed Cache, Jan 2020 - Dec 2025\nBuilt a Python service.";
    let proj_tl = parse_timeline(proj_cv, "2026-12-28", false).unwrap();
    assert_eq!(proj_tl.career_years, 0.0);
    assert_eq!(proj_tl.excluded_intervals.len(), 1);
    let uni_staff_cv =
        "Experience\nSoftware Engineer at Example University, Jan 2020 - Dec 2025\nBuilt Python services.";
    let uni_staff_tl = parse_timeline(uni_staff_cv, "2026-12-28", false).unwrap();
    assert!(uni_staff_tl.career_years >= 5.5);

    // H-R11-6: Season dates (`Spring 2020 - Fall 2025`) do NOT match Spring Framework
    let season_cv = "Experience\nMarketing Manager at Acme, Spring 2020 - Fall 2025\nManaged regional marketing campaigns.";
    let season_sk = analyze_skill("5 years of Spring Framework or 3 years of Rust", season_cv);
    assert!(season_sk.sub_skills.iter().all(|s| !s.present_in_work));
    let season_rep = partial_client
        .audit(
            season_cv,
            "Software Engineer\nRequired\n- 5 years of Spring or 3 years of Rust",
            "2026-12-28",
            AuditOptions::default(),
        )
        .unwrap();
    assert_eq!(season_rep.findings[0].label, Label::Partial);
    // Literal Spring Framework outside date spans still matches!
    let real_spring = analyze_skill(
        "Experience with Spring",
        "Experience\nBackend Engineer at Acme, Jan 2020 - Dec 2025\nBuilt microservices with Spring and Java.",
    );
    assert!(real_spring
        .sub_skills
        .iter()
        .any(|s| s.id == "framework:spring" && s.present_in_work));

    // H-R11-7: `R&D` abbreviation does NOT match R programming language
    let rd_cv =
        "Experience\nR&D Manager at ChemCorp, Jan 2020 - Dec 2025\nManaged laboratory chemists.";
    let rd_sk = analyze_skill("5 years of R or 3 years of Rust", rd_cv);
    assert!(rd_sk.sub_skills.iter().all(|s| !s.present_in_work));
    let rd_rep = partial_client
        .audit(
            rd_cv,
            "Data Scientist\nRequired\n- 5 years of R or 3 years of Rust",
            "2026-12-28",
            AuditOptions::default(),
        )
        .unwrap();
    assert_eq!(rd_rep.findings[0].label, Label::Partial);
    let real_r = analyze_skill(
        "Experience with R",
        "Experience\nData Scientist at Acme, Jan 2020 - Dec 2025\nBuilt statistical models in R.",
    );
    assert!(real_r
        .sub_skills
        .iter()
        .any(|s| s.id == "lang:r" && s.present_in_work));

    // H-R11-8: Colleague/coworker deployment does NOT credit personal work or tenure
    for sentence in [
        "My colleague deployed Python in production.",
        "A coworker deployed Python in production.",
    ] {
        let cv = format!("Experience\nEngineer at Acme, Jan 2020 - Dec 2025\n{sentence}");
        let rep = partial_client
            .audit(
                &cv,
                "Software Engineer\nRequired\n- 5 years of production experience with Python or 3 years of Rust",
                "2026-12-28",
                AuditOptions::default(),
            )
            .unwrap();
        assert_eq!(
            rep.findings[0].label,
            Label::Partial,
            "H-R11-8: Third-party subject `{sentence}` must not rescue tenure"
        );
    }

    // H-R11-9: Seniority/leadership qualifier (`as a team lead`) blocks full Supported tenure rescue
    let lead_cv = "Experience\nJunior Developer at Acme, Jan 2020 - Dec 2025\nBuilt Python services in production. I have never managed a team.";
    let lead_tl = parse_timeline(lead_cv, "2026-12-28", false).unwrap();
    let lead_ten = tenure_guard(
        Label::Contradicted,
        "5 years of production experience with Python as a team lead",
        &lead_tl,
        &TenureContext {
            resume: Some(lead_cv),
            required_skill_ids: None,
            denied: false,
        },
    );
    assert_ne!(
        lead_ten.label,
        Label::Supported,
        "H-R11-9: Leadership qualifier must block full Supported tenure rescue"
    );

    // H-R11-10: Staging, UAT, and development environment cap production requirements cleanly
    for sentence in [
        "Used Python in staging.",
        "Deployed Python to UAT.",
        "Used Python in a development environment.",
    ] {
        let cv = format!("Experience\nEngineer at Acme, Jan 2020 - Dec 2025\n{sentence}");
        let rep = supported_client
            .audit(
                &cv,
                "Software Engineer\nRequired\n- Production experience with Python",
                "2026-12-28",
                AuditOptions::default(),
            )
            .unwrap();
        assert_eq!(
            rep.findings[0].label,
            Label::Partial,
            "H-R11-10: `{sentence}` must cap production requirement to Partial"
        );
        assert_eq!(rep.score.match_score, 50);
    }
    let dev_ver_rep = supported_client
        .audit(
            "Experience\nEngineer at Acme, Jan 2020 - Dec 2025\nUsed Java 17 in a development environment. Deployed Java in production.",
            "Software Engineer\nRequired\n- Production experience with Java 17",
            "2026-12-28",
            AuditOptions::default(),
        )
        .unwrap();
    assert_eq!(dev_ver_rep.findings[0].label, Label::Partial);
    assert_eq!(dev_ver_rep.score.match_score, 50);

    // H-R11-11: Compact alias `Python3` preserves major version 3 (Python 2 capped to Partial)
    let py2_cv =
        "Experience\nEngineer at Acme, Jan 2020 - Dec 2025\nBuilt Python 2 services in production.";
    let py3_rep = supported_client
        .audit(
            py2_cv,
            "Software Engineer\nRequired\n- Production experience with Python3",
            "2026-12-28",
            AuditOptions::default(),
        )
        .unwrap();
    assert_eq!(py3_rep.findings[0].label, Label::Partial);
    assert_eq!(py3_rep.score.match_score, 50);
    let py3_ok = partial_client
        .audit(
            "Experience\nEngineer at Acme, Jan 2020 - Dec 2025\nBuilt Python3 services in production.",
            "Software Engineer\nRequired\n- Production experience with Python 3",
            "2026-12-28",
            AuditOptions::default(),
        )
        .unwrap();
    assert_eq!(py3_ok.findings[0].label, Label::Supported);

    // H-R11-12: Cross-category shared status propagation (clearance + certification)
    assert_eq!(
        credential_guard(
            Label::Supported,
            "Active Secret clearance",
            "Secret clearance and PMP have expired."
        )
        .label,
        Label::Contradicted
    );
    assert_eq!(
        credential_guard(Label::Supported, "CISSP", "CISSP and TS/SCI have expired.").label,
        Label::Contradicted
    );
    assert_eq!(
        credential_guard(
            Label::Supported,
            "CISSP",
            "Previously held Secret clearance and CISSP."
        )
        .label,
        Label::Contradicted
    );
    assert_eq!(
        credential_guard(
            Label::Supported,
            "Active Secret clearance",
            "Secret clearance and PMP are pending."
        )
        .label,
        Label::Partial
    );

    // H-R11-13: Leading expired/pending status binds parenthetical TS/SCI alias
    assert_eq!(
        credential_guard(
            Label::Supported,
            "Active TS/SCI clearance",
            "Expired Top Secret clearance (TS/SCI)."
        )
        .label,
        Label::Contradicted
    );
    assert_eq!(
        credential_guard(
            Label::Supported,
            "Active TS/SCI clearance",
            "Pending Top Secret clearance (TS/SCI)."
        )
        .label,
        Label::Partial
    );
    assert_eq!(
        credential_guard(
            Label::Supported,
            "Active TS/SCI clearance",
            "Active Top Secret clearance (TS/SCI)."
        )
        .label,
        Label::Supported
    );

    // H-R11-14: Adjacent mandatory clauses, grouped OR, and trailing prose
    assert_eq!(
        credential_guard(
            Label::Supported,
            "PMP required, either CISSP or CISM required.",
            "Active CISSP."
        )
        .label,
        Label::NotEvidenced
    );
    assert_eq!(
        credential_guard(
            Label::Supported,
            "Either (CISSP and CISM) or PMP",
            "Active PMP."
        )
        .label,
        Label::Supported
    );
    assert_eq!(
        credential_guard(
            Label::Supported,
            "Either (CISSP and CISM) or PMP",
            "Active CISSP."
        )
        .label,
        Label::NotEvidenced
    );
    assert_eq!(
        credential_guard(
            Label::Supported,
            "CISSP or CISM, strong communication skills",
            "Strong communication skills."
        )
        .label,
        Label::NotEvidenced
    );

    // H-R11-15: Cross-category OR alternatives (`Active Secret clearance or CISSP required`)
    // and isolated polygraph requirements per OR branch
    assert_eq!(
        credential_guard(
            Label::Supported,
            "Active Secret clearance or CISSP required.",
            "Active CISSP."
        )
        .label,
        Label::Supported
    );
    assert_eq!(
        credential_guard(
            Label::Supported,
            "CISSP or Active Secret clearance required.",
            "Active CISSP."
        )
        .label,
        Label::Supported
    );
    assert_eq!(
        credential_guard(
            Label::Supported,
            "Active TS/SCI with Full Scope Polygraph or Active Secret clearance required.",
            "Active Secret clearance."
        )
        .label,
        Label::Supported
    );

    // M-R11-1: Nested OR inside duration alternative keeps inner skill OR bound to its duration in both orders
    let rust4_cv =
        "Experience\nRust Engineer at Acme, Jan 2022 - Dec 2025\nBuilt Rust services for four years.";
    for req in [
        "Software Engineer\nRequired\n- 3 years of (Python or Java) or 5 years of Rust",
        "Software Engineer\nRequired\n- 5 years of Rust or 3 years of (Python or Java)",
    ] {
        let rep = supported_client
            .audit(rust4_cv, req, "2026-12-28", AuditOptions::default())
            .unwrap();
        assert_eq!(
            rep.findings[0].label,
            Label::Partial,
            "M-R11-1: 4yr Rust must cap to Partial for `{req}`"
        );
        assert_eq!(rep.findings[0].duration.as_ref().unwrap().required, 5.0);
    }

    // M-R11-2: Standalone `Last updated 2025-12` preserves Complete timeline confidence
    let upd_cv = "Experience\nPython Developer at Acme, Jan 2020 - Dec 2020\nBuilt Python tools.\nLast updated 2025-12";
    let upd_tl = parse_timeline(upd_cv, "2026-12-28", false).unwrap();
    assert_eq!(upd_tl.confidence, localats::TimelineConfidence::Complete);
    let upd_rep = supported_client
        .audit(
            upd_cv,
            "Software Engineer\nRequired\n- 5 years of Python",
            "2026-12-28",
            AuditOptions::default(),
        )
        .unwrap();
    assert_eq!(upd_rep.findings[0].label, Label::Partial);

    // M-R11-3: Multi-component minimum version (`Python 3.8` fails `Python 3.10+`, `Python 3.11` passes)
    let py38_rep = supported_client
        .audit(
            "Experience\nEngineer at Acme, Jan 2020 - Dec 2025\nBuilt Python 3.8 services in production.",
            "Software Engineer\nRequired\n- Production experience with Python 3.10+",
            "2026-12-28",
            AuditOptions::default(),
        )
        .unwrap();
    assert_eq!(py38_rep.findings[0].label, Label::Partial);
    let py311_rep = partial_client
        .audit(
            "Experience\nEngineer at Acme, Jan 2020 - Dec 2025\nBuilt Python 3.11 services in production.",
            "Software Engineer\nRequired\n- Production experience with Python 3.10+",
            "2026-12-28",
            AuditOptions::default(),
        )
        .unwrap();
    assert_eq!(py311_rep.findings[0].label, Label::Supported);

    // M-R11-4, M-R11-5, M-R11-6, M-R11-7: Credential denial phrasings, bare comma active,
    // pending polygraph isolation, and cert-embedded tech exclusion
    for denied_cv in [
        "I have never had CISSP.",
        "CISSP - not held.",
        "I do not yet hold CISSP.",
    ] {
        let rep = supported_client
            .audit(
                denied_cv,
                "Security Engineer\nRequired\n- CISSP",
                "2026-12-28",
                AuditOptions::default(),
            )
            .unwrap();
        assert_eq!(
            rep.findings[0].label,
            Label::Contradicted,
            "M-R11-4: `{denied_cv}` must contradict CISSP"
        );
    }
    assert_eq!(
        credential_guard(
            Label::Supported,
            "CISSP",
            "I don't hold PMP, CISSP is active."
        )
        .label,
        Label::Supported
    );
    assert_eq!(
        credential_guard(
            Label::Supported,
            "Active TS/SCI clearance",
            "Active TS/SCI clearance (polygraph pending)."
        )
        .label,
        Label::Supported
    );
    let aws_or_cissp = supported_client
        .audit(
            "Experience\nEngineer at Acme, Jan 2020 - Dec 2025\nI have never held AWS Certified Solutions Architect. Active CISSP.",
            "Security Engineer\nRequired\n- AWS Certified Solutions Architect or CISSP",
            "2026-12-28",
            AuditOptions::default(),
        )
        .unwrap();
    assert_eq!(aws_or_cissp.findings[0].label, Label::Supported);

    // M-R11-8: Absent zero-year arm cannot preserve Supported over proven positive-duration shortfall
    for req in [
        "Software Engineer\nRequired\n- 0 years of Python or 8 years of Java",
        "Software Engineer\nRequired\n- 8 years of Java or 0 years of Python",
    ] {
        let rep = supported_client
            .audit(rust4_cv, req, "2026-12-28", AuditOptions::default())
            .unwrap();
        assert_eq!(
            rep.findings[0].label,
            Label::Partial,
            "M-R11-8: Absent 0-year arm must not preserve Supported for `{req}`"
        );
    }
}

#[test]
fn regression_suite_12_guardrail_pipeline_credential_and_perf_regressions() {
    use localats::{AuditOptions, LocalAts, Policy, ReaderBackend, ReaderInput, ReaderOutput};
    use std::time::{Duration, Instant};

    struct FixedReader {
        logits: [f64; 4],
        calibration: Calibration,
    }
    impl FixedReader {
        fn new(logits: [f64; 4]) -> Self {
            Self {
                logits,
                calibration: Calibration::default(),
            }
        }
    }
    impl ReaderBackend for FixedReader {
        fn tokenizer(&self) -> localats::Result<&ByteLevelBpeTokenizer> {
            static TOK: std::sync::OnceLock<ByteLevelBpeTokenizer> = std::sync::OnceLock::new();
            Ok(TOK.get_or_init(|| {
                let raw = r#"{
                  "version": "1.0",
                  "model": {
                    "type": "BPE",
                    "vocab": {
                      "<s>": 0, "<pad>": 1, "</s>": 2, "<unk>": 3,
                      "a": 4, "b": 5, "c": 6, "d": 7, "e": 8, "f": 9, "g": 10, "h": 11,
                      "i": 12, "j": 13, "k": 14, "l": 15, "m": 16, "n": 17, "o": 18, "p": 19,
                      "q": 20, "r": 21, "s": 22, "t": 23, "u": 24, "v": 25, "w": 26, "x": 27,
                      "y": 28, "z": 29, "Ġ": 30, "Ċ": 31, ".": 32, ",": 33, "-": 34, "'": 35,
                      "0": 36, "1": 37, "2": 38, "3": 39, "4": 40, "5": 41, "6": 42, "7": 43,
                      "8": 44, "9": 45, "A": 46, "B": 47, "C": 48, "D": 49, "E": 50, "F": 51,
                      "G": 52, "H": 53, "I": 54, "J": 55, "K": 56, "L": 57, "M": 58, "N": 59,
                      "O": 60, "P": 61, "Q": 62, "R": 63, "S": 64, "T": 65, "U": 66, "V": 67,
                      "W": 68, "X": 69, "Y": 70, "Z": 71, "/": 72, "+": 73, ":": 74, "(": 75, ")": 76
                    },
                    "merges": []
                  },
                  "added_tokens": [
                    {"id": 0, "content": "<s>", "special": true},
                    {"id": 1, "content": "<pad>", "special": true},
                    {"id": 2, "content": "</s>", "special": true},
                    {"id": 3, "content": "<unk>", "special": true}
                  ]
                }"#;
                ByteLevelBpeTokenizer::from_json_str(raw).unwrap()
            }))
        }
        fn max_tokens(&self) -> usize {
            2048
        }
        fn calibration(&self) -> &Calibration {
            &self.calibration
        }
        fn load(&mut self) -> localats::Result<()> {
            Ok(())
        }
        fn score(&mut self, request: &ReaderInput) -> localats::Result<ReaderOutput> {
            let n_reqs = request.membership.len();
            let seq_len = request.input_ids.len();
            Ok(ReaderOutput {
                bio: vec![[5.0, -5.0, -5.0, -5.0, -5.0]; seq_len],
                support: vec![self.logits; n_reqs],
                evidence: vec![vec![0.0; seq_len]; n_reqs],
                null_evidence_prob: None,
                evidence_null_logits: None,
            })
        }
        fn dispose(&mut self) {}
        fn get_info(&self) -> localats::Result<ModelInfo> {
            Ok(ModelInfo {
                id: "mock-r12".to_string(),
                version: "2.0.0".to_string(),
                backend: "mock".to_string(),
                runtime: "mock".to_string(),
                sha256: "0000000000000000000000000000000000000000000000000000000000000000"
                    .to_string(),
                fallback_reason: None,
            })
        }
    }

    let mut supported_client =
        LocalAts::new(FixedReader::new([6.0, 0.0, -4.0, -4.0]), Policy::Strict).unwrap();
    let mut partial_client =
        LocalAts::new(FixedReader::new([0.0, 6.0, -4.0, -4.0]), Policy::Strict).unwrap();
    let mut contradicted_client =
        LocalAts::new(FixedReader::new([-4.0, -4.0, -4.0, 6.0]), Policy::Strict).unwrap();
    let mut not_evidenced_client =
        LocalAts::new(FixedReader::new([-4.0, -4.0, 6.0, -4.0]), Policy::Strict).unwrap();

    // H-R12-1: Unicode symbols at byte 6 (`CISSP®`, `Validé`) NEVER panic credential parsing
    for req in ["CISSP® certification required.", "Validé CISSP required."] {
        let g = credential_guard(Label::Supported, req, "Active CISSP.");
        assert_eq!(g.label, Label::Supported);
    }

    // H-R12-2: R&D manager with ZERO R or Rust evidence caps Supported to Partial (score 0)
    let rd_cv =
        "Experience\nR&D Manager at ChemCorp, Jan 2020 - Dec 2025\nManaged laboratory chemists.";
    let rd_sup = supported_client
        .audit(
            rd_cv,
            "Data Scientist\nRequired\n- 5 years of R or 3 years of Rust",
            "2026-12-28",
            AuditOptions::default(),
        )
        .unwrap();
    assert_eq!(rd_sup.findings[0].label, Label::Partial);
    assert_eq!(rd_sup.score.match_score, 0);

    // H-R12-3: `hosted` and `owned` denials stay Contradicted (0)
    for sent in [
        "I have never hosted Python in production.",
        "I have never owned, deployed, or maintained Python in production.",
    ] {
        let cv = format!("Experience\nEngineer at Acme, Jan 2020 - Dec 2025\n{sent}");
        let rep = contradicted_client
            .audit(
                &cv,
                "Software Engineer\nRequired\n- 5 years of production experience with Python",
                "2026-12-28",
                AuditOptions::default(),
            )
            .unwrap();
        assert_eq!(rep.findings[0].label, Label::Contradicted);
        assert_eq!(rep.score.match_score, 0);
    }

    // H-R12-4: Multi-word contrastive exclusion (`not Spring Boot or Rust`) denies BOTH
    let sb_cv = "Experience\nEngineer at Acme, Jan 2020 - Dec 2025\nI deployed Python, not Spring Boot or Rust, in production.";
    let sb_rust = contradicted_client
        .audit(
            sb_cv,
            "Software Engineer\nRequired\n- 5 years of production experience with Rust",
            "2026-12-28",
            AuditOptions::default(),
        )
        .unwrap();
    assert_eq!(sb_rust.findings[0].label, Label::Contradicted);
    assert_eq!(sb_rust.score.match_score, 0);

    // H-R12-5: Leading negation does NOT leak across `, and I deployed Python in production.`
    let not_me_cv = "Experience\nEngineer at Acme, Jan 2020 - Dec 2025\nI never used Rust, and I deployed Python in production.";
    let not_me_rep = supported_client
        .audit(
            not_me_cv,
            "Software Engineer\nRequired\n- Production experience with Python",
            "2026-12-28",
            AuditOptions::default(),
        )
        .unwrap();
    assert_eq!(not_me_rep.findings[0].label, Label::Supported);
    assert_eq!(not_me_rep.score.match_score, 100);

    // H-R12-6: Third-party auxiliaries (`My colleague has deployed`) AND clause-scoped attribution
    let other_has = "Experience\nEngineer at Acme, Jan 2020 - Dec 2025\nMy colleague has deployed Python in production.";
    let oh_rep = partial_client
        .audit(
            other_has,
            "Software Engineer\nRequired\n- 5 years of production experience with Python or 3 years of Rust",
            "2026-12-28",
            AuditOptions::default(),
        )
        .unwrap();
    assert_eq!(oh_rep.findings[0].label, Label::Partial);
    let other_own = "Experience\nEngineer at Acme, Jan 2020 - Dec 2025\nI deployed Python in production, and my colleague deployed Rust in production.";
    let oo_rep = supported_client
        .audit(
            other_own,
            "Software Engineer\nRequired\n- Production experience with Python",
            "2026-12-28",
            AuditOptions::default(),
        )
        .unwrap();
    assert_eq!(oo_rep.findings[0].label, Label::Supported);
    assert_eq!(oo_rep.score.match_score, 100);

    // H-R12-7: Employer name `Student Finance Inc.` and city `Boston, MA` preserve Work employment
    let stu_emp_tl = parse_timeline(
        "Experience\nSoftware Engineer at Student Finance Inc., Jan 2020 - Dec 2025\nBuilt Python services.",
        "2026-12-28",
        false,
    )
    .unwrap();
    assert!(stu_emp_tl.career_years >= 5.5);
    let boston_tl = parse_timeline(
        "Experience\nSoftware Engineer at Acme, Boston, MA, Jan 2020 - Dec 2025\nBuilt Python services.",
        "2026-12-28",
        false,
    )
    .unwrap();
    assert!(boston_tl.career_years >= 5.5);

    // H-R12-8 & M-R12-9: Historical data span in bullet and `Last updated 2008-12` do NOT inflate tenure
    let data_span_tl = parse_timeline(
        "Experience\nData Analyst at Acme, Jan 2024 - Dec 2024\n- Analyzed historical records covering Jan 2010 - Dec 2024 using Python.",
        "2026-12-28",
        false,
    )
    .unwrap();
    assert!(
        (data_span_tl.career_years - 1.0).abs() < 0.1,
        "H-R12-8: Historical data span must not inflate 1yr role, got {}",
        data_span_tl.career_years
    );
    let upd_2008_tl = parse_timeline(
        "Experience\nEngineer at Acme, Jan 2024 - Dec 2024\nBuilt Python tools.\nLast updated 2008-12",
        "2026-12-28",
        false,
    )
    .unwrap();
    assert!(
        (upd_2008_tl.career_years - 1.0).abs() < 0.1,
        "M-R12-9: `Last updated 2008-12` must not add 5 years, got {}",
        upd_2008_tl.career_years
    );

    // H-R12-9: `Personal Projects` NEVER satisfies paid professional experience (with or without production)
    let proj_only_cv = "Personal Projects\nWeather App, Jan 2020 - Dec 2025\nBuilt a weather app in Python in production.";
    for req in [
        "Software Engineer\nRequired\n- Paid professional experience with Python",
        "Software Engineer\nRequired\n- Paid professional production experience with Python",
    ] {
        let rep = supported_client
            .audit(proj_only_cv, req, "2026-12-28", AuditOptions::default())
            .unwrap();
        assert_eq!(rep.findings[0].label, Label::Partial);
        assert_eq!(rep.score.match_score, 50);
    }

    // H-R12-10: Denied leadership role or denied unrecognized conjunct (COBOL/Fortran) NEVER rescues to Supported
    let lead_cv = "Experience\nJunior Developer at Acme, Jan 2020 - Dec 2025\nBuilt Python services in production. I have never managed a team.";
    let lead_rep = contradicted_client
        .audit(
            lead_cv,
            "Software Engineer\nRequired\n- 5 years of production experience with Python in a leadership role",
            "2026-12-28",
            AuditOptions::default(),
        )
        .unwrap();
    assert_ne!(lead_rep.findings[0].label, Label::Supported);
    assert_eq!(lead_rep.score.match_score, 0);

    let cobol_cv = "Experience\nEngineer at Acme, Jan 2020 - Dec 2025\nBuilt Python services in production. I have never used COBOL.";
    let cobol_rep = contradicted_client
        .audit(
            cobol_cv,
            "Software Engineer\nRequired\n- 5 years of production experience with Python and COBOL",
            "2026-12-28",
            AuditOptions::default(),
        )
        .unwrap();
    assert_eq!(cobol_rep.findings[0].label, Label::Contradicted);
    assert_eq!(cobol_rep.score.match_score, 0);

    // H-R12-11: `C-level` and `Go-to-market` do NOT match C or Go programming languages
    let c_idiom = analyze_skill(
        "5 years of C or 3 years of Rust",
        "Experience\nDirector at Acme, Jan 2020 - Dec 2025\nPresented to C-level executives.",
    );
    assert!(c_idiom.sub_skills.iter().all(|s| !s.present_in_work));
    let go_idiom = analyze_skill(
        "5 years of Go or 3 years of Rust",
        "Experience\nMarketing Lead at Acme, Jan 2020 - Dec 2025\nLed Go-to-market campaigns.",
    );
    assert!(go_idiom.sub_skills.iter().all(|s| !s.present_in_work));

    // H-R12-12: `locally only` and `unit tests` cap production requirements
    for sent in ["Used Python locally only.", "Wrote Python unit tests."] {
        let cv = format!("Experience\nEngineer at Acme, Jan 2020 - Dec 2025\n{sent}");
        let rep = supported_client
            .audit(
                &cv,
                "Software Engineer\nRequired\n- Production experience with Python",
                "2026-12-28",
                AuditOptions::default(),
            )
            .unwrap();
        assert_eq!(rep.findings[0].label, Label::Partial);
        assert_eq!(rep.score.match_score, 50);
    }

    // H-R12-13: Per-branch production scope: staging Rust satisfies non-production Rust OR branch
    let stage_rust_cv =
        "Experience\nEngineer at Acme, Jan 2020 - Dec 2025\nUsed Rust in staging for six years.";
    let sr_rep = partial_client
        .audit(
            stage_rust_cv,
            "Software Engineer\nRequired\n- 5 years of production experience with Python or 3 years of professional experience with Rust",
            "2026-12-28",
            AuditOptions::default(),
        )
        .unwrap();
    assert_eq!(sr_rep.findings[0].label, Label::Supported);
    assert_eq!(sr_rep.score.match_score, 100);

    // H-R12-14: Parenthesized skill OR alternative `Python or (Java and Rust)` stays grouped
    let py_prod_cv =
        "Experience\nEngineer at Acme, Jan 2020 - Dec 2025\nDeployed Python in production.";
    let grp_rep = supported_client
        .audit(
            py_prod_cv,
            "Software Engineer\nRequired\n- Production experience with Python or (Java and Rust)",
            "2026-12-28",
            AuditOptions::default(),
        )
        .unwrap();
    assert_eq!(grp_rep.findings[0].label, Label::Supported);
    assert_eq!(grp_rep.score.match_score, 100);

    // H-R12-15 & M-R12-7: Compact minor versions (`Python3.10+`, `Python3.8`) and exact precision
    let py38_vs_compact = supported_client
        .audit(
            "Experience\nEngineer at Acme, Jan 2020 - Dec 2025\nBuilt Python 3.8 services in production.",
            "Software Engineer\nRequired\n- Production experience with Python3.10+",
            "2026-12-28",
            AuditOptions::default(),
        )
        .unwrap();
    assert_eq!(py38_vs_compact.findings[0].label, Label::Partial);
    let compact_cv_vs_req = supported_client
        .audit(
            "Experience\nEngineer at Acme, Jan 2020 - Dec 2025\nBuilt Python3.8 services in production.",
            "Software Engineer\nRequired\n- Production experience with Python 3.10+",
            "2026-12-28",
            AuditOptions::default(),
        )
        .unwrap();
    assert_eq!(compact_cv_vs_req.findings[0].label, Label::Partial);
    let bare_py3_exact = partial_client
        .audit(
            "Experience\nEngineer at Acme, Jan 2020 - Dec 2025\nBuilt Python 3 services in production.",
            "Software Engineer\nRequired\n- Production experience with Python 3.10",
            "2026-12-28",
            AuditOptions::default(),
        )
        .unwrap();
    assert_eq!(bare_py3_exact.findings[0].label, Label::Partial);

    // H-R12-16: Child implication (`Spring Boot`, `Django`) NEVER rescues versioned parent
    let sb_ver_rep = not_evidenced_client
        .audit(
            "Experience\nEngineer at Acme, Jan 2020 - Dec 2025\nBuilt Spring Boot services in production.",
            "Software Engineer\nRequired\n- Production experience with Java 17",
            "2026-12-28",
            AuditOptions::default(),
        )
        .unwrap();
    assert_eq!(sb_ver_rep.findings[0].label, Label::NotEvidenced);

    // H-R12-17, H-R12-18, M-R12-1..M-R12-5: Credential precision regressions
    assert_eq!(
        credential_guard(
            Label::Supported,
            "CISSP",
            "I earned CISSP and CISM, both now expired."
        )
        .label,
        Label::Contradicted
    );
    assert_eq!(
        credential_guard(Label::Supported, "CISSP", "CISSP and CISM (both expired).").label,
        Label::Contradicted
    );
    assert_eq!(
        credential_guard(
            Label::Supported,
            "CISM",
            "I have never held CISSP and CISM."
        )
        .label,
        Label::Contradicted
    );
    assert_eq!(
        credential_guard(
            Label::Supported,
            "Either CISSP or CISM, PMP also required.",
            "Active CISSP."
        )
        .label,
        Label::NotEvidenced
    );
    assert_eq!(
        credential_guard(
            Label::Supported,
            "Active TS/SCI clearance and a full-scope polygraph required.",
            "Active TS/SCI clearance without a full-scope polygraph."
        )
        .label,
        Label::Contradicted
    );
    assert_eq!(
        credential_guard(
            Label::Supported,
            "PMP and (CISSP or CISM) required.",
            "Active PMP and Active CISSP."
        )
        .label,
        Label::Supported
    );
    assert_eq!(
        credential_guard(
            Label::Supported,
            "Python experience or CISSP certification required",
            "Built Python services in production."
        )
        .label,
        Label::Supported
    );
    assert_eq!(
        credential_guard(Label::Partial, "CISSP", "Active CISSP (not expired).").label,
        Label::Partial
    );
    assert_eq!(
        credential_guard(
            Label::Supported,
            "Active TS/SCI clearance",
            "TS/SCI clearance (no longer active)."
        )
        .label,
        Label::Contradicted
    );
    assert_eq!(
        credential_guard(Label::Supported, "CISSP", "No PMP, active CISSP.").label,
        Label::Supported
    );
    assert_eq!(
        credential_guard(
            Label::Supported,
            "AWS Certified Solutions Architect - Professional",
            "AWS Certified Solutions Architect - Associate / AWS Certified Security - Specialty"
        )
        .label,
        Label::Partial
    );

    // H-R12-19: Cert-embedded K8s / AWS never fires missing_required_skill_group or skill denial
    let cka_rep = supported_client
        .audit(
            "Certifications: Certified Kubernetes Administrator (Active), CISSP (Active).",
            "Security Engineer\nRequired\n- Certified Kubernetes Administrator and either AWS Certified Solutions Architect or CISSP",
            "2026-12-28",
            AuditOptions::default(),
        )
        .unwrap();
    assert_eq!(cka_rep.findings[0].label, Label::Supported);
    assert_eq!(cka_rep.score.match_score, 100);

    let py_aws_rep = supported_client
        .audit(
            "Experience\nEngineer at Acme, Jan 2020 - Dec 2025\nBuilt Python services. Never held AWS Certified Solutions Architect. Active CISSP.",
            "Security Engineer\nRequired\n- Experience with Python, and either AWS Certified Solutions Architect or CISSP",
            "2026-12-28",
            AuditOptions::default(),
        )
        .unwrap();
    assert_eq!(py_aws_rep.findings[0].label, Label::Supported);

    // M-R12-6: Denying Java 8 does NOT erase 1yr Java 17 tenure shortfall
    let j17_cv = "Experience\nMarketing at Old, Jan 2020 - Dec 2024\nEngineer at Acme, Jan 2025 - Dec 2025\nBuilt Java 17 services. Never used Java 8.";
    let j17_rep = supported_client
        .audit(
            j17_cv,
            "Software Engineer\nRequired\n- 5 years of Java 8 or Java 17",
            "2026-12-28",
            AuditOptions::default(),
        )
        .unwrap();
    assert_eq!(j17_rep.findings[0].label, Label::Partial);
    assert_eq!(j17_rep.score.match_score, 0);

    // M-R12-8: Order-independent score (0 in both orders) for 0yr / 8yr tie on 4yr Rust
    let rust4_cv = "Experience\nRust Engineer at Acme, Jan 2022 - Dec 2025\nBuilt Rust services.";
    let z_first = supported_client
        .audit(
            rust4_cv,
            "Software Engineer\nRequired\n- 0 years of Python or 8 years of Java",
            "2026-12-28",
            AuditOptions::default(),
        )
        .unwrap();
    let z_last = supported_client
        .audit(
            rust4_cv,
            "Software Engineer\nRequired\n- 8 years of Java or 0 years of Python",
            "2026-12-28",
            AuditOptions::default(),
        )
        .unwrap();
    assert_eq!(z_first.score.match_score, z_last.score.match_score);
    assert_eq!(z_first.score.match_score, 0);

    // M-R12-12: Linear-time credential parsing on 4,096 comma-separated items
    let wide_req = format!("{} or CISSP", "X, ".repeat(4_096));
    let t0 = Instant::now();
    let wide_res = credential_guard(Label::Supported, &wide_req, "Active CISSP.");
    assert_eq!(wide_res.label, Label::Supported);
    assert!(
        t0.elapsed() < Duration::from_secs(1),
        "M-R12-12: Credential guard must scale linearly on 4,096 commas, took {:?}",
        t0.elapsed()
    );
}

#[test]
fn regression_suite_13_guardrail_pipeline_credential_and_perf_regressions() {
    use localats::{AuditOptions, LocalAts, Policy, ReaderBackend, ReaderInput, ReaderOutput};
    use std::time::{Duration, Instant};

    struct FixedReader {
        logits: [f64; 4],
        calibration: Calibration,
    }
    impl FixedReader {
        fn new(logits: [f64; 4]) -> Self {
            Self {
                logits,
                calibration: Calibration::default(),
            }
        }
    }
    impl ReaderBackend for FixedReader {
        fn tokenizer(&self) -> localats::Result<&ByteLevelBpeTokenizer> {
            static TOK: std::sync::OnceLock<ByteLevelBpeTokenizer> = std::sync::OnceLock::new();
            Ok(TOK.get_or_init(|| {
                let raw = r#"{
                  "version": "1.0",
                  "model": {
                    "type": "BPE",
                    "vocab": {
                      "<s>": 0, "<pad>": 1, "</s>": 2, "<unk>": 3,
                      "a": 4, "b": 5, "c": 6, "d": 7, "e": 8, "f": 9, "g": 10, "h": 11,
                      "i": 12, "j": 13, "k": 14, "l": 15, "m": 16, "n": 17, "o": 18, "p": 19,
                      "q": 20, "r": 21, "s": 22, "t": 23, "u": 24, "v": 25, "w": 26, "x": 27,
                      "y": 28, "z": 29, "Ġ": 30, "Ċ": 31, ".": 32, ",": 33, "-": 34, "'": 35,
                      "0": 36, "1": 37, "2": 38, "3": 39, "4": 40, "5": 41, "6": 42, "7": 43,
                      "8": 44, "9": 45, "A": 46, "B": 47, "C": 48, "D": 49, "E": 50, "F": 51,
                      "G": 52, "H": 53, "I": 54, "J": 55, "K": 56, "L": 57, "M": 58, "N": 59,
                      "O": 60, "P": 61, "Q": 62, "R": 63, "S": 64, "T": 65, "U": 66, "V": 67,
                      "W": 68, "X": 69, "Y": 70, "Z": 71, "/": 72, "+": 73, ":": 74, "(": 75, ")": 76
                    },
                    "merges": []
                  },
                  "added_tokens": [
                    {"id": 0, "content": "<s>", "special": true},
                    {"id": 1, "content": "<pad>", "special": true},
                    {"id": 2, "content": "</s>", "special": true},
                    {"id": 3, "content": "<unk>", "special": true}
                  ]
                }"#;
                ByteLevelBpeTokenizer::from_json_str(raw).unwrap()
            }))
        }
        fn max_tokens(&self) -> usize {
            2048
        }
        fn calibration(&self) -> &Calibration {
            &self.calibration
        }
        fn load(&mut self) -> localats::Result<()> {
            Ok(())
        }
        fn score(&mut self, request: &ReaderInput) -> localats::Result<ReaderOutput> {
            let n_reqs = request.membership.len();
            let seq_len = request.input_ids.len();
            Ok(ReaderOutput {
                bio: vec![[5.0, -5.0, -5.0, -5.0, -5.0]; seq_len],
                support: vec![self.logits; n_reqs],
                evidence: vec![vec![0.0; seq_len]; n_reqs],
                null_evidence_prob: None,
                evidence_null_logits: None,
            })
        }
        fn dispose(&mut self) {}
        fn get_info(&self) -> localats::Result<ModelInfo> {
            Ok(ModelInfo {
                id: "mock-r13".to_string(),
                version: "2.0.0".to_string(),
                backend: "mock".to_string(),
                runtime: "mock".to_string(),
                sha256: "0000000000000000000000000000000000000000000000000000000000000000"
                    .to_string(),
                fallback_reason: None,
            })
        }
    }

    let mut supported_client =
        LocalAts::new(FixedReader::new([6.0, 0.0, -4.0, -4.0]), Policy::Strict).unwrap();
    let mut partial_client =
        LocalAts::new(FixedReader::new([0.0, 6.0, -4.0, -4.0]), Policy::Strict).unwrap();
    let mut contradicted_client =
        LocalAts::new(FixedReader::new([-4.0, -4.0, -4.0, 6.0]), Policy::Strict).unwrap();

    // H-R13-1: Present-tense `never use/deploy/host/maintain` stays Contradicted (0)
    for sent in [
        "I never use Python in production.",
        "I never deploy Python in production.",
        "I never host Python in production.",
        "I never maintain Python in production.",
    ] {
        let cv = format!("Experience\nEngineer at Acme, Jan 2020 - Dec 2025\n{sent}");
        let rep = contradicted_client
            .audit(
                &cv,
                "Software Engineer\nRequired\n- 5 years of production experience with Python",
                "2026-12-28",
                AuditOptions::default(),
            )
            .unwrap();
        assert_eq!(rep.findings[0].label, Label::Contradicted);
        assert_eq!(rep.score.match_score, 0);
    }

    // H-R13-2: Contrastive exclusion starting with an unrecognized token (`not COBOL or Rust`) denies Rust
    let cobol_rust_cv = "Experience\nEngineer at Acme, Jan 2020 - Dec 2025\nI deployed Python, not COBOL or Rust, in production.";
    let cr_rep = contradicted_client
        .audit(
            cobol_rust_cv,
            "Software Engineer\nRequired\n- 5 years of production experience with Rust",
            "2026-12-28",
            AuditOptions::default(),
        )
        .unwrap();
    assert_eq!(cr_rep.findings[0].label, Label::Contradicted);
    assert_eq!(cr_rep.score.match_score, 0);

    // H-R13-3: Uncomma'd `and I deployed Python in production` splits independent subject/predicate
    let no_comma_cv = "Experience\nEngineer at Acme, Jan 2020 - Dec 2025\nI never used Rust and I deployed Python in production.";
    let nc_rep = supported_client
        .audit(
            no_comma_cv,
            "Software Engineer\nRequired\n- Production experience with Python",
            "2026-12-28",
            AuditOptions::default(),
        )
        .unwrap();
    assert_eq!(nc_rep.findings[0].label, Label::Supported);
    assert_eq!(nc_rep.score.match_score, 100);

    // H-R13-4: Third-party adverbs (`has successfully deployed`) and `has automated` earn zero work credit
    for sent in [
        "My colleague has successfully deployed Python in production.",
        "My colleague has automated Python pipelines in production.",
    ] {
        let cv = format!("Experience\nEngineer at Acme, Jan 2020 - Dec 2025\n{sent}");
        let rep = partial_client
            .audit(
                &cv,
                "Software Engineer\nRequired\n- 5 years of production experience with Python or 3 years of Rust",
                "2026-12-28",
                AuditOptions::default(),
            )
            .unwrap();
        assert_eq!(rep.findings[0].label, Label::Partial);
    }

    // H-R13-5: Pipe- and comma-separated `Student Finance Inc.` preserves 6 years of Work employment
    for header in [
        "Software Engineer | Student Finance Inc. | Jan 2020 - Dec 2025",
        "Software Engineer, Student Finance Inc., Jan 2020 - Dec 2025",
    ] {
        let cv = format!("Experience\n{header}\nBuilt Python services in production.");
        let tl = parse_timeline(&cv, "2026-12-28", false).unwrap();
        assert!(
            tl.career_years >= 5.5,
            "H-R13-5: `{header}` must preserve 6 work years, got {}",
            tl.career_years
        );
    }

    // H-R13-6 & M-R13-7: Analytical bullet date ranges and `Last modified: 2008-12` stay out of career_years
    let churn_tl = parse_timeline(
        "Experience\nData Analyst at Acme, Jan 2024 - Dec 2024\n- Analyzed customer churn from Jan 2010 - Dec 2024 using Python.",
        "2026-12-28",
        false,
    )
    .unwrap();
    assert!((churn_tl.career_years - 1.0).abs() < 0.1);
    let mod_tl = parse_timeline(
        "Experience\nEngineer at Acme, Jan 2024 - Dec 2024\nBuilt Python tools.\nLast modified: 2008-12",
        "2026-12-28",
        false,
    )
    .unwrap();
    assert!((mod_tl.career_years - 1.0).abs() < 0.1);

    // H-R13-7: R&D manager + `Skills: R` (inventory-only) caps Supported to Partial (0)
    let rd_inv_cv =
        "Experience\nR&D Manager at ChemCorp, Jan 2020 - Dec 2025\nManaged chemists.\nSkills: R";
    let rd_inv_rep = supported_client
        .audit(
            rd_inv_cv,
            "Data Scientist\nRequired\n- 5 years of R or 3 years of Rust",
            "2026-12-28",
            AuditOptions::default(),
        )
        .unwrap();
    assert_eq!(rd_inv_rep.findings[0].label, Label::Partial);
    assert_eq!(rd_inv_rep.score.match_score, 0);

    // H-R13-8: Personal Projects Django app caps paid Python work to Partial (50)
    let proj_django_cv =
        "Personal Projects\nSide App, Jan 2020 - Dec 2025\nBuilt a Django web app.";
    let pd_rep = supported_client
        .audit(
            proj_django_cv,
            "Software Engineer\nRequired\n- Paid professional experience with Python",
            "2026-12-28",
            AuditOptions::default(),
        )
        .unwrap();
    assert_eq!(pd_rep.findings[0].label, Label::Partial);
    assert_eq!(pd_rep.score.match_score, 50);

    // H-R13-9: Denied `backend development` stays Contradicted (0) on `5 years of production JavaScript in backend development`
    let fe_cv = "Experience\nFrontend Engineer at Acme, Jan 2020 - Dec 2025\nBuilt JavaScript interfaces in production. I have never worked on backend development.";
    let fe_rep = contradicted_client
        .audit(
            fe_cv,
            "Software Engineer\nRequired\n- 5 years of production experience with JavaScript in backend development",
            "2026-12-28",
            AuditOptions::default(),
        )
        .unwrap();
    assert_eq!(fe_rep.findings[0].label, Label::Contradicted);
    assert_eq!(fe_rep.score.match_score, 0);

    // H-R13-10: `Go/No-Go` suppresses BOTH capitalized Go tokens
    let gng_sk = analyze_skill(
        "5 years of Go or 3 years of Rust",
        "Experience\nRelease Manager at Acme, Jan 2020 - Dec 2025\nLed Go/No-Go launch decisions.",
    );
    assert!(gng_sk.sub_skills.iter().all(|s| !s.present_in_work));

    // H-R13-11: `unit testing` and `integration testing` cap production Python to Partial (50)
    for sent in [
        "Used Python for unit testing.",
        "Used Python for integration testing.",
    ] {
        let cv = format!("Experience\nEngineer at Acme, Jan 2020 - Dec 2025\n{sent}");
        let rep = supported_client
            .audit(
                &cv,
                "Software Engineer\nRequired\n- Production experience with Python",
                "2026-12-28",
                AuditOptions::default(),
            )
            .unwrap();
        assert_eq!(rep.findings[0].label, Label::Partial);
        assert_eq!(rep.score.match_score, 50);
    }

    // H-R13-12: Grouped `5 years of production experience with Python or (Java and Rust)` passes on 6yr Python
    let py6_cv =
        "Experience\nEngineer at Acme, Jan 2020 - Dec 2025\nBuilt Python services in production.";
    let grp_dur_rep = supported_client
        .audit(
            py6_cv,
            "Software Engineer\nRequired\n- 5 years of production experience with Python or (Java and Rust)",
            "2026-12-28",
            AuditOptions::default(),
        )
        .unwrap();
    assert_eq!(grp_dur_rep.findings[0].label, Label::Supported);
    assert_eq!(grp_dur_rep.score.match_score, 100);

    // H-R13-13, H-R13-14, H-R13-16, M-R13-1..M-R13-4: Credential regressions
    assert_eq!(
        credential_guard(
            Label::Supported,
            "CISSP",
            "CISSP and TS/SCI clearance (both expired)."
        )
        .label,
        Label::Contradicted
    );
    assert_eq!(
        credential_guard(
            Label::Supported,
            "CISSP",
            "I earned CISSP and CISM, which have since expired."
        )
        .label,
        Label::Contradicted
    );
    assert_eq!(
        credential_guard(
            Label::Supported,
            "Either CISSP or CISM, PMP also required for all applicants.",
            "Active CISSP."
        )
        .label,
        Label::NotEvidenced
    );
    assert_eq!(
        credential_guard(
            Label::Supported,
            "PMP and (CISSP or CISM) required for this role.",
            "Active PMP and Active CISSP."
        )
        .label,
        Label::Supported
    );
    assert_eq!(
        credential_guard(
            Label::Supported,
            "AWS Certified Solutions Architect - Associate",
            "AWS Certified Solutions Architect - Associate (Active) / AWS Certified Security - Specialty (Expired)"
        )
        .label,
        Label::Supported
    );
    for poly_fail in [
        "Active TS/SCI clearance. I did not pass the full-scope polygraph.",
        "Active TS/SCI clearance. I failed the full-scope polygraph.",
    ] {
        assert_eq!(
            credential_guard(
                Label::Supported,
                "Active TS/SCI with Full Scope Polygraph",
                poly_fail
            )
            .label,
            Label::Contradicted
        );
    }
    assert_eq!(
        credential_guard(
            Label::Supported,
            "CISSP",
            "Active CISSP (has not yet expired)."
        )
        .label,
        Label::Supported
    );
    assert_eq!(
        credential_guard(
            Label::Supported,
            "For software engineers, CISSP or CISM required.",
            "Built software services."
        )
        .label,
        Label::NotEvidenced
    );
    assert_eq!(
        credential_guard(
            Label::Supported,
            "AWS Certified Solutions Architect - Professional",
            "AWS Certified Solutions Architect - Associate + AWS Certified Security - Specialty"
        )
        .label,
        Label::Partial
    );

    // H-R13-15: Active CISSP satisfies `Python experience or CISSP` even when Python is explicitly denied
    let choice_cv =
        "Experience\nSecurity Engineer at Acme, Jan 2020 - Dec 2025\nI have never used Python. Active CISSP.";
    for req in [
        "Security Engineer\nRequired\n- Python experience or CISSP",
        "Security Engineer\nRequired\n- CISSP or Python experience",
    ] {
        let rep = supported_client
            .audit(choice_cv, req, "2026-12-28", AuditOptions::default())
            .unwrap();
        assert_eq!(rep.findings[0].label, Label::Supported);
        assert_eq!(rep.score.match_score, 100);
    }

    // M-R13-5: `5 years Java 17 and Certified Kubernetes Administrator` preserves Java 17 version in tenure_guard
    let cert_ver_cv = "Experience\nEngineer at OldCorp, Jan 2020 - Dec 2024\nBuilt Java 8 services.\nEngineer at NewCorp, Jan 2025 - Dec 2025\nBuilt Java 17 services.\nCertifications: Certified Kubernetes Administrator (Active).";
    let cv_rep = supported_client
        .audit(
            cert_ver_cv,
            "Backend Engineer\nRequired\n- 5 years of Java 17 and Certified Kubernetes Administrator",
            "2026-12-28",
            AuditOptions::default(),
        )
        .unwrap();
    assert_eq!(cv_rep.findings[0].label, Label::Partial);
    assert_eq!(cv_rep.score.match_score, 0);

    // M-R13-6: 6yr Rust only against `0 years of Python or 3 years of Java` caps Supported to Partial (0) in both orders
    let rust6_cv = "Experience\nRust Engineer at Acme, Jan 2020 - Dec 2025\nBuilt Rust services.";
    for req in [
        "Software Engineer\nRequired\n- 0 years of Python or 3 years of Java",
        "Software Engineer\nRequired\n- 3 years of Java or 0 years of Python",
    ] {
        let rep = supported_client
            .audit(rust6_cv, req, "2026-12-28", AuditOptions::default())
            .unwrap();
        assert_eq!(rep.findings[0].label, Label::Partial);
        assert_eq!(rep.score.match_score, 0);
    }

    // Version evidence strictness: Django alone / bare Python 3 cannot pass Supported for Python 3.10+
    for cv_line in [
        "Built Django web apps in production.",
        "Built Python 3 services in production.",
    ] {
        let cv = format!("Experience\nEngineer at Acme, Jan 2020 - Dec 2025\n{cv_line}");
        let rep = supported_client
            .audit(
                &cv,
                "Software Engineer\nRequired\n- Production experience with Python 3.10+",
                "2026-12-28",
                AuditOptions::default(),
            )
            .unwrap();
        assert_eq!(rep.findings[0].label, Label::Partial);
        assert_eq!(rep.score.match_score, 50);
    }

    // M-R13-10: Strictly O(N) scaling on `CISSP or PMP, item, ..., item, CISM required.` (4,096 items)
    let trail_req = format!("CISSP or PMP, {} CISM required.", "item, ".repeat(4_096));
    let t0 = Instant::now();
    let trail_res = credential_guard(Label::Supported, &trail_req, "Active CISSP.");
    assert_eq!(trail_res.label, Label::NotEvidenced);
    assert!(
        t0.elapsed() < Duration::from_millis(500),
        "M-R13-10: Mandatory clause splitter must scale linearly, took {:?}",
        t0.elapsed()
    );
}

#[test]
fn regression_suite_14_guardrail_pipeline_credential_memory_and_perf_regressions() {
    use localats::{AuditOptions, LocalAts, Policy, ReaderBackend, ReaderInput, ReaderOutput};
    use std::time::{Duration, Instant};

    struct FixedReader {
        logits: [f64; 4],
        calibration: Calibration,
    }
    impl FixedReader {
        fn new(logits: [f64; 4]) -> Self {
            Self {
                logits,
                calibration: Calibration::default(),
            }
        }
    }
    impl ReaderBackend for FixedReader {
        fn tokenizer(&self) -> localats::Result<&ByteLevelBpeTokenizer> {
            static TOK: std::sync::OnceLock<ByteLevelBpeTokenizer> = std::sync::OnceLock::new();
            Ok(TOK.get_or_init(|| {
                let raw = r#"{
                  "version": "1.0",
                  "model": {
                    "type": "BPE",
                    "vocab": {
                      "<s>": 0, "<pad>": 1, "</s>": 2, "<unk>": 3,
                      "a": 4, "b": 5, "c": 6, "d": 7, "e": 8, "f": 9, "g": 10, "h": 11,
                      "i": 12, "j": 13, "k": 14, "l": 15, "m": 16, "n": 17, "o": 18, "p": 19,
                      "q": 20, "r": 21, "s": 22, "t": 23, "u": 24, "v": 25, "w": 26, "x": 27,
                      "y": 28, "z": 29, "Ġ": 30, "Ċ": 31, ".": 32, ",": 33, "-": 34, "'": 35,
                      "0": 36, "1": 37, "2": 38, "3": 39, "4": 40, "5": 41, "6": 42, "7": 43,
                      "8": 44, "9": 45, "A": 46, "B": 47, "C": 48, "D": 49, "E": 50, "F": 51,
                      "G": 52, "H": 53, "I": 54, "J": 55, "K": 56, "L": 57, "M": 58, "N": 59,
                      "O": 60, "P": 61, "Q": 62, "R": 63, "S": 64, "T": 65, "U": 66, "V": 67,
                      "W": 68, "X": 69, "Y": 70, "Z": 71, "/": 72, "+": 73, ":": 74, "(": 75, ")": 76
                    },
                    "merges": []
                  },
                  "added_tokens": [
                    {"id": 0, "content": "<s>", "special": true},
                    {"id": 1, "content": "<pad>", "special": true},
                    {"id": 2, "content": "</s>", "special": true},
                    {"id": 3, "content": "<unk>", "special": true}
                  ]
                }"#;
                ByteLevelBpeTokenizer::from_json_str(raw).unwrap()
            }))
        }
        fn max_tokens(&self) -> usize {
            2048
        }
        fn calibration(&self) -> &Calibration {
            &self.calibration
        }
        fn load(&mut self) -> localats::Result<()> {
            Ok(())
        }
        fn score(&mut self, request: &ReaderInput) -> localats::Result<ReaderOutput> {
            let n_reqs = request.membership.len();
            let seq_len = request.input_ids.len();
            Ok(ReaderOutput {
                bio: vec![[5.0, -5.0, -5.0, -5.0, -5.0]; seq_len],
                support: vec![self.logits; n_reqs],
                evidence: vec![vec![0.0; seq_len]; n_reqs],
                null_evidence_prob: None,
                evidence_null_logits: None,
            })
        }
        fn dispose(&mut self) {}
        fn get_info(&self) -> localats::Result<ModelInfo> {
            Ok(ModelInfo {
                id: "mock-r14".to_string(),
                version: "2.0.0".to_string(),
                backend: "mock".to_string(),
                runtime: "mock".to_string(),
                sha256: "0000000000000000000000000000000000000000000000000000000000000000"
                    .to_string(),
                fallback_reason: None,
            })
        }
    }

    let mut supported_client =
        LocalAts::new(FixedReader::new([6.0, 0.0, -4.0, -4.0]), Policy::Strict).unwrap();
    let mut partial_client =
        LocalAts::new(FixedReader::new([0.0, 6.0, -4.0, -4.0]), Policy::Strict).unwrap();
    let mut contradicted_client =
        LocalAts::new(FixedReader::new([-4.0, -4.0, -4.0, 6.0]), Policy::Strict).unwrap();
    let strict_opts = AuditOptions::default();

    // R14 Regression #1 (`credAlt0,1,2,10` vs control `credAlt11`):
    // Failed, colleague-held, never-passed, or not-currently-held CISSP must NEVER satisfy
    // `Python experience or CISSP` when Python is denied; applicant-held CISSP control stays 100.
    for cv in [
        "Experience\nEngineer at Acme, Jan 2020 - Dec 2025\nI have never used Python. I failed the CISSP exam.",
        "Experience\nEngineer at Acme, Jan 2020 - Dec 2025\nI have never used Python. My colleague holds CISSP.",
        "Experience\nEngineer at Acme, Jan 2020 - Dec 2025\nI have never used Python. I never passed CISSP.",
        "Experience\nEngineer at Acme, Jan 2020 - Dec 2025\nI have never used Python. I do not currently hold CISSP.",
    ] {
        for client in [&mut supported_client, &mut contradicted_client] {
            let rep = client
                .audit(
                    cv,
                    "Security Engineer\nRequired\n- Python experience or CISSP",
                    "2026-12-28",
                    strict_opts.clone(),
                )
                .unwrap();
            assert_eq!(
                rep.findings[0].label,
                Label::Contradicted,
                "R14 credAlt: `{cv}` must stay Contradicted"
            );
            assert_eq!(rep.score.match_score, 0);
        }
    }
    let active_ctrl = contradicted_client
        .audit(
            "Experience\nEngineer at Acme, Jan 2020 - Dec 2025\nI have never used Python. I hold CISSP.",
            "Security Engineer\nRequired\n- Python experience or CISSP",
            "2026-12-28",
            strict_opts.clone(),
        )
        .unwrap();
    assert_eq!(active_ctrl.findings[0].label, Label::Supported);
    assert_eq!(active_ctrl.score.match_score, 100);

    // R14 Regression #2 (`mixed5_0`, `mixed0_0`):
    // Active CISSP must NEVER drop non-credential conjuncts (`8 years of Rust` / `Rust experience`).
    let mixed_cv = "Experience\nEngineer at Acme, Jan 2020 - Dec 2025\nI have never used Python or Rust. Active CISSP.";
    for req in [
        "Engineer\nRequired\n- Python experience or (CISSP and 8 years of Rust) required.",
        "Engineer\nRequired\n- Python experience or (CISSP and Rust experience) required.",
    ] {
        let rep = supported_client
            .audit(mixed_cv, req, "2026-12-28", strict_opts.clone())
            .unwrap();
        assert_eq!(rep.findings[0].label, Label::Contradicted);
        assert_eq!(rep.score.match_score, 0);
    }

    // R14 Regression #3 (`waived1`): Waiver (`or equivalent experience`) is NOT a proven credential.
    let waived_cv = "Experience\nEngineer at Acme, Jan 2020 - Dec 2025\nI have never used Python. I have no CISSP and no equivalent experience.";
    let waived_rep = supported_client
        .audit(
            waived_cv,
            "Engineer\nRequired\n- Python experience or CISSP or equivalent experience required",
            "2026-12-28",
            strict_opts.clone(),
        )
        .unwrap();
    assert_eq!(waived_rep.findings[0].label, Label::Contradicted);
    assert_eq!(waived_rep.score.match_score, 0);

    // R14 Regression #4 (`status2`) & `round13/status8,9`:
    // Independent subject `and I have no PMP` preserves active CISSP; `but both expired` denies both.
    assert_eq!(
        credential_guard(
            Label::Supported,
            "Active CISSP required.",
            "I hold CISSP and I have no PMP."
        )
        .label,
        Label::Supported
    );
    assert_eq!(
        credential_guard(
            Label::Supported,
            "Active CISSP required.",
            "I hold CISSP and CISM, but both expired last year."
        )
        .label,
        Label::Contradicted
    );

    // R14 Regression #5 (`ts0`): Long-form `Top Secret/SCI` clearance stays intact (tier 5).
    assert_eq!(
        credential_guard(
            Label::Supported,
            "Active TS/SCI clearance required.",
            "Active Top Secret/SCI clearance."
        )
        .label,
        Label::Supported
    );

    // R14 `nest0`: `PMP and (Python experience or CISSP)` with active PMP+CISSP and Python denial -> 100;
    // missing PMP -> 0.
    let nest_ok = contradicted_client
        .audit(
            "Experience\nEngineer at Acme, Jan 2020 - Dec 2025\nI have never used Python. Active PMP and CISSP.",
            "Security Engineer\nRequired\n- PMP and (Python experience or CISSP)",
            "2026-12-28",
            strict_opts.clone(),
        )
        .unwrap();
    assert_eq!(nest_ok.findings[0].label, Label::Supported);
    assert_eq!(nest_ok.score.match_score, 100);
    let nest_missing_pmp = supported_client
        .audit(
            "Experience\nEngineer at Acme, Jan 2020 - Dec 2025\nI have never used Python. Active CISSP.",
            "Security Engineer\nRequired\n- PMP and (Python experience or CISSP)",
            "2026-12-28",
            strict_opts.clone(),
        )
        .unwrap();
    assert_ne!(nest_missing_pmp.findings[0].label, Label::Supported);
    assert_eq!(nest_missing_pmp.score.match_score, 0);

    // R14 `mand0_0` / `followup/hold0..2`: Leading obligation before parenthesized OR choice.
    for req in [
        "Must hold (CISSP or CISM).",
        "Must hold an active (CISSP or CISM) certification.",
        "Requires (CISSP or CISM).",
    ] {
        assert_eq!(
            credential_guard(Label::Supported, req, "Active CISSP.").label,
            Label::Supported,
            "R14 mand: `{req}` must accept active CISSP"
        );
    }

    // R14 `deny0` (`never once`), `excl0` (multi-word unknown exclusion `Visual Basic`),
    // `subject0/2/3/4` (fresh subject modifiers `now` / `have been deploying`), `third0..4` (3sg verbs).
    let never_once = contradicted_client
        .audit(
            "Experience\nEngineer at Acme, Jan 2020 - Dec 2025\nI have never once used Python in production.",
            "Engineer\nRequired\n- 5 years of Python",
            "2026-12-28",
            strict_opts.clone(),
        )
        .unwrap();
    assert_eq!(never_once.findings[0].label, Label::Contradicted);
    assert_eq!(never_once.score.match_score, 0);

    let excl_vb = supported_client
        .audit(
            "Experience\nEngineer at Acme, Jan 2020 - Dec 2025\nI deployed Python, not Visual Basic or Rust, in production.",
            "Engineer\nRequired\n- 5 years of Rust",
            "2026-12-28",
            strict_opts.clone(),
        )
        .unwrap();
    assert_eq!(excl_vb.findings[0].label, Label::Contradicted);
    assert_eq!(excl_vb.score.match_score, 0);

    for cv in [
        "Experience\nEngineer at Acme, Jan 2020 - Dec 2025\nI never used Rust and I now deploy Python in production.",
        "Experience\nEngineer at Acme, Jan 2020 - Dec 2025\nI never used Rust and I have been deploying Python in production.",
    ] {
        let rep = supported_client
            .audit(
                cv,
                "Engineer\nRequired\n- Production experience with Python",
                "2026-12-28",
                strict_opts.clone(),
            )
            .unwrap();
        assert_eq!(rep.findings[0].label, Label::Supported);
        assert_eq!(rep.score.match_score, 100);
    }

    for cv in [
        "Experience\nEngineer at Acme, Jan 2020 - Dec 2025\nMy colleague deploys Python in production.",
        "Experience\nEngineer at Acme, Jan 2020 - Dec 2025\nMy colleague uses Python in production.",
    ] {
        let rep = supported_client
            .audit(
                cv,
                "Engineer\nRequired\n- 5 years of Python",
                "2026-12-28",
                strict_opts.clone(),
            )
            .unwrap();
        assert_eq!(rep.findings[0].label, Label::Partial);
        assert_eq!(rep.score.match_score, 0);
    }

    // R14 `history0,1,3,7` + `scope0..2` (Hobbies) + M7 (`Resume updated in 2008-12`, `Last update: 2008-12`):
    for bullet in [
        "- Analyzed staff turnover from Jan 2010 - Dec 2024 using Python.",
        "- Analyzed developer productivity from Jan 2010 - Dec 2024 using Python.",
        "- Analyzed customer churn at Acme from Jan 2010 - Dec 2024 using Python.",
    ] {
        let cv = format!("Experience\nAnalyst at Beta, Jan 2024 - Dec 2024\n{bullet}");
        let tl = parse_timeline(&cv, "2026-12-28", false).unwrap();
        assert!(
            (tl.career_years - 1.0).abs() < 0.05,
            "R14 history: `{bullet}` inflated career_years to {}",
            tl.career_years
        );
    }
    let hobby_cv = "Hobbies\nWeather App, Jan 2020 - Dec 2025\nBuilt a Django weather app.";
    let hobby_tl = parse_timeline(hobby_cv, "2026-12-28", false).unwrap();
    assert_eq!(hobby_tl.career_years, 0.0);
    let hobby_rep = supported_client
        .audit(
            hobby_cv,
            "Engineer\nRequired\n- Paid experience with Python",
            "2026-12-28",
            strict_opts.clone(),
        )
        .unwrap();
    assert_eq!(hobby_rep.findings[0].label, Label::Partial);
    assert_eq!(hobby_rep.score.match_score, 50);

    for meta_line in ["Resume updated in 2008-12", "Last update: 2008-12"] {
        let cv = format!("{meta_line}\nExperience\nEngineer at Acme, Jan 2024 - Dec 2024\nBuilt Python services.");
        let tl = parse_timeline(&cv, "2026-12-28", false).unwrap();
        assert!(
            (tl.career_years - 1.0).abs() < 0.05,
            "M7: `{meta_line}` inflated career_years to {}",
            tl.career_years
        );
    }

    // R14 `go0,1,10` (`Go / No-Go`) & `followup/years0..4` (`Python 5 years of experience`):
    let go_rep = supported_client
        .audit(
            "Experience\nProduct Manager at Acme, Jan 2020 - Dec 2025\nLed Go / No-Go launch decisions.",
            "Engineer\nRequired\n- 5 years of Go",
            "2026-12-28",
            strict_opts.clone(),
        )
        .unwrap();
    assert_eq!(go_rep.findings[0].label, Label::Partial);
    assert_eq!(go_rep.score.match_score, 0);

    let py5_rep = supported_client
        .audit(
            "Experience\nEngineer at Acme, Jan 2020 - Dec 2025\nBuilt Python 3.11 services in production.",
            "Engineer\nRequired\n- Python 5 years of experience",
            "2026-12-28",
            strict_opts.clone(),
        )
        .unwrap();
    assert_eq!(py5_rep.findings[0].label, Label::Supported);
    assert_eq!(py5_rep.score.match_score, 100);

    // R14 `env13..17` (Django in staging + local testing):
    for line in [
        "Deployed Django in staging.",
        "Used Django only in a test environment.",
        "Used Python for local testing.",
        "Used Python for local development.",
    ] {
        let cv = format!("Experience\nEngineer at Acme, Jan 2020 - Dec 2025\n{line}");
        let rep = supported_client
            .audit(
                &cv,
                "Engineer\nRequired\n- Production experience with Python",
                "2026-12-28",
                strict_opts.clone(),
            )
            .unwrap();
        assert_eq!(
            rep.findings[0].label,
            Label::Partial,
            "R14 env: `{line}` must cap production Python to Partial"
        );
        assert_eq!(rep.score.match_score, 50);
    }

    // R14 `version0..2` (unversioned Python vs Python 3.10+) & `versMin0..4` (1yr 3.11 + 5yr unversioned/3/Django):
    let unvers_rep = supported_client
        .audit(
            "Experience\nEngineer at Acme, Jan 2020 - Dec 2025\nBuilt Python services in production.",
            "Engineer\nRequired\n- Production experience with Python 3.10+",
            "2026-12-28",
            strict_opts.clone(),
        )
        .unwrap();
    assert_eq!(unvers_rep.findings[0].label, Label::Partial);
    assert_eq!(unvers_rep.score.match_score, 50);

    for old_line in [
        "Built Python services.",
        "Built Python 3 services.",
        "Built Django services.",
    ] {
        let cv = format!(
            "Experience\nEngineer at Old, Jan 2019 - Dec 2023\n{old_line}\nEngineer at New, Jan 2024 - Dec 2024\nBuilt Python 3.11 services."
        );
        let rep = supported_client
            .audit(
                &cv,
                "Engineer\nRequired\n- 5 years of Python 3.10+",
                "2026-12-28",
                strict_opts.clone(),
            )
            .unwrap();
        assert_eq!(
            rep.findings[0].label,
            Label::Partial,
            "R14 versMin: `{old_line}` must not count toward 5yr Python 3.10+"
        );
        assert_eq!(rep.score.match_score, 0);
    }

    // R14 `followup/dnf2_0,1` & `round13/group0` (outer parens around DNF + Partial rescue):
    let dnf_cv =
        "Experience\nEngineer at Acme, Jan 2020 - Dec 2025\nBuilt Python services in production.";
    for req in [
        "Engineer\nRequired\n- 5 years of production experience with (Python or (Java and Rust))",
        "Engineer\nRequired\n- 5 years of production experience with Python or (Java and Rust)",
    ] {
        for client in [&mut supported_client, &mut partial_client] {
            let rep = client
                .audit(dnf_cv, req, "2026-12-28", strict_opts.clone())
                .unwrap();
            assert_eq!(
                rep.findings[0].label,
                Label::Supported,
                "R14 dnf2/group0: `{req}` must pass Supported"
            );
            assert_eq!(rep.score.match_score, 100);
        }
    }

    // R14 Domain denial on Supported (`round13/backend0`, `followup/domain0_0..4_1`):
    let domain_rep = supported_client
        .audit(
            "Experience\nEngineer at Acme, Jan 2020 - Dec 2025\nBuilt frontend JavaScript apps. I have never worked in backend development.",
            "Engineer\nRequired\n- 5 years of JavaScript in backend development",
            "2026-12-28",
            strict_opts.clone(),
        )
        .unwrap();
    assert_eq!(domain_rep.findings[0].label, Label::Contradicted);
    assert_eq!(domain_rep.score.match_score, 0);

    // R14 Resource & scaling checks:
    // 1. Repeated denied Rust mentions on one line must produce <= 1 denial span linearly.
    let rep_line = format!("I never used {}", "Rust, ".repeat(4_096));
    let sk_mem = analyze_skill("Rust experience", &rep_line);
    assert_eq!(sk_mem.denials.len(), 1);

    // 2. Deeply nested redundant parens (4,096) and plural-expiry chains (4,096) scale linearly.
    let nested_req = format!("{}CISSP{}", "(".repeat(4_096), ")".repeat(4_096));
    let t1 = Instant::now();
    assert_eq!(
        credential_guard(Label::Supported, &nested_req, "Active CISSP.").label,
        Label::Supported
    );
    assert!(
        t1.elapsed() < Duration::from_millis(250),
        "R14 nested parens must scale linearly, took {:?}",
        t1.elapsed()
    );

    let plural_cv = format!("{}CISSP and CISM are both expired.", "PMP, ".repeat(2_048));
    let t2 = Instant::now();
    assert_eq!(
        credential_guard(Label::Supported, "Active CISSP required.", &plural_cv).label,
        Label::Contradicted
    );
    assert!(
        t2.elapsed() < Duration::from_millis(500),
        "R14 plural-expiry chain must scale linearly, took {:?}",
        t2.elapsed()
    );
}

#[test]
fn regression_suite_15_guardrail_credential_tenure_and_scaling_regressions() {
    use localats::{AuditOptions, LocalAts, Policy, ReaderBackend, ReaderInput, ReaderOutput};
    use std::time::{Duration, Instant};

    struct FixedReader {
        logits: [f64; 4],
        calibration: Calibration,
    }
    impl FixedReader {
        fn new(logits: [f64; 4]) -> Self {
            Self {
                logits,
                calibration: Calibration::default(),
            }
        }
    }
    impl ReaderBackend for FixedReader {
        fn tokenizer(&self) -> localats::Result<&ByteLevelBpeTokenizer> {
            static TOK: std::sync::OnceLock<ByteLevelBpeTokenizer> = std::sync::OnceLock::new();
            Ok(TOK.get_or_init(|| {
                let raw = r#"{
                  "version": "1.0",
                  "model": {
                    "type": "BPE",
                    "vocab": {
                      "<s>": 0, "<pad>": 1, "</s>": 2, "<unk>": 3,
                      "a": 4, "b": 5, "c": 6, "d": 7, "e": 8, "f": 9, "g": 10, "h": 11,
                      "i": 12, "j": 13, "k": 14, "l": 15, "m": 16, "n": 17, "o": 18, "p": 19,
                      "q": 20, "r": 21, "s": 22, "t": 23, "u": 24, "v": 25, "w": 26, "x": 27,
                      "y": 28, "z": 29, "Ġ": 30, "Ċ": 31, ".": 32, ",": 33, "-": 34, "'": 35,
                      "0": 36, "1": 37, "2": 38, "3": 39, "4": 40, "5": 41, "6": 42, "7": 43,
                      "8": 44, "9": 45, "A": 46, "B": 47, "C": 48, "D": 49, "E": 50, "F": 51,
                      "G": 52, "H": 53, "I": 54, "J": 55, "K": 56, "L": 57, "M": 58, "N": 59,
                      "O": 60, "P": 61, "Q": 62, "R": 63, "S": 64, "T": 65, "U": 66, "V": 67,
                      "W": 68, "X": 69, "Y": 70, "Z": 71, "/": 72, "+": 73, ":": 74, "(": 75, ")": 76
                    },
                    "merges": []
                  },
                  "added_tokens": [
                    {"id": 0, "content": "<s>", "special": true},
                    {"id": 1, "content": "<pad>", "special": true},
                    {"id": 2, "content": "</s>", "special": true},
                    {"id": 3, "content": "<unk>", "special": true}
                  ]
                }"#;
                ByteLevelBpeTokenizer::from_json_str(raw).unwrap()
            }))
        }
        fn max_tokens(&self) -> usize {
            2048
        }
        fn calibration(&self) -> &Calibration {
            &self.calibration
        }
        fn load(&mut self) -> localats::Result<()> {
            Ok(())
        }
        fn score(&mut self, request: &ReaderInput) -> localats::Result<ReaderOutput> {
            let n_reqs = request.membership.len();
            let seq_len = request.input_ids.len();
            Ok(ReaderOutput {
                bio: vec![[5.0, -5.0, -5.0, -5.0, -5.0]; seq_len],
                support: vec![self.logits; n_reqs],
                evidence: vec![vec![0.0; seq_len]; n_reqs],
                null_evidence_prob: None,
                evidence_null_logits: None,
            })
        }
        fn dispose(&mut self) {}
        fn get_info(&self) -> localats::Result<ModelInfo> {
            Ok(ModelInfo {
                id: "mock-r15".to_string(),
                version: "2.0.0".to_string(),
                backend: "mock".to_string(),
                runtime: "mock".to_string(),
                sha256: "0000000000000000000000000000000000000000000000000000000000000000"
                    .to_string(),
                fallback_reason: None,
            })
        }
    }

    let mut supported_client =
        LocalAts::new(FixedReader::new([6.0, 0.0, -4.0, -4.0]), Policy::Strict).unwrap();
    let mut partial_client =
        LocalAts::new(FixedReader::new([0.0, 6.0, -4.0, -4.0]), Policy::Strict).unwrap();
    let mut contradicted_client =
        LocalAts::new(FixedReader::new([-4.0, -4.0, -4.0, 6.0]), Policy::Strict).unwrap();

    // 1. `focus/must1`, `must0`, `must2/6/7`, `must3`: mandatory conjuncts after `in addition to`,
    // trailing `, ... also required`, and unrecognized obligations (`US citizenship`, `passport`,
    // `driver's license`) must NEVER be erased by a credential choice.
    let must1_cv =
        "Experience\nEngineer at Acme, Jan 2020 - Dec 2025\nI have never used Python. Active CISSP.";
    let must1_rep = contradicted_client
        .audit(
            must1_cv,
            "Engineer\nRequired\n- An active (CISSP or CISM) certification is required in addition to 8 years of Python experience.",
            "2026-12-28",
            AuditOptions::default(),
        )
        .unwrap();
    assert_eq!(must1_rep.findings[0].label, Label::Contradicted);
    assert_eq!(must1_rep.score.match_score, 0);

    let must3_cv =
        "Experience\nEngineer at Acme, Jan 2020 - Dec 2025\nI have never used Rust. Active CISSP.";
    let must3_rep = contradicted_client
        .audit(
            must3_cv,
            "Engineer\nRequired\n- Either CISSP or CISM, 8 years of Rust also required.",
            "2026-12-28",
            AuditOptions::default(),
        )
        .unwrap();
    assert_eq!(must3_rep.findings[0].label, Label::Contradicted);
    assert_eq!(must3_rep.score.match_score, 0);

    for req in [
        "Engineer\nRequired\n- Python experience or (CISSP and US citizenship)",
        "Engineer\nRequired\n- Python experience or (CISSP and valid passport)",
        "Engineer\nRequired\n- Python experience or (CISSP and driver's license)",
    ] {
        let rep = contradicted_client
            .audit(must1_cv, req, "2026-12-28", AuditOptions::default())
            .unwrap();
        assert_eq!(rep.findings[0].label, Label::Contradicted);
        assert_eq!(rep.score.match_score, 0);
    }

    // 2. `r15/alt6,8` (recently expired), `r15/alt0` (`but it expired`), `r15/alt2` (`Our director`),
    // `r15/alt11` (`have not taken`), and `r15/ts0,1,2,6` (rejected/applying/ineligible/refused TS/SCI).
    for cv in [
        "Experience\nEngineer at Acme, Jan 2020 - Dec 2025\nI have never used Python. CISSP and CISM have recently expired.",
        "Experience\nEngineer at Acme, Jan 2020 - Dec 2025\nI have never used Python. I hold CISSP, but it expired last year.",
        "Experience\nEngineer at Acme, Jan 2020 - Dec 2025\nI have never used Python. Our director holds CISSP.",
        "Experience\nEngineer at Acme, Jan 2020 - Dec 2025\nI have never used Python. I have not taken the CISSP exam.",
    ] {
        let rep = contradicted_client
            .audit(
                cv,
                "Engineer\nRequired\n- Python experience or CISSP",
                "2026-12-28",
                AuditOptions::default(),
            )
            .unwrap();
        assert_eq!(rep.findings[0].label, Label::Contradicted, "failed on: {cv}");
        assert_eq!(rep.score.match_score, 0);
    }
    for cv in [
        "Experience\nEngineer at Acme, Jan 2020 - Dec 2025\nI have never used Python. My application for Top Secret/SCI clearance was rejected.",
        "Experience\nEngineer at Acme, Jan 2020 - Dec 2025\nI have never used Python. I am applying for Top Secret/SCI clearance.",
        "Experience\nEngineer at Acme, Jan 2020 - Dec 2025\nI have never used Python. I am ineligible for Top Secret/SCI clearance.",
        "Experience\nEngineer at Acme, Jan 2020 - Dec 2025\nI have never used Python. My Top Secret/SCI clearance was refused.",
    ] {
        let rep = contradicted_client
            .audit(
                cv,
                "Engineer\nRequired\n- Python experience or active TS/SCI clearance",
                "2026-12-28",
                AuditOptions::default(),
            )
            .unwrap();
        assert_eq!(rep.findings[0].label, Label::Contradicted, "failed on: {cv}");
        assert_eq!(rep.score.match_score, 0);
    }

    // 3. `r15/cert2,4,5,7,9`: Unrelated actions & `"other certifications"` must NOT taint active CISSP.
    for cv in [
        "I hold CISSP and worked with a security engineer.",
        "I hold an active CISSP, but both of my other certifications expired.",
        "I hold CISSP and taught a security workshop.",
    ] {
        assert_eq!(
            credential_guard(Label::Supported, "Active CISSP required.", cv).label,
            Label::Supported,
            "R15 cert control regressed on: {cv}"
        );
    }

    // 4. `focus/dnf0_*` & `r15/short0_0`: 3-month cap, boss actor, and `lack production experience`.
    for line in [
        "I used Python in production for only three months.",
        "My boss deployed Python in production.",
        "I lack production experience with Python.",
    ] {
        let cv = format!("Experience\nEngineer at Acme, Jan 2020 - Dec 2025\n{line}");
        let rep = partial_client
            .audit(
                &cv,
                "Engineer\nRequired\n- 5 years of production experience with Python or (Java and Rust)",
                "2026-12-28",
                AuditOptions::default(),
            )
            .unwrap();
        assert_ne!(
            rep.findings[0].label,
            Label::Supported,
            "R15 dnf0 must not rescue `{line}` to Supported"
        );
        assert_eq!(rep.score.match_score, 0);
    }
    let short_multi = partial_client
        .audit(
            "Experience\nEngineer at Acme, Jan 2020 - Dec 2025\nI used Python in production for only three months.",
            "Engineer\nRequired\n- 5 years of production Python or 3 years of Rust",
            "2026-12-28",
            AuditOptions::default(),
        )
        .unwrap();
    assert_ne!(short_multi.findings[0].label, Label::Supported);
    assert_eq!(short_multi.score.match_score, 0);

    // 5. `focus/domain0_0`, `domain1_1`: Unrelated Excel/Ruby denials must NOT contradict Python backend.
    for extra in [
        "I have never used Excel for accounting.",
        "I have never used Ruby for backend development.",
    ] {
        let cv = format!(
            "Experience\nBackend Engineer at Acme, Jan 2020 - Dec 2025\nBuilt Python services for backend development. {extra}"
        );
        let rep = supported_client
            .audit(
                &cv,
                "Engineer\nRequired\n- 5 years of Python for backend development",
                "2026-12-28",
                AuditOptions::default(),
            )
            .unwrap();
        assert_eq!(
            rep.findings[0].label,
            Label::Supported,
            "regressed on: {extra}"
        );
        assert_eq!(rep.score.match_score, 100);
    }

    // 6. `r15/subject10,11,13`: First-person contractor & `for client work` stay Supported (100).
    for line in [
        "I was a contractor working with Python in production.",
        "I deployed Python in production for client work.",
    ] {
        let cv = format!("Experience\nEngineer at Acme, Jan 2020 - Dec 2025\n{line}");
        let rep = supported_client
            .audit(
                &cv,
                "Engineer\nRequired\n- Production experience with Python",
                "2026-12-28",
                AuditOptions::default(),
            )
            .unwrap();
        assert_eq!(
            rep.findings[0].label,
            Label::Supported,
            "regressed on: {line}"
        );
        assert_eq!(rep.score.match_score, 100);
    }

    // 7. `r15/job0..3`: Role titles beginning with gerunds keep full 6 years.
    for title in [
        "Reporting Analyst at Acme, Jan 2020 - Dec 2024",
        "Modeling Engineer at Acme, Jan 2020 - Dec 2024",
        "Monitoring Engineer at Acme, Jan 2020 - Dec 2024",
        "Forecasting Analyst at Acme, Jan 2020 - Dec 2024",
    ] {
        let cv = format!(
            "Experience\n{title}\nBuilt Python services.\nEngineer at Beta, Jan 2025 - Dec 2025"
        );
        let tl = parse_timeline(&cv, "2026-12-28", false).unwrap();
        assert!(
            (tl.career_years - 6.0).abs() < 0.05,
            "R15 job title `{title}` lost tenure: {}",
            tl.career_years
        );
    }

    // 8. `focus/year0_2` (`Python 3 years`), `focus/version0_1,0_4` (hobby/edu 3.11),
    // `r15/go0..2` (`Go / No Go`, `Go to Market`, `Go Live`), `r15/duration3` (`(3yr Java or 8yr Rust)`).
    let py3_dur = supported_client
        .audit(
            "Experience\nEngineer at Acme, Jan 2020 - Dec 2025\nBuilt Python services in production.",
            "Engineer\nRequired\n- Python 3 years of experience",
            "2026-12-28",
            AuditOptions::default(),
        )
        .unwrap();
    assert_eq!(py3_dur.findings[0].label, Label::Supported);
    assert_eq!(py3_dur.score.match_score, 100);

    let hobby_ver = supported_client
        .audit(
            "Experience\nEngineer at Acme, Jan 2020 - Dec 2025\nBuilt Python services.\nHobbies\nBuilt a Python 3.11 weather app.",
            "Engineer\nRequired\n- 5 years of Python 3.10+",
            "2026-12-28",
            AuditOptions::default(),
        )
        .unwrap();
    assert_eq!(hobby_ver.findings[0].label, Label::Partial);
    assert_eq!(hobby_ver.score.match_score, 0);

    for line in [
        "Led Go / No Go launch decisions.",
        "Owned Go to Market strategy.",
        "Managed Go Live planning.",
    ] {
        let cv = format!("Experience\nPM at Acme, Jan 2020 - Dec 2025\n{line}");
        let rep = supported_client
            .audit(
                &cv,
                "Engineer\nRequired\n- 5 years of Go",
                "2026-12-28",
                AuditOptions::default(),
            )
            .unwrap();
        assert_eq!(
            rep.findings[0].label,
            Label::Partial,
            "regressed on: {line}"
        );
        assert_eq!(rep.score.match_score, 0);
    }

    let wrapped_dur = supported_client
        .audit(
            "Experience\nEngineer at Acme, Jan 2020 - Dec 2025\nBuilt Python and Rust services.",
            "Engineer\nRequired\n- (3 years of Java or 8 years of Rust)",
            "2026-12-28",
            AuditOptions::default(),
        )
        .unwrap();
    assert_eq!(wrapped_dur.findings[0].label, Label::Partial);
    assert_eq!(wrapped_dur.score.match_score, 0);
    assert_eq!(
        wrapped_dur.findings[0].duration.as_ref().unwrap().required,
        8.0
    );

    // 9. R15 scaling: grouped skill DNF, alternating plural statuses, redundant skill parens.
    let dnf_budget = if cfg!(debug_assertions) {
        Duration::from_secs(4)
    } else {
        Duration::from_millis(500)
    };
    let parens_budget = if cfg!(debug_assertions) {
        Duration::from_secs(2)
    } else {
        Duration::from_millis(250)
    };
    let dnf_req = format!(
        "{} ({}(Java and Rust))",
        "alpha ".repeat(1_024),
        "R or ".repeat(1_024)
    );
    let t0 = Instant::now();
    let _ = analyze_skill(&dnf_req, "Experience\nBuilt Rust and Java services.");
    assert!(
        t0.elapsed() < dnf_budget,
        "R15 grouped skill DNF must stay linear, took {:?}",
        t0.elapsed()
    );

    let alt_cv = "PMP are expired, CKA are pending, ".repeat(2_048);
    let t1 = Instant::now();
    let _ = credential_guard(Label::Supported, "Active PMP required.", &alt_cv);
    assert!(
        t1.elapsed() < dnf_budget,
        "R15 alternating plural statuses must scale linearly, took {:?}",
        t1.elapsed()
    );

    let skill_parens = format!(
        "{}Python or (Java and Rust){}",
        "(".repeat(4_096),
        ")".repeat(4_096)
    );
    let t2 = Instant::now();
    let _ = analyze_skill(&skill_parens, "Experience\nBuilt Python services.");
    assert!(
        t2.elapsed() < parens_budget,
        "R15 redundant skill parens must scale linearly, took {:?}",
        t2.elapsed()
    );
}

#[test]
fn regression_suite_16_guardrail_credential_tenure_and_shared_memory_regressions() {
    use localats::LocalAts;
    use std::time::{Duration, Instant};

    struct FixedReader {
        logits: [f64; 4],
        calibration: Calibration,
    }
    impl FixedReader {
        fn new(logits: [f64; 4]) -> Self {
            Self {
                logits,
                calibration: Calibration::default(),
            }
        }
    }
    impl ReaderBackend for FixedReader {
        fn tokenizer(&self) -> localats::Result<&ByteLevelBpeTokenizer> {
            static TOK: std::sync::OnceLock<ByteLevelBpeTokenizer> = std::sync::OnceLock::new();
            Ok(TOK.get_or_init(|| {
                let raw = r#"{
                  "version": "1.0",
                  "model": {
                    "type": "BPE",
                    "vocab": {
                      "<s>": 0, "<pad>": 1, "</s>": 2, "<unk>": 3,
                      "a": 4, "b": 5, "c": 6, "d": 7, "e": 8, "f": 9, "g": 10, "h": 11,
                      "i": 12, "j": 13, "k": 14, "l": 15, "m": 16, "n": 17, "o": 18, "p": 19,
                      "q": 20, "r": 21, "s": 22, "t": 23, "u": 24, "v": 25, "w": 26, "x": 27,
                      "y": 28, "z": 29, "Ġ": 30, "Ċ": 31, ".": 32, ",": 33, "-": 34, "'": 35,
                      "0": 36, "1": 37, "2": 38, "3": 39, "4": 40, "5": 41, "6": 42, "7": 43,
                      "8": 44, "9": 45, "A": 46, "B": 47, "C": 48, "D": 49, "E": 50, "F": 51,
                      "G": 52, "H": 53, "I": 54, "J": 55, "K": 56, "L": 57, "M": 58, "N": 59,
                      "O": 60, "P": 61, "Q": 62, "R": 63, "S": 64, "T": 65, "U": 66, "V": 67,
                      "W": 68, "X": 69, "Y": 70, "Z": 71, "/": 72, "+": 73, ":": 74, "(": 75, ")": 76
                    },
                    "merges": []
                  },
                  "added_tokens": [
                    {"id": 0, "content": "<s>", "special": true},
                    {"id": 1, "content": "<pad>", "special": true},
                    {"id": 2, "content": "</s>", "special": true},
                    {"id": 3, "content": "<unk>", "special": true}
                  ]
                }"#;
                ByteLevelBpeTokenizer::from_json_str(raw).unwrap()
            }))
        }
        fn max_tokens(&self) -> usize {
            2048
        }
        fn calibration(&self) -> &Calibration {
            &self.calibration
        }
        fn load(&mut self) -> localats::Result<()> {
            Ok(())
        }
        fn score(&mut self, request: &ReaderInput) -> localats::Result<ReaderOutput> {
            let n_reqs = request.membership.len();
            let seq_len = request.input_ids.len();
            Ok(ReaderOutput {
                bio: vec![[5.0, -5.0, -5.0, -5.0, -5.0]; seq_len],
                support: vec![self.logits; n_reqs],
                evidence: vec![vec![0.0; seq_len]; n_reqs],
                null_evidence_prob: None,
                evidence_null_logits: None,
            })
        }
        fn dispose(&mut self) {}
        fn get_info(&self) -> localats::Result<ModelInfo> {
            Ok(ModelInfo {
                id: "mock-r16".to_string(),
                version: "2.0.0".to_string(),
                backend: "mock".to_string(),
                runtime: "mock".to_string(),
                sha256: "0000000000000000000000000000000000000000000000000000000000000000"
                    .to_string(),
                fallback_reason: None,
            })
        }
    }

    let mut supported_client =
        LocalAts::new(FixedReader::new([6.0, 0.0, -4.0, -4.0]), Policy::Strict).unwrap();
    let mut partial_client =
        LocalAts::new(FixedReader::new([0.0, 6.0, -4.0, -4.0]), Policy::Strict).unwrap();
    let mut contradicted_client =
        LocalAts::new(FixedReader::new([-4.0, -4.0, -4.0, 6.0]), Policy::Strict).unwrap();

    // 1. `r15/ts2` & `r16/clear2,4,7`: Exact phrasing for clearance non-qualification, never
    // granted, and awaiting must NEVER promote Contradicted to Supported.
    for clearance_stmt in [
        "I do not qualify for Top Secret/SCI clearance.",
        "I am not qualified for TS/SCI clearance.",
        "I was never granted TS/SCI clearance.",
        "I am awaiting TS/SCI clearance.",
    ] {
        let cv = format!(
            "Experience\nEngineer at Acme, Jan 2020 - Dec 2025\nI have never used Python. {clearance_stmt}"
        );
        let rep = contradicted_client
            .audit(
                &cv,
                "Software Engineer\nRequired\n- Python experience or active TS/SCI clearance required.",
                "2026-12-28",
                AuditOptions::default(),
            )
            .unwrap();
        assert_eq!(
            rep.findings[0].label,
            Label::Contradicted,
            "clearance must stay Contradicted for: {clearance_stmt}"
        );
        assert_eq!(rep.score.match_score, 0);
    }

    // 2. `r15/alt3,13,15,18` & `r16/cred0,1,4,5,7,8,9,10,17,19,23,24`: Order-independent third-party,
    // pending, suspended, non-possession, and denied credential phrases must stay Contradicted.
    for cred_stmt in [
        "I trained CISSP holders.",
        "I did not sit the CISSP exam.",
        "I paid for my colleague to take the CISSP exam.",
        "I have never used CISSP.",
        "My manager holds PMP and CISSP.",
        "My manager holds CISSP and PMP.",
        "Our director holds CISM and CISSP.",
        "Our director holds CISSP and CISM.",
        "I am applying for CISM and CISSP.",
        "I am applying for CISSP and CISM.",
        "My CISSP and CISM have been suspended.",
        "I hold CISSP, but it was suspended.",
        "I tutored CISSP candidates.",
        "I hold PMP and do not hold CISM and CISSP.",
        "CISSP is required for my role.",
        "I declined the CISSP exam.",
    ] {
        let cv = format!(
            "Experience\nEngineer at Acme, Jan 2020 - Dec 2025\nI have never used Python. {cred_stmt}"
        );
        let rep = contradicted_client
            .audit(
                &cv,
                "Software Engineer\nRequired\n- Python experience or CISSP certification required.",
                "2026-12-28",
                AuditOptions::default(),
            )
            .unwrap();
        assert_eq!(
            rep.findings[0].label,
            Label::Contradicted,
            "credential alternative must NOT promote for: {cred_stmt}"
        );
        assert_eq!(rep.score.match_score, 0);
    }

    // `r16/cred14,15`: Unrelated expired clearance / other certifications must NOT poison active CISSP.
    for active_stmt in [
        "I hold CISSP and my security clearance expired.",
        "I hold CISSP and both of my other certifications expired.",
    ] {
        let cv = format!(
            "Experience\nEngineer at Acme, Jan 2020 - Dec 2025\nI have never used Python. {active_stmt}"
        );
        let rep = contradicted_client
            .audit(
                &cv,
                "Software Engineer\nRequired\n- Python experience or CISSP certification required.",
                "2026-12-28",
                AuditOptions::default(),
            )
            .unwrap();
        assert_eq!(
            rep.findings[0].label,
            Label::Supported,
            "active CISSP must survive unrelated expiry: {active_stmt}"
        );
        assert_eq!(rep.score.match_score, 100);
    }

    // 3. `r16/mixed0_0` & `r16/both0_0,2_0,3_1`: Preserve modal obligations after comma and
    // `, plus` / comma-paren mandatory conjuncts.
    let mixed0 = contradicted_client
        .audit(
            "Experience\nEngineer at Acme, Jan 2020 - Dec 2025\nI have never used Python. Active CISSP. I have no passport.",
            "Software Engineer\nRequired\n- Python experience or CISSP, applicants must also have a valid passport.",
            "2026-12-28",
            AuditOptions::default(),
        )
        .unwrap();
    assert_eq!(mixed0.findings[0].label, Label::Contradicted);
    assert_eq!(mixed0.score.match_score, 0);

    for req in [
        "PMP required, plus (CISSP or CISM).",
        "PMP, (CISSP or CISM) required.",
    ] {
        let rep = supported_client
            .audit(
                "Experience\nEngineer at Acme, Jan 2020 - Dec 2025\nActive PMP and CISSP.",
                &format!("Software Engineer\nRequired\n- {req}"),
                "2026-12-28",
                AuditOptions::default(),
            )
            .unwrap();
        assert_eq!(rep.findings[0].label, Label::Supported, "req: {req}");
        assert_eq!(rep.score.match_score, 100);
    }

    let both3_1 = supported_client
        .audit(
            "Experience\nEngineer at Acme, Jan 2020 - Dec 2025\nActive CISSP.",
            "Software Engineer\nRequired\n- Either CISSP or CISM, you must also hold PMP.",
            "2026-12-28",
            AuditOptions::default(),
        )
        .unwrap();
    assert_eq!(both3_1.findings[0].label, Label::NotEvidenced);
    assert_eq!(both3_1.score.match_score, 0);

    // 4. `focus/dnf0_4,1_4`, `r15/subject1,4,7,9,16`, `r16/scope0,1,2,17,21`: Third-party actor
    // modifiers (`alone`, `external vendor`, `solely responsible`, `platform team`) and negated
    // involvement/history must NEVER earn tenure or rescue Contradicted.
    for bad_stmt in [
        "My manager alone used Python in production.",
        "My director alone used Python in production.",
        "Our external vendor alone deployed Python in production.",
        "My colleague was solely responsible for deploying Python in production.",
        "The platform team deployed Python in production.",
        "I have never been involved in deploying Python in production.",
        "I have no history of deploying Python in production.",
    ] {
        let cv = format!("Experience\nEngineer at Acme, Jan 2020 - Dec 2025\n{bad_stmt}");
        for req in [
            "5 years of production experience with Python or (Java and Rust)",
            "5 years of production experience with Python or 3 years of Rust",
        ] {
            let rep_s = supported_client
                .audit(
                    &cv,
                    &format!("Software Engineer\nRequired\n- {req}"),
                    "2026-12-28",
                    AuditOptions::default(),
                )
                .unwrap();
            assert_ne!(
                rep_s.findings[0].label,
                Label::Supported,
                "Supported must be capped for `{bad_stmt}` on `{req}`"
            );
            assert_eq!(rep_s.score.match_score, 0);

            let rep_c = contradicted_client
                .audit(
                    &cv,
                    &format!("Software Engineer\nRequired\n- {req}"),
                    "2026-12-28",
                    AuditOptions::default(),
                )
                .unwrap();
            assert_ne!(
                rep_c.findings[0].label,
                Label::Supported,
                "Contradicted must NOT rescue for `{bad_stmt}` on `{req}`"
            );
            assert_eq!(rep_c.score.match_score, 0);
        }
    }

    // 5. `focus/domain0_3,1_3`: Third-party domain denial must NOT negate candidate's own work.
    for req in [
        "5 years of Python for backend development",
        "5 years of backend development with Python",
    ] {
        let rep = supported_client
            .audit(
                "Experience\nEngineer at Acme, Jan 2020 - Dec 2025\nI developed backend services with Python in production for six years. My colleague has never worked in backend development.",
                &format!("Software Engineer\nRequired\n- {req}"),
                "2026-12-28",
                AuditOptions::default(),
            )
            .unwrap();
        assert_eq!(rep.findings[0].label, Label::Supported, "req: {req}");
        assert_eq!(rep.score.match_score, 100);
    }

    // 6. `r15/duration5` & `r16/logic0_0..2_3,4_1,7_2,9_2`: Parenthesized conjunctive durations,
    // outer mandatory skills around duration choices, nested paren OR inside duration branch, and
    // unrecognized-skill branches.
    let dur5 = supported_client
        .audit(
            "Experience\nEngineer at Acme, Jan 2020 - Dec 2025\nDeveloped Python and Rust services in production.",
            "Software Engineer\nRequired\n- (3 years of Python and 8 years of Rust)",
            "2026-12-28",
            AuditOptions::default(),
        )
        .unwrap();
    assert_eq!(dur5.findings[0].label, Label::Partial);
    assert_eq!(dur5.score.match_score, 0);
    assert_eq!(dur5.findings[0].duration.as_ref().unwrap().required, 8.0);

    for req in [
        "Must have (3 years of Java or 5 years of Rust) and Python",
        "(3 years of Java or 5 years of Rust) and Python",
        "Python and (3 years of Java or 5 years of Rust)",
    ] {
        let rep_denied = contradicted_client
            .audit(
                "Experience\nEngineer at Acme, Jan 2020 - Dec 2025\nBuilt Java services. I have never used Python.",
                &format!("Software Engineer\nRequired\n- {req}"),
                "2026-12-28",
                AuditOptions::default(),
            )
            .unwrap();
        assert_eq!(
            rep_denied.findings[0].label,
            Label::Contradicted,
            "outer denied Python must stay Contradicted: {req}"
        );
        assert_eq!(rep_denied.score.match_score, 0);

        let rep_missing = supported_client
            .audit(
                "Experience\nEngineer at Acme, Jan 2020 - Dec 2025\nBuilt Java services.",
                &format!("Software Engineer\nRequired\n- {req}"),
                "2026-12-28",
                AuditOptions::default(),
            )
            .unwrap();
        assert_eq!(
            rep_missing.findings[0].label,
            Label::Partial,
            "outer missing Python must cap Supported: {req}"
        );
        assert_eq!(rep_missing.score.match_score, 0);
    }

    let logic7_2 = partial_client
        .audit(
            "Experience\nEngineer at Acme, Jan 2020 - Dec 2025\nBuilt Python services in production.",
            "Software Engineer\nRequired\n- 5 years of (Python or (Java and Rust)) or 8 years of Go",
            "2026-12-28",
            AuditOptions::default(),
        )
        .unwrap();
    assert_eq!(logic7_2.findings[0].label, Label::Supported);
    assert_eq!(logic7_2.score.match_score, 100);

    let logic9_2 = supported_client
        .audit(
            "Experience\nEngineer at Acme, Jan 2020 - Dec 2025\nBuilt Python services in production.",
            "Software Engineer\nRequired\n- Production experience with Python and (Java or (COBOL and Fortran))",
            "2026-12-28",
            AuditOptions::default(),
        )
        .unwrap();
    assert_eq!(logic9_2.findings[0].label, Label::Partial);

    // 7. `r16/time0,3,6,8`, `r16/vers0,2,5`, `r16/scope6,7,10,12,13,15`: Per-skill/per-version
    // exposure duration caps, weeks, and strict upper bounds.
    for (stmt, req) in [
        (
            "Used Rust for six years and Python for only three months.",
            "5 years of experience with Python",
        ),
        (
            "I used Python for three months and Java for five years.",
            "5 years of experience with Python",
        ),
        (
            "Used Python for less than five years.",
            "5 years of experience with Python",
        ),
        (
            "Used Python for only three weeks.",
            "5 years of experience with Python",
        ),
        (
            "Used Java 8 in production. Used Java 17 in production for only three months.",
            "5 years of experience with Java 17",
        ),
        (
            "Used Java 8 in production for six years. Used Java 17 in production for only three months.",
            "5 years of experience with Java 17",
        ),
        (
            "Used Java in production. Used Java 17 for only three months.",
            "5 years of experience with Java 17",
        ),
        (
            "I used Python in production for less than five years.",
            "5 years of production experience with Python or (Java and Rust)",
        ),
        (
            "I used Python in production for under five years.",
            "5 years of production experience with Python or (Java and Rust)",
        ),
        (
            "I used Python in production for less than 60 months.",
            "5 years of production experience with Python or (Java and Rust)",
        ),
        (
            "I used Python in production for only 3 weeks.",
            "5 years of production experience with Python or (Java and Rust)",
        ),
        (
            "I used Rust for six years and Python in production for only three months.",
            "5 years of production experience with Python or (Java and Rust)",
        ),
    ] {
        let cv = format!("Experience\nEngineer at Acme, Jan 2020 - Dec 2025\n{stmt}");
        let rep = supported_client
            .audit(
                &cv,
                &format!("Software Engineer\nRequired\n- {req}"),
                "2026-12-28",
                AuditOptions::default(),
            )
            .unwrap();
        assert_eq!(
            rep.findings[0].label,
            Label::Partial,
            "exposure cap failed for `{stmt}` against `{req}`"
        );
        assert_eq!(rep.score.match_score, 0);
    }

    // 8. `r16/job1,5,6`: Reporting Analyst / Monitoring Engineer with `from` retains 6 career
    // years, while roleless dated Skills inventory earns 0 career years.
    for role_line in [
        "Reporting Analyst at Acme from Jan 2020 - Dec 2024",
        "Monitoring Engineer at Acme from Jan 2020 - Dec 2024",
    ] {
        let cv = format!(
            "Experience\n{role_line}\nBuilt Python services in production.\nSoftware Engineer at Beta, Jan 2025 - Dec 2025\nBuilt Python services in production."
        );
        let tl = parse_timeline(&cv, "2026-12-28", false).unwrap();
        assert!(
            (tl.career_years - 6.0).abs() < 0.05,
            "expected 6.0 career years for `{role_line}`, got {}",
            tl.career_years
        );
    }
    let skills_dated_tl =
        parse_timeline("Skills\nPython (Jan 2020 - Dec 2025)", "2026-12-28", false).unwrap();
    assert_eq!(skills_dated_tl.career_years, 0.0);

    // 9. R16 scaling: Recognized shared skill prefix + large parenthesized OR must stay O(P + B).
    let shared_req = format!(
        "{}({}(Java and Rust))",
        "Go and ".repeat(768),
        "R or ".repeat(768)
    );
    let shared_cv = "Experience\nEngineer at Acme, Jan 2020 - Dec 2025\nI deployed Rust.";
    let t_shared = Instant::now();
    let _ = analyze_skill(&shared_req, shared_cv);
    let shared_tl = parse_timeline(shared_cv, "2026-12-28", false).unwrap();
    let _ = tenure_guard(
        Label::Partial,
        &format!("5 years of {shared_req}"),
        &shared_tl,
        &TenureContext {
            resume: Some(shared_cv),
            required_skill_ids: None,
            denied: false,
        },
    );
    assert!(
        t_shared.elapsed() < Duration::from_secs(2),
        "R16 recognized shared prefix + DNF must stay O(P + B), took {:?}",
        t_shared.elapsed()
    );
}

#[test]
fn regression_suite_17_mixed_cred_exposure_timeline_and_duration_scaling_regressions() {
    use localats::LocalAts;
    use std::time::{Duration, Instant};

    struct FixedReader {
        logits: [f64; 4],
        calibration: Calibration,
    }
    impl FixedReader {
        fn new(logits: [f64; 4]) -> Self {
            Self {
                logits,
                calibration: Calibration::default(),
            }
        }
    }
    impl ReaderBackend for FixedReader {
        fn tokenizer(&self) -> localats::Result<&ByteLevelBpeTokenizer> {
            static TOK: std::sync::OnceLock<ByteLevelBpeTokenizer> = std::sync::OnceLock::new();
            Ok(TOK.get_or_init(|| {
                let raw = r#"{
                  "version": "1.0",
                  "model": {
                    "type": "BPE",
                    "vocab": {
                      "<s>": 0, "<pad>": 1, "</s>": 2, "<unk>": 3,
                      "a": 4, "b": 5, "c": 6, "d": 7, "e": 8, "f": 9, "g": 10, "h": 11,
                      "i": 12, "j": 13, "k": 14, "l": 15, "m": 16, "n": 17, "o": 18, "p": 19,
                      "q": 20, "r": 21, "s": 22, "t": 23, "u": 24, "v": 25, "w": 26, "x": 27,
                      "y": 28, "z": 29, "Ġ": 30, "Ċ": 31, ".": 32, ",": 33, "-": 34, "'": 35,
                      "0": 36, "1": 37, "2": 38, "3": 39, "4": 40, "5": 41, "6": 42, "7": 43,
                      "8": 44, "9": 45, "A": 46, "B": 47, "C": 48, "D": 49, "E": 50, "F": 51,
                      "G": 52, "H": 53, "I": 54, "J": 55, "K": 56, "L": 57, "M": 58, "N": 59,
                      "O": 60, "P": 61, "Q": 62, "R": 63, "S": 64, "T": 65, "U": 66, "V": 67,
                      "W": 68, "X": 69, "Y": 70, "Z": 71, "/": 72, "+": 73, ":": 74, "(": 75, ")": 76
                    },
                    "merges": []
                  },
                  "added_tokens": [
                    {"id": 0, "content": "<s>", "special": true},
                    {"id": 1, "content": "<pad>", "special": true},
                    {"id": 2, "content": "</s>", "special": true},
                    {"id": 3, "content": "<unk>", "special": true}
                  ]
                }"#;
                ByteLevelBpeTokenizer::from_json_str(raw).unwrap()
            }))
        }
        fn max_tokens(&self) -> usize {
            2048
        }
        fn calibration(&self) -> &Calibration {
            &self.calibration
        }
        fn load(&mut self) -> localats::Result<()> {
            Ok(())
        }
        fn score(&mut self, request: &ReaderInput) -> localats::Result<ReaderOutput> {
            let n_reqs = request.membership.len();
            let seq_len = request.input_ids.len();
            Ok(ReaderOutput {
                bio: vec![[5.0, -5.0, -5.0, -5.0, -5.0]; seq_len],
                support: vec![self.logits; n_reqs],
                evidence: vec![vec![0.0; seq_len]; n_reqs],
                null_evidence_prob: None,
                evidence_null_logits: None,
            })
        }
        fn dispose(&mut self) {}
        fn get_info(&self) -> localats::Result<ModelInfo> {
            Ok(ModelInfo {
                id: "mock-r17".to_string(),
                version: "2.0.0".to_string(),
                backend: "mock".to_string(),
                runtime: "mock".to_string(),
                sha256: "0000000000000000000000000000000000000000000000000000000000000000"
                    .to_string(),
                fallback_reason: None,
            })
        }
    }

    let mut supported_client =
        LocalAts::new(FixedReader::new([6.0, 0.0, -4.0, -4.0]), Policy::Strict).unwrap();
    let mut partial_client =
        LocalAts::new(FixedReader::new([0.0, 6.0, -4.0, -4.0]), Policy::Strict).unwrap();
    let mut contradicted_client =
        LocalAts::new(FixedReader::new([-4.0, -4.0, -4.0, 6.0]), Policy::Strict).unwrap();

    // 1. Mixed alternative regression (`focus/must6`, `secondary/credit7_2` vs `credit5_2`):
    // Unrecognized credential arms MUST NOT suppress `explicit_skill_denial` when the credential
    // arm is not proven satisfied, while a genuinely satisfied credential pair still passes.
    let must6_cv = "Experience\nEngineer at Acme, Jan 2020 - Dec 2025\nI have never used Python. Active CISSP. I have no passport.";
    let must6_jd =
        "Software Engineer\nRequired\n- Python experience or (CISSP and an active passport) required.";
    for client in [&mut supported_client, &mut partial_client] {
        let rep = client
            .audit(must6_cv, must6_jd, "2026-12-28", AuditOptions::default())
            .unwrap();
        assert_eq!(rep.findings[0].label, Label::Contradicted);
        assert_eq!(rep.score.match_score, 0);
    }

    let credit7_cv = "Experience\nEngineer at Acme, Jan 2020 - Dec 2025\nI have never used Python. I hold an active CISSP and CISM.";
    let credit_jd = "Software Engineer\nRequired\n- Experience with Python or (CISSP and PMP)";
    let credit7_rep = supported_client
        .audit(credit7_cv, credit_jd, "2026-12-28", AuditOptions::default())
        .unwrap();
    assert_eq!(credit7_rep.findings[0].label, Label::Contradicted);
    assert_eq!(credit7_rep.score.match_score, 0);

    let credit5_cv = "Experience\nEngineer at Acme, Jan 2020 - Dec 2025\nI have never used Python. I hold an active CISSP and PMP.";
    let credit5_rep = contradicted_client
        .audit(credit5_cv, credit_jd, "2026-12-28", AuditOptions::default())
        .unwrap();
    assert_eq!(credit5_rep.findings[0].label, Label::Supported);
    assert_eq!(credit5_rep.score.match_score, 100);

    // 2. Denied/third-party/non-possession credentials (`extras/ts0,ts2`, `cred0..3,18,19,29`, `r14/status6`).
    let ts_rep = contradicted_client
        .audit(
            "Experience\nEngineer at Acme, Jan 2020 - Dec 2025\nI have never used Python. I have not been granted TS/SCI clearance.",
            "Software Engineer\nRequired\n- Python experience or active TS/SCI clearance required.",
            "2026-12-28",
            AuditOptions::default(),
        )
        .unwrap();
    assert_eq!(ts_rep.findings[0].label, Label::Contradicted);
    assert_eq!(ts_rep.score.match_score, 0);

    for stmt in [
        "My manager holds PMP and a valid CISSP.",
        "My manager holds PMP and active CISSP.",
        "Active CISSP is required for my role.",
        "My job requires CISSP.",
        "I have applied for CISM and CISSP.",
    ] {
        let cv = format!(
            "Experience\nEngineer at Acme, Jan 2020 - Dec 2025\nI have never used Python. {stmt}"
        );
        let rep = contradicted_client
            .audit(
                &cv,
                "Software Engineer\nRequired\n- Python experience or CISSP certification required.",
                "2026-12-28",
                AuditOptions::default(),
            )
            .unwrap();
        assert_eq!(
            rep.findings[0].label,
            Label::Contradicted,
            "must stay Contradicted for: {stmt}"
        );
        assert_eq!(rep.score.match_score, 0);
    }

    assert_eq!(
        credential_guard(
            Label::Supported,
            "Active CISSP required.",
            "Active CISSP and CISM (both expired)."
        )
        .label,
        Label::Contradicted
    );

    // 3. Negated work, third-party appositives, and slash-separated exclusions
    // (`extras/subject2,7,8`, `r14/excl6`).
    for stmt in [
        "I was not involved in deploying Python in production.",
        "I was never responsible for deploying Python in production.",
        "My manager, not me, deployed Python in production.",
    ] {
        let cv = format!("Experience\nEngineer at Acme, Jan 2020 - Dec 2025\n{stmt}");
        let jd = "Software Engineer\nRequired\n- 5 years of production experience with Python or (Java and Rust)";
        let rep_c = contradicted_client
            .audit(&cv, jd, "2026-12-28", AuditOptions::default())
            .unwrap();
        assert_ne!(rep_c.findings[0].label, Label::Supported, "stmt: {stmt}");
        assert_eq!(rep_c.score.match_score, 0);
        let rep_s = supported_client
            .audit(&cv, jd, "2026-12-28", AuditOptions::default())
            .unwrap();
        assert_ne!(rep_s.findings[0].label, Label::Supported, "stmt: {stmt}");
        assert_eq!(rep_s.score.match_score, 0);
    }

    let excl6 = contradicted_client
        .audit(
            "Experience\nEngineer at Acme, Jan 2020 - Dec 2025\nI deployed Python, not COBOL / Rust, in production.",
            "Software Engineer\nRequired\n- 5 years of production experience with Rust",
            "2026-12-28",
            AuditOptions::default(),
        )
        .unwrap();
    assert_eq!(excl6.findings[0].label, Label::Contradicted);
    assert_eq!(excl6.score.match_score, 0);

    // 4. Exposure attribution, article/half/compound durations (`extras/time0,1,2,15,19`, `months0`).
    for (stmt, req, expected) in [
        (
            "I used Python and Rust for only three months and Java for six years.",
            "5 years of experience with Python",
            Label::Partial,
        ),
        (
            "I used Rust and Python for only three months and Java for six years.",
            "5 years of experience with Python",
            Label::Partial,
        ),
        (
            "I used Python for only a week.",
            "5 years of experience with Python",
            Label::Partial,
        ),
        (
            "I used Python for four and a half years.",
            "5 years of experience with Python",
            Label::Partial,
        ),
        (
            "I used Python for five years and six months.",
            "5.5 years of experience with Python",
            Label::Supported,
        ),
    ] {
        let cv = format!("Experience\nEngineer at Acme, Jan 2020 - Dec 2025\n{stmt}");
        let rep = supported_client
            .audit(
                &cv,
                &format!("Software Engineer\nRequired\n- {req}"),
                "2026-12-28",
                AuditOptions::default(),
            )
            .unwrap();
        assert_eq!(
            rep.findings[0].label, expected,
            "exposure mismatch for `{stmt}` against `{req}`"
        );
    }

    // 5. Punctuated / wrapped / `+`-suffixed conjunctive durations (`extras/logic0,1,7,9`).
    for req in [
        "(3 years of Java and 8 years of Rust).",
        "Must have (3 years of Java and 8 years of Rust)",
        "(3+ years of Java and 8+ years of Rust)",
    ] {
        let rep = supported_client
            .audit(
                "Experience\nEngineer at Acme, Jan 2020 - Dec 2025\nI developed Java, Rust and Python services in production.",
                &format!("Software Engineer\nRequired\n- {req}"),
                "2026-12-28",
                AuditOptions::default(),
            )
            .unwrap();
        assert_eq!(rep.findings[0].label, Label::Partial, "req: {req}");
        assert_eq!(rep.score.match_score, 0);
        assert_eq!(rep.findings[0].duration.as_ref().unwrap().required, 8.0);
    }

    // 6. Timeline (`secondary/skills7,8` and `secondary/role1,12`).
    for skills_cv in [
        "Skills\nPython at home (Jan 2020 - Dec 2025)",
        "Skills\nPython at an intermediate level (Jan 2020 - Dec 2025)",
    ] {
        let tl = parse_timeline(skills_cv, "2026-12-28", false).unwrap();
        assert_eq!(
            tl.career_years, 0.0,
            "Skills line must not count as employment: {skills_cv}"
        );
    }
    for role_line in [
        "Reporting Analyst at Acme Data from Jan 2020 - Dec 2024",
        "Reporting Analyst II at Acme from Jan 2020 - Dec 2024",
    ] {
        let cv = format!(
            "Experience\n{role_line}\nBuilt Python services in production.\nSoftware Engineer at Beta, Jan 2025 - Dec 2025\nBuilt Python services in production."
        );
        let tl = parse_timeline(&cv, "2026-12-28", false).unwrap();
        assert!(
            (tl.career_years - 6.0).abs() < 0.05,
            "expected 6.0 years for `{role_line}`, got {}",
            tl.career_years
        );
    }

    // 7. R17 scaling: Distinct versioned prefixes with outer/inner duration choices and sibling parens.
    let n = 256usize;
    let distinct_prefix: String = (1..=n).map(|i| format!("Java {} and ", 1000 + i)).collect();
    let cv = "Experience\nEngineer at Acme, Jan 2020 - Dec 2025\nI deployed Rust.";
    let tl = parse_timeline(cv, "2026-12-28", false).unwrap();

    let outer_req = format!(
        "{distinct_prefix}({}3 years of Rust)",
        "5 years of R or ".repeat(n)
    );
    let t_outer = Instant::now();
    let _ = tenure_guard(
        Label::Supported,
        &outer_req,
        &tl,
        &TenureContext {
            resume: Some(cv),
            required_skill_ids: None,
            denied: false,
        },
    );
    assert!(
        t_outer.elapsed() < Duration::from_secs(2),
        "R17 outer distinct-prefix duration choice must stay O(P + B), took {:?}",
        t_outer.elapsed()
    );

    let inner_req = format!(
        "3 years of {distinct_prefix}({}(Java and Rust)) or 8 years of Python",
        "R or ".repeat(n)
    );
    let t_inner = Instant::now();
    let _ = analyze_skill(&inner_req, cv);
    assert!(
        t_inner.elapsed() < Duration::from_secs(2),
        "R17 inner distinct-prefix duration choice must stay O(P + B), took {:?}",
        t_inner.elapsed()
    );

    let parens_req = format!(
        "{}3 years of Java and 5 years of Rust",
        "(zz) ".repeat(2_048)
    );
    let t_parens = Instant::now();
    let _ = analyze_skill(&parens_req, cv);
    assert!(
        t_parens.elapsed() < Duration::from_secs(1),
        "R17 sibling parens before durations must stay O(N), took {:?}",
        t_parens.elapsed()
    );
}

#[test]
fn regression_suite_18_cred_mixed_alt_exposure_compound_and_inventory_regressions() {
    use localats::LocalAts;

    struct FixedReader {
        logits: [f64; 4],
        calibration: Calibration,
    }
    impl FixedReader {
        fn new(logits: [f64; 4]) -> Self {
            Self {
                logits,
                calibration: Calibration::default(),
            }
        }
    }
    impl ReaderBackend for FixedReader {
        fn tokenizer(&self) -> localats::Result<&ByteLevelBpeTokenizer> {
            static TOK: std::sync::OnceLock<ByteLevelBpeTokenizer> = std::sync::OnceLock::new();
            Ok(TOK.get_or_init(|| {
                let raw = r#"{
                  "version": "1.0",
                  "model": {
                    "type": "BPE",
                    "vocab": {
                      "<s>": 0, "<pad>": 1, "</s>": 2, "<unk>": 3,
                      "a": 4, "b": 5, "c": 6, "d": 7, "e": 8, "f": 9, "g": 10, "h": 11,
                      "i": 12, "j": 13, "k": 14, "l": 15, "m": 16, "n": 17, "o": 18, "p": 19,
                      "q": 20, "r": 21, "s": 22, "t": 23, "u": 24, "v": 25, "w": 26, "x": 27,
                      "y": 28, "z": 29, "Ġ": 30, "Ċ": 31, ".": 32, ",": 33, "-": 34, "'": 35,
                      "0": 36, "1": 37, "2": 38, "3": 39, "4": 40, "5": 41, "6": 42, "7": 43,
                      "8": 44, "9": 45, "A": 46, "B": 47, "C": 48, "D": 49, "E": 50, "F": 51,
                      "G": 52, "H": 53, "I": 54, "J": 55, "K": 56, "L": 57, "M": 58, "N": 59,
                      "O": 60, "P": 61, "Q": 62, "R": 63, "S": 64, "T": 65, "U": 66, "V": 67,
                      "W": 68, "X": 69, "Y": 70, "Z": 71, "/": 72, "+": 73, ":": 74, "(": 75, ")": 76
                    },
                    "merges": []
                  },
                  "added_tokens": [
                    {"id": 0, "content": "<s>", "special": true},
                    {"id": 1, "content": "<pad>", "special": true},
                    {"id": 2, "content": "</s>", "special": true},
                    {"id": 3, "content": "<unk>", "special": true}
                  ]
                }"#;
                ByteLevelBpeTokenizer::from_json_str(raw).unwrap()
            }))
        }
        fn max_tokens(&self) -> usize {
            2048
        }
        fn calibration(&self) -> &Calibration {
            &self.calibration
        }
        fn load(&mut self) -> localats::Result<()> {
            Ok(())
        }
        fn score(&mut self, request: &ReaderInput) -> localats::Result<ReaderOutput> {
            let n_reqs = request.membership.len();
            let seq_len = request.input_ids.len();
            Ok(ReaderOutput {
                bio: vec![[5.0, -5.0, -5.0, -5.0, -5.0]; seq_len],
                support: vec![self.logits; n_reqs],
                evidence: vec![vec![0.0; seq_len]; n_reqs],
                null_evidence_prob: None,
                evidence_null_logits: None,
            })
        }
        fn dispose(&mut self) {}
        fn get_info(&self) -> localats::Result<ModelInfo> {
            Ok(ModelInfo {
                id: "mock-r18".to_string(),
                version: "2.0.0".to_string(),
                backend: "mock".to_string(),
                runtime: "mock".to_string(),
                sha256: "0000000000000000000000000000000000000000000000000000000000000000"
                    .to_string(),
                fallback_reason: None,
            })
        }
    }

    let mut supported_client =
        LocalAts::new(FixedReader::new([6.0, 0.0, -4.0, -4.0]), Policy::Strict).unwrap();
    let mut partial_client =
        LocalAts::new(FixedReader::new([0.0, 6.0, -4.0, -4.0]), Policy::Strict).unwrap();
    let mut contradicted_client =
        LocalAts::new(FixedReader::new([-4.0, -4.0, -4.0, 6.0]), Policy::Strict).unwrap();

    // 1. `r18/cred0,1,5,9`, `extras/cred4,5`, `extras/ts5,6`: Contractions, requirement-infinitive,
    // coordinated role requirements, discussion-only, third-party `alone`, and `waiting for`.
    for (stmt, req) in [
        (
            "I've applied for CISM and CISSP.",
            "Python experience or CISSP certification required.",
        ),
        (
            "I\u{2019}ve applied for CISM and CISSP.",
            "Python experience or CISSP certification required.",
        ),
        (
            "My job requires me to hold CISSP.",
            "Python experience or CISSP certification required.",
        ),
        (
            "My role requires CISM and CISSP.",
            "Python experience or CISSP certification required.",
        ),
        (
            "My manager alone holds CISSP.",
            "Python experience or CISSP certification required.",
        ),
        (
            "My manager and I discussed CISSP.",
            "Python experience or CISSP certification required.",
        ),
        (
            "I am waiting for TS/SCI clearance.",
            "Python experience or active TS/SCI clearance required.",
        ),
        (
            "I am still waiting for TS/SCI clearance.",
            "Python experience or active TS/SCI clearance required.",
        ),
    ] {
        let cv = format!(
            "Experience\nEngineer at Acme, Jan 2020 - Dec 2025\nI have never used Python. {stmt}"
        );
        let rep = contradicted_client
            .audit(
                &cv,
                &format!("Software Engineer\nRequired\n- {req}"),
                "2026-12-28",
                AuditOptions::default(),
            )
            .unwrap();
        assert_eq!(
            rep.findings[0].label,
            Label::Contradicted,
            "must stay Contradicted for: {stmt}"
        );
        assert_eq!(rep.score.match_score, 0);
    }

    // 2. `extras/mixed0_2` (valid passport + CISSP survives), `extras/mixed0_0` (no passport fails),
    // and `r18/alt2_0` (COBOL + Fortran survives).
    let mixed0_2_cv = "Experience\nEngineer at Acme, Jan 2020 - Dec 2025\nI have never used Python. Active CISSP. I have a valid passport.";
    let mixed0_jd =
        "Software Engineer\nRequired\n- Python experience or (CISSP and a valid passport) required.";
    let mixed0_2_s = supported_client
        .audit(
            mixed0_2_cv,
            mixed0_jd,
            "2026-12-28",
            AuditOptions::default(),
        )
        .unwrap();
    assert_eq!(mixed0_2_s.findings[0].label, Label::Supported);
    assert_eq!(mixed0_2_s.score.match_score, 100);
    let mixed0_2_p = partial_client
        .audit(
            mixed0_2_cv,
            mixed0_jd,
            "2026-12-28",
            AuditOptions::default(),
        )
        .unwrap();
    assert_eq!(mixed0_2_p.findings[0].label, Label::Partial);
    assert_eq!(mixed0_2_p.score.match_score, 50);

    let alt2_0_s = supported_client
        .audit(
            "Experience\nEngineer at Acme, Jan 2020 - Dec 2025\nI have never used Python. I developed COBOL and Fortran services in production.",
            "Software Engineer\nRequired\n- Experience with Python or (COBOL and Fortran)",
            "2026-12-28",
            AuditOptions::default(),
        )
        .unwrap();
    assert_eq!(alt2_0_s.findings[0].label, Label::Supported);
    assert_eq!(alt2_0_s.score.match_score, 100);

    // 3. `extras/subject10` & `r18/sub5`: Negated participation & parenthesized third-party actor.
    for stmt in [
        "I did not participate in deploying Python in production.",
        "My manager (not me) deployed Python in production.",
    ] {
        let cv = format!("Experience\nEngineer at Acme, Jan 2020 - Dec 2025\n{stmt}");
        let jd = "Software Engineer\nRequired\n- 5 years of production experience with Python or (Java and Rust)";
        let rep_c = contradicted_client
            .audit(&cv, jd, "2026-12-28", AuditOptions::default())
            .unwrap();
        assert_ne!(rep_c.findings[0].label, Label::Supported, "stmt: {stmt}");
        assert_eq!(rep_c.score.match_score, 0);
    }

    // 4. `extras/time10`, `r18/time6,11,14`, `r18/half0,2`: `plus`, `four and a half`, `and six
    // years of Rust`, `days`, and `half a year`.
    for (stmt, req) in [
        (
            "I used Python for three months plus Rust for six years.",
            "5 years of experience with Python",
        ),
        (
            "I used Python for four and a half years and Java for six years.",
            "5 years of experience with Python",
        ),
        (
            "I used Python for three months and six years of Rust.",
            "5 years of experience with Python",
        ),
        (
            "I used Python for only two days.",
            "5 years of experience with Python",
        ),
        (
            "I used Python for half a year.",
            "1 year of experience with Python",
        ),
    ] {
        let cv = format!("Experience\nEngineer at Acme, Jan 2020 - Dec 2025\n{stmt}");
        let rep = supported_client
            .audit(
                &cv,
                &format!("Software Engineer\nRequired\n- {req}"),
                "2026-12-28",
                AuditOptions::default(),
            )
            .unwrap();
        assert_eq!(
            rep.findings[0].label,
            Label::Partial,
            "exposure cap failed for `{stmt}` against `{req}`"
        );
        assert_eq!(rep.score.match_score, 0);
    }

    // 5. `r18/logic10_1`: Compound conjunctive duration branch inside OR disjunction.
    let logic10_1 = supported_client
        .audit(
            "Experience\nEngineer at Acme, Jan 2020 - Dec 2025\nBuilt Java and Rust services for six years.",
            "Software Engineer\nRequired\n- (3 years of Java and 8 years of Rust) or 9 years of Java",
            "2026-12-28",
            AuditOptions::default(),
        )
        .unwrap();
    assert_eq!(logic10_1.findings[0].label, Label::Partial);
    assert_eq!(logic10_1.score.match_score, 0);

    // 6. `secondary/skills10,11`: `Languages` heading & `SQL Developer` tool under `Skills`.
    for cv in [
        "Languages\nPython (Jan 2020 - Dec 2025)",
        "Skills\nPython, SQL Developer (Jan 2020 - Dec 2025)",
    ] {
        let tl = parse_timeline(cv, "2026-12-28", false).unwrap();
        assert_eq!(
            tl.career_years, 0.0,
            "inventory must yield 0 employment years: {cv}"
        );
    }
}

#[test]
fn regression_suite_19_cred_alt_negation_compound_and_inventory_regressions() {
    use localats::LocalAts;
    use std::time::{Duration, Instant};

    struct FixedReader {
        logits: [f64; 4],
        calibration: Calibration,
    }
    impl FixedReader {
        fn new(logits: [f64; 4]) -> Self {
            Self {
                logits,
                calibration: Calibration::default(),
            }
        }
    }
    impl ReaderBackend for FixedReader {
        fn tokenizer(&self) -> localats::Result<&ByteLevelBpeTokenizer> {
            static TOK: std::sync::OnceLock<ByteLevelBpeTokenizer> = std::sync::OnceLock::new();
            Ok(TOK.get_or_init(|| {
                let raw = r#"{
                  "version": "1.0",
                  "model": {
                    "type": "BPE",
                    "vocab": {
                      "<s>": 0, "<pad>": 1, "</s>": 2, "<unk>": 3,
                      "a": 4, "b": 5, "c": 6, "d": 7, "e": 8, "f": 9, "g": 10, "h": 11,
                      "i": 12, "j": 13, "k": 14, "l": 15, "m": 16, "n": 17, "o": 18, "p": 19,
                      "q": 20, "r": 21, "s": 22, "t": 23, "u": 24, "v": 25, "w": 26, "x": 27,
                      "y": 28, "z": 29, "Ġ": 30, "Ċ": 31, ".": 32, ",": 33, "-": 34, "'": 35,
                      "0": 36, "1": 37, "2": 38, "3": 39, "4": 40, "5": 41, "6": 42, "7": 43,
                      "8": 44, "9": 45, "A": 46, "B": 47, "C": 48, "D": 49, "E": 50, "F": 51,
                      "G": 52, "H": 53, "I": 54, "J": 55, "K": 56, "L": 57, "M": 58, "N": 59,
                      "O": 60, "P": 61, "Q": 62, "R": 63, "S": 64, "T": 65, "U": 66, "V": 67,
                      "W": 68, "X": 69, "Y": 70, "Z": 71, "/": 72, "+": 73, ":": 74, "(": 75, ")": 76
                    },
                    "merges": []
                  },
                  "added_tokens": [
                    {"id": 0, "content": "<s>", "special": true},
                    {"id": 1, "content": "<pad>", "special": true},
                    {"id": 2, "content": "</s>", "special": true},
                    {"id": 3, "content": "<unk>", "special": true}
                  ]
                }"#;
                ByteLevelBpeTokenizer::from_json_str(raw).unwrap()
            }))
        }
        fn max_tokens(&self) -> usize {
            2048
        }
        fn calibration(&self) -> &Calibration {
            &self.calibration
        }
        fn load(&mut self) -> localats::Result<()> {
            Ok(())
        }
        fn score(&mut self, request: &ReaderInput) -> localats::Result<ReaderOutput> {
            let n_reqs = request.membership.len();
            let seq_len = request.input_ids.len();
            Ok(ReaderOutput {
                bio: vec![[5.0, -5.0, -5.0, -5.0, -5.0]; seq_len],
                support: vec![self.logits; n_reqs],
                evidence: vec![vec![0.0; seq_len]; n_reqs],
                null_evidence_prob: None,
                evidence_null_logits: None,
            })
        }
        fn dispose(&mut self) {}
        fn get_info(&self) -> localats::Result<ModelInfo> {
            Ok(ModelInfo {
                id: "mock-r19".to_string(),
                version: "2.0.0".to_string(),
                backend: "mock".to_string(),
                runtime: "mock".to_string(),
                sha256: "0000000000000000000000000000000000000000000000000000000000000000"
                    .to_string(),
                fallback_reason: None,
            })
        }
    }

    let mut supported_client =
        LocalAts::new(FixedReader::new([6.0, 0.0, -4.0, -4.0]), Policy::Strict).unwrap();
    let mut partial_client =
        LocalAts::new(FixedReader::new([0.0, 6.0, -4.0, -4.0]), Policy::Strict).unwrap();
    let mut contradicted_client =
        LocalAts::new(FixedReader::new([-4.0, -4.0, -4.0, 6.0]), Policy::Strict).unwrap();

    // 1. `r18/cred8,27`, `r18/ts12`, `r19/cred0,6,10`: Obligation, auxiliary-have discussion,
    // `yet to be granted`, parenthesized third-party `(not me)`, and contracted `I've been waiting`.
    for (stmt, req) in [
        (
            "I am required to hold CISSP.",
            "Python experience or CISSP certification required.",
        ),
        (
            "I am required to have an active CISSP.",
            "Python experience or CISSP certification required.",
        ),
        (
            "TS/SCI clearance has yet to be granted.",
            "Python experience or active TS/SCI clearance required.",
        ),
        (
            "I have discussed CISSP.",
            "Python experience or CISSP certification required.",
        ),
        (
            "My manager (not me) holds CISSP.",
            "Python experience or CISSP certification required.",
        ),
        (
            "I\u{2019}ve been waiting for CISM and CISSP.",
            "Python experience or CISSP certification required.",
        ),
    ] {
        let cv = format!(
            "Experience\nEngineer at Acme, Jan 2020 - Dec 2025\nI have never used Python. {stmt}"
        );
        let rep = contradicted_client
            .audit(
                &cv,
                &format!("Software Engineer\nRequired\n- {req}"),
                "2026-12-28",
                AuditOptions::default(),
            )
            .unwrap();
        assert_eq!(
            rep.findings[0].label,
            Label::Contradicted,
            "must stay Contradicted for: {stmt}"
        );
        assert_eq!(rep.score.match_score, 0);
    }
    // Positive control: genuine possession still passes.
    let cred_ok = contradicted_client
        .audit(
            "Experience\nEngineer at Acme, Jan 2020 - Dec 2025\nI have never used Python. I hold CISSP.",
            "Software Engineer\nRequired\n- Python experience or CISSP certification required.",
            "2026-12-28",
            AuditOptions::default(),
        )
        .unwrap();
    assert_eq!(cred_ok.findings[0].label, Label::Supported);
    assert_eq!(cred_ok.score.match_score, 100);

    // 2. `r18/alt1_0`, `r19/alt4`, `r19/alt7`, `r19/pass2`: Plain and grouped unrecognized ORs.
    let alt1_0 = supported_client
        .audit(
            "Experience\nEngineer at Acme, Jan 2020 - Dec 2025\nI have never used Python. I developed COBOL and Fortran services in production.",
            "Software Engineer\nRequired\n- Experience with Python or COBOL",
            "2026-12-28",
            AuditOptions::default(),
        )
        .unwrap();
    assert_eq!(alt1_0.findings[0].label, Label::Supported);
    assert_eq!(alt1_0.score.match_score, 100);

    for (stmt, req) in [
        (
            "I have never used Python. My role requires COBOL and Fortran.",
            "Experience with Python or (COBOL and Fortran)",
        ),
        (
            "I have never used Python. I developed COBOL. My manager knows Fortran.",
            "Experience with Python or (COBOL and Fortran)",
        ),
        (
            "I have never used Python. Active CISSP. My manager has a valid passport.",
            "Python experience or (CISSP and a valid passport) required.",
        ),
    ] {
        let cv = format!("Experience\nEngineer at Acme, Jan 2020 - Dec 2025\n{stmt}");
        let jd = format!("Software Engineer\nRequired\n- {req}");
        for client in [&mut supported_client, &mut partial_client] {
            let rep = client
                .audit(&cv, &jd, "2026-12-28", AuditOptions::default())
                .unwrap();
            assert_eq!(
                rep.findings[0].label,
                Label::Contradicted,
                "must fail for `{stmt}` against `{req}`"
            );
            assert_eq!(rep.score.match_score, 0);
        }
    }

    // 3. `r18/sub10,11`, `r19/den7`: Negated `help`, `nothing to do with`, third-party `participated`.
    for stmt in [
        "I did not help deploy Python in production.",
        "I had nothing to do with deploying Python in production.",
        "My manager participated in deploying Python in production.",
    ] {
        let cv = format!("Experience\nEngineer at Acme, Jan 2020 - Dec 2025\n{stmt}");
        let jd = "Software Engineer\nRequired\n- 5 years of production experience with Python or (Java and Rust)";
        for client in [
            &mut contradicted_client,
            &mut partial_client,
            &mut supported_client,
        ] {
            let rep = client
                .audit(&cv, jd, "2026-12-28", AuditOptions::default())
                .unwrap();
            assert_ne!(
                rep.findings[0].label,
                Label::Supported,
                "must not earn Supported for: {stmt}"
            );
            assert_eq!(rep.score.match_score, 0);
        }
    }

    // 4. `r18/time21,26,23` & `r18/logic5_1`: `+`, `then`, `four-and-a-half`, tight `+` conjunct.
    for stmt in [
        "I used Python for 3 months + Rust for 6 years.",
        "I used Python for three months then Rust for six years.",
        "I used Python for four-and-a-half years.",
    ] {
        let cv = format!("Experience\nEngineer at Acme, Jan 2020 - Dec 2025\n{stmt}");
        let rep = supported_client
            .audit(
                &cv,
                "Software Engineer\nRequired\n- 5 years of experience with Python",
                "2026-12-28",
                AuditOptions::default(),
            )
            .unwrap();
        assert_eq!(rep.findings[0].label, Label::Partial, "stmt: {stmt}");
        assert_eq!(rep.score.match_score, 0);
    }
    let logic5_1 = supported_client
        .audit(
            "Experience\nEngineer at Acme, Jan 2020 - Dec 2025\nBuilt Java and Rust services for six years.",
            "Software Engineer\nRequired\n- (3 years of Java+8 years of Rust)",
            "2026-12-28",
            AuditOptions::default(),
        )
        .unwrap();
    assert_eq!(logic5_1.findings[0].label, Label::Partial);
    assert_eq!(logic5_1.score.match_score, 0);
    assert_eq!(
        logic5_1.findings[0].duration.as_ref().unwrap().required,
        8.0
    );

    // 5. `r19/inv1,15`: `Programming Languages` heading and comma-separated tool under `Skills`.
    for cv in [
        "Programming Languages\nPython (Jan 2020 - Dec 2025)",
        "Skills\nSQL Developer, Python (Jan 2020 - Dec 2025)",
    ] {
        let tl = parse_timeline(cv, "2026-12-28", false).unwrap();
        assert_eq!(
            tl.career_years, 0.0,
            "inventory must yield 0 career years: {cv}"
        );
    }
    // Control: pipe-separated real job entry under `Skills` keeps career years.
    let qa_tl = parse_timeline("Skills\nQA Tester | 2016 - 2020", "2026-12-28", false).unwrap();
    assert_eq!(qa_tl.career_years, 5.0);

    // 6. R19 `compound19` scaling: 256 repeated compound durations must run linearly.
    let compound_cv = format!(
        "Experience\nEngineer at Acme, Jan 2020 - Dec 2025\nI used Python for three months and {}.",
        vec!["one year and two months of Rust"; 256].join(" and ")
    );
    let tl = parse_timeline(&compound_cv, "2026-12-28", false).unwrap();
    let t0 = Instant::now();
    let tg = tenure_guard(
        Label::Supported,
        "5 years of Python",
        &tl,
        &TenureContext {
            resume: Some(&compound_cv),
            required_skill_ids: None,
            denied: false,
        },
    );
    let elapsed = t0.elapsed();
    assert_eq!(tg.label, Label::Partial);
    let compound_budget = if cfg!(debug_assertions) {
        Duration::from_secs(4)
    } else {
        Duration::from_millis(500)
    };
    assert!(
        elapsed < compound_budget,
        "R19 compound19 scaling must stay linear, took {elapsed:?}"
    );

    // 7. Structural class coverage: verb-agnostic third-party subjects, general verbal denials
    // (with non-denial controls), future/hypothetical/obligation modalities, fractional durations,
    // punctuation connectors (`&`, `/`, `+`, `before`, `|`), and tool-with-role-noun inventories.
    for stmt in [
        "My manager (not me) earned CISSP.",
        "My colleague on the infra team is CISSP certified.",
        "CISSP is held by my manager.",
        "I hope to earn CISSP next year.",
        "I will obtain CISSP next month.",
        "I must hold an active CISSP for this role.",
        "I have to get CISSP soon.",
        "I've not held CISSP.",
        "I am unable to hold CISSP.",
        "I've still been waiting for CISM and CISSP.",
        "I reviewed CISSP study materials.",
        "CISSP is on my roadmap.",
    ] {
        let cv = format!(
            "Experience\nEngineer at Acme, Jan 2020 - Dec 2025\nI have never used Python. {stmt}"
        );
        let rep = contradicted_client
            .audit(
                &cv,
                "Software Engineer\nRequired\n- Python experience or CISSP certification required.",
                "2026-12-28",
                AuditOptions::default(),
            )
            .unwrap();
        assert_eq!(
            rep.findings[0].label,
            Label::Contradicted,
            "structural credential check failed for: {stmt}"
        );
    }

    for stmt in [
        "I did not join the Python deployment team in production.",
        "I never got to use Python in production.",
        "I could not deploy Python in production.",
        "I was unable to deploy Python in production.",
        "I avoided using Python in production.",
        "I have yet to deploy Python in production.",
        "My colleague on the platform team deployed Python in production.",
        "Python in production was deployed by my manager.",
    ] {
        let cv = format!("Experience\nEngineer at Acme, Jan 2020 - Dec 2025\n{stmt}");
        let rep = contradicted_client
            .audit(
                &cv,
                "Software Engineer\nRequired\n- 5 years of production experience with Python or (Java and Rust)",
                "2026-12-28",
                AuditOptions::default(),
            )
            .unwrap();
        assert_ne!(
            rep.findings[0].label,
            Label::Supported,
            "structural skill negation/third-party check failed for: {stmt}"
        );
    }

    // Non-denial controls must NOT falsely deny Python!
    for stmt in [
        "I did not only use Python in production, I also used Rust.",
        "I never stopped using Python in production.",
        "My manager and I deployed Python in production.",
    ] {
        let cv = format!("Experience\nEngineer at Acme, Jan 2020 - Dec 2025\n{stmt}");
        let analysis = analyze_skill("Production experience with Python", &cv);
        assert!(
            analysis.denials.is_empty(),
            "non-denial control must not emit denial for: {stmt}"
        );
    }

    // Fractional durations & diverse connectors (`&`, `+`, `/`, `before`, `|`, `4 1/2`, `4½`, `a half year`).
    for stmt in [
        "I used Python for 3 months+Rust for 6 years.",
        "I used Python for 3 months & Rust for 6 years.",
        "I used Python for 3 months / Rust for 6 years.",
        "I used Python for 3 months before Rust for 6 years.",
        "I used Python for 3 months | Rust for 6 years.",
        "I used Python for 4 1/2 years.",
        "I used Python for 4\u{00bd} years.",
        "I used Python for a half year.",
        "I used Python for just shy of 5 years.",
    ] {
        let cv = format!("Experience\nEngineer at Acme, Jan 2020 - Dec 2025\n{stmt}");
        let rep = supported_client
            .audit(
                &cv,
                "Software Engineer\nRequired\n- 5 years of experience with Python",
                "2026-12-28",
                AuditOptions::default(),
            )
            .unwrap();
        assert_eq!(
            rep.findings[0].label,
            Label::Partial,
            "structural exposure check failed for: {stmt}"
        );
    }

    // Requirement logic connectors: `&`, `plus`, `/`
    for req in [
        "(3 years of Java & 8 years of Rust)",
        "(3 years of Java plus 8 years of Rust)",
        "(3 years of Java+8 years of Rust)",
    ] {
        let rep = supported_client
            .audit(
                "Experience\nEngineer at Acme, Jan 2020 - Dec 2025\nBuilt Java and Rust services for six years.",
                &format!("Software Engineer\nRequired\n- {req}"),
                "2026-12-28",
                AuditOptions::default(),
            )
            .unwrap();
        assert_eq!(rep.findings[0].label, Label::Partial, "req: {req}");
        assert_eq!(
            rep.findings[0].duration.as_ref().unwrap().required,
            8.0,
            "req: {req}"
        );
    }

    // Tool-with-role-noun & expanded inventory headings under Skills/Frameworks/Platforms.
    for cv in [
        "Skills\nAWS Secrets Manager | Jan 2020 - Dec 2025",
        "Skills\nOracle SQL Developer | Jan 2020 - Dec 2025",
        "Skills\nGoogle Tag Manager - Jan 2020 - Dec 2025",
        "Frameworks & Libraries\nPython (Jan 2020 - Dec 2025)",
        "Cloud Platforms\nAWS (Jan 2020 - Dec 2025)",
        "Skills & Technologies\nPython (Jan 2020 - Dec 2025)",
        "Tools and Languages\nPython (Jan 2020 - Dec 2025)",
        "Languages and Frameworks\nPython (Jan 2020 - Dec 2025)",
        "Spoken Languages\nPython (Jan 2020 - Dec 2025)",
    ] {
        let tl = parse_timeline(cv, "2026-12-28", false).unwrap();
        assert_eq!(
            tl.career_years, 0.0,
            "inventory heading/tool must yield 0 career years: {cv}"
        );
    }

    // 8. Round 20 remaining items verified locally:
    // - `r19/cred7,21`, `r18/cred31`, `r20/cred2,18`
    for stmt in [
        "My manager, not me, holds CISSP.",
        "My job requires that I hold CISSP.",
        "I have applied for CISM and an active CISSP.",
        "I am legally required to hold CISSP.",
        "I used to hold CISSP.",
    ] {
        let cv = format!(
            "Experience\nEngineer at Acme, Jan 2020 - Dec 2025\nI have never used Python. {stmt}"
        );
        let rep = contradicted_client
            .audit(
                &cv,
                "Software Engineer\nRequired\n- Python experience or CISSP certification required.",
                "2026-12-28",
                AuditOptions::default(),
            )
            .unwrap();
        assert_eq!(
            rep.findings[0].label,
            Label::Contradicted,
            "R20 cred check failed for: {stmt}"
        );
        assert_eq!(rep.score.match_score, 0);
    }
    // - `r19/den11,17`, `r20/den8`
    for stmt in [
        "I played no part in deploying Python in production.",
        "I had no role in deploying Python in production.",
        "I had no part in deploying Python in production.",
    ] {
        let cv = format!("Experience\nEngineer at Acme, Jan 2020 - Dec 2025\n{stmt}");
        let rep = contradicted_client
            .audit(
                &cv,
                "Software Engineer\nRequired\n- 5 years of production experience with Python or (Java and Rust)",
                "2026-12-28",
                AuditOptions::default(),
            )
            .unwrap();
        assert_ne!(
            rep.findings[0].label,
            Label::Supported,
            "R20 denial failed for: {stmt}"
        );
        assert_eq!(rep.score.match_score, 0);
    }
    // - `r20/alt7` & `r19/pass2_14`
    for (stmt, req) in [
        (
            "I have never used Python. I developed COBOL and my manager knows Fortran.",
            "Experience with Python or (COBOL and Fortran)",
        ),
        (
            "I have never used Python. Active CISSP. I have a passport. It expired last year.",
            "Experience with Python or (CISSP and a valid passport)",
        ),
    ] {
        let cv = format!("Experience\nEngineer at Acme, Jan 2020 - Dec 2025\n{stmt}");
        let rep = supported_client
            .audit(
                &cv,
                &format!("Software Engineer\nRequired\n- {req}"),
                "2026-12-28",
                AuditOptions::default(),
            )
            .unwrap();
        assert_eq!(
            rep.findings[0].label,
            Label::Contradicted,
            "R20 alt check failed for: {stmt}"
        );
        assert_eq!(rep.score.match_score, 0);
    }
    // - `r20/time10..13` & `r20/logic3_0`
    for stmt in [
        "I used Python for 3 months/Rust for 6 years.",
        "I used Python for 3 months|Rust for 6 years.",
        "I used Python for 3 months\u{2014}Rust for 6 years.",
    ] {
        let cv = format!("Experience\nEngineer at Acme, Jan 2020 - Dec 2025\n{stmt}");
        let rep = supported_client
            .audit(
                &cv,
                "Software Engineer\nRequired\n- 5 years of experience with Python",
                "2026-12-28",
                AuditOptions::default(),
            )
            .unwrap();
        assert_eq!(rep.findings[0].label, Label::Partial, "R20 time: {stmt}");
        assert_eq!(rep.score.match_score, 0);
    }
    let logic3_0 = supported_client
        .audit(
            "Experience\nEngineer at Acme, Jan 2020 - Dec 2025\nBuilt Java 17, C++ and Rust services for six years.",
            "Software Engineer\nRequired\n- (3 years of Java 17+8 years of Rust)",
            "2026-12-28",
            AuditOptions::default(),
        )
        .unwrap();
    assert_eq!(logic3_0.findings[0].label, Label::Partial);
    assert_eq!(logic3_0.score.match_score, 0);
    assert_eq!(
        logic3_0.findings[0].duration.as_ref().unwrap().required,
        8.0
    );
    // - `r20/inv12`: `SQL Developer at Acme | 2016 - 2020` under `Skills` keeps 5.0 career years.
    let inv12_tl = parse_timeline(
        "Skills\nSQL Developer at Acme | 2016 - 2020",
        "2026-12-28",
        false,
    )
    .unwrap();
    assert_eq!(inv12_tl.career_years, 5.0);

    // 9. Round 21 items verified locally:
    // - `r21/b6,b8,b9`: PL/SQL slash preserved in both directions.
    let plsql_short = supported_client
        .audit(
            "Experience\nEngineer at Acme, Jan 2020 - Dec 2025\nI had 3 months of PL/SQL and 6 years of Rust.",
            "Software Engineer\nRequired\n- 5 years of experience with PL/SQL",
            "2026-12-28",
            AuditOptions::default(),
        )
        .unwrap();
    assert_eq!(plsql_short.findings[0].label, Label::Partial);
    assert_eq!(plsql_short.score.match_score, 0);

    let plsql_ok = supported_client
        .audit(
            "Experience\nEngineer at Acme, Jan 2020 - Dec 2025\nI had 6 years of PL/SQL and 3 months of Rust.",
            "Software Engineer\nRequired\n- 5 years of experience with PL/SQL",
            "2026-12-28",
            AuditOptions::default(),
        )
        .unwrap();
    assert_eq!(plsql_ok.findings[0].label, Label::Supported);
    assert_eq!(plsql_ok.score.match_score, 100);

    // - `r21/b38,b40`: Unrecognized skill/clearance explicit short exposure cap.
    for (stmt, req) in [
        (
            "I worked on UI/UX for 3 months.",
            "5 years of experience with UI/UX",
        ),
        (
            "I held TS/SCI clearance for 3 months.",
            "5 years of experience with TS/SCI clearance",
        ),
    ] {
        let cv = format!("Experience\nEngineer at Acme, Jan 2020 - Dec 2025\n{stmt}");
        let rep = supported_client
            .audit(
                &cv,
                &format!("Software Engineer\nRequired\n- {req}"),
                "2026-12-28",
                AuditOptions::default(),
            )
            .unwrap();
        assert_eq!(rep.findings[0].label, Label::Partial, "stmt: {stmt}");
        assert_eq!(rep.score.match_score, 0);
    }

    // - `r21/time5,6` (`-` separator) & `r21/logic9_0` (`C+++8 years`).
    for stmt in [
        "I used Python for 3 months-Rust for 6 years.",
        "I used Python for 3 months - Rust for 6 years.",
    ] {
        let cv = format!("Experience\nEngineer at Acme, Jan 2020 - Dec 2025\n{stmt}");
        let rep = supported_client
            .audit(
                &cv,
                "Software Engineer\nRequired\n- 5 years of experience with Python",
                "2026-12-28",
                AuditOptions::default(),
            )
            .unwrap();
        assert_eq!(rep.findings[0].label, Label::Partial, "stmt: {stmt}");
        assert_eq!(rep.score.match_score, 0);
    }
    let logic9_0 = supported_client
        .audit(
            "Experience\nEngineer at Acme, Jan 2020 - Dec 2025\nBuilt C++ and Rust services for six years.",
            "Software Engineer\nRequired\n- (3 years of C+++8 years of Rust)",
            "2026-12-28",
            AuditOptions::default(),
        )
        .unwrap();
    assert_eq!(logic9_0.findings[0].label, Label::Partial);
    assert_eq!(
        logic9_0.findings[0].duration.as_ref().unwrap().required,
        8.0
    );

    // - `r20/cred15`, `r21/b60`, `r21/b58`: Direct `need CISSP`, `asks that`, comma-appositive after `and`.
    for stmt in [
        "I need CISSP.",
        "My employer asks that I hold CISSP.",
        "I hold CISM and my manager, not me, holds CISSP.",
    ] {
        let cv = format!(
            "Experience\nEngineer at Acme, Jan 2020 - Dec 2025\nI have never used Python. {stmt}"
        );
        let rep = contradicted_client
            .audit(
                &cv,
                "Software Engineer\nRequired\n- Python experience or CISSP certification required.",
                "2026-12-28",
                AuditOptions::default(),
            )
            .unwrap();
        assert_eq!(rep.findings[0].label, Label::Contradicted, "stmt: {stmt}");
        assert_eq!(rep.score.match_score, 0);
    }

    // - `r21/den6`, `r21/den5`: `no role whatsoever in` & `no responsibility for`.
    for stmt in [
        "I played no role whatsoever in deploying Python in production.",
        "I had no responsibility for deploying Python in production.",
    ] {
        let cv = format!("Experience\nEngineer at Acme, Jan 2020 - Dec 2025\n{stmt}");
        let rep = contradicted_client
            .audit(
                &cv,
                "Software Engineer\nRequired\n- 5 years of production experience with Python or (Java and Rust)",
                "2026-12-28",
                AuditOptions::default(),
            )
            .unwrap();
        assert_ne!(rep.findings[0].label, Label::Supported, "stmt: {stmt}");
        assert_eq!(rep.score.match_score, 0);
    }

    // - `r21/b52` (unrelated expired visa keeps valid passport) & `r21/alt15` (`while my manager`).
    let visa_ok = supported_client
        .audit(
            "Experience\nEngineer at Acme, Jan 2020 - Dec 2025\nI have never used Python. Active CISSP. I have a valid passport. That visa expired last year.",
            "Software Engineer\nRequired\n- Experience with Python or (CISSP and a valid passport)",
            "2026-12-28",
            AuditOptions::default(),
        )
        .unwrap();
    assert_eq!(visa_ok.findings[0].label, Label::Supported);
    assert_eq!(visa_ok.score.match_score, 100);

    let alt15 = supported_client
        .audit(
            "Experience\nEngineer at Acme, Jan 2020 - Dec 2025\nI have never used Python. I developed COBOL while my manager knows Fortran.",
            "Software Engineer\nRequired\n- Experience with Python or (COBOL and Fortran)",
            "2026-12-28",
            AuditOptions::default(),
        )
        .unwrap();
    assert_eq!(alt15.findings[0].label, Label::Contradicted);
    assert_eq!(alt15.score.match_score, 0);

    // - `r21/inv9` (Oxford comma) & `r21/inv25` (`at advanced level`).
    for cv in [
        "Tools, Languages, and Frameworks\nPython (Jan 2020 - Dec 2025)",
        "Skills\nSQL Developer, Python at advanced level (Jan 2020 - Dec 2025)",
    ] {
        let tl = parse_timeline(cv, "2026-12-28", false).unwrap();
        assert_eq!(tl.career_years, 0.0, "R21 inv: {cv}");
    }

    // - R21 repeated `Java 17+` linear scaling check (strictly O(N), zero suffix rescan).
    let repeated_ver_req = format!(
        "3 years of {}and 8 years of Rust",
        "Java 17+ ".repeat(2_048)
    );
    let rep_tl = parse_timeline(
        "Experience\nEngineer at Acme, Jan 2020 - Dec 2025\nBuilt Java 17 and Rust services.",
        "2026-12-28",
        false,
    )
    .unwrap();
    let tv = Instant::now();
    let tg_ver = tenure_guard(
        Label::Supported,
        &repeated_ver_req,
        &rep_tl,
        &TenureContext {
            resume: Some(
                "Experience\nEngineer at Acme, Jan 2020 - Dec 2025\nBuilt Java 17 and Rust services.",
            ),
            required_skill_ids: None,
            denied: false,
        },
    );
    let ver_elapsed = tv.elapsed();
    assert_eq!(tg_ver.label, Label::Partial);
    assert_eq!(tg_ver.duration.as_ref().unwrap().required, 8.0);
    let ver_budget = if cfg!(debug_assertions) {
        Duration::from_secs(4)
    } else {
        Duration::from_millis(500)
    };
    assert!(
        ver_elapsed < ver_budget,
        "R21 repeated Java 17+ must stay linear, took {ver_elapsed:?}"
    );
}

#[test]
fn regression_suite_20_unified_core_and_credential_prefix_regressions() {
    use localats::pipeline::{
        audit_preview, extract_job_requirements, AuditOptions, DocumentMetadata,
        PREVIEW_REPORT_SCHEMA_VERSION,
    };
    use localats::types::{Calibration, ModelInfo, ReaderBackend, ReaderInput, ReaderOutput};
    use localats::LocalAts;

    struct MiniReader {
        tokenizer: ByteLevelBpeTokenizer,
        support_logits: [f64; 4],
        max_tokens: usize,
        calibration: Calibration,
    }
    impl MiniReader {
        fn new(support_logits: [f64; 4]) -> Self {
            let tokenizer = ByteLevelBpeTokenizer::from_json_value(&serde_json::json!({
                "model": { "type": "BPE", "vocab": { "[CLS]": 1, "[SEP]": 2, "[UNK]": 3 }, "merges": [] }
            }))
            .unwrap();
            Self {
                tokenizer,
                support_logits,
                max_tokens: 4096,
                calibration: Calibration {
                    temperature: 1.0,
                    class_bias: [0.0; 4],
                },
            }
        }
    }
    impl ReaderBackend for MiniReader {
        fn load(&mut self) -> localats::Result<()> {
            Ok(())
        }
        fn dispose(&mut self) {}
        fn tokenizer(&self) -> localats::Result<&ByteLevelBpeTokenizer> {
            Ok(&self.tokenizer)
        }
        fn max_tokens(&self) -> usize {
            self.max_tokens
        }
        fn calibration(&self) -> &Calibration {
            &self.calibration
        }
        fn get_info(&self) -> localats::Result<ModelInfo> {
            Ok(ModelInfo {
                id: "localats-v2-mini".into(),
                version: "2.0.0".into(),
                backend: "mock".into(),
                runtime: "test".into(),
                sha256: "0".repeat(64),
                fallback_reason: None,
            })
        }
        fn score(&mut self, input: &ReaderInput) -> localats::Result<ReaderOutput> {
            let n = input.input_ids.len();
            let r = input.membership.len();
            Ok(ReaderOutput {
                bio: vec![[1.0, 0.0, 0.0, 0.0, 0.0]; n],
                support: vec![self.support_logits; r],
                evidence: vec![vec![0.0; n]; r],
                null_evidence_prob: None,
                evidence_null_logits: None,
            })
        }
    }

    // H7: Leading mandatory experience prefix before credential alternatives must NEVER be stripped
    // or allow an explicit Python denial to be promoted to Supported.
    let mut contradicted_client =
        LocalAts::new(MiniReader::new([-4.0, -4.0, -4.0, 6.0]), Policy::Strict).unwrap();
    let cv = "Experience\nEngineer at Acme, Jan 2020 - Dec 2025\nI have never used Python. Active CISSP.";
    let rep = contradicted_client
        .audit(
            cv,
            "Engineer\nRequired\n- Besides the mandatory 8 years of Python experience, CISSP or CISM is required.",
            "2026-12-28",
            AuditOptions::default(),
        )
        .unwrap();
    assert_eq!(rep.findings[0].label, Label::Contradicted);
    assert_eq!(rep.score.match_score, 0);

    // Benign audience preamble before credential OR-alternative still works.
    let mut supported_client =
        LocalAts::new(MiniReader::new([6.0, 0.0, -4.0, -4.0]), Policy::Strict).unwrap();
    let benign_rep = supported_client
        .audit(
            "Experience\nEngineer at Acme, Jan 2020 - Dec 2025\nActive CISSP.",
            "Engineer\nRequired\n- For software engineers, CISSP or CISM is required.",
            "2026-12-28",
            AuditOptions::default(),
        )
        .unwrap();
    assert_eq!(benign_rep.findings[0].label, Label::Supported);

    // H8: PreparedJob binds tokenizer fingerprint AND effective extraction max_tokens budget.
    let jd = "Required\n- Python experience\n- Rust experience";
    let mut b_4096 = MiniReader::new([6.0, 0.0, -4.0, -4.0]);
    b_4096.max_tokens = 4096;
    let tok_fp = b_4096.tokenizer.live_fingerprint_sha256();
    let prepared = extract_job_requirements(jd, &mut b_4096, None).unwrap();
    assert_eq!(prepared.extraction_max_tokens(), 4096);
    assert_eq!(prepared.tokenizer_sha256(), tok_fp);

    let mut b_7999 = MiniReader::new([6.0, 0.0, -4.0, -4.0]);
    b_7999.max_tokens = 7999;
    let mut c_7999 = LocalAts::new(b_7999, Policy::Strict).unwrap();
    let err_budget = c_7999
        .audit(
            "Experience\nEngineer, Jan 2020 - Dec 2025\nBuilt Python and Rust systems.",
            jd,
            "2026-12-28",
            AuditOptions {
                prepared_job: Some(&prepared),
                ..AuditOptions::default()
            },
        )
        .unwrap_err();
    assert!(err_budget.to_string().contains("budget"));

    let alt_tok = ByteLevelBpeTokenizer::from_json_value(&serde_json::json!({
        "model": {
            "type": "BPE",
            "vocab": { "[CLS]": 1, "[SEP]": 2, "[UNK]": 3, "extra": 4 },
            "merges": []
        }
    }))
    .unwrap();
    let mut b_alt_tok = MiniReader::new([6.0, 0.0, -4.0, -4.0]);
    b_alt_tok.max_tokens = 4096;
    b_alt_tok.tokenizer = alt_tok;
    let mut c_alt_tok = LocalAts::new(b_alt_tok, Policy::Strict).unwrap();
    assert!(c_alt_tok
        .audit(
            "Experience\nEngineer, Jan 2020 - Dec 2025\nBuilt Python and Rust systems.",
            jd,
            "2026-12-28",
            AuditOptions {
                prepared_job: Some(&prepared),
                ..AuditOptions::default()
            },
        )
        .is_err());

    // M10 & M12: Preview enforces skill-specific tenure, major version mismatch, duration-only support,
    // and emits the distinct `localats.preview.v1` schema discriminator.
    let preview = audit_preview(
        "Experience\nBackend Engineer, Jan 2020 - Dec 2022\nBuilt Python services in production.\nSystems Engineer, Jan 2023 - Dec 2025\nBuilt Rust and Java 8 services in production.",
        "Required\n- 5 years of Python experience\n- Production experience with Java 17\n- 5 years of software engineering experience",
        "2026-12-28",
        None,
        None,
        None,
    )
    .unwrap();
    assert_eq!(preview.schema_version, PREVIEW_REPORT_SCHEMA_VERSION);
    let py_f = preview
        .findings
        .iter()
        .find(|f| f.text.contains("Python"))
        .unwrap();
    assert_eq!(py_f.label, Label::Partial);
    // M11: skill_tenure_shortfall reports qualifying skill years (~3.0), not total career years (6.0).
    assert!(py_f.duration.as_ref().unwrap().years < 4.0);
    let java_f = preview
        .findings
        .iter()
        .find(|f| f.text.contains("Java 17"))
        .unwrap();
    assert_eq!(java_f.label, Label::Partial);
    let dur_f = preview
        .findings
        .iter()
        .find(|f| f.text.contains("software engineering"))
        .unwrap();
    assert_eq!(dur_f.label, Label::Supported);

    // M13: Neural AuditSession emits `hidden_text_detected` warning when metadata flags hidden text.
    let hidden_rep = supported_client
        .audit(
            "Experience\nEngineer, Jan 2020 - Dec 2025\nBuilt Python services.",
            "Required\n- Python experience",
            "2026-12-28",
            AuditOptions {
                document_metadata: Some(DocumentMetadata {
                    pdf_layout: None,
                    hidden_text_detected: Some(true),
                    warnings: vec!["PDF contained hidden white text.".to_string()],
                }),
                ..AuditOptions::default()
            },
        )
        .unwrap();
    assert!(hidden_rep
        .document_diagnostics
        .warnings
        .iter()
        .any(|w| w == "hidden_text_detected"));

    // Mandatory prefix obligations with credentials or eligibility criteria must never be waived
    // by trailing credential alternatives, and explicit skill denials must survive.
    for (req_quote, res_text) in [
        (
            "Besides the mandatory 8 years of Python experience under TS/SCI clearance, CISSP or CISM is required.",
            "I have never used Python. Active CISSP.",
        ),
        (
            "Besides the mandatory 8 years of Python experience, CISSP or CISM is required.",
            "I have never used Python. Active CISM.",
        ),
    ] {
        let rep = contradicted_client
            .audit(
                res_text,
                &format!("Required\n- {req_quote}"),
                "2026-12-28",
                AuditOptions::default(),
            )
            .unwrap();
        assert_eq!(rep.findings[0].label, Label::Contradicted, "req={req_quote}");
        assert!(
            !rep.findings[0]
                .trace
                .rules_applied
                .iter()
                .any(|r| r == "credential_alternative_satisfied"),
            "req={req_quote}"
        );
    }

    // Non-keyword mandatory prefixes (US citizenship, valid passport) must not be dropped as benign.
    let citizenship_rep = contradicted_client
        .audit(
            "Active CISSP. I have never used Python.",
            "Required\n- US citizenship, CISSP or Python",
            "2026-12-28",
            AuditOptions::default(),
        )
        .unwrap();
    assert!(
        !citizenship_rep.findings[0]
            .trace
            .rules_applied
            .iter()
            .any(|r| r == "credential_alternative_satisfied")
    );

    // Alternative skill-tenure shortfalls report qualifying branch years (3.0), not career years (6.0).
    let alt_tl = parse_timeline(
        "Experience\nBackend Engineer, Jan 2020 - Dec 2022\nBuilt Python services.\nSystems Engineer, Jan 2023 - Dec 2025\nBuilt Rust services.",
        "2026-12-28",
        false,
    )
    .unwrap();
    let alt_res = tenure_guard(
        Label::Supported,
        "5 years of Python or 5 years of Rust",
        &alt_tl,
        &TenureContext {
            resume: Some("Experience\nBackend Engineer, Jan 2020 - Dec 2022\nBuilt Python services.\nSystems Engineer, Jan 2023 - Dec 2025\nBuilt Rust services."),
            required_skill_ids: None,
            denied: false,
        },
    );
    assert_eq!(alt_res.label, Label::Partial);
    assert_eq!(alt_res.rule.as_deref(), Some("skill_tenure_shortfall"));
    assert!(alt_res.duration.as_ref().unwrap().years <= 3.1);

    // Preview must never award Supported for undated skill tenure, uncertain-layout short tenure,
    // or unrelated scoped durations (sales management / people management on pure SWE resume).
    let undated_preview = audit_preview(
        "Experience\nBackend Engineer\nBuilt Python services in production.",
        "Required\n- 5 years of Python experience",
        "2026-12-28",
        None,
        None,
        None,
    )
    .unwrap();
    assert_eq!(undated_preview.findings[0].label, Label::Partial);

    let uncertain_preview = audit_preview(
        "Experience\nBackend Engineer, Jan 2025 - Dec 2025\nBuilt Python services in production.",
        "Required\n- 5 years of Python experience",
        "2026-12-28",
        None,
        Some(true),
        None,
    )
    .unwrap();
    assert_eq!(uncertain_preview.findings[0].label, Label::Partial);

    let scoped_preview = audit_preview(
        "Experience\nSenior Software Engineer, Jan 2020 - Dec 2025\nBuilt distributed backend services in production.",
        "Required\n- 5 years of sales management\n- 5 years of people management",
        "2026-12-28",
        None,
        None,
        None,
    )
    .unwrap();
    assert!(scoped_preview
        .findings
        .iter()
        .all(|f| f.label != Label::Supported));

    // Mutating public special token IDs after extraction invalidates PreparedJob binding.
    let mut b_mut_tok = MiniReader::new([6.0, 0.0, -4.0, -4.0]);
    b_mut_tok.max_tokens = 4096;
    b_mut_tok.tokenizer.cls_id = 99;
    let mut c_mut_tok = LocalAts::new(b_mut_tok, Policy::Strict).unwrap();
    assert!(c_mut_tok
        .audit(
            "Experience\nEngineer, Jan 2020 - Dec 2025\nBuilt Python and Rust systems.",
            jd,
            "2026-12-28",
            AuditOptions {
                prepared_job: Some(&prepared),
                ..AuditOptions::default()
            },
        )
        .is_err());

    // O(N) performance check: many repeated comma clauses complete quickly without quadratic blowup.
    let many_clauses = format!("{}CISSP or CISM required", "Python, ".repeat(1200));
    let start = std::time::Instant::now();
    let _ = credential_guard(Label::Supported, &many_clauses, "Active CISSP.");
    assert!(
        start.elapsed().as_millis() < 250,
        "credential_guard took {:?} on 1200 clauses",
        start.elapsed()
    );

    // Oxford-comma serial disjunctions must stay disjunctive for both non-credential and credential candidates.
    let oxford_deg = supported_client
        .audit(
            "Experience\nSoftware Engineer, Jan 2019 - Dec 2025\nBuilt backend services in production. BS in Computer Science.",
            "Required\n- Bachelor's degree, 5 years of software experience, or CISSP",
            "2026-12-28",
            AuditOptions::default(),
        )
        .unwrap();
    assert_eq!(oxford_deg.findings[0].label, Label::Supported);
    let oxford_py = supported_client
        .audit(
            "Experience\nSoftware Engineer, Jan 2019 - Dec 2025\nBuilt Python services in production.",
            "Required\n- Experience with Python, Java, or CISSP",
            "2026-12-28",
            AuditOptions::default(),
        )
        .unwrap();
    assert_eq!(oxford_py.findings[0].label, Label::Supported);
    let oxford_cissp = contradicted_client
        .audit(
            "Experience\nSecurity Engineer, Jan 2019 - Dec 2025\nActive CISSP.",
            "Required\n- Experience with Python, Java, or CISSP",
            "2026-12-28",
            AuditOptions::default(),
        )
        .unwrap();
    assert_eq!(oxford_cissp.findings[0].label, Label::Supported);

    // Eligibility prefixes (`For US citizens only`) and mixed credential+obligation prefixes
    // without leading `Besides` must never be waived by trailing credential ORs.
    for req_quote in [
        "For US citizens only, CISSP or Python",
        "Mandatory 8 years of Python experience under TS/SCI clearance, CISSP or CISM is required.",
    ] {
        let rep = contradicted_client
            .audit(
                "Experience\nEngineer, Jan 2020 - Dec 2025\nI have never used Python. Not a US citizen. Active CISSP.",
                &format!("Required\n- {req_quote}"),
                "2026-12-28",
                AuditOptions::default(),
            )
            .unwrap();
        assert_eq!(rep.findings[0].label, Label::Contradicted, "req={req_quote}");
        assert!(
            !rep.findings[0]
                .trace
                .rules_applied
                .iter()
                .any(|r| r == "credential_alternative_satisfied"),
            "req={req_quote}"
        );
    }

    // Strongly SUPPORTED mock logits must still be downgraded to Contradicted with explicit_skill_denial
    // when a mandatory skill clause precedes pure recognized OR or duration OR alternatives.
    for req_quote in [
        "Python required, Rust or Go is required.",
        "Besides mandatory Python, Rust or Go is required.",
        "Besides the mandatory 8 years of Python experience, CISSP or 5 years of Rust is required.",
    ] {
        let rep = supported_client
            .audit(
                "Experience\nEngineer, Jan 2019 - Dec 2025\nI have never used Python. Built Rust and Go services in production. Active CISSP.",
                &format!("Required\n- {req_quote}"),
                "2026-12-28",
                AuditOptions::default(),
            )
            .unwrap();
        assert_eq!(rep.findings[0].label, Label::Contradicted, "req={req_quote}");
        assert!(
            rep.findings[0]
                .trace
                .rules_applied
                .iter()
                .any(|r| r == "explicit_skill_denial"),
            "req={req_quote}"
        );
    }

    // Unicode headers must produce identical preview results to ASCII headers (char-vs-byte safety).
    let ascii_prev = audit_preview(
        "Bengaluru, Karnataka\nExperience\nManager, Jan 2019 - Dec 2019\nLed sales management.\nEngineer, Jan 2020 - Dec 2025\nBuilt Python.",
        "Required\n- 5 years of sales management",
        "2026-12-28",
        None,
        None,
        None,
    )
    .unwrap();
    let kannada_prev = audit_preview(
        "Bengaluru, ಕರ್ನಾಟಕ\nExperience\nManager, Jan 2019 - Dec 2019\nLed sales management.\nEngineer, Jan 2020 - Dec 2025\nBuilt Python.",
        "Required\n- 5 years of sales management",
        "2026-12-28",
        None,
        None,
        None,
    )
    .unwrap();
    assert_eq!(ascii_prev.findings[0].label, Label::Partial);
    assert_eq!(kannada_prev.findings[0].label, Label::Partial);
    assert_eq!(ascii_prev.score.match_score, kannada_prev.score.match_score);

    // Mixed skill + free-text scope, missing mandatory credential, and inline Skills: header must not score Supported in preview.
    let mixed_scope_prev = audit_preview(
        "Experience\nEngineer, Jan 2020 - Dec 2025\nBuilt Python services in production.\nSkills: sales management",
        "Required\n- 5 years of sales management with Python\n- 5 years of Python and a mandatory CISSP certification\n- 5 years of sales management",
        "2026-12-28",
        None,
        None,
        None,
    )
    .unwrap();
    assert!(mixed_scope_prev
        .findings
        .iter()
        .all(|f| f.label != Label::Supported));

    // Nested multi-duration branch shortfall missing outer mandatory skill must report 0.0 qualifying years.
    let nested_tl = parse_timeline(
        "Experience\nSenior Engineer, Jan 2018 - Dec 2025\nBuilt Java and Rust services in production.",
        "2026-12-28",
        false,
    )
    .unwrap();
    let nested_res = tenure_guard(
        Label::Supported,
        "((3 years of Java and 4 years of Rust) or 5 years of Go) and Python",
        &nested_tl,
        &TenureContext {
            resume: Some("Experience\nSenior Engineer, Jan 2018 - Dec 2025\nBuilt Java and Rust services in production."),
            required_skill_ids: None,
            denied: false,
        },
    );
    assert_eq!(nested_res.label, Label::Partial);
    assert_eq!(nested_res.rule.as_deref(), Some("skill_tenure_shortfall"));
    assert_eq!(nested_res.duration.as_ref().unwrap().years, 0.0);
}
