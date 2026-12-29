//! Security, integrity, adversarial input, DOCX hardening, and CLI sandbox tests.

use std::fs;
use std::path::Path;
use std::time::{Duration, Instant};

use serde_json::json;

use localats::guardrails::skill_guard::analyze_skill;
use localats::inference::calibration::{calibrate, softmax};
#[cfg(unix)]
use localats::pack::open_contained_regular_file;
use localats::pack::{
    open_regular_file, read_pack_record, read_verified_bytes, sha256_hex, validate_local_path,
    verify_file, verify_pinned_manifest, ContainedDir, FileIntegritySpec, MAX_PACK_RECORD_BYTES,
};
use localats::pipeline::{
    audit_resume, extract_job_requirements, plan_job_batches, AuditOptions, CancellationToken,
    DocumentMetadata,
};
use localats::router::{default_pack_catalog, PackDescriptor};
use localats::structure::date_parser::parse_date_ranges;
use localats::structure::jd_resolver::{resolve_requirements, trim_job};
use localats::structure::timeline::parse_timeline;
use localats::tokenizer::{ByteLevelBpeTokenizer, Token};
use localats::types::{Calibration, ModelInfo, Policy, ReaderBackend, ReaderInput, ReaderOutput};

fn temp_dir(name: &str) -> std::path::PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "localats_rs_test_{}_{}_{}",
        name,
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    fs::create_dir_all(&dir).unwrap();
    dir
}

#[test]
fn audit_options_and_cancellation_are_send_sync() {
    fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<CancellationToken>();
    assert_send_sync::<AuditOptions<'static>>();
    assert_send_sync::<DocumentMetadata>();
}

#[test]
fn non_finite_logits_rejected() {
    assert!(softmax(&[1.0, f64::NAN, 0.0, 0.0]).is_err());
    assert!(softmax(&[1.0, f64::INFINITY, 0.0, 0.0]).is_err());
    assert!(calibrate(&[f64::NEG_INFINITY, 0.0, 0.0, 0.0], &Calibration::default()).is_err());
}

#[test]
fn node_installer_manifest_interoperability_for_24m_and_68m() {
    // B1: Node JSON.stringify writes `temperature: 1` and `classBias: [-0.75, 0, 0, 0]` as JSON integers.
    let dir = temp_dir("node_manifest_interop");
    let catalog = default_pack_catalog();
    for pack_id in ["localats-v2-24m-tech-en", "localats-v2-68m-tech-en"] {
        let pack = catalog
            .iter()
            .find_map(|p| match p {
                PackDescriptor::Available(av) if av.id == pack_id => Some(av),
                _ => None,
            })
            .unwrap();
        let node_json = json!({
            "schemaVersion": "localats.model.v1",
            "id": pack.manifest.id,
            "version": pack.manifest.version,
            "filename": pack.manifest.filename,
            "bytes": pack.manifest.bytes,
            "sha256": pack.manifest.sha256,
            "tokenizerSha256": pack.manifest.tokenizer_sha256,
            "maxTokens": pack.manifest.max_tokens,
            "windowMaxTokens": pack.manifest.window_max_tokens,
            "windowOverlapTokens": pack.manifest.window_overlap_tokens,
            "calibration": { "temperature": 1, "classBias": [-0.75, 0, 0, 0] },
            "jdOnlyBio": true,
            "includeNullSlot": true
        });
        fs::write(
            dir.join("model_manifest.json"),
            serde_json::to_vec(&node_json).unwrap(),
        )
        .unwrap();
        verify_pinned_manifest(&dir, &pack.manifest)
            .expect("Node-serialized integer calibration values must verify cleanly");

        // Tampered calibration must still fail closed
        let mut tampered = node_json.clone();
        tampered["calibration"]["temperature"] = json!(1.5);
        fs::write(
            dir.join("model_manifest.json"),
            serde_json::to_vec(&tampered).unwrap(),
        )
        .unwrap();
        assert!(verify_pinned_manifest(&dir, &pack.manifest).is_err());
    }

    // H-R7-11: Genuine Node-serialized v1 manifest with high-precision float temperature (`1.2531802920794555`)
    // MUST round-trip cleanly via `serde_json/float_roundtrip` and verify against `v1_pack_catalog`.
    let v1_pack = localats::v1_pack_catalog()
        .into_iter()
        .find_map(|p| match p {
            PackDescriptor::Available(av) => Some(*av),
            PackDescriptor::Planned(_) => None,
        })
        .unwrap();
    let v1_node_json = serde_json::to_string(&v1_pack.manifest).unwrap();
    assert!(v1_node_json.contains("1.2531802920794555"));
    fs::write(dir.join("model_manifest.json"), v1_node_json.as_bytes()).unwrap();
    verify_pinned_manifest(&dir, &v1_pack.manifest)
        .expect("Node-serialized v1 catalog manifest must verify cleanly with float_roundtrip");

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn local_path_validation_blocks_unc_devices_and_ads() {
    assert!(validate_local_path(Path::new("//server/share/cv.txt")).is_err());
    assert!(validate_local_path(Path::new(r"\\server\share\cv.txt")).is_err());
    assert!(validate_local_path(Path::new(r"\\?\C:\cv.txt")).is_err());
    assert!(validate_local_path(Path::new(r"\\.\PhysicalDrive0")).is_err());
    assert!(validate_local_path(Path::new("/tmp/CON")).is_err());
    assert!(validate_local_path(Path::new("/tmp/NUL.txt")).is_err());
    assert!(validate_local_path(Path::new("/tmp/COM\u{00b9}")).is_err());
    assert!(validate_local_path(Path::new("/tmp/LPT\u{00b2}.txt")).is_err());
    assert!(validate_local_path(Path::new("/tmp/CONIN$")).is_err());
    assert!(validate_local_path(Path::new("/tmp/CONOUT$.txt")).is_err());
    assert!(validate_local_path(Path::new("/tmp/resume.txt:Zone.Identifier")).is_err());
    assert!(validate_local_path(Path::new("")).is_err());

    // M-R3-11: ContainedDir relative/child helpers enforce validate_local_path consistently
    let dir = temp_dir("contained_path_rules");
    let grant = ContainedDir::open(&dir).unwrap();
    assert!(grant
        .open_relative_regular_nofollow(Path::new("CON"))
        .is_err());
    assert!(grant
        .open_relative_regular_nofollow(Path::new("resume.txt:stream"))
        .is_err());
    assert!(grant.open_child_nofollow("NUL.txt").is_err());
    assert!(grant.child_is_regular_file("COM1").is_err());
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn pack_integrity_and_metadata_caps() {
    let dir = temp_dir("pack_integrity");
    let file_path = dir.join("model.bin");
    let data = b"deterministic-model-bytes";
    fs::write(&file_path, data).unwrap();

    let good = FileIntegritySpec {
        bytes: data.len() as u64,
        sha256: sha256_hex(data),
    };
    assert_eq!(read_verified_bytes(&file_path, &good).unwrap(), data);
    verify_file(&file_path, &good).unwrap();

    // Tampered digest fails closed
    let bad_sha = FileIntegritySpec {
        bytes: data.len() as u64,
        sha256: "0".repeat(64),
    };
    assert!(read_verified_bytes(&file_path, &bad_sha).is_err());
    assert!(verify_file(&file_path, &bad_sha).is_err());

    // Tampered size fails closed
    let bad_len = FileIntegritySpec {
        bytes: (data.len() + 1) as u64,
        sha256: sha256_hex(data),
    };
    assert!(read_verified_bytes(&file_path, &bad_len).is_err());
    assert!(verify_file(&file_path, &bad_len).is_err());

    // Oversized JSON metadata (> 64 KiB) rejected
    let big_json = dir.join("model_manifest.json");
    let pad = "a".repeat((MAX_PACK_RECORD_BYTES as usize) + 128);
    fs::write(&big_json, format!("{{\"pad\":\"{pad}\"}}")).unwrap();
    assert!(read_pack_record(&big_json).is_err());

    // Directory cannot be opened as a regular file
    assert!(open_regular_file(&dir).is_err());

    let _ = fs::remove_dir_all(&dir);
}

#[cfg(unix)]
#[test]
fn fifo_and_symlink_escape_rejected() {
    let dir = temp_dir("fifo_and_symlink");
    let fifo = dir.join("pipe.fifo");
    let status = std::process::Command::new("mkfifo")
        .arg(&fifo)
        .status()
        .expect("mkfifo should exist on Unix");
    assert!(status.success());

    let start = Instant::now();
    assert!(open_regular_file(&fifo).is_err());
    assert!(start.elapsed() < Duration::from_secs(2));

    // H1 / H-R2-1: Symlink inside allowed root pointing outside OR pointing inside must BOTH be rejected
    let allowed = dir.join("allowed");
    let outside = dir.join("outside");
    fs::create_dir_all(&allowed).unwrap();
    fs::create_dir_all(&outside).unwrap();
    let secret = outside.join("secret.txt");
    fs::write(&secret, "top secret").unwrap();
    let link_out = allowed.join("cv.txt");
    std::os::unix::fs::symlink(&secret, &link_out).unwrap();
    assert!(open_contained_regular_file(&allowed, &link_out).is_err());

    let real_inside = allowed.join("real.txt");
    fs::write(&real_inside, "legitimate inside file").unwrap();
    let link_inside = allowed.join("intra_link.txt");
    std::os::unix::fs::symlink(&real_inside, &link_inside).unwrap();
    assert!(
        open_contained_regular_file(&allowed, &link_inside).is_err(),
        "Intra-directory symlink must also be rejected"
    );
    let grant = localats::ContainedDir::open(&allowed).unwrap();
    assert!(grant.open_regular_file_nofollow(&real_inside).is_ok());
    assert!(grant.open_regular_file_nofollow(&link_inside).is_err());
    assert!(
        grant
            .open_relative_regular_nofollow(Path::new("real.txt/."))
            .is_err(),
        "L-R8-1: Directory-only trailing `/.` on relative file path must be rejected"
    );

    // H-R4-2: RELATIVE leaf symlink inside allowed root MUST also be rejected
    let rel_link_inside = allowed.join("rel_link.txt");
    std::os::unix::fs::symlink("real.txt", &rel_link_inside).unwrap();
    assert!(
        grant.open_regular_file_nofollow(&rel_link_inside).is_err(),
        "Relative leaf symlink must be rejected by ContainedDir::open_regular_file_nofollow"
    );
    assert!(
        grant
            .open_relative_regular_nofollow(Path::new("rel_link.txt"))
            .is_err(),
        "Relative leaf symlink must be rejected by ContainedDir::open_relative_regular_nofollow"
    );

    // H-R3-1 / H-R4-1: Symlinked grant root (bare, `/`, `/.`, `/./`) MUST ALL be rejected,
    // and trailing literal `\` on Unix must NOT alias an existing directory.
    let sym_root = dir.join("allowed_link");
    std::os::unix::fs::symlink(&allowed, &sym_root).unwrap();
    for suffix in ["", "/", "/.", "/./"] {
        let candidate = Path::new(&format!("{}{suffix}", sym_root.display())).to_path_buf();
        assert!(
            ContainedDir::open(&candidate).is_err(),
            "Symlinked grant root `{}` must be rejected",
            candidate.display()
        );
    }
    let backslash_nonexistent = Path::new(&format!("{}\\", allowed.display())).to_path_buf();
    assert!(
        ContainedDir::open(&backslash_nonexistent).is_err(),
        "Nonexistent trailing-backslash path on Unix must not alias real directory"
    );

    // M-R3-12: Hard-linked regular document file (`nlink > 1`) MUST be rejected
    let hard_link_file = allowed.join("hardlinked.txt");
    fs::hard_link(&real_inside, &hard_link_file).unwrap();
    assert!(
        grant.open_regular_file_nofollow(&hard_link_file).is_err(),
        "Hard-linked document file must be rejected"
    );
    let _ = fs::remove_file(&hard_link_file);
    // After removing the second link (`nlink == 1`), reading `real_inside` succeeds again.
    assert!(grant.open_regular_file_nofollow(&real_inside).is_ok());

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn prepared_job_binding_and_document_metadata_propagation() {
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

    struct Mock {
        tokenizer: ByteLevelBpeTokenizer,
        cal: Calibration,
    }
    impl ReaderBackend for Mock {
        fn tokenizer(&self) -> localats::Result<&ByteLevelBpeTokenizer> {
            Ok(&self.tokenizer)
        }
        fn max_tokens(&self) -> usize {
            512
        }
        fn calibration(&self) -> &Calibration {
            &self.cal
        }
        fn load(&mut self) -> localats::Result<()> {
            Ok(())
        }
        fn score(&mut self, req: &ReaderInput) -> localats::Result<ReaderOutput> {
            let n = req.input_ids.len();
            let r = req.membership.len();
            Ok(ReaderOutput {
                bio: vec![[10.0, 0.0, 0.0, 0.0, 0.0]; n],
                support: vec![[5.0, 0.0, 0.0, 0.0]; r],
                evidence: vec![vec![0.0; n]; r],
                null_evidence_prob: None,
                evidence_null_logits: None,
            })
        }
        fn dispose(&mut self) {}
        fn get_info(&self) -> localats::Result<ModelInfo> {
            Ok(ModelInfo {
                id: "localats-v2-68m-tech-en".into(),
                version: "2.0.0".into(),
                backend: "mock".into(),
                runtime: "test".into(),
                sha256: "a".repeat(64),
                fallback_reason: None,
            })
        }
    }

    let mut backend = Mock {
        tokenizer,
        cal: Calibration::default(),
    };
    let job_java = "Required\n- Experience with Java";
    let job_rust = "Required\n- Experience with Rust";
    let prepared = extract_job_requirements(job_java, &mut backend, None).unwrap();

    // M-R6-4: Immutable ExtractedJobRequirements accessors + explicit partial pre_extracted_requirements marks coverage_complete=false
    assert_eq!(prepared.requirements().len(), 1);
    assert_eq!(prepared.diagnostics().resolved_requirements, 1);
    assert!(!prepared.normalized_jd_sha256().is_empty());
    let partial_rep = audit_resume(
        &mut backend,
        "Experience\nSoftware Engineer at Acme, Jan 2020 - Dec 2025\nBuilt Java services.",
        job_java,
        "2026-12-28",
        Policy::Strict,
        AuditOptions {
            pre_extracted_requirements: Some(prepared.requirements()),
            ..AuditOptions::default()
        },
    )
    .unwrap();
    assert_eq!(
        partial_rep.document_diagnostics.coverage_complete,
        Some(false)
    );
    assert!(partial_rep
        .document_diagnostics
        .warnings
        .iter()
        .any(|w| w == "caller_supplied_requirements"));

    // H13: Reusing Java's PreparedJob on same-length Rust JD must fail closed
    let mismatch = audit_resume(
        &mut backend,
        "Built Rust systems.",
        job_rust,
        "2026-12-28",
        Policy::Strict,
        AuditOptions {
            prepared_job: Some(&prepared),
            ..AuditOptions::default()
        },
    );
    assert!(mismatch.is_err());

    // M8 / M-R2-8: DocumentMetadata propagates hidden_text_detected, warnings, and typed PdfLayout::Scanned -> Ambiguous timeline
    let report = audit_resume(
        &mut backend,
        "Experience\nSoftware Engineer at Acme, Jan 2020 - Dec 2025\nBuilt Java services.",
        job_java,
        "2026-12-28",
        Policy::Strict,
        AuditOptions {
            prepared_job: Some(&prepared),
            document_metadata: Some(DocumentMetadata {
                pdf_layout: Some(localats::PdfLayout::Scanned),
                hidden_text_detected: Some(true),
                warnings: vec!["Hidden text excluded".into()],
            }),
            ..AuditOptions::default()
        },
    )
    .unwrap();
    assert_eq!(report.document_diagnostics.hidden_text_detected, Some(true));
    assert_eq!(
        report.document_diagnostics.pdf_layout,
        Some(localats::PdfLayout::Scanned)
    );
    assert_eq!(
        report.timeline.confidence,
        localats::TimelineConfidence::Ambiguous
    );
    assert!(report
        .timeline
        .diagnostics
        .contains(&"uncertain_document_layout".to_string()));
    assert!(report
        .document_diagnostics
        .warnings
        .contains(&"Hidden text excluded".to_string()));

    // M-R7-1 & M-R7-8: End-to-end pipeline checks for:
    // (1) independent_affirmative_reconcile stays conservatively Partial (50%), NOT promoted to Supported;
    // (2) explicit_skill_denial preserves verified denial evidence even when neural null_evidence_prob is 0.9.
    struct ContrNullMock {
        tokenizer: ByteLevelBpeTokenizer,
        cal: Calibration,
    }
    impl ReaderBackend for ContrNullMock {
        fn tokenizer(&self) -> localats::Result<&ByteLevelBpeTokenizer> {
            Ok(&self.tokenizer)
        }
        fn max_tokens(&self) -> usize {
            512
        }
        fn calibration(&self) -> &Calibration {
            &self.cal
        }
        fn load(&mut self) -> localats::Result<()> {
            Ok(())
        }
        fn score(&mut self, req: &ReaderInput) -> localats::Result<ReaderOutput> {
            let n = req.input_ids.len();
            let r = req.membership.len();
            Ok(ReaderOutput {
                bio: vec![[10.0, 0.0, 0.0, 0.0, 0.0]; n],
                support: vec![[0.0, 0.0, 0.0, 5.0]; r],
                evidence: vec![vec![0.0; n]; r],
                null_evidence_prob: Some(vec![0.9; r]),
                evidence_null_logits: None,
            })
        }
        fn dispose(&mut self) {}
        fn get_info(&self) -> localats::Result<ModelInfo> {
            Ok(ModelInfo {
                id: "localats-v2-68m-tech-en".into(),
                version: "2.0.0".into(),
                backend: "mock".into(),
                runtime: "test".into(),
                sha256: "a".repeat(64),
                fallback_reason: None,
            })
        }
    }
    let mut cn_backend = ContrNullMock {
        tokenizer: backend.tokenizer().unwrap().clone(),
        cal: Calibration::default(),
    };
    let indep_rep = audit_resume(
        &mut cn_backend,
        "Experience\nEngineer at Acme, Jan 2020 - Dec 2025\nNever used Python in staging, deployed Kafka in production.",
        "Required\n- Production experience with Kafka",
        "2026-12-28",
        Policy::Strict,
        AuditOptions::default(),
    )
    .unwrap();
    assert_eq!(indep_rep.findings.len(), 1);
    assert_eq!(indep_rep.findings[0].label, localats::Label::Partial);
    assert_eq!(indep_rep.score.match_score, 50);
    assert!(indep_rep.findings[0]
        .trace
        .rules_applied
        .contains(&"independent_affirmative_reconcile".to_string()));
    assert!(!indep_rep.findings[0]
        .trace
        .rules_applied
        .contains(&"production_scope_rescue".to_string()));

    let denial_rep = audit_resume(
        &mut cn_backend,
        "Experience\nNever used Python.",
        "Required\n- Experience with Python",
        "2026-12-28",
        Policy::Strict,
        AuditOptions::default(),
    )
    .unwrap();
    assert_eq!(denial_rep.findings.len(), 1);
    assert_eq!(denial_rep.findings[0].label, localats::Label::Contradicted);
    assert!(
        denial_rep.findings[0].evidence_spans.is_empty(),
        "Frozen cross-SDK conformance contract (audit_r_n_plus_1_null_dominant_suppresses_denial_citations) suppresses citations when null_evidence_prob > threshold"
    );

    // H-R2-4: Isolate the exact 256 / 257 requirement-count boundary (without hitting batch limits)
    struct BigBudgetMock {
        tokenizer: ByteLevelBpeTokenizer,
        cal: Calibration,
        cancel_after_score: Option<CancellationToken>,
    }
    impl ReaderBackend for BigBudgetMock {
        fn tokenizer(&self) -> localats::Result<&ByteLevelBpeTokenizer> {
            Ok(&self.tokenizer)
        }
        fn max_tokens(&self) -> usize {
            7999
        }
        fn calibration(&self) -> &Calibration {
            &self.cal
        }
        fn load(&mut self) -> localats::Result<()> {
            Ok(())
        }
        fn score(&mut self, req: &ReaderInput) -> localats::Result<ReaderOutput> {
            if let Some(ref tok) = self.cancel_after_score {
                tok.cancel();
            }
            let n = req.input_ids.len();
            let r = req.membership.len();
            Ok(ReaderOutput {
                bio: vec![[10.0, 0.0, 0.0, 0.0, 0.0]; n],
                support: vec![[5.0, 0.0, 0.0, 0.0]; r],
                evidence: vec![vec![0.0; n]; r],
                null_evidence_prob: None,
                evidence_null_logits: None,
            })
        }
        fn dispose(&mut self) {}
        fn get_info(&self) -> localats::Result<ModelInfo> {
            Ok(ModelInfo {
                id: "localats-v2-68m-tech-en".into(),
                version: "2.0.0".into(),
                backend: "mock".into(),
                runtime: "test".into(),
                sha256: "a".repeat(64),
                fallback_reason: None,
            })
        }
    }

    let mut big_backend = BigBudgetMock {
        tokenizer: backend.tokenizer.clone(),
        cal: Calibration::default(),
        cancel_after_score: None,
    };
    let make_short_jd = |count: usize| {
        format!(
            "Required:\n{}",
            (0..count)
                .map(|i| format!("- Use API {i}"))
                .collect::<Vec<_>>()
                .join("\n")
        )
    };
    let ok_256 = audit_resume(
        &mut big_backend,
        "Used API services.",
        &make_short_jd(256),
        "2026-12-28",
        Policy::Strict,
        AuditOptions {
            jd_only_bio_pass: Some(true),
            ..AuditOptions::default()
        },
    )
    .expect("256 requirements must succeed");
    assert_eq!(ok_256.findings.len(), 256);

    let jd_257 = make_short_jd(257);
    let err_jd_only = audit_resume(
        &mut big_backend,
        "Used API services.",
        &jd_257,
        "2026-12-28",
        Policy::Strict,
        AuditOptions {
            jd_only_bio_pass: Some(true),
            ..AuditOptions::default()
        },
    );
    match err_jd_only {
        Err(localats::LocalAtsError::LimitExceeded(msg)) => {
            assert!(
                msg.contains("Requirement count"),
                "Expected requirement-count limit error, got: {msg}"
            );
        }
        other => panic!("Expected LimitExceeded(Requirement count), got {other:?}"),
    }
    let err_joint = audit_resume(
        &mut big_backend,
        "Used API services.",
        &jd_257,
        "2026-12-28",
        Policy::Strict,
        AuditOptions {
            jd_only_bio_pass: Some(false),
            ..AuditOptions::default()
        },
    );
    match err_joint {
        Err(localats::LocalAtsError::LimitExceeded(msg)) => {
            assert!(
                msg.contains("Requirement count"),
                "Expected requirement-count limit error, got: {msg}"
            );
        }
        other => panic!("Expected LimitExceeded(Requirement count), got {other:?}"),
    }

    // M-R2-3 / M-R3-4: Mid-audit cancellation triggered after scoring aborts before final report return
    let prepared_big = extract_job_requirements(job_java, &mut big_backend, None).unwrap();
    let mid_cancel = CancellationToken::new();
    big_backend.cancel_after_score = Some(mid_cancel.clone());
    let cancelled = audit_resume(
        &mut big_backend,
        "Built Java services.",
        job_java,
        "2026-12-28",
        Policy::Strict,
        AuditOptions {
            prepared_job: Some(&prepared_big),
            cancellation: Some(mid_cancel),
            ..AuditOptions::default()
        },
    );
    assert!(matches!(cancelled, Err(localats::LocalAtsError::Cancelled)));
}

#[test]
fn adversarial_performance_and_dos_bounds() {
    let dense_skill_budget = if cfg!(debug_assertions) {
        Duration::from_secs(10)
    } else {
        Duration::from_secs(2)
    };
    let fast_budget = if cfg!(debug_assertions) {
        Duration::from_secs(8)
    } else {
        Duration::from_secs(2)
    };

    // H5: 140KB single line with 10,000 repeated skill mentions must not blow up memory or CPU
    let huge_skill_line = format!("Experience\n{}", "Python Rust Go ".repeat(5_000));
    let start = Instant::now();
    let _ = analyze_skill("Experience with Python", &huge_skill_line);
    assert!(
        start.elapsed() < dense_skill_budget,
        "skill_guard took too long on dense single line: {:?}",
        start.elapsed()
    );

    // H6: Dense single-line date ranges must not exhibit cubic blowup
    let dense_dates = "Software Engineer at Acme (2020-2021); ".repeat(200);
    let start = Instant::now();
    let _ = parse_timeline(&dense_dates, "2026-12-28", false).unwrap();
    assert!(
        start.elapsed() < fast_budget,
        "parse_timeline took too long on dense dates: {:?}",
        start.elapsed()
    );

    // H7: Long heading line must not multiply into hundreds of 1-token batches
    let long_heading_job = format!(
        "Required Qualifications: {}\n- Rust systems experience\n{}",
        "word ".repeat(1400),
        "detail ".repeat(400)
    );
    let mut toks = Vec::new();
    let mut off = 0usize;
    for (idx, w) in long_heading_job.split_whitespace().enumerate() {
        let end = off + w.len();
        toks.push(Token::new(idx as u32, off, end));
        off = end + 1;
    }
    let batches = plan_job_batches(&long_heading_job, &toks, 1433);
    assert!(
        batches.len() <= 10,
        "Heading prefix amplification produced too many batches: {}",
        batches.len()
    );

    // L2: trim_job must never exceed limit even when inserting gap newlines
    let sep_job = "Required\n- Rust programming\nNoise paragraph one two three four five\n- Python programming\n";
    let mut stoks = Vec::new();
    for (i, ch) in sep_job.chars().enumerate() {
        stoks.push(Token::new(ch as u32, i, i + 1));
    }
    let trimmed = trim_job(sep_job, &stoks, 45);
    assert!(
        trimmed.len() <= 45,
        "trim_job exceeded limit: {}",
        trimmed.len()
    );

    // M11: Long unbroken string tokenizes in O(N log N)
    let mut vocab = serde_json::Map::new();
    vocab.insert("a".into(), json!(1));
    vocab.insert("aa".into(), json!(2));
    vocab.insert("aaaa".into(), json!(3));
    let tok = ByteLevelBpeTokenizer::from_json_value(&json!({
        "model": {"type": "BPE", "vocab": vocab, "merges": ["a a", "aa aa"]}
    }))
    .unwrap();
    let start = Instant::now();
    let encoded = tok.encode(&"a".repeat(20_000));
    assert_eq!(encoded.len(), 5_000);
    assert!(
        start.elapsed() < fast_budget,
        "BPE tokenization took too long: {:?}",
        start.elapsed()
    );

    // General linear-time regex sanity
    let hostile = format!(
        "Required Qualifications:\n- {} {}\n{}\n",
        "Experience with ".repeat(400),
        "Python, ".repeat(400),
        "2020-".repeat(500),
    );
    let start = Instant::now();
    let _ = resolve_requirements(&hostile, &[]);
    let _ = parse_date_ranges(&hostile, "2026-12-28").unwrap();
    assert!(start.elapsed() < fast_budget);
}

#[cfg(feature = "onnx")]
#[test]
fn onnx_constructors_enforce_trust_boundaries() {
    use localats::router::default_desktop_pack;
    use localats::{init_onnx_runtime, OnnxBackend, OnnxOptions};

    // H-R2-3: Relative runtime library path must be rejected
    assert!(init_onnx_runtime("Cargo.toml").is_err());

    let pack = default_desktop_pack();
    let mut no_tok_sha = pack.manifest.clone();
    no_tok_sha.tokenizer_sha256 = None;
    assert!(
        OnnxBackend::from_custom_manifest(
            "/tmp/nonexistent",
            no_tok_sha,
            None,
            OnnxOptions::default()
        )
        .is_err(),
        "Custom manifest without tokenizerSha256 must be rejected"
    );

    // Unloaded backend tokenizer() returns Err instead of panicking
    let mut backend =
        OnnxBackend::from_pack("/tmp/nonexistent", pack.clone(), OnnxOptions::default()).unwrap();
    assert!(backend.tokenizer().is_err());
    assert!(backend.get_info().is_err());
    // L-R3-2: Bare custom model filename ("nonexistent_bare.onnx") resolves sibling dir "."
    // cleanly rather than failing local-path validation on an empty parent path.
    let mut bare_custom = OnnxBackend::from_custom_manifest(
        "nonexistent_bare.onnx",
        pack.manifest.clone(),
        None,
        OnnxOptions::default(),
    )
    .unwrap();
    let bare_err = bare_custom.load().unwrap_err();
    assert!(
        !matches!(bare_err, localats::LocalAtsError::InvalidInput(_)),
        "Bare custom filename must fall back to `.` rather than failing empty-path validation: {bare_err:?}"
    );

    // M-R2-5: Nonexistent child directory must fail with IntegrityFailed, never fall back to parent
    let parent = temp_dir("onnx_parent_no_fallback");
    let missing_child = parent.join("missing_child");
    let mut child_backend =
        OnnxBackend::from_pack(&missing_child, pack, OnnxOptions::default()).unwrap();
    assert!(matches!(
        child_backend.load(),
        Err(localats::LocalAtsError::IntegrityFailed(_))
    ));
    let _ = fs::remove_dir_all(&parent);
    assert!(matches!(
        backend.load(),
        Err(localats::LocalAtsError::IntegrityFailed(_))
    ));
}

#[cfg(feature = "docx")]
mod docx_security_tests {
    use std::io::{Cursor, Write};
    use std::time::{Duration, Instant};
    use zip::write::SimpleFileOptions;
    use zip::{CompressionMethod, ZipWriter};

    use localats::{extract_docx_resume, DocumentMetadata};

    fn build_zip(entries: &[(&str, &[u8], CompressionMethod)]) -> Vec<u8> {
        let mut cursor = Cursor::new(Vec::new());
        {
            let mut writer = ZipWriter::new(&mut cursor);
            for &(name, data, method) in entries {
                let opts = SimpleFileOptions::default().compression_method(method);
                writer.start_file(name, opts).unwrap();
                writer.write_all(data).unwrap();
            }
            writer.finish().unwrap();
        }
        cursor.into_inner()
    }

    #[test]
    fn extracts_visible_text_excludes_direct_and_style_inherited_hidden_runs() {
        let styles_xml = r#"<?xml version="1.0" encoding="UTF-8"?>
<w:styles xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">
  <w:style w:type="character" w:styleId="BaseHidden">
    <w:rPr><w:vanish/></w:rPr>
  </w:style>
  <w:style w:type="character" w:styleId="DerivedHidden">
    <w:basedOn w:val="BaseHidden"/>
  </w:style>
</w:styles>"#;
        let rels_xml = r#"<?xml version="1.0" encoding="UTF-8"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
  <Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/header" Target="header1.xml"/>
  <Relationship Id="rId2" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/header" Target="header2.xml"/>
</Relationships>"#;
        let header1_xml = r#"<?xml version="1.0" encoding="UTF-8"?>
<w:hdr xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">
  <w:p><w:r><w:t>Referenced Header</w:t></w:r></w:p>
</w:hdr>"#;
        let header2_unreferenced_xml = r#"<?xml version="1.0" encoding="UTF-8"?>
<w:hdr xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">
  <w:p><w:r><w:t>UNREFERENCED RELS HEADER</w:t></w:r></w:p>
</w:hdr>"#;
        let orphan_header_xml = r#"<?xml version="1.0" encoding="UTF-8"?>
<w:hdr xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">
  <w:p><w:r><w:t>UNREFERENCED ORPHAN HEADER</w:t></w:r></w:p>
</w:hdr>"#;
        let doc_xml = r#"<?xml version="1.0" encoding="UTF-8"?>
<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main" xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">
  <w:body>
    <w:p>
      <w:r><w:t>Senior Rust Engineer at Acme (2021 - Present)</w:t></w:r>
    </w:p>
    <w:p>
      <w:pPr><w:numPr/></w:pPr>
      <w:r><w:t>Built distributed storage &amp; gRPC services.</w:t></w:r>
    </w:p>
    <w:p>
      <w:r><w:rPr><w:vanish/></w:rPr><w:t>SECRET KEYWORD STUFFING VANISH</w:t></w:r>
      <w:r><w:rPr><w:color w:val="FEFEFE"/></w:rPr><w:t>WHITE TEXT STUFFING</w:t></w:r>
      <w:r><w:rPr><w:sz w:val="2"/></w:rPr><w:t>TINY FONT STUFFING</w:t></w:r>
      <w:r><w:rPr><w:rStyle w:val="DerivedHidden"/></w:rPr><w:t>STYLE INHERITED HIDDEN</w:t></w:r>
      <w:r><w:rPr><w:vanish val="0"/></w:rPr><w:t>UNQUALIFIED VAL CANNOT BYPASS VANISH</w:t></w:r>
    </w:p>
    <w:sectPr>
      <w:headerReference w:type="default" r:id="rId1"/>
    </w:sectPr>
  </w:body>
</w:document>"#;

        let bytes = build_zip(&[
            (
                "word/document.xml",
                doc_xml.as_bytes(),
                CompressionMethod::Deflated,
            ),
            (
                "word/styles.xml",
                styles_xml.as_bytes(),
                CompressionMethod::Deflated,
            ),
            (
                "word/_rels/document.xml.rels",
                rels_xml.as_bytes(),
                CompressionMethod::Deflated,
            ),
            (
                "word/header1.xml",
                header1_xml.as_bytes(),
                CompressionMethod::Deflated,
            ),
            (
                "word/header2.xml",
                header2_unreferenced_xml.as_bytes(),
                CompressionMethod::Deflated,
            ),
            (
                "word/header99.xml",
                orphan_header_xml.as_bytes(),
                CompressionMethod::Deflated,
            ),
        ]);
        let ex = extract_docx_resume(&bytes).unwrap();
        assert!(ex.text.contains("Referenced Header"));
        assert!(!ex.text.contains("UNREFERENCED RELS HEADER"));
        assert!(!ex.text.contains("UNREFERENCED ORPHAN HEADER"));
        assert!(ex.text.contains("Senior Rust Engineer at Acme"));
        assert!(ex
            .text
            .contains("• Built distributed storage & gRPC services."));
        assert!(!ex.text.contains("VANISH"));
        assert!(!ex.text.contains("WHITE TEXT"));
        assert!(!ex.text.contains("TINY FONT"));
        assert!(!ex.text.contains("STYLE INHERITED HIDDEN"));
        assert!(!ex.text.contains("UNQUALIFIED VAL"));
        assert_eq!(ex.suspicious_hidden_items, 5);
        let meta = DocumentMetadata::from_docx(&ex);
        assert_eq!(meta.hidden_text_detected, Some(true));
    }

    #[test]
    fn rejects_expanded_duplicate_attrs_zip64_overflow_and_cross_part_char_budget() {
        // H-R2-7: Dual prefixes bound to same WordprocessingML namespace must be rejected
        let dual_pfx = r#"<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main" xmlns:w2="http://schemas.openxmlformats.org/wordprocessingml/2006/main"><w:body><w:p><w:r><w:rPr><w:vanish w:val="1" w2:val="0"/></w:rPr><w:t>Hidden</w:t></w:r></w:p></w:body></w:document>"#;
        let dual_bytes = build_zip(&[(
            "word/document.xml",
            dual_pfx.as_bytes(),
            CompressionMethod::Stored,
        )]);
        assert!(extract_docx_resume(&dual_bytes).is_err());

        // M-R2-1: Malformed ZIP64 locator with u64::MAX offset returns Err cleanly without panic
        let mut malformed = Vec::new();
        // ZIP64 EOCD locator (20 bytes): sig 0x07064b50, disk 0, rel_off u64::MAX, disks 1
        malformed.extend_from_slice(&0x0706_4b50u32.to_le_bytes());
        malformed.extend_from_slice(&0u32.to_le_bytes());
        malformed.extend_from_slice(&u64::MAX.to_le_bytes());
        malformed.extend_from_slice(&1u32.to_le_bytes());
        // EOCD (22 bytes)
        malformed.extend_from_slice(&0x0605_4b50u32.to_le_bytes());
        malformed.extend_from_slice(&[0u8; 18]);
        assert!(extract_docx_resume(&malformed).is_err());

        // M-R2-2: Shared document-wide 2,000,000 char budget rejects body + referenced header exceeding 2M
        let half_plus = "A".repeat(1_100_000);
        let rels_xml = r#"<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships"><Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/header" Target="header1.xml"/></Relationships>"#;
        let hdr_xml = format!(
            r#"<w:hdr xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"><w:p><w:r><w:t>{half_plus}</w:t></w:r></w:p></w:hdr>"#
        );
        let body_xml = format!(
            r#"<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main" xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships"><w:body><w:p><w:r><w:t>{half_plus}</w:t></w:r></w:p><w:sectPr><w:headerReference r:id="rId1"/></w:sectPr></w:body></w:document>"#
        );
        let budget_zip = build_zip(&[
            (
                "word/document.xml",
                body_xml.as_bytes(),
                CompressionMethod::Stored,
            ),
            (
                "word/header1.xml",
                hdr_xml.as_bytes(),
                CompressionMethod::Stored,
            ),
            (
                "word/_rels/document.xml.rels",
                rels_xml.as_bytes(),
                CompressionMethod::Stored,
            ),
        ]);
        assert!(matches!(
            extract_docx_resume(&budget_zip),
            Err(localats::LocalAtsError::LimitExceeded(_))
        ));

        // H-R3-5: docDefaults hidden text, direct vanish=0 override, independent sz/szCs,
        // historical sectPrChange exclusion, and package-root `/header1.xml` rejection
        let styles_defaults = r#"<w:styles xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">
  <w:docDefaults><w:rPrDefault><w:rPr><w:vanish/></w:rPr></w:rPrDefault></w:docDefaults>
</w:styles>"#;
        let rels_root = r#"<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
  <Relationship Id="rIdRoot" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/header" Target="/header1.xml"/>
  <Relationship Id="rIdHist" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/header" Target="header2.xml"/>
</Relationships>"#;
        let doc_defaults = r#"<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main" xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">
  <w:body>
    <w:p>
      <w:r><w:t>HIDDEN BY DOC DEFAULTS</w:t></w:r>
      <w:r><w:rPr><w:vanish w:val="0"/></w:rPr><w:t>VISIBLE BY DIRECT OVERRIDE</w:t></w:r>
      <w:r><w:rPr><w:vanish w:val="0"/><w:sz w:val="2"/><w:szCs w:val="24"/></w:rPr><w:t>TINY SZ NOT CLEARED BY SZCS</w:t></w:r>
    </w:p>
    <w:sectPr>
      <w:headerReference r:id="rIdRoot"/>
      <w:sectPrChange w:id="1"><w:sectPr><w:headerReference r:id="rIdHist"/></w:sectPr></w:sectPrChange>
    </w:sectPr>
  </w:body>
</w:document>"#;
        let hdr_text = br#"<w:hdr xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"><w:p><w:r><w:t>SHOULD NOT APPEAR</w:t></w:r></w:p></w:hdr>"#;
        let defaults_zip = build_zip(&[
            (
                "word/document.xml",
                doc_defaults.as_bytes(),
                CompressionMethod::Stored,
            ),
            (
                "word/styles.xml",
                styles_defaults.as_bytes(),
                CompressionMethod::Stored,
            ),
            (
                "word/_rels/document.xml.rels",
                rels_root.as_bytes(),
                CompressionMethod::Stored,
            ),
            ("word/header1.xml", hdr_text, CompressionMethod::Stored),
            ("word/header2.xml", hdr_text, CompressionMethod::Stored),
        ]);
        let ex_def = extract_docx_resume(&defaults_zip).unwrap();
        assert!(ex_def.text.contains("VISIBLE BY DIRECT OVERRIDE"));
        assert!(!ex_def.text.contains("HIDDEN BY DOC DEFAULTS"));
        assert!(!ex_def.text.contains("TINY SZ NOT CLEARED BY SZCS"));
        assert!(!ex_def.text.contains("SHOULD NOT APPEAR"));
        assert_eq!(ex_def.suspicious_hidden_items, 2);

        // H-R3-5: Cyclic style inheritance MUST fail deterministically
        let cyclic_styles = r#"<w:styles xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">
  <w:style w:type="character" w:styleId="A"><w:basedOn w:val="B"/></w:style>
  <w:style w:type="character" w:styleId="B"><w:basedOn w:val="A"/></w:style>
</w:styles>"#;
        let simple_doc = r#"<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"><w:body><w:p><w:r><w:t>Hello</w:t></w:r></w:p></w:body></w:document>"#;
        let cyclic_zip = build_zip(&[
            (
                "word/document.xml",
                simple_doc.as_bytes(),
                CompressionMethod::Stored,
            ),
            (
                "word/styles.xml",
                cyclic_styles.as_bytes(),
                CompressionMethod::Stored,
            ),
        ]);
        assert!(extract_docx_resume(&cyclic_zip).is_err());

        // M-R3-1: Mismatched EOCD entries_on_disk (+8) vs total_entries (+10) MUST be rejected
        let mut mismatch_eocd = build_zip(&[(
            "word/document.xml",
            simple_doc.as_bytes(),
            CompressionMethod::Stored,
        )]);
        let eocd_off = mismatch_eocd.len() - 22;
        mismatch_eocd[eocd_off + 8] = 2; // entries_on_disk = 2 while total_entries = 1
        assert!(extract_docx_resume(&mismatch_eocd).is_err());

        // H-R4-4 & M-R4-4: Historical rPrChange must not unhide currently vanished run;
        // default paragraph style (`w:default="1"`) applies when no pStyle is set;
        // first-page and even-page headers require titlePg / evenAndOddHeaders.
        let r4_styles = r#"<w:styles xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">
  <w:style w:type="paragraph" w:default="1" w:styleId="DefaultHidden">
    <w:rPr><w:vanish/></w:rPr>
  </w:style>
  <w:style w:type="paragraph" w:styleId="VisiblePara">
    <w:rPr><w:vanish w:val="0"/></w:rPr>
  </w:style>
</w:styles>"#;
        let r4_rels = r#"<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
  <Relationship Id="rIdDef" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/header" Target="header1.xml"/>
  <Relationship Id="rIdFirst" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/header" Target="header2.xml"/>
  <Relationship Id="rIdEven" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/header" Target="header3.xml"/>
</Relationships>"#;
        let r4_doc = r#"<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main" xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">
  <w:body>
    <w:p><w:r><w:t>HIDDEN BY DEFAULT PARAGRAPH STYLE</w:t></w:r></w:p>
    <w:p>
      <w:pPr><w:pStyle w:val="VisiblePara"/></w:pPr>
      <w:r>
        <w:rPr>
          <w:vanish/>
          <w:rPrChange w:id="1" w:author="old"><w:rPr><w:vanish w:val="0"/></w:rPr></w:rPrChange>
        </w:rPr>
        <w:t>HIDDEN RUN WITH HISTORICAL VISIBLE RPRCHANGE</w:t>
      </w:r>
      <w:r><w:t>LEGIT VISIBLE BODY</w:t></w:r>
    </w:p>
    <w:sectPr>
      <w:headerReference w:type="default" r:id="rIdDef"/>
      <w:headerReference w:type="first" r:id="rIdFirst"/>
      <w:headerReference w:type="even" r:id="rIdEven"/>
    </w:sectPr>
  </w:body>
</w:document>"#;
        let hdr_def = br#"<w:hdr xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"><w:p><w:pPr><w:pStyle w:val="VisiblePara"/></w:pPr><w:r><w:t>DEFAULT HEADER OK</w:t></w:r></w:p></w:hdr>"#;
        let hdr_first = br#"<w:hdr xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"><w:p><w:pPr><w:pStyle w:val="VisiblePara"/></w:pPr><w:r><w:t>FIRST HEADER DISABLED</w:t></w:r></w:p></w:hdr>"#;
        let hdr_even = br#"<w:hdr xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"><w:p><w:pPr><w:pStyle w:val="VisiblePara"/></w:pPr><w:r><w:t>EVEN HEADER DISABLED</w:t></w:r></w:p></w:hdr>"#;
        let r4_zip = build_zip(&[
            (
                "word/document.xml",
                r4_doc.as_bytes(),
                CompressionMethod::Stored,
            ),
            (
                "word/styles.xml",
                r4_styles.as_bytes(),
                CompressionMethod::Stored,
            ),
            (
                "word/_rels/document.xml.rels",
                r4_rels.as_bytes(),
                CompressionMethod::Stored,
            ),
            ("word/header1.xml", hdr_def, CompressionMethod::Stored),
            ("word/header2.xml", hdr_first, CompressionMethod::Stored),
            ("word/header3.xml", hdr_even, CompressionMethod::Stored),
        ]);
        let r4_ex = extract_docx_resume(&r4_zip).unwrap();
        assert!(r4_ex.text.contains("LEGIT VISIBLE BODY"));
        assert!(r4_ex.text.contains("DEFAULT HEADER OK"));
        assert!(!r4_ex.text.contains("HIDDEN BY DEFAULT PARAGRAPH STYLE"));
        assert!(!r4_ex.text.contains("HISTORICAL VISIBLE RPRCHANGE"));
        assert!(!r4_ex.text.contains("FIRST HEADER DISABLED"));
        assert!(!r4_ex.text.contains("EVEN HEADER DISABLED"));
        assert_eq!(r4_ex.suspicious_hidden_items, 2);

        // M-R5-7, M-R5-8, M-R5-9, LOW 4:
        // - Self-closing `<w:style w:type="paragraph" w:styleId="VisibleSelfClose"/>` overrides hidden default paragraph style
        // - Section 2 `<w:titlePg/>` inherits Section 1's `first` headerReference
        // - `<mc:Fallback><w:evenAndOddHeaders/></mc:Fallback>` in settings.xml does NOT enable even headers
        // - `<w:moveFrom>` is skipped (only destination emitted, never duplicated)
        // - Vanished `<w:br/>` inside hidden run does NOT split visible text into two lines
        let r5_styles = r#"<w:styles xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">
  <w:style w:type="paragraph" w:default="1" w:styleId="DefParaHidden"><w:rPr><w:vanish/></w:rPr></w:style>
  <w:style w:type="paragraph" w:styleId="VisibleSelfClose"/>
</w:styles>"#;
        let r5_settings = r#"<w:settings xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main" xmlns:mc="http://schemas.openxmlformats.org/markup-compatibility/2006" xmlns:w14="http://schemas.microsoft.com/office/word/2010/wordml">
  <mc:AlternateContent><mc:Choice Requires="w14"/><mc:Fallback><w:evenAndOddHeaders/></mc:Fallback></mc:AlternateContent>
</w:settings>"#;
        let r5_rels = r#"<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
  <Relationship Id="rIdFirst" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/header" Target="header1.xml"/>
  <Relationship Id="rIdEven" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/header" Target="header2.xml"/>
</Relationships>"#;
        let r5_doc = r#"<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main" xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">
  <w:body>
    <w:p>
      <w:pPr><w:pStyle w:val="VisibleSelfClose"/>
        <w:sectPr><w:headerReference w:type="first" r:id="rIdFirst"/><w:headerReference w:type="even" r:id="rIdEven"/></w:sectPr>
      </w:pPr>
      <w:r><w:t>Ru</w:t></w:r><w:r><w:rPr><w:vanish/></w:rPr><w:br/></w:r><w:r><w:t>st</w:t></w:r>
    </w:p>
    <w:p>
      <w:pPr><w:pStyle w:val="VisibleSelfClose"/></w:pPr>
      <w:moveFrom w:id="1"><w:r><w:t>Python</w:t></w:r></w:moveFrom>
      <w:r><w:t> vs </w:t></w:r>
      <w:moveTo w:id="2"><w:r><w:t>Python</w:t></w:r></w:moveTo>
    </w:p>
    <w:sectPr><w:titlePg/></w:sectPr>
  </w:body>
</w:document>"#;
        let r5_h1 = br#"<w:hdr xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"><w:p><w:pPr><w:pStyle w:val="VisibleSelfClose"/></w:pPr><w:r><w:t>INHERITED FIRST HEADER</w:t></w:r></w:p></w:hdr>"#;
        let r5_h2 = br#"<w:hdr xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"><w:p><w:pPr><w:pStyle w:val="VisibleSelfClose"/></w:pPr><w:r><w:t>FALLBACK EVEN HEADER MUST NOT APPEAR</w:t></w:r></w:p></w:hdr>"#;
        let r5_zip = build_zip(&[
            (
                "word/document.xml",
                r5_doc.as_bytes(),
                CompressionMethod::Stored,
            ),
            (
                "word/styles.xml",
                r5_styles.as_bytes(),
                CompressionMethod::Stored,
            ),
            (
                "word/settings.xml",
                r5_settings.as_bytes(),
                CompressionMethod::Stored,
            ),
            (
                "word/_rels/document.xml.rels",
                r5_rels.as_bytes(),
                CompressionMethod::Stored,
            ),
            ("word/header1.xml", r5_h1, CompressionMethod::Stored),
            ("word/header2.xml", r5_h2, CompressionMethod::Stored),
        ]);
        let r5_ex = extract_docx_resume(&r5_zip).unwrap();
        assert!(
            r5_ex.lines.contains(&"Rust".to_string()),
            "Vanished break must not split Rust: {:?}",
            r5_ex.lines
        );
        assert!(r5_ex.text.contains("INHERITED FIRST HEADER"));
        assert!(!r5_ex.text.contains("FALLBACK EVEN HEADER"));
        assert_eq!(
            r5_ex.text.matches("Python").count(),
            1,
            "moveFrom must not duplicate moved text: {}",
            r5_ex.text
        );

        // H-R6-7: Nested DOCX text boxes preserve surrounding text in source order AND preserve outer hidden run state
        let txbx_doc = br#"<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">
  <w:body>
    <w:p>
      <w:r><w:t>Before</w:t></w:r>
      <w:r><w:drawing><w:txbxContent><w:p><w:r><w:t>Box</w:t></w:r></w:p></w:txbxContent></w:drawing></w:r>
      <w:r><w:t>After</w:t></w:r>
    </w:p>
  </w:body>
</w:document>"#;
        let txbx_ex = extract_docx_resume(&build_zip(&[(
            "word/document.xml",
            txbx_doc,
            CompressionMethod::Stored,
        )]))
        .unwrap();
        assert_eq!(txbx_ex.text, "Before\nBox\nAfter");

        let boxhidden_doc = br#"<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">
  <w:body>
    <w:p>
      <w:r>
        <w:rPr><w:vanish/></w:rPr>
        <w:t>StartHidden</w:t>
        <w:drawing><w:txbxContent><w:p><w:r><w:t>Visible</w:t></w:r></w:p></w:txbxContent></w:drawing>
        <w:t>EndHidden</w:t>
      </w:r>
    </w:p>
  </w:body>
</w:document>"#;
        let bh_ex = extract_docx_resume(&build_zip(&[(
            "word/document.xml",
            boxhidden_doc,
            CompressionMethod::Stored,
        )]))
        .unwrap();
        assert_eq!(bh_ex.text, "Visible");
        assert!(!bh_ex.text.contains("StartHidden"));
        assert!(!bh_ex.text.contains("EndHidden"));
        assert_eq!(bh_ex.suspicious_hidden_items, 2);
        assert!(bh_ex.suspicious_hidden_text.contains("StartHidden"));
        assert!(bh_ex.suspicious_hidden_text.contains("EndHidden"));

        // H-R6-8: ECMA-376 style-level `<w:vanish>` toggle inheritance vs direct formatting override
        let toggle_styles = br#"<w:styles xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">
  <w:style w:type="character" w:styleId="BaseHidden"><w:rPr><w:vanish/></w:rPr></w:style>
  <w:style w:type="character" w:styleId="ChildToggleVisible"><w:basedOn w:val="BaseHidden"/><w:rPr><w:vanish/></w:rPr></w:style>
  <w:style w:type="character" w:styleId="ChildRetainHidden"><w:basedOn w:val="BaseHidden"/><w:rPr><w:vanish w:val="0"/></w:rPr></w:style>
</w:styles>"#;
        let toggle_doc = br#"<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">
  <w:body>
    <w:p>
      <w:r><w:rPr><w:rStyle w:val="BaseHidden"/></w:rPr><w:t>BaseText</w:t></w:r>
      <w:r><w:rPr><w:rStyle w:val="ChildToggleVisible"/></w:rPr><w:t>ShouldShow</w:t></w:r>
      <w:r><w:rPr><w:rStyle w:val="ChildRetainHidden"/></w:rPr><w:t>ShouldHide</w:t></w:r>
      <w:r><w:rPr><w:rStyle w:val="BaseHidden"/><w:vanish w:val="0"/></w:rPr><w:t>DirectOverrideShow</w:t></w:r>
    </w:p>
  </w:body>
</w:document>"#;
        let tog_ex = extract_docx_resume(&build_zip(&[
            ("word/document.xml", toggle_doc, CompressionMethod::Stored),
            ("word/styles.xml", toggle_styles, CompressionMethod::Stored),
        ]))
        .unwrap();
        assert!(tog_ex.text.contains("ShouldShow"));
        assert!(tog_ex.text.contains("DirectOverrideShow"));
        assert!(!tog_ex.text.contains("BaseText"));
        assert!(!tog_ex.text.contains("ShouldHide"));
        assert!(tog_ex.suspicious_hidden_text.contains("BaseText"));
        assert!(tog_ex.suspicious_hidden_text.contains("ShouldHide"));

        // M-R6-5: `<mc:AlternateContent>` selects ONLY the first understood `<mc:Choice>`, else `<mc:Fallback>`
        let choices_doc = br#"<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main" xmlns:mc="http://schemas.openxmlformats.org/markup-compatibility/2006" xmlns:future="http://example.com/unknown-future-ns">
  <w:body>
    <mc:AlternateContent>
      <mc:Choice Requires="w"><w:p><w:r><w:t>First</w:t></w:r></w:p></mc:Choice>
      <mc:Choice Requires="w"><w:p><w:r><w:t>Second</w:t></w:r></w:p></mc:Choice>
      <mc:Fallback><w:p><w:r><w:t>FallbackOne</w:t></w:r></w:p></mc:Fallback>
    </mc:AlternateContent>
    <mc:AlternateContent>
      <mc:Choice Requires="future"><w:p><w:r><w:t>UnknownChoice</w:t></w:r></w:p></mc:Choice>
      <mc:Fallback><w:p><w:r><w:t>FallbackTwo</w:t></w:r></w:p></mc:Fallback>
    </mc:AlternateContent>
  </w:body>
</w:document>"#;
        let ch_ex = extract_docx_resume(&build_zip(&[(
            "word/document.xml",
            choices_doc,
            CompressionMethod::Stored,
        )]))
        .unwrap();
        assert_eq!(ch_ex.text, "First\nFallbackTwo");

        // H-R7-9: Nested phonetic `<w:ruby>` runs inside a vanished run must NOT clear outer hidden buffer or expose "After"
        let ruby_doc =
            br#"<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">
  <w:body>
    <w:p>
      <w:r><w:t>Visible</w:t></w:r>
      <w:r>
        <w:rPr><w:vanish/></w:rPr>
        <w:t>Before</w:t>
        <w:ruby>
          <w:rt><w:r><w:t>Reading</w:t></w:r></w:rt>
          <w:rubyBase><w:r><w:t>Base</w:t></w:r></w:rubyBase>
        </w:ruby>
        <w:t>After</w:t>
      </w:r>
    </w:p>
  </w:body>
</w:document>"#;
        let ruby_ex = extract_docx_resume(&build_zip(&[(
            "word/document.xml",
            ruby_doc,
            CompressionMethod::Stored,
        )]))
        .unwrap();
        assert_eq!(ruby_ex.text, "Visible");
        assert!(!ruby_ex.text.contains("Before"));
        assert!(!ruby_ex.text.contains("After"));
        assert!(ruby_ex.suspicious_hidden_text.contains("Before"));
        assert!(ruby_ex.suspicious_hidden_text.contains("After"));
        assert!(ruby_ex.suspicious_hidden_items >= 2);

        // H-R7-10: Hidden table style `<w:tblStyle>` hides table cell text unless directly overridden
        let tbl_styles =
            br#"<w:styles xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">
  <w:style w:type="table" w:styleId="HiddenTable"><w:rPr><w:vanish/></w:rPr></w:style>
</w:styles>"#;
        let tbl_doc =
            br#"<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">
  <w:body>
    <w:p><w:r><w:t>Visible</w:t></w:r></w:p>
    <w:tbl>
      <w:tblPr><w:tblStyle w:val="HiddenTable"/></w:tblPr>
      <w:tr><w:tc><w:p>
        <w:r><w:t>HiddenCell</w:t></w:r>
        <w:r><w:rPr><w:vanish w:val="0"/></w:rPr><w:t>DirectVisibleCell</w:t></w:r>
      </w:p></w:tc></w:tr>
    </w:tbl>
  </w:body>
</w:document>"#;
        let tbl_ex = extract_docx_resume(&build_zip(&[
            ("word/document.xml", tbl_doc, CompressionMethod::Stored),
            ("word/styles.xml", tbl_styles, CompressionMethod::Stored),
        ]))
        .unwrap();
        assert!(tbl_ex.text.contains("Visible"));
        assert!(tbl_ex.text.contains("DirectVisibleCell"));
        assert!(!tbl_ex.text.contains("HiddenCell"));
        assert!(tbl_ex.suspicious_hidden_text.contains("HiddenCell"));

        // M-R7-5: `<mc:Choice Requires="w">` wrapping `<w:titlePg/>` is transparent to active `<w:sectPr>` ancestry
        let hb_rels = br#"<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
  <Relationship Id="rIdFirst" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/header" Target="header1.xml"/>
</Relationships>"#;
        let hb_doc = br#"<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main" xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships" xmlns:mc="http://schemas.openxmlformats.org/markup-compatibility/2006">
  <w:body>
    <w:p>
      <w:pPr><w:sectPr><w:headerReference w:type="first" r:id="rIdFirst"/></w:sectPr></w:pPr>
      <w:r><w:t>Body</w:t></w:r>
    </w:p>
    <w:p><w:r><w:t>Second</w:t></w:r></w:p>
    <w:sectPr>
      <mc:AlternateContent><mc:Choice Requires="w"><w:titlePg/></mc:Choice></mc:AlternateContent>
    </w:sectPr>
  </w:body>
</w:document>"#;
        let hb_h1 = br#"<w:hdr xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"><w:p><w:r><w:t>FIRST HEADER</w:t></w:r></w:p></w:hdr>"#;
        let hb_ex = extract_docx_resume(&build_zip(&[
            ("word/document.xml", hb_doc, CompressionMethod::Stored),
            (
                "word/_rels/document.xml.rels",
                hb_rels,
                CompressionMethod::Stored,
            ),
            ("word/header1.xml", hb_h1, CompressionMethod::Stored),
        ]))
        .unwrap();
        assert!(hb_ex.text.contains("FIRST HEADER"));
        assert!(hb_ex.text.contains("Body"));
        assert!(hb_ex.text.contains("Second"));

        // H-R8-8: Historical `<w:tblPrChange>` inside `<w:tblPr>` must NOT overwrite current table style
        let hist_tbl_styles =
            br#"<w:styles xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">
  <w:style w:type="table" w:styleId="HiddenTable"><w:rPr><w:vanish/></w:rPr></w:style>
  <w:style w:type="table" w:styleId="VisibleTable"/>
</w:styles>"#;
        let hist_tbl_doc =
            br#"<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">
  <w:body>
    <w:tbl>
      <w:tblPr>
        <w:tblStyle w:val="HiddenTable"/>
        <w:tblPrChange w:id="1" w:author="Editor">
          <w:tblPr><w:tblStyle w:val="VisibleTable"/></w:tblPr>
        </w:tblPrChange>
      </w:tblPr>
      <w:tr><w:tc><w:p><w:r><w:t>StillHiddenCell</w:t></w:r></w:p></w:tc></w:tr>
    </w:tbl>
    <w:tbl>
      <w:tblPr>
        <w:tblStyle w:val="VisibleTable"/>
        <w:tblPrChange w:id="2" w:author="Editor">
          <w:tblPr><w:tblStyle w:val="HiddenTable"/></w:tblPr>
        </w:tblPrChange>
      </w:tblPr>
      <w:tr><w:tc><w:p><w:r><w:t>StillVisibleCell</w:t></w:r></w:p></w:tc></w:tr>
    </w:tbl>
  </w:body>
</w:document>"#;
        let htbl_ex = extract_docx_resume(&build_zip(&[
            ("word/document.xml", hist_tbl_doc, CompressionMethod::Stored),
            (
                "word/styles.xml",
                hist_tbl_styles,
                CompressionMethod::Stored,
            ),
        ]))
        .unwrap();
        assert!(htbl_ex.text.contains("StillVisibleCell"));
        assert!(!htbl_ex.text.contains("StillHiddenCell"));
        assert!(htbl_ex.suspicious_hidden_text.contains("StillHiddenCell"));

        // Low: `<w:noBreakHyphen/>` normalizes to `-`
        let hyp_doc =
            br#"<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">
  <w:body><w:p><w:r><w:t>full</w:t><w:noBreakHyphen/><w:t>stack</w:t></w:r></w:p></w:body>
</w:document>"#;
        let hyp_ex = extract_docx_resume(&build_zip(&[(
            "word/document.xml",
            hyp_doc,
            CompressionMethod::Stored,
        )]))
        .unwrap();
        assert_eq!(hyp_ex.text, "full-stack");

        // H-R9-8: Self-closing `<w:trPr><w:del .../></w:trPr>` deletes the entire table row,
        // while historical `<w:trPrChange>` retains the live row.
        let del_row_doc =
            br#"<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">
  <w:body>
    <w:tbl>
      <w:tr><w:tc><w:p><w:r><w:t>Live</w:t></w:r></w:p></w:tc></w:tr>
      <w:tr>
        <w:trPr><w:del w:id="1" w:author="Editor"/></w:trPr>
        <w:tc><w:p><w:r><w:t>Deleted Python</w:t></w:r></w:p></w:tc>
      </w:tr>
      <w:tr>
        <w:trPr>
          <w:trPrChange w:id="2" w:author="Editor">
            <w:trPr><w:del w:id="3" w:author="Editor"/></w:trPr>
          </w:trPrChange>
        </w:trPr>
        <w:tc><w:p><w:r><w:t>Still current</w:t></w:r></w:p></w:tc>
      </w:tr>
    </w:tbl>
  </w:body>
</w:document>"#;
        let del_row_ex = extract_docx_resume(&build_zip(&[(
            "word/document.xml",
            del_row_doc,
            CompressionMethod::Stored,
        )]))
        .unwrap();
        assert!(del_row_ex.text.contains("Live"));
        assert!(del_row_ex.text.contains("Still current"));
        assert!(
            !del_row_ex.text.contains("Deleted Python"),
            "H-R9-8: Deleted table row must not appear in visible output: {}",
            del_row_ex.text
        );

        // M-R9-3: Active `<w:tblStylePr w:type="firstRow">` visibility applies iff `w:tblLook`
        // enables `firstRow`, and direct run `<w:vanish w:val="0"/>` overrides it.
        let first_row_styles =
            br#"<w:styles xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">
  <w:style w:type="table" w:styleId="HideFirst">
    <w:tblStylePr w:type="firstRow">
      <w:rPr><w:vanish/></w:rPr>
    </w:tblStylePr>
  </w:style>
</w:styles>"#;
        let first_yes_doc =
            br#"<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">
  <w:body>
    <w:tbl>
      <w:tblPr>
        <w:tblStyle w:val="HideFirst"/>
        <w:tblLook w:val="0020" w:firstRow="1"/>
      </w:tblPr>
      <w:tr><w:tc><w:p><w:r><w:t>First Python</w:t></w:r></w:p></w:tc></w:tr>
      <w:tr><w:tc><w:p><w:r><w:t>Second</w:t></w:r></w:p></w:tc></w:tr>
    </w:tbl>
  </w:body>
</w:document>"#;
        let first_yes = extract_docx_resume(&build_zip(&[
            (
                "word/document.xml",
                first_yes_doc,
                CompressionMethod::Stored,
            ),
            (
                "word/styles.xml",
                first_row_styles,
                CompressionMethod::Stored,
            ),
        ]))
        .unwrap();
        assert!(!first_yes.text.contains("First Python"));
        assert!(first_yes.text.contains("Second"));
        assert_eq!(first_yes.suspicious_hidden_items, 1);
        assert!(first_yes.suspicious_hidden_text.contains("First Python"));

        let first_no_doc =
            br#"<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">
  <w:body>
    <w:tbl>
      <w:tblPr>
        <w:tblStyle w:val="HideFirst"/>
        <w:tblLook w:val="0000" w:firstRow="0"/>
      </w:tblPr>
      <w:tr><w:tc><w:p><w:r><w:t>First Python</w:t></w:r></w:p></w:tc></w:tr>
      <w:tr><w:tc><w:p><w:r><w:t>Second</w:t></w:r></w:p></w:tc></w:tr>
    </w:tbl>
  </w:body>
</w:document>"#;
        let first_no = extract_docx_resume(&build_zip(&[
            ("word/document.xml", first_no_doc, CompressionMethod::Stored),
            (
                "word/styles.xml",
                first_row_styles,
                CompressionMethod::Stored,
            ),
        ]))
        .unwrap();
        assert!(first_no.text.contains("First Python"));
        assert!(first_no.text.contains("Second"));
        assert_eq!(first_no.suspicious_hidden_items, 0);

        // M-R9-4: Reject empty document.xml, foreign root `<x/>`, adjacent double roots, and
        // text outside root; continue to accept valid empty `<w:body/>`.
        for bad_doc in [
            b"".as_slice(),
            b"<x/>".as_slice(),
            b"<w:document xmlns:w=\"http://schemas.openxmlformats.org/wordprocessingml/2006/main\"><w:body><w:p><w:r><w:t>One</w:t></w:r></w:p></w:body></w:document><w:document xmlns:w=\"http://schemas.openxmlformats.org/wordprocessingml/2006/main\"><w:body><w:p><w:r><w:t>Two</w:t></w:r></w:p></w:body></w:document>".as_slice(),
            b"junk<w:document xmlns:w=\"http://schemas.openxmlformats.org/wordprocessingml/2006/main\"><w:body/></w:document>".as_slice(),
            b"<w:document xmlns:w=\"http://schemas.openxmlformats.org/wordprocessingml/2006/main\"/>".as_slice(),
        ] {
            assert!(
                extract_docx_resume(&build_zip(&[(
                    "word/document.xml",
                    bad_doc,
                    CompressionMethod::Stored,
                )]))
                .is_err(),
                "M-R9-4: Malformed document.xml root must be rejected: {:?}",
                String::from_utf8_lossy(bad_doc)
            );
        }
        let valid_empty = extract_docx_resume(&build_zip(&[(
            "word/document.xml",
            b"<w:document xmlns:w=\"http://schemas.openxmlformats.org/wordprocessingml/2006/main\"><w:body/></w:document>",
            CompressionMethod::Stored,
        )]))
        .unwrap();
        assert!(valid_empty.text.is_empty());

        // H-R10-15: Tracked `<w:tcPr><w:cellDel .../></w:tcPr>` removes cell content while
        // historical `<w:tcPrChange>` preserves live cell content.
        let cell_del_doc =
            br#"<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">
  <w:body>
    <w:tbl>
      <w:tr>
        <w:tc>
          <w:tcPr><w:cellDel w:id="1" w:author="Editor"/></w:tcPr>
          <w:p><w:r><w:t>DeletedCell</w:t></w:r></w:p>
        </w:tc>
        <w:tc>
          <w:tcPr>
            <w:tcPrChange w:id="2" w:author="Editor">
              <w:tcPr><w:cellDel w:id="3" w:author="Editor"/></w:tcPr>
            </w:tcPrChange>
          </w:tcPr>
          <w:p><w:r><w:t>LiveCell</w:t></w:r></w:p>
        </w:tc>
      </w:tr>
    </w:tbl>
  </w:body>
</w:document>"#;
        let cell_del_ex = extract_docx_resume(&build_zip(&[(
            "word/document.xml",
            cell_del_doc,
            CompressionMethod::Stored,
        )]))
        .unwrap();
        assert!(!cell_del_ex.text.contains("DeletedCell"));
        assert_eq!(cell_del_ex.text, "LiveCell");

        // M-R10-5: Deleted row contributes ZERO hidden-text diagnostics and does NOT consume
        // the `firstRow` conditional formatting position of the surviving first row.
        let del_hidden_doc =
            br#"<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">
  <w:body>
    <w:tbl>
      <w:tblPr>
        <w:tblStyle w:val="HideFirst"/>
        <w:tblLook w:val="0020" w:firstRow="1"/>
      </w:tblPr>
      <w:tr>
        <w:trPr><w:del w:id="1" w:author="Editor"/></w:trPr>
        <w:tc><w:p><w:r><w:rPr><w:vanish/></w:rPr><w:t>RemovedHidden</w:t></w:r></w:p></w:tc>
      </w:tr>
      <w:tr><w:tc><w:p><w:r><w:t>SurvivingFirst</w:t></w:r></w:p></w:tc></w:tr>
      <w:tr><w:tc><w:p><w:r><w:t>SurvivingSecond</w:t></w:r></w:p></w:tc></w:tr>
    </w:tbl>
  </w:body>
</w:document>"#;
        let del_hidden_ex = extract_docx_resume(&build_zip(&[
            (
                "word/document.xml",
                del_hidden_doc,
                CompressionMethod::Stored,
            ),
            (
                "word/styles.xml",
                first_row_styles,
                CompressionMethod::Stored,
            ),
        ]))
        .unwrap();
        assert!(!del_hidden_ex.text.contains("RemovedHidden"));
        assert!(!del_hidden_ex
            .suspicious_hidden_text
            .contains("RemovedHidden"));
        assert!(!del_hidden_ex.text.contains("SurvivingFirst"));
        assert!(del_hidden_ex
            .suspicious_hidden_text
            .contains("SurvivingFirst"));
        assert_eq!(del_hidden_ex.text, "SurvivingSecond");
        assert_eq!(del_hidden_ex.suspicious_hidden_items, 1);

        // M-R10-6: Active `lastRow` (`0040`/`w:lastRow="1"`) and `lastCol` (`0100`/`w:lastColumn="1"`)
        // hide final row/column text while direct `<w:vanish w:val="0"/>` overrides cleanly.
        let last_cond_styles =
            br#"<w:styles xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">
  <w:style w:type="table" w:styleId="HideLast">
    <w:tblStylePr w:type="lastRow"><w:rPr><w:vanish/></w:rPr></w:tblStylePr>
    <w:tblStylePr w:type="lastCol"><w:rPr><w:vanish/></w:rPr></w:tblStylePr>
  </w:style>
</w:styles>"#;
        let last_row_doc =
            br#"<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">
  <w:body>
    <w:tbl>
      <w:tblPr>
        <w:tblStyle w:val="HideLast"/>
        <w:tblLook w:val="0040" w:lastRow="1"/>
      </w:tblPr>
      <w:tr><w:tc><w:p><w:r><w:t>KeepTop</w:t></w:r></w:p></w:tc></w:tr>
      <w:tr><w:tc><w:p><w:r><w:t>HideBottom</w:t></w:r><w:r><w:rPr><w:vanish w:val="0"/></w:rPr><w:t> OverrideVisible</w:t></w:r></w:p></w:tc></w:tr>
    </w:tbl>
  </w:body>
</w:document>"#;
        let last_row_ex = extract_docx_resume(&build_zip(&[
            ("word/document.xml", last_row_doc, CompressionMethod::Stored),
            (
                "word/styles.xml",
                last_cond_styles,
                CompressionMethod::Stored,
            ),
        ]))
        .unwrap();
        assert!(last_row_ex.text.contains("KeepTop"));
        assert!(last_row_ex.text.contains("OverrideVisible"));
        assert!(!last_row_ex.text.contains("HideBottom"));
        assert!(last_row_ex.suspicious_hidden_text.contains("HideBottom"));

        let last_col_doc =
            br#"<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">
  <w:body>
    <w:tbl>
      <w:tblPr>
        <w:tblStyle w:val="HideLast"/>
        <w:tblLook w:val="0100" w:lastColumn="1"/>
      </w:tblPr>
      <w:tr>
        <w:tc><w:p><w:r><w:t>LeftKeep</w:t></w:r></w:p></w:tc>
        <w:tc><w:p><w:r><w:t>RightHide</w:t></w:r></w:p></w:tc>
      </w:tr>
    </w:tbl>
  </w:body>
</w:document>"#;
        let last_col_ex = extract_docx_resume(&build_zip(&[
            ("word/document.xml", last_col_doc, CompressionMethod::Stored),
            (
                "word/styles.xml",
                last_cond_styles,
                CompressionMethod::Stored,
            ),
        ]))
        .unwrap();
        assert_eq!(last_col_ex.text, "LeftKeep");
        assert!(last_col_ex.suspicious_hidden_text.contains("RightHide"));

        // M-R10-7: Reject out-of-body paragraph, duplicate body, and unselected-MCE body.
        for bad_body in [
            br#"<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"><w:body/><w:p><w:r><w:t>Outside</w:t></w:r></w:p></w:document>"#.as_slice(),
            br#"<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"><w:body><w:p><w:r><w:t>A</w:t></w:r></w:p></w:body><w:body><w:p><w:r><w:t>B</w:t></w:r></w:p></w:body></w:document>"#.as_slice(),
            br#"<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main" xmlns:mc="http://schemas.openxmlformats.org/markup-compatibility/2006" xmlns:fut="http://example.com/future"><mc:AlternateContent><mc:Choice Requires="fut"><w:body/></mc:Choice><mc:Fallback><w:p><w:r><w:t>Fallback</w:t></w:r></w:p></mc:Fallback></mc:AlternateContent></w:document>"#.as_slice(),
        ] {
            assert!(
                extract_docx_resume(&build_zip(&[(
                    "word/document.xml",
                    bad_body,
                    CompressionMethod::Stored,
                )]))
                .is_err(),
                "M-R10-7: Invalid body structure must be rejected"
            );
        }

        // M-R10-8: Foreign roots in styles.xml, settings.xml, and document.xml.rels are rejected.
        let ok_doc = br#"<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"><w:body><w:p><w:r><w:t>Python</w:t></w:r></w:p></w:body></w:document>"#;
        assert!(extract_docx_resume(&build_zip(&[
            ("word/document.xml", ok_doc, CompressionMethod::Stored),
            (
                "word/styles.xml",
                br#"<x xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"><w:docDefaults><w:rPrDefault><w:rPr><w:vanish/></w:rPr></w:rPrDefault></w:docDefaults></x>"#,
                CompressionMethod::Stored,
            ),
        ]))
        .is_err());
        assert!(extract_docx_resume(&build_zip(&[
            ("word/document.xml", ok_doc, CompressionMethod::Stored),
            (
                "word/settings.xml",
                br#"<x xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"><w:evenAndOddHeaders/></x>"#,
                CompressionMethod::Stored,
            ),
        ]))
        .is_err());
        assert!(extract_docx_resume(&build_zip(&[
            ("word/document.xml", ok_doc, CompressionMethod::Stored),
            (
                "word/_rels/document.xml.rels",
                br#"<x xmlns="http://schemas.openxmlformats.org/package/2006/relationships"><Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/header" Target="header1.xml"/></x>"#,
                CompressionMethod::Stored,
            ),
        ]))
        .is_err());

        // H-R11-16: Conditional `band1Horz` white text and `nwCell` vanish styles hide text when
        // enabled in `w:tblLook` and stay visible when disabled.
        let band_styles =
            br#"<w:styles xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">
  <w:style w:type="table" w:styleId="BandStyle">
    <w:tblStylePr w:type="band1Horz"><w:rPr><w:color w:val="FFFFFF"/></w:rPr></w:tblStylePr>
    <w:tblStylePr w:type="nwCell"><w:rPr><w:vanish/></w:rPr></w:tblStylePr>
  </w:style>
</w:styles>"#;
        let band_on_doc =
            br#"<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">
  <w:body>
    <w:tbl>
      <w:tblPr>
        <w:tblStyle w:val="BandStyle"/>
        <w:tblLook w:val="0400" w:noHBand="0" w:noVBand="1"/>
      </w:tblPr>
      <w:tr><w:tc><w:p><w:r><w:t>Python</w:t></w:r></w:p></w:tc></w:tr>
      <w:tr><w:tc><w:p><w:r><w:t>Live</w:t></w:r></w:p></w:tc></w:tr>
      <w:tr><w:tc><w:p><w:r><w:t>Rust</w:t></w:r></w:p></w:tc></w:tr>
    </w:tbl>
  </w:body>
</w:document>"#;
        let band_on_ex = extract_docx_resume(&build_zip(&[
            ("word/document.xml", band_on_doc, CompressionMethod::Stored),
            ("word/styles.xml", band_styles, CompressionMethod::Stored),
        ]))
        .unwrap();
        assert_eq!(band_on_ex.text, "Live");
        assert!(band_on_ex.suspicious_hidden_text.contains("Python"));
        assert!(band_on_ex.suspicious_hidden_text.contains("Rust"));

        let band_off_doc =
            br#"<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">
  <w:body>
    <w:tbl>
      <w:tblPr>
        <w:tblStyle w:val="BandStyle"/>
        <w:tblLook w:val="0600" w:noHBand="1" w:noVBand="1"/>
      </w:tblPr>
      <w:tr><w:tc><w:p><w:r><w:t>Python</w:t></w:r></w:p></w:tc></w:tr>
      <w:tr><w:tc><w:p><w:r><w:t>Live</w:t></w:r></w:p></w:tc></w:tr>
    </w:tbl>
  </w:body>
</w:document>"#;
        let band_off_ex = extract_docx_resume(&build_zip(&[
            ("word/document.xml", band_off_doc, CompressionMethod::Stored),
            ("word/styles.xml", band_styles, CompressionMethod::Stored),
        ]))
        .unwrap();
        assert!(band_off_ex.text.contains("Python"));
        assert!(band_off_ex.text.contains("Live"));
        assert_eq!(band_off_ex.suspicious_hidden_items, 0);

        let corner_doc =
            br#"<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">
  <w:body>
    <w:tbl>
      <w:tblPr>
        <w:tblStyle w:val="BandStyle"/>
        <w:tblLook w:val="06A0" w:firstRow="1" w:firstColumn="1" w:noHBand="1" w:noVBand="1"/>
      </w:tblPr>
      <w:tr>
        <w:tc><w:p><w:r><w:t>HiddenCorner</w:t></w:r></w:p></w:tc>
        <w:tc><w:p><w:r><w:t>VisibleHeader</w:t></w:r></w:p></w:tc>
      </w:tr>
    </w:tbl>
  </w:body>
</w:document>"#;
        let corner_ex = extract_docx_resume(&build_zip(&[
            ("word/document.xml", corner_doc, CompressionMethod::Stored),
            ("word/styles.xml", band_styles, CompressionMethod::Stored),
        ]))
        .unwrap();
        assert_eq!(corner_ex.text, "VisibleHeader");
        assert!(corner_ex.suspicious_hidden_text.contains("HiddenCorner"));

        // H-R11-17: ECMA-376 §17.7.6 precedence — column overrides (`firstCol`) apply AFTER row
        // overrides (`lastRow`) in both color directions.
        let prec_row_black_styles =
            br#"<w:styles xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">
  <w:style w:type="table" w:styleId="RowBlackColWhite">
    <w:tblStylePr w:type="lastRow"><w:rPr><w:color w:val="000000"/></w:rPr></w:tblStylePr>
    <w:tblStylePr w:type="firstCol"><w:rPr><w:color w:val="FFFFFF"/></w:rPr></w:tblStylePr>
  </w:style>
  <w:style w:type="table" w:styleId="RowWhiteColBlack">
    <w:tblStylePr w:type="lastRow"><w:rPr><w:color w:val="FFFFFF"/></w:rPr></w:tblStylePr>
    <w:tblStylePr w:type="firstCol"><w:rPr><w:color w:val="000000"/></w:rPr></w:tblStylePr>
  </w:style>
</w:styles>"#;
        let row_black_doc =
            br#"<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">
  <w:body>
    <w:tbl>
      <w:tblPr>
        <w:tblStyle w:val="RowBlackColWhite"/>
        <w:tblLook w:val="06C0" w:lastRow="1" w:firstColumn="1" w:noHBand="1" w:noVBand="1"/>
      </w:tblPr>
      <w:tr>
        <w:tc><w:p><w:r><w:t>Java</w:t></w:r></w:p></w:tc>
        <w:tc><w:p><w:r><w:t>TopRight</w:t></w:r></w:p></w:tc>
      </w:tr>
      <w:tr>
        <w:tc><w:p><w:r><w:t>Python</w:t></w:r></w:p></w:tc>
        <w:tc><w:p><w:r><w:t>BottomRight</w:t></w:r></w:p></w:tc>
      </w:tr>
    </w:tbl>
  </w:body>
</w:document>"#;
        let rb_ex = extract_docx_resume(&build_zip(&[
            (
                "word/document.xml",
                row_black_doc,
                CompressionMethod::Stored,
            ),
            (
                "word/styles.xml",
                prec_row_black_styles,
                CompressionMethod::Stored,
            ),
        ]))
        .unwrap();
        assert!(!rb_ex.text.contains("Python"));
        assert!(!rb_ex.text.contains("Java"));
        assert!(rb_ex.text.contains("TopRight"));
        assert!(rb_ex.text.contains("BottomRight"));
        assert!(rb_ex.suspicious_hidden_text.contains("Python"));

        let row_white_doc =
            br#"<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">
  <w:body>
    <w:tbl>
      <w:tblPr>
        <w:tblStyle w:val="RowWhiteColBlack"/>
        <w:tblLook w:val="06C0" w:lastRow="1" w:firstColumn="1" w:noHBand="1" w:noVBand="1"/>
      </w:tblPr>
      <w:tr>
        <w:tc><w:p><w:r><w:t>TopLeft</w:t></w:r></w:p></w:tc>
        <w:tc><w:p><w:r><w:t>TopRight</w:t></w:r></w:p></w:tc>
      </w:tr>
      <w:tr>
        <w:tc><w:p><w:r><w:t>Python</w:t></w:r></w:p></w:tc>
        <w:tc><w:p><w:r><w:t>HiddenRight</w:t></w:r></w:p></w:tc>
      </w:tr>
    </w:tbl>
  </w:body>
</w:document>"#;
        let rw_ex = extract_docx_resume(&build_zip(&[
            (
                "word/document.xml",
                row_white_doc,
                CompressionMethod::Stored,
            ),
            (
                "word/styles.xml",
                prec_row_black_styles,
                CompressionMethod::Stored,
            ),
        ]))
        .unwrap();
        assert!(rw_ex.text.contains("Python"));
        assert!(!rw_ex.text.contains("HiddenRight"));
        assert!(rw_ex.suspicious_hidden_text.contains("HiddenRight"));

        // H-R11-18: Unsupported `mc:Ignorable` subtree is skipped by default and processed ONLY
        // when explicitly opted in via `mc:ProcessContent`.
        let mc_ignore_doc = br#"<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main" xmlns:mc="http://schemas.openxmlformats.org/markup-compatibility/2006" xmlns:x="http://example.com/ext" mc:Ignorable="x">
  <w:body>
    <w:p><w:r><w:t>Visible</w:t></w:r></w:p>
    <x:metadata><w:p><w:r><w:t>Hidden Python</w:t></w:r></w:p></x:metadata>
  </w:body>
</w:document>"#;
        let mci_ex = extract_docx_resume(&build_zip(&[(
            "word/document.xml",
            mc_ignore_doc,
            CompressionMethod::Stored,
        )]))
        .unwrap();
        assert_eq!(mci_ex.text, "Visible");
        assert!(!mci_ex.text.contains("Hidden Python"));

        let mc_process_doc = br#"<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main" xmlns:mc="http://schemas.openxmlformats.org/markup-compatibility/2006" xmlns:x="http://example.com/ext" mc:Ignorable="x" mc:ProcessContent="x:metadata">
  <w:body>
    <w:p><w:r><w:t>Visible</w:t></w:r></w:p>
    <x:metadata><w:p><w:r><w:t>Processed Python</w:t></w:r></w:p></x:metadata>
  </w:body>
</w:document>"#;
        let mcp_ex = extract_docx_resume(&build_zip(&[(
            "word/document.xml",
            mc_process_doc,
            CompressionMethod::Stored,
        )]))
        .unwrap();
        assert_eq!(mcp_ex.text, "Visible\nProcessed Python");

        // M-R11-9: Positional tab `<w:ptab/>` separates adjacent tokens like `<w:tab/>`.
        let ptab_doc =
            br#"<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">
  <w:body><w:p><w:r><w:t>Python</w:t><w:ptab w:relativeTo="margin" w:alignment="right" w:leader="none"/><w:t>Engineer</w:t></w:r></w:p></w:body>
</w:document>"#;
        let ptab_ex = extract_docx_resume(&build_zip(&[(
            "word/document.xml",
            ptab_doc,
            CompressionMethod::Stored,
        )]))
        .unwrap();
        assert_eq!(ptab_ex.text, "Python Engineer");

        // M-R11-10: Hidden-only nested text box does NOT split surrounding visible word `Rust`.
        let hidden_box_doc =
            br#"<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">
  <w:body>
    <w:p>
      <w:r><w:t>Ru</w:t></w:r>
      <w:r><w:drawing><w:txbxContent><w:p><w:r><w:rPr><w:vanish/></w:rPr><w:t>SecretBox</w:t></w:r></w:p></w:txbxContent></w:drawing></w:r>
      <w:r><w:t>st</w:t></w:r>
    </w:p>
  </w:body>
</w:document>"#;
        let hbox_ex = extract_docx_resume(&build_zip(&[(
            "word/document.xml",
            hidden_box_doc,
            CompressionMethod::Stored,
        )]))
        .unwrap();
        assert_eq!(hbox_ex.text, "Rust");
        assert!(hbox_ex.suspicious_hidden_text.contains("SecretBox"));
        assert_eq!(hbox_ex.suspicious_hidden_items, 1);

        // H-R12-20: Configured `tblStyleRowBandSize` / `tblStyleColBandSize` = 2 AND ECMA-376
        // band precedence (`band1Vert` BEFORE `band1Horz`, so white horizontal band wins over black
        // vertical band).
        let band2_styles =
            br#"<w:styles xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">
  <w:style w:type="table" w:styleId="RowBand2">
    <w:tblPr><w:tblStyleRowBandSize w:val="2"/></w:tblPr>
    <w:tblStylePr w:type="band1Horz"><w:rPr><w:color w:val="FFFFFF"/></w:rPr></w:tblStylePr>
  </w:style>
  <w:style w:type="table" w:styleId="BandPrecedence">
    <w:tblStylePr w:type="band1Vert"><w:rPr><w:color w:val="000000"/></w:rPr></w:tblStylePr>
    <w:tblStylePr w:type="band1Horz"><w:rPr><w:color w:val="FFFFFF"/></w:rPr></w:tblStylePr>
  </w:style>
</w:styles>"#;
        let row_size2_doc =
            br#"<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">
  <w:body>
    <w:tbl>
      <w:tblPr>
        <w:tblStyle w:val="RowBand2"/>
        <w:tblLook w:val="0400" w:noHBand="0" w:noVBand="1"/>
      </w:tblPr>
      <w:tr><w:tc><w:p><w:r><w:t>Row0Hide</w:t></w:r></w:p></w:tc></w:tr>
      <w:tr><w:tc><w:p><w:r><w:t>Row1Hide</w:t></w:r></w:p></w:tc></w:tr>
      <w:tr><w:tc><w:p><w:r><w:t>Row2Show</w:t></w:r></w:p></w:tc></w:tr>
      <w:tr><w:tc><w:p><w:r><w:t>Row3Show</w:t></w:r></w:p></w:tc></w:tr>
    </w:tbl>
  </w:body>
</w:document>"#;
        let rs2_ex = extract_docx_resume(&build_zip(&[
            (
                "word/document.xml",
                row_size2_doc,
                CompressionMethod::Stored,
            ),
            ("word/styles.xml", band2_styles, CompressionMethod::Stored),
        ]))
        .unwrap();
        assert_eq!(rs2_ex.text, "Row2Show\nRow3Show");
        assert!(rs2_ex.suspicious_hidden_text.contains("Row0Hide"));
        assert!(rs2_ex.suspicious_hidden_text.contains("Row1Hide"));

        let band_both_doc =
            br#"<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">
  <w:body>
    <w:tbl>
      <w:tblPr>
        <w:tblStyle w:val="BandPrecedence"/>
        <w:tblLook w:val="0000" w:noHBand="0" w:noVBand="0"/>
      </w:tblPr>
      <w:tr><w:tc><w:p><w:r><w:t>HideByHorzBand</w:t></w:r></w:p></w:tc></w:tr>
    </w:tbl>
  </w:body>
</w:document>"#;
        let bb_ex = extract_docx_resume(&build_zip(&[
            (
                "word/document.xml",
                band_both_doc,
                CompressionMethod::Stored,
            ),
            ("word/styles.xml", band2_styles, CompressionMethod::Stored),
        ]))
        .unwrap();
        assert!(!bb_ex.text.contains("HideByHorzBand"));
        assert!(bb_ex.suspicious_hidden_text.contains("HideByHorzBand"));

        // H-R12-21: `mc:ProcessContent`-unwrapped elements are transparent to Word ancestry
        // (`<w:tcPr><x:wrap><w:cellDel/></x:wrap></w:tcPr>` still deletes the cell, and
        // `<w:tblPr><x:wrap><w:tblStyle .../></x:wrap></w:tblPr>` still applies the table style).
        let pc_wrap_doc = br#"<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main" xmlns:mc="http://schemas.openxmlformats.org/markup-compatibility/2006" xmlns:x="http://example.com/ext" mc:Ignorable="x" mc:ProcessContent="x:wrap">
  <w:body>
    <w:tbl>
      <w:tr>
        <w:tc>
          <w:tcPr><x:wrap><w:cellDel w:id="1" w:author="Editor"/></x:wrap></w:tcPr>
          <w:p><w:r><w:t>DeletedWrapped</w:t></w:r></w:p>
        </w:tc>
        <w:tc><w:p><w:r><w:t>Live</w:t></w:r></w:p></w:tc>
      </w:tr>
    </w:tbl>
  </w:body>
</w:document>"#;
        let pcw_ex = extract_docx_resume(&build_zip(&[(
            "word/document.xml",
            pc_wrap_doc,
            CompressionMethod::Stored,
        )]))
        .unwrap();
        assert_eq!(pcw_ex.text, "Live");
        assert!(!pcw_ex.text.contains("DeletedWrapped"));

        // M-R12-10: Nested hidden text box inside a vanished run in a table cell preserves all 3
        // hidden items in exact source order (`Before`, `Box`, `After`).
        let box_cell_doc =
            br#"<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">
  <w:body>
    <w:tbl>
      <w:tr><w:tc><w:p>
        <w:r>
          <w:rPr><w:vanish/></w:rPr>
          <w:t>Before</w:t>
          <w:drawing><w:txbxContent><w:p><w:r><w:rPr><w:vanish/></w:rPr><w:t>Box</w:t></w:r></w:p></w:txbxContent></w:drawing>
          <w:t>After</w:t>
        </w:r>
      </w:p></w:tc></w:tr>
    </w:tbl>
  </w:body>
</w:document>"#;
        let bc_ex = extract_docx_resume(&build_zip(&[(
            "word/document.xml",
            box_cell_doc,
            CompressionMethod::Stored,
        )]))
        .unwrap();
        assert!(bc_ex.text.is_empty());
        assert_eq!(bc_ex.suspicious_hidden_items, 3);
        assert_eq!(bc_ex.suspicious_hidden_text, "Before Box After");

        // M-R12-11: Nested `<w:ruby>` runs inside a cell where black `lastCol` overrides white
        // `firstRow` inherit final resolved table color and remain visible (`StartReadPythonEnd`).
        let ruby_tbl_styles =
            br#"<w:styles xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">
  <w:style w:type="table" w:styleId="WhiteFirstBlackLastCol">
    <w:tblStylePr w:type="firstRow"><w:rPr><w:color w:val="FFFFFF"/></w:rPr></w:tblStylePr>
    <w:tblStylePr w:type="lastCol"><w:rPr><w:color w:val="000000"/></w:rPr></w:tblStylePr>
  </w:style>
</w:styles>"#;
        let ruby_tbl_doc =
            br#"<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">
  <w:body>
    <w:tbl>
      <w:tblPr>
        <w:tblStyle w:val="WhiteFirstBlackLastCol"/>
        <w:tblLook w:val="0720" w:firstRow="1" w:lastColumn="1" w:noHBand="1" w:noVBand="1"/>
      </w:tblPr>
      <w:tr>
        <w:tc><w:p><w:r><w:t>HiddenCol0</w:t></w:r></w:p></w:tc>
        <w:tc><w:p><w:r>
          <w:t>Start</w:t>
          <w:ruby>
            <w:rt><w:r><w:t>Read</w:t></w:r></w:rt>
            <w:rubyBase><w:r><w:t>Python</w:t></w:r></w:rubyBase>
          </w:ruby>
          <w:t>End</w:t>
        </w:r></w:p></w:tc>
      </w:tr>
    </w:tbl>
  </w:body>
</w:document>"#;
        let rt_ex = extract_docx_resume(&build_zip(&[
            ("word/document.xml", ruby_tbl_doc, CompressionMethod::Stored),
            (
                "word/styles.xml",
                ruby_tbl_styles,
                CompressionMethod::Stored,
            ),
        ]))
        .unwrap();
        assert_eq!(rt_ex.text, "StartReadPythonEnd");
        assert!(rt_ex.suspicious_hidden_text.contains("HiddenCol0"));
        assert!(!rt_ex.suspicious_hidden_text.contains("Read"));
        assert!(!rt_ex.suspicious_hidden_text.contains("Python"));

        // H-R13-17: Missing `<w:tblLook>` defaults horizontal banding enabled, AND padded integer
        // attributes (`w:val=" 2 "`) parse cleanly per XML Schema whitespace rules.
        let pad_band_styles =
            br#"<w:styles xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">
  <w:style w:type="table" w:styleId="RowBand2Pad">
    <w:tblPr><w:tblStyleRowBandSize w:val=" 2 "/></w:tblPr>
    <w:tblStylePr w:type="band1Horz"><w:rPr><w:color w:val="FFFFFF"/></w:rPr></w:tblStylePr>
  </w:style>
</w:styles>"#;
        let nolook_doc =
            br#"<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">
  <w:body>
    <w:tbl>
      <w:tblPr><w:tblStyle w:val="RowBand2Pad"/></w:tblPr>
      <w:tr><w:tc><w:p><w:r><w:t>Row0Hide</w:t></w:r></w:p></w:tc></w:tr>
      <w:tr><w:tc><w:p><w:r><w:t>Row1Hide</w:t></w:r></w:p></w:tc></w:tr>
      <w:tr><w:tc><w:p><w:r><w:t>Row2Show</w:t></w:r></w:p></w:tc></w:tr>
    </w:tbl>
  </w:body>
</w:document>"#;
        let nl_ex = extract_docx_resume(&build_zip(&[
            ("word/document.xml", nolook_doc, CompressionMethod::Stored),
            (
                "word/styles.xml",
                pad_band_styles,
                CompressionMethod::Stored,
            ),
        ]))
        .unwrap();
        assert_eq!(nl_ex.text, "Row2Show");
        assert!(nl_ex.suspicious_hidden_text.contains("Row0Hide"));
        assert!(nl_ex.suspicious_hidden_text.contains("Row1Hide"));

        // H-R13-18: ECMA-376 §10.1.3 reset rule — child redeclaring `mc:Ignorable="x"` without
        // renewing `mc:ProcessContent` cancels ancestor `mc:ProcessContent="x:wrap"`.
        let mc_reset_doc = br#"<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main" xmlns:mc="http://schemas.openxmlformats.org/markup-compatibility/2006" xmlns:x="http://example.com/ext" mc:Ignorable="x" mc:ProcessContent="x:wrap">
  <w:body mc:Ignorable="x">
    <x:wrap><w:p><w:r><w:t>IgnoredMetadata</w:t></w:r></w:p></x:wrap>
    <w:tbl>
      <w:tr>
        <w:tc>
          <w:tcPr><x:wrap><w:cellDel w:id="1" w:author="Editor"/></x:wrap></w:tcPr>
          <w:p><w:r><w:t>Python</w:t></w:r></w:p>
        </w:tc>
        <w:tc><w:p><w:r><w:t>Live</w:t></w:r></w:p></w:tc>
      </w:tr>
    </w:tbl>
  </w:body>
</w:document>"#;
        let mcr_ex = extract_docx_resume(&build_zip(&[(
            "word/document.xml",
            mc_reset_doc,
            CompressionMethod::Stored,
        )]))
        .unwrap();
        assert!(!mcr_ex.text.contains("IgnoredMetadata"));
        assert_eq!(mcr_ex.text, "Python | Live");

        // M-R13-8: Empty nested text box inside a vanished run in a table cell preserves 2 distinct
        // hidden items (`Before After`), matching standalone extraction.
        let empty_box_cell =
            br#"<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">
  <w:body>
    <w:tbl>
      <w:tr><w:tc><w:p>
        <w:r>
          <w:rPr><w:vanish/></w:rPr>
          <w:t>Before</w:t>
          <w:drawing><w:txbxContent/></w:drawing>
          <w:t>After</w:t>
        </w:r>
      </w:p></w:tc></w:tr>
    </w:tbl>
  </w:body>
</w:document>"#;
        let ebc_ex = extract_docx_resume(&build_zip(&[(
            "word/document.xml",
            empty_box_cell,
            CompressionMethod::Stored,
        )]))
        .unwrap();
        assert_eq!(ebc_ex.suspicious_hidden_items, 2);
        assert_eq!(ebc_ex.suspicious_hidden_text, "Before After");

        // M-R13-9: Conditional `firstRow` `<w:vanish/>` XOR paragraph-style `<w:vanish/>` cancels
        // to visible for BOTH outer text AND nested `<w:ruby>` runs (`StartReadPythonEnd`).
        let ruby_tog_styles =
            br#"<w:styles xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">
  <w:style w:type="table" w:styleId="VanishFirst">
    <w:tblStylePr w:type="firstRow"><w:rPr><w:vanish/></w:rPr></w:tblStylePr>
  </w:style>
  <w:style w:type="paragraph" w:styleId="VanishPara">
    <w:rPr><w:vanish/></w:rPr>
  </w:style>
</w:styles>"#;
        let ruby_tog_doc =
            br#"<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">
  <w:body>
    <w:tbl>
      <w:tblPr>
        <w:tblStyle w:val="VanishFirst"/>
        <w:tblLook w:val="0620" w:firstRow="1" w:noHBand="1" w:noVBand="1"/>
      </w:tblPr>
      <w:tr><w:tc><w:p>
        <w:pPr><w:pStyle w:val="VanishPara"/></w:pPr>
        <w:r>
          <w:t>Start</w:t>
          <w:ruby>
            <w:rt><w:r><w:t>Read</w:t></w:r></w:rt>
            <w:rubyBase><w:r><w:t>Python</w:t></w:r></w:rubyBase>
          </w:ruby>
          <w:t>End</w:t>
        </w:r>
      </w:p></w:tc></w:tr>
    </w:tbl>
  </w:body>
</w:document>"#;
        let rtog_ex = extract_docx_resume(&build_zip(&[
            ("word/document.xml", ruby_tog_doc, CompressionMethod::Stored),
            (
                "word/styles.xml",
                ruby_tog_styles,
                CompressionMethod::Stored,
            ),
        ]))
        .unwrap();
        assert_eq!(rtog_ex.text, "StartReadPythonEnd");
        assert_eq!(rtog_ex.suspicious_hidden_items, 0);
    }

    #[test]
    fn rejects_doctype_duplicate_attrs_and_excessive_xml_depth() {
        let xxe_xml = r#"<?xml version="1.0"?><!DOCTYPE foo [<!ENTITY xxe "boom">]><w:document/>"#;
        let bytes = build_zip(&[(
            "word/document.xml",
            xxe_xml.as_bytes(),
            CompressionMethod::Stored,
        )]);
        assert!(extract_docx_resume(&bytes).is_err());

        let dup_attr = r#"<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"><w:body><w:p><w:r><w:rPr><w:vanish w:val="1" w:val="0"/></w:rPr><w:t>Hi</w:t></w:r></w:p></w:body></w:document>"#;
        let dup_bytes = build_zip(&[(
            "word/document.xml",
            dup_attr.as_bytes(),
            CompressionMethod::Stored,
        )]);
        assert!(extract_docx_resume(&dup_bytes).is_err());

        let depth_open = "<a>".repeat(140);
        let depth_close = "</a>".repeat(140);
        let deep_xml = format!(
            r#"<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"><w:body>{depth_open}{depth_close}</w:body></w:document>"#
        );
        let deep_bytes = build_zip(&[(
            "word/document.xml",
            deep_xml.as_bytes(),
            CompressionMethod::Stored,
        )]);
        assert!(matches!(
            extract_docx_resume(&deep_bytes),
            Err(localats::LocalAtsError::LimitExceeded(_))
        ));
    }

    #[test]
    fn rejects_zip_compression_ratio_bomb_and_duplicate_cd_entry() {
        let bomb_body = format!("<w:document>{}</w:document>", " ".repeat(1_000_000));
        let bytes = build_zip(&[(
            "word/document.xml",
            bomb_body.as_bytes(),
            CompressionMethod::Deflated,
        )]);
        assert!(extract_docx_resume(&bytes).is_err());

        // H8: Duplicate physical `word/document.xml` entries in central directory must be rejected
        // Craft a real adversarial duplicate-entry ZIP by mutating a second entry's name bytes.
        let xml = b"<w:document xmlns:w=\"http://schemas.openxmlformats.org/wordprocessingml/2006/main\"><w:body><w:p><w:r><w:t>Hello</w:t></w:r></w:p></w:body></w:document>";
        let mut dup_zip = build_zip(&[
            ("word/document.xml", xml, CompressionMethod::Stored),
            ("word/documen2.xml", xml, CompressionMethod::Stored),
        ]);
        let needle = b"word/documen2.xml";
        let replacement = b"word/document.xml";
        let mut replaced = 0usize;
        let mut pos = 0usize;
        while pos + needle.len() <= dup_zip.len() {
            if &dup_zip[pos..pos + needle.len()] == needle {
                dup_zip[pos..pos + needle.len()].copy_from_slice(replacement);
                replaced += 1;
                pos += needle.len();
            } else {
                pos += 1;
            }
        }
        assert!(
            replaced >= 2,
            "Expected both local and central directory headers patched"
        );
        assert!(extract_docx_resume(&dup_zip).is_err());
    }

    #[test]
    fn rejects_non_canonical_part_path_and_handles_uneven_table_linearly() {
        let xml = b"<w:document xmlns:w=\"http://schemas.openxmlformats.org/wordprocessingml/2006/main\"><w:body><w:p><w:r><w:t>Hello</w:t></w:r></w:p></w:body></w:document>";
        let bytes = build_zip(&[("Word/Document.xml", xml, CompressionMethod::Stored)]);
        assert!(extract_docx_resume(&bytes).is_err());

        // H10: Uneven table (1 tall cell of 500 lines + 50 single-line cells) completes rapidly
        let tall_cell: String = (0..500)
            .map(|i| format!("<w:p><w:r><w:t>Line {i}</w:t></w:r></w:p>"))
            .collect();
        let short_cells: String = (0..50)
            .map(|i| format!("<w:tc><w:p><w:r><w:t>Cell {i}</w:t></w:r></w:p></w:tc>"))
            .collect();
        let table_xml = format!(
            r#"<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"><w:body><w:tbl><w:tr><w:tc>{tall_cell}</w:tc>{short_cells}</w:tr></w:tbl></w:body></w:document>"#
        );
        let tbytes = build_zip(&[(
            "word/document.xml",
            table_xml.as_bytes(),
            CompressionMethod::Deflated,
        )]);
        let start = Instant::now();
        let ex = extract_docx_resume(&tbytes).unwrap();
        assert_eq!(ex.lines.len(), 500);
        assert!(start.elapsed() < Duration::from_secs(2));
    }

    #[test]
    fn regression_suite_14_docx_ruby_sz_mc_tblprex_mustunderstand_regressions() {
        let w = "http://schemas.openxmlformats.org/wordprocessingml/2006/main";
        let mc = "http://schemas.openxmlformats.org/markup-compatibility/2006";

        // 1. Regression #6 (`rubyDefaultCell.docx`): Default character style with `<w:vanish/>`
        // inside a table cell nested `<w:ruby>` must NOT double-XOR toggle visible.
        let ruby_styles = format!(
            r#"<w:styles xmlns:w="{w}">
                <w:style w:type="character" w:default="1" w:styleId="DefChar">
                    <w:rPr><w:vanish/></w:rPr>
                </w:style>
            </w:styles>"#
        );
        let ruby_doc = format!(
            r#"<w:document xmlns:w="{w}"><w:body>
                <w:tbl><w:tr><w:tc><w:p>
                    <w:r>
                        <w:ruby>
                            <w:rt><w:r><w:t>Read</w:t></w:r></w:rt>
                            <w:rubyBase><w:r><w:t>Python</w:t></w:r></w:rubyBase>
                        </w:ruby>
                    </w:r>
                    <w:r><w:rPr><w:vanish w:val="0"/></w:rPr><w:t>Live</w:t></w:r>
                </w:p></w:tc></w:tr></w:tbl>
            </w:body></w:document>"#
        );
        let ruby_bytes = build_zip(&[
            (
                "word/styles.xml",
                ruby_styles.as_bytes(),
                CompressionMethod::Deflated,
            ),
            (
                "word/document.xml",
                ruby_doc.as_bytes(),
                CompressionMethod::Deflated,
            ),
        ]);
        let ruby_ex = extract_docx_resume(&ruby_bytes).unwrap();
        assert_eq!(ruby_ex.lines, vec!["Live"]);
        assert!(ruby_ex.suspicious_hidden_items >= 1);

        // 2. `szstyletrue.docx` & `szCsstyletrue.docx`: Padded style font sizes `" 2 "` hide text.
        for tag_name in ["sz", "szCs"] {
            let sz_styles = format!(
                r#"<w:styles xmlns:w="{w}">
                    <w:style w:type="character" w:styleId="Tiny">
                        <w:rPr><w:{tag_name} w:val=" 2 "/></w:rPr>
                    </w:style>
                </w:styles>"#
            );
            let sz_doc = format!(
                r#"<w:document xmlns:w="{w}"><w:body>
                    <w:p>
                        <w:r><w:rPr><w:rStyle w:val="Tiny"/></w:rPr><w:t>Python</w:t></w:r>
                        <w:r><w:t>Live</w:t></w:r>
                    </w:p>
                </w:body></w:document>"#
            );
            let sz_bytes = build_zip(&[
                (
                    "word/styles.xml",
                    sz_styles.as_bytes(),
                    CompressionMethod::Deflated,
                ),
                (
                    "word/document.xml",
                    sz_doc.as_bytes(),
                    CompressionMethod::Deflated,
                ),
            ]);
            let sz_ex = extract_docx_resume(&sz_bytes).unwrap();
            assert_eq!(sz_ex.lines, vec!["Live"]);
            assert!(sz_ex.suspicious_hidden_items >= 1);
        }

        // 3. `mcwrapped.docx` & `mcbefore.docx`: `mc:ProcessContent` wrapper around unselected
        // Fallback or unsupported Choice inside `<mc:AlternateContent>` must not leak text.
        let mc_wrapped = format!(
            r#"<w:document xmlns:w="{w}" xmlns:mc="{mc}" xmlns:x="urn:example:x"
                mc:Ignorable="x" mc:ProcessContent="x:wrap"><w:body>
                <mc:AlternateContent>
                    <mc:Choice Requires="w"><w:p><w:r><w:t>Live</w:t></w:r></w:p></mc:Choice>
                    <x:wrap><mc:Fallback><w:p><w:r><w:t>Python</w:t></w:r></w:p></mc:Fallback></x:wrap>
                </mc:AlternateContent>
            </w:body></w:document>"#
        );
        let mc_before = format!(
            r#"<w:document xmlns:w="{w}" xmlns:mc="{mc}" xmlns:x="urn:example:x"
                mc:Ignorable="x" mc:ProcessContent="x:wrap"><w:body>
                <mc:AlternateContent>
                    <x:wrap><mc:Choice Requires="x"><w:p><w:r><w:t>Python</w:t></w:r></w:p></mc:Choice></x:wrap>
                    <mc:Fallback><w:p><w:r><w:t>Live</w:t></w:r></w:p></mc:Fallback>
                </mc:AlternateContent>
            </w:body></w:document>"#
        );
        for xml in [mc_wrapped, mc_before] {
            let bytes = build_zip(&[(
                "word/document.xml",
                xml.as_bytes(),
                CompressionMethod::Deflated,
            )]);
            let ex = extract_docx_resume(&bytes).unwrap();
            assert_eq!(ex.lines, vec!["Live"]);
        }

        // 4. `mustx.docx` vs `mustw.docx`: `mc:MustUnderstand` rejects unsupported namespaces.
        let must_x = format!(
            r#"<w:document xmlns:w="{w}" xmlns:mc="{mc}" xmlns:x="urn:example:x" mc:MustUnderstand="x">
                <w:body><w:p><w:r><w:t>Live</w:t></w:r></w:p></w:body>
            </w:document>"#
        );
        let must_x_bytes = build_zip(&[(
            "word/document.xml",
            must_x.as_bytes(),
            CompressionMethod::Deflated,
        )]);
        assert!(extract_docx_resume(&must_x_bytes).is_err());

        let must_w = format!(
            r#"<w:document xmlns:w="{w}" xmlns:mc="{mc}" mc:MustUnderstand="w">
                <w:body><w:p><w:r><w:t>Live</w:t></w:r></w:p></w:body>
            </w:document>"#
        );
        let must_w_bytes = build_zip(&[(
            "word/document.xml",
            must_w.as_bytes(),
            CompressionMethod::Deflated,
        )]);
        assert_eq!(
            extract_docx_resume(&must_w_bytes).unwrap().lines,
            vec!["Live"]
        );

        // 5. `bandOverride.docx`: Row-level `<w:tblPrEx><w:tblLook w:noHBand="0"/></w:tblPrEx>`
        // enables horizontal banding on rows even when table-level `tblLook` has `noHBand="1"`.
        let band_styles = format!(
            r#"<w:styles xmlns:w="{w}">
                <w:style w:type="table" w:styleId="BandHide">
                    <w:tblPr><w:tblStyleRowBandSize w:val="2"/></w:tblPr>
                    <w:tblStylePr w:type="band1Horz">
                        <w:rPr><w:vanish/></w:rPr>
                    </w:tblStylePr>
                </w:style>
            </w:styles>"#
        );
        let band_doc = format!(
            r#"<w:document xmlns:w="{w}"><w:body><w:tbl>
                <w:tblPr>
                    <w:tblStyle w:val="BandHide"/>
                    <w:tblLook w:firstRow="0" w:lastRow="0" w:noHBand="1"/>
                </w:tblPr>
                <w:tr><w:tblPrEx><w:tblLook w:noHBand="0"/></w:tblPrEx><w:tc><w:p><w:r><w:t>A</w:t></w:r></w:p></w:tc></w:tr>
                <w:tr><w:tblPrEx><w:tblLook w:noHBand="0"/></w:tblPrEx><w:tc><w:p><w:r><w:t>Python</w:t></w:r></w:p></w:tc></w:tr>
                <w:tr><w:tblPrEx><w:tblLook w:noHBand="0"/></w:tblPrEx><w:tc><w:p><w:r><w:t>C</w:t></w:r></w:p></w:tc></w:tr>
                <w:tr><w:tblPrEx><w:tblLook w:noHBand="0"/></w:tblPrEx><w:tc><w:p><w:r><w:t>D</w:t></w:r></w:p></w:tc></w:tr>
            </w:tbl></w:body></w:document>"#
        );
        let band_bytes = build_zip(&[
            (
                "word/styles.xml",
                band_styles.as_bytes(),
                CompressionMethod::Deflated,
            ),
            (
                "word/document.xml",
                band_doc.as_bytes(),
                CompressionMethod::Deflated,
            ),
        ]);
        let band_ex = extract_docx_resume(&band_bytes).unwrap();
        assert_eq!(band_ex.lines, vec!["C", "D"]);
        assert_eq!(band_ex.suspicious_hidden_items, 2);

        // 6. `emptyRubyCell.docx`: Empty nested `<w:ruby>` run inside vanished table-cell run
        // preserves `Before` and `After` as two separate hidden items.
        let empty_ruby_doc = format!(
            r#"<w:document xmlns:w="{w}"><w:body>
                <w:tbl><w:tr><w:tc><w:p>
                    <w:r>
                        <w:rPr><w:vanish/></w:rPr>
                        <w:t>Before</w:t>
                        <w:ruby><w:rt><w:r/></w:rt><w:rubyBase><w:r/></w:rubyBase></w:ruby>
                        <w:t>After</w:t>
                    </w:r>
                    <w:r><w:t>Live</w:t></w:r>
                </w:p></w:tc></w:tr></w:tbl>
            </w:body></w:document>"#
        );
        let empty_ruby_bytes = build_zip(&[(
            "word/document.xml",
            empty_ruby_doc.as_bytes(),
            CompressionMethod::Deflated,
        )]);
        let empty_ruby_ex = extract_docx_resume(&empty_ruby_bytes).unwrap();
        assert_eq!(empty_ruby_ex.lines, vec!["Live"]);
        assert_eq!(empty_ruby_ex.suspicious_hidden_items, 2);
    }

    #[test]
    fn regression_suite_15_docx_ruby_fields_xml_and_mc_scaling_regressions() {
        let w = "http://schemas.openxmlformats.org/wordprocessingml/2006/main";
        let mc = "http://schemas.openxmlformats.org/markup-compatibility/2006";

        // 1. `outerCell.docx` & `explicitCell.docx`: Outer run overrides default hidden character
        // style via `rStyle` or direct `vanish="0"`, while nested `<w:ruby>` runs without overrides
        // still inherit default hidden character style (matching standalone controls -> `StartEnd`).
        let ruby_styles = format!(
            r#"<w:styles xmlns:w="{w}">
                <w:style w:type="character" w:default="1" w:styleId="DefChar">
                    <w:rPr><w:vanish/></w:rPr>
                </w:style>
                <w:style w:type="character" w:styleId="NormalChar"/>
            </w:styles>"#
        );
        let outer_cell_doc = format!(
            r#"<w:document xmlns:w="{w}"><w:body>
                <w:tbl><w:tr><w:tc><w:p>
                    <w:r>
                        <w:rPr><w:rStyle w:val="NormalChar"/></w:rPr>
                        <w:t>Start</w:t>
                        <w:ruby>
                            <w:rt><w:r><w:t>Read</w:t></w:r></w:rt>
                            <w:rubyBase><w:r><w:t>Python</w:t></w:r></w:rubyBase>
                        </w:ruby>
                        <w:t>End</w:t>
                    </w:r>
                </w:p><w:p><w:r><w:rPr><w:vanish w:val="0"/></w:rPr><w:t>Live</w:t></w:r></w:p></w:tc></w:tr></w:tbl>
            </w:body></w:document>"#
        );
        let explicit_cell_doc = format!(
            r#"<w:document xmlns:w="{w}"><w:body>
                <w:tbl><w:tr><w:tc><w:p>
                    <w:r>
                        <w:rPr><w:vanish w:val="0"/></w:rPr>
                        <w:t>Start</w:t>
                        <w:ruby>
                            <w:rt><w:r><w:t>Read</w:t></w:r></w:rt>
                            <w:rubyBase><w:r><w:t>Python</w:t></w:r></w:rubyBase>
                        </w:ruby>
                        <w:t>End</w:t>
                    </w:r>
                </w:p><w:p><w:r><w:rPr><w:vanish w:val="0"/></w:rPr><w:t>Live</w:t></w:r></w:p></w:tc></w:tr></w:tbl>
            </w:body></w:document>"#
        );
        for doc in [outer_cell_doc, explicit_cell_doc] {
            let bytes = build_zip(&[
                (
                    "word/styles.xml",
                    ruby_styles.as_bytes(),
                    CompressionMethod::Deflated,
                ),
                (
                    "word/document.xml",
                    doc.as_bytes(),
                    CompressionMethod::Deflated,
                ),
            ]);
            let ex = extract_docx_resume(&bytes).unwrap();
            assert_eq!(ex.lines, vec!["StartEnd", "Live"]);
        }

        // 2. `nestedField.docx`: Nested MERGEFIELD result inside outer IF instruction is excluded.
        let nested_field_doc = format!(
            r#"<w:document xmlns:w="{w}"><w:body><w:p>
                <w:r><w:fldChar w:fldCharType="begin"/></w:r>
                <w:r><w:instrText> IF </w:instrText></w:r>
                <w:r><w:fldChar w:fldCharType="begin"/></w:r>
                <w:r><w:instrText> MERGEFIELD Skill </w:instrText></w:r>
                <w:r><w:fldChar w:fldCharType="separate"/></w:r>
                <w:r><w:t>Python</w:t></w:r>
                <w:r><w:fldChar w:fldCharType="end"/></w:r>
                <w:r><w:fldChar w:fldCharType="separate"/></w:r>
                <w:r><w:t>Live</w:t></w:r>
                <w:r><w:fldChar w:fldCharType="end"/></w:r>
            </w:p></w:body></w:document>"#
        );
        let nf_bytes = build_zip(&[(
            "word/document.xml",
            nested_field_doc.as_bytes(),
            CompressionMethod::Deflated,
        )]);
        assert_eq!(extract_docx_resume(&nf_bytes).unwrap().lines, vec!["Live"]);

        // 3. `unboundElem.docx`: Undeclared element namespace prefix must fail.
        let unbound_doc = format!(
            r#"<w:document xmlns:w="{w}"><w:body><u:foo/><w:p><w:r><w:t>Live</w:t></w:r></w:p></w:body></w:document>"#
        );
        let unbound_bytes = build_zip(&[(
            "word/document.xml",
            unbound_doc.as_bytes(),
            CompressionMethod::Deflated,
        )]);
        assert!(extract_docx_resume(&unbound_bytes).is_err());

        // 4. `depthself.docx`: Self-closing element at depth 129 must be rejected like paired tags.
        let open_128 = "<w:r>".repeat(126);
        let close_128 = "</w:r>".repeat(126);
        let depth_self_doc = format!(
            r#"<w:document xmlns:w="{w}"><w:body>{open_128}<w:t/>{close_128}</w:body></w:document>"#
        );
        let ds_bytes = build_zip(&[(
            "word/document.xml",
            depth_self_doc.as_bytes(),
            CompressionMethod::Deflated,
        )]);
        assert!(matches!(
            extract_docx_resume(&ds_bytes),
            Err(localats::LocalAtsError::LimitExceeded(_))
        ));

        // 5. `paddedBand.docx`: Padded `noHBand=" 0 "` enables horizontal banding.
        let band_styles = format!(
            r#"<w:styles xmlns:w="{w}">
                <w:style w:type="table" w:styleId="BandHide">
                    <w:tblPr><w:tblStyleRowBandSize w:val="2"/></w:tblPr>
                    <w:tblStylePr w:type="band1Horz"><w:rPr><w:vanish/></w:rPr></w:tblStylePr>
                </w:style>
            </w:styles>"#
        );
        let padded_band_doc = format!(
            r#"<w:document xmlns:w="{w}"><w:body><w:tbl>
                <w:tblPr><w:tblStyle w:val="BandHide"/><w:tblLook w:noHBand=" 0 "/></w:tblPr>
                <w:tr><w:tc><w:p><w:r><w:t>A</w:t></w:r></w:p></w:tc></w:tr>
                <w:tr><w:tc><w:p><w:r><w:t>Python</w:t></w:r></w:p></w:tc></w:tr>
                <w:tr><w:tc><w:p><w:r><w:t>C</w:t></w:r></w:p></w:tc></w:tr>
                <w:tr><w:tc><w:p><w:r><w:t>D</w:t></w:r></w:p></w:tc></w:tr>
            </w:tbl></w:body></w:document>"#
        );
        let pb_bytes = build_zip(&[
            (
                "word/styles.xml",
                band_styles.as_bytes(),
                CompressionMethod::Deflated,
            ),
            (
                "word/document.xml",
                padded_band_doc.as_bytes(),
                CompressionMethod::Deflated,
            ),
        ]);
        assert_eq!(
            extract_docx_resume(&pb_bytes).unwrap().lines,
            vec!["C", "D"]
        );

        // 6. R15 MC scaling: 2,048 distinct `mc:ProcessContent` names with 2,048 elements runs linearly.
        let pc_list = (0..2_048)
            .map(|i| format!("x:e{i}"))
            .collect::<Vec<_>>()
            .join(" ");
        let pc_elems = (0..2_048).map(|i| format!("<x:e{i}/>")).collect::<String>();
        let mc_scale_doc = format!(
            r#"<w:document xmlns:w="{w}" xmlns:mc="{mc}" xmlns:x="urn:example:x"
                mc:Ignorable="x" mc:ProcessContent="{pc_list}"><w:body>{pc_elems}
                <w:p><w:r><w:t>Live</w:t></w:r></w:p>
            </w:body></w:document>"#
        );
        let ms_bytes = build_zip(&[(
            "word/document.xml",
            mc_scale_doc.as_bytes(),
            CompressionMethod::Deflated,
        )]);
        let t0 = Instant::now();
        assert_eq!(extract_docx_resume(&ms_bytes).unwrap().lines, vec!["Live"]);
        assert!(
            t0.elapsed() < Duration::from_millis(500),
            "R15 mc:ProcessContent lookup must be O(1), took {:?}",
            t0.elapsed()
        );
    }

    #[test]
    fn regression_suite_16_docx_boxinstr_deleted_ns_requires_and_field_scaling_regressions() {
        let w = "http://schemas.openxmlformats.org/wordprocessingml/2006/main";
        let mc = "http://schemas.openxmlformats.org/markup-compatibility/2006";

        // 1. `doc16/boxInstr`: VML text box inside an enclosing field instruction must NOT leak
        // visible text or hidden diagnostics into the extracted resume.
        let box_instr_doc = format!(
            r#"<w:document xmlns:w="{w}" xmlns:v="urn:schemas-microsoft-com:vml">
  <w:body>
    <w:p>
      <w:r><w:fldChar w:fldCharType="begin"/></w:r>
      <w:r><w:instrText>IF 1 = 1 </w:instrText></w:r>
      <w:r><w:pict><v:shape><v:textbox><w:txbxContent>
        <w:p><w:r><w:t>Python</w:t></w:r><w:r><w:rPr><w:vanish/></w:rPr><w:t>SecretBox</w:t></w:r></w:p>
      </w:txbxContent></v:textbox></v:shape></w:pict></w:r>
      <w:r><w:fldChar w:fldCharType="separate"/></w:r>
      <w:r><w:t>Live</w:t></w:r>
      <w:r><w:fldChar w:fldCharType="end"/></w:r>
    </w:p>
  </w:body>
</w:document>"#
        );
        let box_ex = extract_docx_resume(&build_zip(&[(
            "word/document.xml",
            box_instr_doc.as_bytes(),
            CompressionMethod::Stored,
        )]))
        .unwrap();
        assert_eq!(box_ex.lines, vec!["Live"]);
        assert_eq!(box_ex.suspicious_hidden_items, 0);

        // 2. `doc16/deletedBefore`: Field delimiters inside deleted table cells must NOT swallow
        // surviving cells in the same row.
        let deleted_before_doc = format!(
            r#"<w:document xmlns:w="{w}">
  <w:body>
    <w:tbl>
      <w:tr>
        <w:tc><w:tcPr><w:cellDel w:id="1" w:author="A"/></w:tcPr><w:p><w:r><w:fldChar w:fldCharType="begin"/></w:r></w:p></w:tc>
        <w:tc><w:p><w:r><w:t>Live</w:t></w:r></w:p></w:tc>
        <w:tc><w:tcPr><w:cellDel w:id="2" w:author="A"/></w:tcPr><w:p><w:r><w:fldChar w:fldCharType="end"/></w:r></w:p></w:tc>
      </w:tr>
    </w:tbl>
    <w:p><w:r><w:t>After</w:t></w:r></w:p>
  </w:body>
</w:document>"#
        );
        let del_ex = extract_docx_resume(&build_zip(&[(
            "word/document.xml",
            deleted_before_doc.as_bytes(),
            CompressionMethod::Stored,
        )]))
        .unwrap();
        assert_eq!(del_ex.lines, vec!["Live", "After"]);

        // `doc16/stray`: Inline tokens outside `<w:body>` must be rejected.
        let stray_doc = format!(
            r#"<w:document xmlns:w="{w}"><w:body><w:p><w:r><w:t>Live</w:t></w:r></w:p></w:body><w:noBreakHyphen/></w:document>"#
        );
        assert!(extract_docx_resume(&build_zip(&[(
            "word/document.xml",
            stray_doc.as_bytes(),
            CompressionMethod::Stored,
        )]))
        .is_err());

        // 3. `doc16/badns`, `doc16/badxml`: Reserved `xmlns` and `xml` prefix bindings must reject.
        for bad_ns_doc in [
            format!(
                r#"<w:document xmlns:w="{w}" xmlns:xmlns="{w}"><w:body><xmlns:p><xmlns:r><xmlns:t>Ghost</xmlns:t></xmlns:r></xmlns:p><w:p><w:r><w:t>Live</w:t></w:r></w:p></w:body></w:document>"#
            ),
            format!(
                r#"<w:document xmlns:w="{w}" xmlns:xml="urn:wrong"><w:body><w:p><w:r><w:t>Live</w:t></w:r></w:p></w:body></w:document>"#
            ),
            format!(
                r#"<w:document xmlns:w="{w}" xmlns:x="http://www.w3.org/XML/1998/namespace"><w:body><w:p><w:r><w:t>Live</w:t></w:r></w:p></w:body></w:document>"#
            ),
        ] {
            assert!(
                extract_docx_resume(&build_zip(&[(
                    "word/document.xml",
                    bad_ns_doc.as_bytes(),
                    CompressionMethod::Stored,
                )]))
                .is_err(),
                "reserved namespace binding must be rejected"
            );
        }

        // 4. `doc16/requires500001`: Excess tokens inside `mc:Choice Requires` must hit budget.
        let req_tokens = "w ".repeat(500_001);
        let req_doc = format!(
            r#"<w:document xmlns:w="{w}" xmlns:mc="{mc}"><w:body><mc:AlternateContent><mc:Choice Requires="{req_tokens}"><w:p><w:r><w:t>Live</w:t></w:r></w:p></mc:Choice><mc:Fallback/></mc:AlternateContent></w:body></w:document>"#
        );
        assert!(extract_docx_resume(&build_zip(&[(
            "word/document.xml",
            req_doc.as_bytes(),
            CompressionMethod::Deflated,
        )]))
        .is_err());

        // 5. R16 nested result fields scaling: `(BS)^n T^n E^n` at n=8,192 must run in O(n).
        let n = 8_192usize;
        let bs =
            r#"<w:fldChar w:fldCharType="begin"/><w:fldChar w:fldCharType="separate"/>"#.repeat(n);
        let ts = "<w:t>x</w:t>".repeat(n);
        let es = r#"<w:fldChar w:fldCharType="end"/>"#.repeat(n);
        let nested_fields_doc = format!(
            r#"<w:document xmlns:w="{w}"><w:body><w:p><w:r>{bs}{ts}{es}</w:r></w:p></w:body></w:document>"#
        );
        let nf_bytes = build_zip(&[(
            "word/document.xml",
            nested_fields_doc.as_bytes(),
            CompressionMethod::Stored,
        )]);
        let t_nf = Instant::now();
        let nf_ex = extract_docx_resume(&nf_bytes).unwrap();
        assert_eq!(nf_ex.text.len(), n);
        assert!(
            t_nf.elapsed() < Duration::from_secs(2),
            "nested result fields must scale linearly, took {:?}",
            t_nf.elapsed()
        );
    }

    #[test]
    fn regression_suite_17_docx_nested_deleted_table_field_isolation_regressions() {
        let w = "http://schemas.openxmlformats.org/wordprocessingml/2006/main";

        // 1. `doc17/deletedBeforeNested`: Field delimiters inside a nested table within a deleted
        // outer cell (or deleted outer row) must NOT swallow surviving cells.
        let nested_cell_del = format!(
            r#"<w:document xmlns:w="{w}">
  <w:body>
    <w:tbl>
      <w:tr>
        <w:tc><w:tcPr><w:cellDel w:id="1" w:author="A"/></w:tcPr><w:tbl><w:tr><w:tc><w:p><w:r><w:fldChar w:fldCharType="begin"/></w:r></w:p></w:tc></w:tr></w:tbl><w:p/></w:tc>
        <w:tc><w:p><w:r><w:t>Live</w:t></w:r></w:p></w:tc>
        <w:tc><w:tcPr><w:cellDel w:id="2" w:author="A"/></w:tcPr><w:tbl><w:tr><w:tc><w:p><w:r><w:fldChar w:fldCharType="end"/></w:r></w:p></w:tc></w:tr></w:tbl><w:p/></w:tc>
      </w:tr>
    </w:tbl>
    <w:p><w:r><w:t>After</w:t></w:r></w:p>
  </w:body>
</w:document>"#
        );
        let ex1 = extract_docx_resume(&build_zip(&[(
            "word/document.xml",
            nested_cell_del.as_bytes(),
            CompressionMethod::Stored,
        )]))
        .unwrap();
        assert_eq!(ex1.lines, vec!["Live", "After"]);

        // 2. `doc17/sepNested`: A `separate` delimiter inside a nested table within a deleted
        // outer cell must NOT prematurely end an enclosing field instruction and leak `Python`.
        let sep_nested = format!(
            r#"<w:document xmlns:w="{w}">
  <w:body>
    <w:p><w:r><w:fldChar w:fldCharType="begin"/></w:r></w:p>
    <w:tbl>
      <w:tr>
        <w:tc><w:tcPr><w:cellDel w:id="1" w:author="A"/></w:tcPr><w:tbl><w:tr><w:tc><w:p><w:r><w:fldChar w:fldCharType="separate"/></w:r></w:p></w:tc></w:tr></w:tbl><w:p/></w:tc>
        <w:tc><w:p><w:r><w:t>Python</w:t></w:r></w:p></w:tc>
      </w:tr>
    </w:tbl>
    <w:p><w:r><w:fldChar w:fldCharType="separate"/></w:r><w:r><w:t>Live</w:t></w:r><w:r><w:fldChar w:fldCharType="end"/></w:r></w:p>
  </w:body>
</w:document>"#
        );
        let ex2 = extract_docx_resume(&build_zip(&[(
            "word/document.xml",
            sep_nested.as_bytes(),
            CompressionMethod::Stored,
        )]))
        .unwrap();
        assert_eq!(ex2.lines, vec!["Live"]);

        // 3. Deleted outer row containing a nested table with a field `begin` delimiter.
        let nested_row_del = format!(
            r#"<w:document xmlns:w="{w}">
  <w:body>
    <w:tbl>
      <w:tr>
        <w:trPr><w:del w:id="1" w:author="A"/></w:trPr>
        <w:tc><w:tbl><w:tr><w:tc><w:p><w:r><w:fldChar w:fldCharType="begin"/></w:r></w:p></w:tc></w:tr></w:tbl><w:p/></w:tc>
      </w:tr>
      <w:tr>
        <w:tc><w:p><w:r><w:t>Live</w:t></w:r></w:p></w:tc>
      </w:tr>
    </w:tbl>
  </w:body>
</w:document>"#
        );
        let ex3 = extract_docx_resume(&build_zip(&[(
            "word/document.xml",
            nested_row_del.as_bytes(),
            CompressionMethod::Stored,
        )]))
        .unwrap();
        assert_eq!(ex3.lines, vec!["Live"]);
    }
}

#[cfg(feature = "cli")]
mod cli_security_tests {
    use super::temp_dir;
    use std::fs;
    use std::process::Command;

    #[test]
    fn cli_enforces_allow_dir_allow_document_text_and_non_utf8_safety() {
        let bin = env!("CARGO_BIN_EXE_localats-rs");
        let empty_models = temp_dir("cli_empty_models");

        // model-status JSON schema
        let status_out = Command::new(bin)
            .args(["model-status", "--model-dir"])
            .arg(&empty_models)
            .arg("--json")
            .output()
            .unwrap();
        assert_eq!(status_out.status.code(), Some(2));
        let parsed: serde_json::Value =
            serde_json::from_slice(&status_out.stdout).expect("valid JSON");
        assert_eq!(
            parsed["schemaVersion"].as_str(),
            Some("localats.tool.model-status.v1")
        );
        assert_eq!(parsed["offlineReady"].as_bool(), Some(false));

        let allowed = temp_dir("cli_allowed");
        let outside = temp_dir("cli_outside");
        let res_in = allowed.join("resume.txt");
        let jd_in = allowed.join("jd.txt");
        let jd_out = outside.join("jd.txt");
        fs::write(
            &res_in,
            "Senior software engineer with Python and AWS experience.",
        )
        .unwrap();
        fs::write(
            &jd_in,
            "We are looking for a software engineer who will build Python and AWS services.",
        )
        .unwrap();
        fs::write(&jd_out, "Required: Python experience.").unwrap();

        // B3: Missing --allow-dir MUST fail with ACCESS_DENIED
        let no_grant = Command::new(bin)
            .args(["audit"])
            .arg(&res_in)
            .arg(&jd_in)
            .arg("--model-dir")
            .arg(&empty_models)
            .arg("--json")
            .output()
            .unwrap();
        assert_eq!(no_grant.status.code(), Some(1));
        let no_grant_json: serde_json::Value = serde_json::from_slice(&no_grant.stdout).unwrap();
        assert_eq!(no_grant_json["code"].as_str(), Some("ACCESS_DENIED"));

        // B3: --include-quotes WITHOUT --allow-document-text MUST fail with DISCLOSURE_DENIED
        let no_disc = Command::new(bin)
            .args(["audit"])
            .arg(&res_in)
            .arg(&jd_in)
            .arg("--allow-dir")
            .arg(&allowed)
            .arg("--include-quotes")
            .arg("--model-dir")
            .arg(&empty_models)
            .arg("--json")
            .output()
            .unwrap();
        assert_eq!(no_disc.status.code(), Some(1));
        let no_disc_json: serde_json::Value = serde_json::from_slice(&no_disc.stdout).unwrap();
        assert_eq!(no_disc_json["code"].as_str(), Some("DISCLOSURE_DENIED"));

        // --allow-dir rejects files outside allowed directory without echoing filesystem paths
        let denied_out = Command::new(bin)
            .args(["audit"])
            .arg(&res_in)
            .arg(&jd_out)
            .arg("--allow-dir")
            .arg(&allowed)
            .arg("--model-dir")
            .arg(&empty_models)
            .arg("--json")
            .output()
            .unwrap();
        assert_eq!(denied_out.status.code(), Some(1));
        let err_json: serde_json::Value = serde_json::from_slice(&denied_out.stdout).unwrap();
        assert_eq!(err_json["code"].as_str(), Some("ACCESS_DENIED"));
        let stdout_str = String::from_utf8_lossy(&denied_out.stdout);
        assert!(
            !stdout_str.contains(&outside.to_string_lossy().to_string()),
            "Error JSON must not leak local filesystem paths"
        );

        // H-R2-1: Intra-directory symlink inside --allow-dir MUST also fail with ACCESS_DENIED
        #[cfg(unix)]
        {
            let intra_link = allowed.join("resume_link.txt");
            std::os::unix::fs::symlink(&res_in, &intra_link).unwrap();
            let sym_out = Command::new(bin)
                .args(["audit"])
                .arg(&intra_link)
                .arg(&jd_in)
                .arg("--allow-dir")
                .arg(&allowed)
                .arg("--model-dir")
                .arg(&empty_models)
                .arg("--json")
                .output()
                .unwrap();
            assert_eq!(sym_out.status.code(), Some(1));
            let sym_json: serde_json::Value = serde_json::from_slice(&sym_out.stdout).unwrap();
            assert_eq!(sym_json["code"].as_str(), Some("ACCESS_DENIED"));
        }

        // M-R6-7 & Low: Relative `--runtime-lib` AND relative `ORT_DYLIB_PATH` both fail preflight with PARSE_FAILED
        let rel_rt_out = Command::new(bin)
            .args(["audit"])
            .arg(&res_in)
            .arg(&jd_in)
            .arg("--allow-dir")
            .arg(&allowed)
            .arg("--model-dir")
            .arg(&empty_models)
            .arg("--runtime-lib")
            .arg("runtime.dll")
            .arg("--json")
            .output()
            .unwrap();
        assert_eq!(rel_rt_out.status.code(), Some(1));
        let rel_rt_json: serde_json::Value = serde_json::from_slice(&rel_rt_out.stdout).unwrap();
        assert_eq!(rel_rt_json["code"].as_str(), Some("PARSE_FAILED"));

        let rel_env_out = Command::new(bin)
            .env("ORT_DYLIB_PATH", "runtime.dll")
            .args(["audit"])
            .arg(&res_in)
            .arg(&jd_in)
            .arg("--allow-dir")
            .arg(&allowed)
            .arg("--model-dir")
            .arg(&empty_models)
            .arg("--json")
            .output()
            .unwrap();
        assert_eq!(rel_env_out.status.code(), Some(1));
        let rel_env_json: serde_json::Value = serde_json::from_slice(&rel_env_out.stdout).unwrap();
        assert_eq!(rel_env_json["code"].as_str(), Some("PARSE_FAILED"));

        // M-R7-6: File paths ending in `/.` or containing `missing/../` MUST be rejected
        let dot_end = format!("{}/.", res_in.display());
        let dot_out = Command::new(bin)
            .args(["audit"])
            .arg(&dot_end)
            .arg(&jd_in)
            .arg("--allow-dir")
            .arg(&allowed)
            .arg("--model-dir")
            .arg(&empty_models)
            .arg("--json")
            .output()
            .unwrap();
        assert_eq!(dot_out.status.code(), Some(1));
        let dot_json: serde_json::Value = serde_json::from_slice(&dot_out.stdout).unwrap();
        assert_eq!(dot_json["code"].as_str(), Some("ACCESS_DENIED"));

        let missing_parent = allowed.join("missing").join("..").join("resume.txt");
        let mp_out = Command::new(bin)
            .args(["audit"])
            .arg(&missing_parent)
            .arg(&jd_in)
            .arg("--allow-dir")
            .arg(&allowed)
            .arg("--model-dir")
            .arg(&empty_models)
            .arg("--json")
            .output()
            .unwrap();
        assert_eq!(mp_out.status.code(), Some(1));
        let mp_json: serde_json::Value = serde_json::from_slice(&mp_out.stdout).unwrap();
        assert_eq!(mp_json["code"].as_str(), Some("ACCESS_DENIED"));

        // M12: Non-UTF-8 OS argument must not panic (Unix)
        #[cfg(unix)]
        {
            use std::ffi::OsString;
            use std::os::unix::ffi::OsStringExt;
            let bad_arg = OsString::from_vec(vec![0xff, 0xfe, b'x']);
            let non_utf8_out = Command::new(bin)
                .arg("model-status")
                .arg("--model-dir")
                .arg(&bad_arg)
                .arg("--json")
                .output()
                .unwrap();
            assert_eq!(non_utf8_out.status.code(), Some(1));
            let err_val: serde_json::Value =
                serde_json::from_slice(&non_utf8_out.stdout).expect("sanitized JSON error");
            assert_eq!(
                err_val["schemaVersion"].as_str(),
                Some("localats.tool.error.v1")
            );
        }

        let _ = fs::remove_dir_all(&empty_models);
        let _ = fs::remove_dir_all(&allowed);
        let _ = fs::remove_dir_all(&outside);
    }
}

#[cfg(feature = "onnx")]
mod onnx_descriptor_validation_tests {
    use localats::{default_pack_catalog, OnnxBackend, OnnxOptions, PackDescriptor};

    #[test]
    fn from_pack_rejects_mismatched_descriptor_version() {
        let mut pack = default_pack_catalog()
            .into_iter()
            .find_map(|d| match d {
                PackDescriptor::Available(av) => Some(*av),
                PackDescriptor::Planned(_) => None,
            })
            .unwrap();
        pack.version = "0.0.1".to_string();
        let res = OnnxBackend::from_pack("/tmp/nonexistent-pack-dir", pack, OnnxOptions::default());
        assert!(
            res.is_err(),
            "L-R6-2: OnnxBackend::from_pack must reject descriptor version mismatch with manifest"
        );
    }

    #[test]
    fn from_custom_manifest_enforces_token_and_overlap_bounds() {
        let pack = default_pack_catalog()
            .into_iter()
            .find_map(|d| match d {
                PackDescriptor::Available(av) => Some(*av),
                PackDescriptor::Planned(_) => None,
            })
            .unwrap();
        // M-R7-7: overlap == window_max_tokens MUST be rejected by from_custom_manifest
        let res = OnnxBackend::from_custom_manifest(
            "/tmp/nonexistent-pack-dir",
            pack.manifest,
            Some(pack.tokenizer_bytes),
            OnnxOptions {
                max_tokens: Some(512),
                window_max_tokens: Some(512),
                window_overlap_tokens: Some(512),
                ..OnnxOptions::default()
            },
        );
        assert!(
            res.is_err(),
            "M-R7-7: OnnxBackend::from_custom_manifest must reject window_overlap_tokens >= window_max_tokens"
        );
    }
}
