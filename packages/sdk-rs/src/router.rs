//! Fail-closed model catalog routing, language/segment assessment, and catalog validation.

use std::collections::{BTreeSet, HashMap, HashSet};
use std::sync::LazyLock;

use regex::Regex;
use serde::{Deserialize, Serialize};
use unicode_normalization::UnicodeNormalization;

use crate::error::{LocalAtsError, Result};
use crate::pack::{validate_manifest, ModelManifest};
use crate::types::{Calibration, Policy};

const ROUTER_DATA_JSON: &str = include_str!("../data/router-data.json");

/// Default LocalATS v2 desktop Pro model pack ID (68M).
pub const V2_PRO_68M_PACK_ID: &str = "localats-v2-68m-tech-en";

/// Lightweight LocalATS v2 browser/edge model pack ID (24M).
pub const V2_BROWSER_24M_PACK_ID: &str = "localats-v2-24m-tech-en";

/// Supported qualified pipeline IDs.
pub const SUPPORTED_PIPELINES: [&str; 2] = ["tech-en-v1", "tech-en-v2"];

const MAX_SAFE_PRIORITY: i64 = 9_007_199_254_740_991;

static SLUG_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"^[a-z0-9]+(?:-[a-z0-9]+)*$").unwrap());
static LANG_CODE_RE: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"^[a-z]{2}$").unwrap());
static SHA256_RE: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"^[0-9a-f]{64}$").unwrap());
static VERSION_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"^[12]\.(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)$").unwrap());
static DOWNLOAD_URL_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"^https://[^/?#@]+(?:/[^?#]*)?$").unwrap());
static WORD_RE: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"[a-z\u{00c0}-\u{024f}]+").unwrap());

const VALID_TIERS: [&str; 4] = ["browser-24m", "browser-32m", "pro-68m", "server-1b"];

static PLANNED_PACK_KEYS: LazyLock<HashSet<&'static str>> = LazyLock::new(|| {
    ["status", "id", "languages", "segments", "tier", "priority"]
        .into_iter()
        .collect()
});
static AVAILABLE_PACK_KEYS: LazyLock<HashSet<&'static str>> = LazyLock::new(|| {
    [
        "status",
        "id",
        "languages",
        "segments",
        "tier",
        "priority",
        "version",
        "manifest",
        "tokenizerBytes",
        "configSha256",
        "configBytes",
        "executionProfile",
        "capabilities",
        "downloadBaseUrl",
    ]
    .into_iter()
    .collect()
});
static PROFILE_KEYS: LazyLock<HashSet<&'static str>> = LazyLock::new(|| {
    [
        "id",
        "maxTokens",
        "windowMaxTokens",
        "windowOverlapTokens",
        "policy",
    ]
    .into_iter()
    .collect()
});
static CAP_KEYS: LazyLock<HashSet<&'static str>> = LazyLock::new(|| {
    ["runtimes", "languagePairs", "pipeline"]
        .into_iter()
        .collect()
});
static PIPELINE_KEYS: LazyLock<HashSet<&'static str>> =
    LazyLock::new(|| ["pipelineId", "rulesetVersion"].into_iter().collect());

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
struct LanguageMarkers {
    words: String,
    phrases: Vec<String>,
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
struct RouterData {
    router_version: String,
    language_threshold: f64,
    conflict_threshold: f64,
    language_evidence_floor: usize,
    language_evidence_target: f64,
    segment_threshold: f64,
    segment_evidence_target: f64,
    languages: HashMap<String, LanguageMarkers>,
    segments: HashMap<String, String>,
}

static ROUTER_DATA: LazyLock<RouterData> = LazyLock::new(|| {
    serde_json::from_str(ROUTER_DATA_JSON).expect("embedded router-data.json must be valid JSON")
});

/// Execution profile bound to a model pack.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ExecutionProfile {
    pub id: String,
    pub max_tokens: usize,
    pub window_max_tokens: usize,
    pub window_overlap_tokens: usize,
    pub policy: Policy,
}

/// Qualified job/resume language pair.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LanguagePair {
    pub job: String,
    pub resume: String,
}

/// Pipeline identity and ruleset binding.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct PipelineBinding {
    pub pipeline_id: String,
    pub ruleset_version: String,
}

/// Pack runtime, language-pair, and pipeline capabilities.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct PackCapabilities {
    pub runtimes: Vec<String>,
    pub language_pairs: Vec<LanguagePair>,
    pub pipeline: PipelineBinding,
}

/// Qualified executable model pack descriptor.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct AvailablePack {
    pub id: String,
    pub version: String,
    pub languages: Vec<String>,
    pub segments: Vec<String>,
    pub tier: String,
    pub priority: i64,
    pub manifest: ModelManifest,
    pub tokenizer_bytes: u64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub config_sha256: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub config_bytes: Option<u64>,
    pub execution_profile: ExecutionProfile,
    pub capabilities: PackCapabilities,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub download_base_url: Option<String>,
}

/// Planned (not yet available) catalog entry.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct PlannedPack {
    pub id: String,
    pub languages: Vec<String>,
    pub segments: Vec<String>,
    pub tier: String,
    pub priority: i64,
}

/// Model catalog entry (`status = "available"` or `"planned"`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "status", rename_all = "snake_case")]
pub enum PackDescriptor {
    Available(Box<AvailablePack>),
    Planned(PlannedPack),
}

impl PackDescriptor {
    /// Pack slug identifier.
    #[must_use]
    pub fn id(&self) -> &str {
        match self {
            Self::Available(p) => &p.id,
            Self::Planned(p) => &p.id,
        }
    }

    /// Returns `Some(&AvailablePack)` when the pack is available.
    #[must_use]
    pub fn as_available(&self) -> Option<&AvailablePack> {
        match self {
            Self::Available(p) => Some(p),
            Self::Planned(_) => None,
        }
    }
}

/// Language assessment result for a document.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LanguageAssessment {
    pub primary: String,
    pub detected: Vec<String>,
    pub mixed: bool,
    pub confidence: f64,
}

/// Segment assessment result for a job description.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SegmentAssessment {
    pub primary: String,
    pub confidence: f64,
}

/// Routing metadata returned on successful [`resolve_model_pack`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct RoutingDecision {
    pub router_version: String,
    pub job_language: LanguageAssessment,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub resume_language: Option<LanguageAssessment>,
    pub job_segment: SegmentAssessment,
    pub effective_job_language: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub effective_resume_language: Option<String>,
    pub target_segment: String,
    pub fallback_used: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub warning: Option<String>,
}

/// Fail-closed routing error returned by [`resolve_model_pack`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct RoutingError {
    pub code: String,
    pub message: String,
    pub supported_languages: Vec<String>,
    pub supported_segments: Vec<String>,
    pub available_models: Vec<String>,
}

/// Result of [`resolve_model_pack`].
#[derive(Debug, Clone, PartialEq)]
pub enum RouteResolution {
    Ok {
        pack: Box<AvailablePack>,
        routing: RoutingDecision,
    },
    Err(RoutingError),
}

/// Input options for [`resolve_model_pack`].
#[derive(Debug, Clone)]
pub struct RouteRequest<'a> {
    pub jd_text: &'a str,
    pub resume_text: Option<&'a str>,
    pub runtime: &'a str,
    pub language: &'a str,
    pub segment: &'a str,
    pub model: &'a str,
    pub allow_fallback: bool,
    pub catalog: Option<&'a [PackDescriptor]>,
    pub supported_pipelines: Option<&'a [&'a str]>,
}

impl<'a> RouteRequest<'a> {
    /// Construct a default auto-routing request for `jd_text`, optional `resume_text`, and `runtime`.
    #[must_use]
    pub fn new(jd_text: &'a str, resume_text: Option<&'a str>, runtime: &'a str) -> Self {
        Self {
            jd_text,
            resume_text,
            runtime,
            language: "auto",
            segment: "auto",
            model: "auto",
            allow_fallback: false,
            catalog: None,
            supported_pipelines: None,
        }
    }
}

/// Canonical LocalATS v1 execution profile (`localats-v1-4096-strict`).
#[must_use]
pub fn localats_v1_execution_profile() -> ExecutionProfile {
    ExecutionProfile {
        id: "localats-v1-4096-strict".into(),
        max_tokens: 4096,
        window_max_tokens: 4096,
        window_overlap_tokens: 256,
        policy: Policy::Strict,
    }
}

/// Canonical LocalATS v2 execution profile (`localats-v2-4096-strict`).
#[must_use]
pub fn localats_v2_execution_profile() -> ExecutionProfile {
    ExecutionProfile {
        id: "localats-v2-4096-strict".into(),
        max_tokens: 4096,
        window_max_tokens: 4096,
        window_overlap_tokens: 256,
        policy: Policy::Strict,
    }
}

/// Canonical LocalATS v2 server execution profile (`localats-v2-7999-strict`).
#[must_use]
pub fn localats_v2_server_execution_profile() -> ExecutionProfile {
    ExecutionProfile {
        id: "localats-v2-7999-strict".into(),
        max_tokens: 7999,
        window_max_tokens: 4096,
        window_overlap_tokens: 256,
        policy: Policy::Strict,
    }
}

fn v2_available_packs() -> Vec<PackDescriptor> {
    vec![
        PackDescriptor::Available(Box::new(AvailablePack {
            id: "localats-v2-24m-tech-en".into(),
            version: "2.0.0".into(),
            languages: vec!["en".into()],
            segments: vec!["tech".into()],
            tier: "browser-24m".into(),
            priority: 200,
            manifest: ModelManifest {
                schema_version: "localats.model.v1".into(),
                id: "localats-v2-24m-tech-en".into(),
                version: "2.0.0".into(),
                filename: "localats-v2-24m-tech-en.onnx".into(),
                bytes: 37_070_972,
                sha256: "bc3d8901b4781939fa313f53d8873d8d158fccb406b556d4159308ace7e92ca8".into(),
                tokenizer_sha256: Some(
                    "f64652c0d4292921662f8a34068ed38c9db4a8e78daae667eaff88a30494ef8b".into(),
                ),
                max_tokens: 7999,
                window_max_tokens: Some(4096),
                window_overlap_tokens: Some(256),
                reduce_range: None,
                jd_only_bio: Some(true),
                jd_only_bio_pass: None,
                include_null_slot: Some(true),
                support_head_type: None,
                calibration: Calibration {
                    temperature: 1.0,
                    class_bias: [-0.75, 0.0, 0.0, 0.0],
                },
            },
            tokenizer_bytes: 1_571_945,
            config_sha256: None,
            config_bytes: None,
            execution_profile: localats_v2_execution_profile(),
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
        })),
        PackDescriptor::Available(Box::new(AvailablePack {
            id: "localats-v2-68m-tech-en".into(),
            version: "2.0.0".into(),
            languages: vec!["en".into()],
            segments: vec!["tech".into()],
            tier: "pro-68m".into(),
            priority: 180,
            manifest: ModelManifest {
                schema_version: "localats.model.v1".into(),
                id: "localats-v2-68m-tech-en".into(),
                version: "2.0.0".into(),
                filename: "localats-v2-68m-tech-en.onnx".into(),
                bytes: 113_974_595,
                sha256: "b66775d2a15ad4430eb5120c177af74755f5350cb27a695f2f538e44a89d64b8".into(),
                tokenizer_sha256: Some(
                    "f64652c0d4292921662f8a34068ed38c9db4a8e78daae667eaff88a30494ef8b".into(),
                ),
                max_tokens: 7999,
                window_max_tokens: Some(4096),
                window_overlap_tokens: Some(256),
                reduce_range: None,
                jd_only_bio: Some(true),
                jd_only_bio_pass: None,
                include_null_slot: Some(true),
                support_head_type: None,
                calibration: Calibration {
                    temperature: 1.0,
                    class_bias: [-0.75, 0.0, 0.0, 0.0],
                },
            },
            tokenizer_bytes: 1_571_945,
            config_sha256: None,
            config_bytes: None,
            execution_profile: localats_v2_execution_profile(),
            capabilities: PackCapabilities {
                runtimes: vec!["node-cpu".into(), "python-onnx".into()],
                language_pairs: vec![LanguagePair {
                    job: "en".into(),
                    resume: "en".into(),
                }],
                pipeline: PipelineBinding {
                    pipeline_id: "tech-en-v2".into(),
                    ruleset_version: "2.0.0".into(),
                },
            },
            download_base_url: None,
        })),
        PackDescriptor::Available(Box::new(AvailablePack {
            id: "localats-v2-1b-tech-en".into(),
            version: "2.0.0".into(),
            languages: vec!["en".into()],
            segments: vec!["tech".into()],
            tier: "server-1b".into(),
            priority: 210,
            manifest: ModelManifest {
                schema_version: "localats.model.v1".into(),
                id: "localats-v2-1b-tech-en".into(),
                version: "2.0.0".into(),
                filename: "localats-v2-1b-tech-en.safetensors".into(),
                bytes: 2_072_663_368,
                sha256: "a70617c6beffd0874da8a5a7a47af0e8c75d9786125755295714f8749ea61ba7".into(),
                tokenizer_sha256: Some(
                    "6c8aaa9a542084f2457eab775d4eeb51f92a70c0fd9de28d5edb0ddec3c08d30".into(),
                ),
                max_tokens: 7999,
                window_max_tokens: Some(4096),
                window_overlap_tokens: Some(256),
                reduce_range: None,
                jd_only_bio: Some(true),
                jd_only_bio_pass: None,
                include_null_slot: Some(true),
                support_head_type: Some("factored".into()),
                calibration: Calibration {
                    temperature: 1.0,
                    class_bias: [-0.05, 0.0, 0.05, 0.0],
                },
            },
            tokenizer_bytes: 3_583_228,
            config_sha256: Some(
                "f407a00298188ba3ca4ba86cc31fd20d8264197930a6266d7ef948b88b793b6f".into(),
            ),
            config_bytes: Some(2290),
            execution_profile: localats_v2_server_execution_profile(),
            capabilities: PackCapabilities {
                runtimes: vec!["python-torch".into()],
                language_pairs: vec![LanguagePair {
                    job: "en".into(),
                    resume: "en".into(),
                }],
                pipeline: PipelineBinding {
                    pipeline_id: "tech-en-v2".into(),
                    ruleset_version: "2.0.0".into(),
                },
            },
            download_base_url: None,
        })),
    ]
}

/// Legacy v1 pack catalog (`localats-v1-32m-tech-en` + planned regional/segment packs).
#[must_use]
pub fn v1_pack_catalog() -> Vec<PackDescriptor> {
    let mut packs = vec![PackDescriptor::Available(Box::new(AvailablePack {
        id: "localats-v1-32m-tech-en".into(),
        version: "1.1.0".into(),
        languages: vec!["en".into()],
        segments: vec!["tech".into()],
        tier: "browser-32m".into(),
        priority: 100,
        manifest: ModelManifest {
            schema_version: "localats.model.v1".into(),
            id: "localats-v1-32m-tech-en".into(),
            version: "1.1.0".into(),
            filename: "localats-v1-32m-tech-en.onnx".into(),
            bytes: 46_292_122,
            sha256: "04752fe28e4cd5cc664b09fab98c4834db72491efd7054f29cd636ec1ef7a26c".into(),
            tokenizer_sha256: Some(
                "6c8aaa9a542084f2457eab775d4eeb51f92a70c0fd9de28d5edb0ddec3c08d30".into(),
            ),
            max_tokens: 7999,
            window_max_tokens: Some(4096),
            window_overlap_tokens: Some(256),
            reduce_range: None,
            jd_only_bio: None,
            jd_only_bio_pass: None,
            include_null_slot: None,
            support_head_type: None,
            calibration: Calibration {
                temperature: 1.253_180_292_079_455_5,
                class_bias: [0.0, 0.0, 0.0, 0.0],
            },
        },
        tokenizer_bytes: 3_583_228,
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
                pipeline_id: "tech-en-v1".into(),
                ruleset_version: "1.1.3".into(),
            },
        },
        download_base_url: Some("https://models.localats.com".into()),
    }))];

    for segment in ["tech", "legal", "marketing"] {
        let regions: &[&str] = if segment == "tech" {
            &["eu"]
        } else {
            &["en", "eu"]
        };
        for region in regions {
            let languages = if *region == "en" {
                vec!["en".into()]
            } else {
                ["de", "es", "fr", "it", "nl", "pt"]
                    .iter()
                    .map(|s| (*s).to_string())
                    .collect()
            };
            packs.push(PackDescriptor::Planned(PlannedPack {
                id: format!("{segment}-{region}"),
                priority: 0,
                tier: "browser-32m".into(),
                languages,
                segments: vec![segment.into()],
            }));
        }
    }
    packs
}

/// Full default v2 + legacy v1 model catalog.
#[must_use]
pub fn default_pack_catalog() -> Vec<PackDescriptor> {
    let mut packs = v2_available_packs();
    packs.extend(v1_pack_catalog());
    packs
}

/// Alias for [`default_pack_catalog`] matching `V2_PACK_CATALOG`.
#[must_use]
pub fn v2_pack_catalog() -> Vec<PackDescriptor> {
    default_pack_catalog()
}

/// Return the pinned default desktop Pro (68M) pack descriptor.
#[must_use]
pub fn default_desktop_pack() -> AvailablePack {
    default_pack_catalog()
        .into_iter()
        .find_map(|p| match p {
            PackDescriptor::Available(av) if av.id == V2_PRO_68M_PACK_ID => Some(*av),
            _ => None,
        })
        .expect("default catalog must include localats-v2-68m-tech-en")
}

/// Return the embedded canonical `router-data.json` string for parity tests.
#[must_use]
pub const fn embedded_router_data_json() -> &'static str {
    ROUTER_DATA_JSON
}

fn router_words(text: &str) -> Vec<String> {
    let norm: String = text.nfkc().collect::<String>().to_lowercase();
    WORD_RE
        .find_iter(&norm)
        .map(|m| m.as_str().to_string())
        .collect()
}

/// Assess the primary language and confidence of `text` using frozen marker weights.
#[must_use]
pub fn assess_language(text: &str) -> LanguageAssessment {
    let data = &*ROUTER_DATA;
    let tokens = router_words(text);
    let distinct: HashSet<&str> = tokens.iter().map(String::as_str).collect();
    let mut phrases: HashSet<String> = HashSet::new();
    for pair in tokens.windows(2) {
        phrases.insert(format!("{} {}", pair[0], pair[1]));
    }
    for tri in tokens.windows(3) {
        phrases.insert(format!("{} {} {}", tri[0], tri[1], tri[2]));
    }
    let mut rankings: Vec<(&str, usize)> = data
        .languages
        .iter()
        .map(|(code, markers)| {
            let word_hits = markers
                .words
                .split(' ')
                .filter(|w| distinct.contains(*w))
                .count();
            let phrase_hits = markers
                .phrases
                .iter()
                .filter(|p| phrases.contains(p.as_str()))
                .count();
            (code.as_str(), word_hits + 2 * phrase_hits)
        })
        .collect();
    rankings.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(b.0)));

    let (code, first) = rankings[0];
    let second = rankings.get(1).map_or(0, |r| r.1);
    let detected: Vec<String> = rankings
        .iter()
        .filter(|&&(_, weight)| weight >= data.language_evidence_floor && 2 * weight >= first)
        .map(|&(lang, _)| lang.to_string())
        .collect();
    let confidence = if first > 0 {
        ((first as f64) / data.language_evidence_target).min(1.0) * (first as f64)
            / ((first + second) as f64)
    } else {
        0.0
    };
    LanguageAssessment {
        primary: if confidence >= data.language_threshold {
            code.to_string()
        } else {
            "unknown".to_string()
        },
        mixed: detected.len() > 1,
        detected,
        confidence,
    }
}

/// Assess the domain segment (`tech`, `legal`, `marketing`, or `unknown`) of a job description.
#[must_use]
pub fn assess_segment(text: &str) -> SegmentAssessment {
    let data = &*ROUTER_DATA;
    let tokens = router_words(text);
    let distinct: HashSet<&str> = tokens.iter().map(String::as_str).collect();
    let mut rankings: Vec<(&str, usize)> = data
        .segments
        .iter()
        .map(|(segment, markers)| {
            let hits = markers.split(' ').filter(|w| distinct.contains(*w)).count();
            (segment.as_str(), hits)
        })
        .collect();
    rankings.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(b.0)));
    let (segment, first) = rankings[0];
    let second = rankings.get(1).map_or(0, |r| r.1);
    let confidence = if first > 0 {
        ((first as f64) / data.segment_evidence_target).min(1.0) * (first as f64)
            / ((first + second) as f64)
    } else {
        0.0
    };
    SegmentAssessment {
        primary: if confidence >= data.segment_threshold {
            segment.to_string()
        } else {
            "unknown".to_string()
        },
        confidence,
    }
}

/// Validate a single [`AvailablePack`] descriptor and its manifest, execution profile, and
/// capabilities bindings. Shared between [`validate_pack_catalog`] and `OnnxBackend` constructors.
pub(crate) fn validate_available_pack(av: &AvailablePack) -> Result<ModelManifest> {
    let unique_langs: HashSet<&str> = av.languages.iter().map(String::as_str).collect();
    let unique_segs: HashSet<&str> = av.segments.iter().map(String::as_str).collect();
    if !SLUG_RE.is_match(&av.id)
        || !(-MAX_SAFE_PRIORITY..=MAX_SAFE_PRIORITY).contains(&av.priority)
        || !VALID_TIERS.contains(&av.tier.as_str())
        || av.languages.is_empty()
        || unique_langs.len() != av.languages.len()
        || av.segments.is_empty()
        || unique_segs.len() != av.segments.len()
        || av.languages.iter().any(|c| !LANG_CODE_RE.is_match(c))
        || av.segments.iter().any(|s| !SLUG_RE.is_match(s))
    {
        return Err(LocalAtsError::InvalidManifest(
            "Invalid pack descriptor".into(),
        ));
    }
    let manifest = validate_manifest(&av.manifest)?;
    let profile = &av.execution_profile;
    let caps = &av.capabilities;
    let max_safe_u64 = MAX_SAFE_PRIORITY as u64;
    let unique_runtimes: HashSet<&str> = caps.runtimes.iter().map(String::as_str).collect();
    let unique_pairs: HashSet<(&str, &str)> = caps
        .language_pairs
        .iter()
        .map(|p| (p.job.as_str(), p.resume.as_str()))
        .collect();
    if manifest.id != av.id
        || manifest.version != av.version
        || manifest.tokenizer_sha256.is_none()
        || av.tokenizer_bytes < 1
        || av.tokenizer_bytes > max_safe_u64
        || av
            .config_sha256
            .as_deref()
            .is_some_and(|s| !SHA256_RE.is_match(s))
        || av.config_bytes.is_some_and(|b| b < 1 || b > max_safe_u64)
        || av
            .download_base_url
            .as_deref()
            .is_some_and(|u| !DOWNLOAD_URL_RE.is_match(u))
        || !(8 <= profile.window_max_tokens
            && profile.window_max_tokens <= profile.max_tokens
            && profile.max_tokens <= manifest.max_tokens)
        || profile.window_overlap_tokens >= profile.window_max_tokens
        || !SLUG_RE.is_match(&profile.id)
        || caps.runtimes.is_empty()
        || unique_runtimes.len() != caps.runtimes.len()
        || caps.runtimes.iter().any(|rt| {
            !matches!(
                rt.as_str(),
                "browser-wasm" | "node-cpu" | "python-onnx" | "python-torch"
            ) || ((rt == "python-torch") != manifest.filename.ends_with(".safetensors"))
        })
        || caps.language_pairs.is_empty()
        || unique_pairs.len() != caps.language_pairs.len()
        || caps
            .language_pairs
            .iter()
            .any(|pair| !av.languages.contains(&pair.job) || !av.languages.contains(&pair.resume))
        || !SLUG_RE.is_match(&caps.pipeline.pipeline_id)
        || !VERSION_RE.is_match(&caps.pipeline.ruleset_version)
    {
        return Err(LocalAtsError::InvalidManifest(
            "Invalid available pack binding".into(),
        ));
    }
    Ok(manifest)
}

/// Validate pack descriptor identities, manifests, and cross-field semantic bindings.
pub fn validate_pack_catalog(catalog: &[PackDescriptor]) -> Result<()> {
    if catalog.is_empty() {
        return Err(LocalAtsError::InvalidManifest(
            "Model pack catalog must not be empty".into(),
        ));
    }
    let mut ids: HashSet<&str> = HashSet::new();
    for pack in catalog {
        match pack {
            PackDescriptor::Available(av) => {
                if !ids.insert(av.id.as_str()) {
                    return Err(LocalAtsError::InvalidManifest(
                        "Invalid pack descriptor".into(),
                    ));
                }
                let _ = validate_available_pack(av)?;
            }
            PackDescriptor::Planned(p) => {
                let unique_langs: HashSet<&str> = p.languages.iter().map(String::as_str).collect();
                let unique_segs: HashSet<&str> = p.segments.iter().map(String::as_str).collect();
                if !SLUG_RE.is_match(&p.id)
                    || !ids.insert(p.id.as_str())
                    || !(-MAX_SAFE_PRIORITY..=MAX_SAFE_PRIORITY).contains(&p.priority)
                    || !VALID_TIERS.contains(&p.tier.as_str())
                    || p.languages.is_empty()
                    || unique_langs.len() != p.languages.len()
                    || p.segments.is_empty()
                    || unique_segs.len() != p.segments.len()
                    || p.languages.iter().any(|c| !LANG_CODE_RE.is_match(c))
                    || p.segments.iter().any(|s| !SLUG_RE.is_match(s))
                {
                    return Err(LocalAtsError::InvalidManifest(
                        "Invalid pack descriptor".into(),
                    ));
                }
            }
        }
    }
    Ok(())
}

/// Strictly validate a raw JSON catalog array against `model-catalog-v1.schema.json` before
/// deserializing, rejecting unknown fields (including executable assets on planned packs),
/// explicit nulls, and non-integer priorities.
pub fn validate_pack_catalog_value(value: &serde_json::Value) -> Result<Vec<PackDescriptor>> {
    let invalid = || LocalAtsError::InvalidManifest("Invalid pack descriptor".into());
    let arr = value.as_array().ok_or_else(invalid)?;
    if arr.is_empty() {
        return Err(LocalAtsError::InvalidManifest(
            "Model pack catalog must not be empty".into(),
        ));
    }
    for item in arr {
        let obj = item.as_object().ok_or_else(invalid)?;
        let status = obj
            .get("status")
            .and_then(serde_json::Value::as_str)
            .ok_or_else(invalid)?;
        let prio_val = obj.get("priority").ok_or_else(invalid)?;
        if prio_val.is_boolean() || prio_val.as_i64().is_none() {
            return Err(invalid());
        }
        match status {
            "planned" => {
                if obj.keys().any(|k| !PLANNED_PACK_KEYS.contains(k.as_str())) {
                    return Err(LocalAtsError::InvalidManifest(
                        "Planned packs cannot contain executable assets".into(),
                    ));
                }
            }
            "available" => {
                if obj
                    .keys()
                    .any(|k| !AVAILABLE_PACK_KEYS.contains(k.as_str()))
                {
                    return Err(invalid());
                }
                if let Some(m) = obj.get("manifest") {
                    crate::pack::validate_manifest_value(m)?;
                } else {
                    return Err(invalid());
                }
                let prof = obj
                    .get("executionProfile")
                    .and_then(serde_json::Value::as_object)
                    .ok_or_else(invalid)?;
                if prof.keys().any(|k| !PROFILE_KEYS.contains(k.as_str())) {
                    return Err(invalid());
                }
                let caps = obj
                    .get("capabilities")
                    .and_then(serde_json::Value::as_object)
                    .ok_or_else(invalid)?;
                if caps.keys().any(|k| !CAP_KEYS.contains(k.as_str())) {
                    return Err(invalid());
                }
                let pipe = caps
                    .get("pipeline")
                    .and_then(serde_json::Value::as_object)
                    .ok_or_else(invalid)?;
                if pipe.keys().any(|k| !PIPELINE_KEYS.contains(k.as_str())) {
                    return Err(invalid());
                }
                for pair in caps
                    .get("languagePairs")
                    .and_then(serde_json::Value::as_array)
                    .ok_or_else(invalid)?
                {
                    let po = pair.as_object().ok_or_else(invalid)?;
                    if po.len() != 2 || !po.contains_key("job") || !po.contains_key("resume") {
                        return Err(invalid());
                    }
                }
                for opt_key in ["configSha256", "configBytes", "downloadBaseUrl"] {
                    if let Some(v) = obj.get(opt_key) {
                        if v.is_null() {
                            return Err(invalid());
                        }
                    }
                }
            }
            _ => return Err(invalid()),
        }
    }
    let catalog: Vec<PackDescriptor> = serde_json::from_value(value.clone())?;
    validate_pack_catalog(&catalog)?;
    Ok(catalog)
}

/// Route a desktop audit through language and segment qualification, selecting
/// `localats-v2-68m-tech-en` by default (or `localats-v2-24m-tech-en` when `lightweight_24m` is `true`).
pub fn resolve_desktop_pack(
    jd_text: &str,
    resume_text: Option<&str>,
    lightweight_24m: bool,
    allow_fallback: bool,
) -> Result<RouteResolution> {
    let mut req = RouteRequest::new(jd_text, resume_text, "node-cpu");
    req.model = if lightweight_24m {
        V2_BROWSER_24M_PACK_ID
    } else {
        V2_PRO_68M_PACK_ID
    };
    req.allow_fallback = allow_fallback;
    resolve_model_pack(&req)
}

/// Fail-closed model pack resolver with exact TS/Python wire semantics.
pub fn resolve_model_pack(input: &RouteRequest<'_>) -> Result<RouteResolution> {
    let default_cat;
    let catalog: &[PackDescriptor] = match input.catalog {
        Some(c) => c,
        None => {
            default_cat = default_pack_catalog();
            &default_cat
        }
    };
    let pipelines: HashSet<&str> = match input.supported_pipelines {
        Some(list) => list.iter().copied().collect(),
        None => SUPPORTED_PIPELINES.into_iter().collect(),
    };
    validate_pack_catalog(catalog)?;

    let available: Vec<&AvailablePack> = catalog
        .iter()
        .filter_map(PackDescriptor::as_available)
        .collect();

    let fail = |code: &str, message: &str, pool: &[&AvailablePack]| -> RouteResolution {
        let supported_languages: Vec<String> = pool
            .iter()
            .flat_map(|p| p.languages.iter().cloned())
            .collect::<BTreeSet<_>>()
            .into_iter()
            .collect();
        let supported_segments: Vec<String> = pool
            .iter()
            .flat_map(|p| p.segments.iter().cloned())
            .collect::<BTreeSet<_>>()
            .into_iter()
            .collect();
        let available_models: Vec<String> = pool
            .iter()
            .map(|p| p.id.clone())
            .collect::<BTreeSet<_>>()
            .into_iter()
            .collect();
        RouteResolution::Err(RoutingError {
            code: code.to_string(),
            message: message.to_string(),
            supported_languages,
            supported_segments,
            available_models,
        })
    };

    if input.language != "auto" && !LANG_CODE_RE.is_match(input.language) {
        return Ok(fail(
            "UNSUPPORTED_LANGUAGE",
            "Choose a two-letter language code or auto.",
            &available,
        ));
    }
    if !SLUG_RE.is_match(input.segment) {
        return Ok(fail(
            "UNSUPPORTED_SEGMENT",
            "Choose a segment ID or auto.",
            &available,
        ));
    }
    if !SLUG_RE.is_match(input.model)
        || !matches!(
            input.runtime,
            "node-cpu" | "browser-wasm" | "python-onnx" | "python-torch"
        )
    {
        return Ok(fail(
            "UNSUPPORTED_MODEL",
            "Choose a valid model and runtime, and a boolean allow_fallback.",
            &available,
        ));
    }

    let eligible_runtime: Vec<&AvailablePack> = available
        .iter()
        .copied()
        .filter(|p| p.capabilities.runtimes.iter().any(|r| r == input.runtime))
        .collect();

    let supports_pipeline = |pack: &AvailablePack| -> bool {
        let pipe = &pack.capabilities.pipeline;
        pipelines.contains(pipe.pipeline_id.as_str())
            && (pipe.pipeline_id != "tech-en-v1" || pipe.ruleset_version == "1.1.3")
            && (pipe.pipeline_id != "tech-en-v2" || pipe.ruleset_version == "2.0.0")
    };

    let mut candidates: Vec<&AvailablePack> = eligible_runtime
        .iter()
        .copied()
        .filter(|p| supports_pipeline(p))
        .collect();

    if input.model != "auto" {
        let Some(&pinned) = eligible_runtime.iter().find(|p| p.id == input.model) else {
            return Ok(fail(
                "UNSUPPORTED_MODEL",
                "The requested model is unavailable for this runtime.",
                &candidates,
            ));
        };
        if !supports_pipeline(pinned) {
            return Ok(fail(
                "UNSUPPORTED_PIPELINE",
                "The model's pipeline is unqualified.",
                &candidates,
            ));
        }
        candidates = vec![pinned];
    }

    if candidates.is_empty() {
        if !eligible_runtime.is_empty() {
            return Ok(fail(
                "UNSUPPORTED_PIPELINE",
                "No qualified pipeline is available for this runtime.",
                &candidates,
            ));
        }
        return Ok(fail(
            "UNSUPPORTED_MODEL",
            "No executable pack is available for this runtime.",
            &candidates,
        ));
    }

    let data = &*ROUTER_DATA;
    let job_language = assess_language(input.jd_text);
    let resume_language = input.resume_text.map(assess_language);
    let mut assessments = vec![&job_language];
    if let Some(ref rl) = resume_language {
        assessments.push(rl);
    }

    if input.language == "auto" && assessments.iter().any(|a| a.primary == "unknown") {
        return Ok(fail(
            "LANGUAGE_UNCERTAIN",
            "Select a language or provide fuller prose.",
            &candidates,
        ));
    }
    if input.language != "auto"
        && assessments
            .iter()
            .any(|a| a.primary != input.language && a.confidence >= data.conflict_threshold)
    {
        return Ok(fail(
            "UNSUPPORTED_LANGUAGE",
            "The selected language conflicts with the detected prose.",
            &candidates,
        ));
    }

    let effective_job = if input.language == "auto" {
        job_language.primary.clone()
    } else {
        input.language.to_string()
    };
    let effective_resume = resume_language.as_ref().map(|rl| {
        if input.language == "auto" {
            rl.primary.clone()
        } else {
            input.language.to_string()
        }
    });

    let language_matches: Vec<&AvailablePack> = candidates
        .iter()
        .copied()
        .filter(|pack| {
            pack.capabilities.language_pairs.iter().any(|pair| {
                pair.job == effective_job
                    && effective_resume
                        .as_deref()
                        .is_none_or(|er| pair.resume == er)
            })
        })
        .collect();

    if language_matches.is_empty() {
        let known_language = candidates
            .iter()
            .any(|pack| pack.languages.contains(&effective_job));
        if let Some(ref er) = effective_resume {
            if *er != effective_job || known_language {
                return Ok(fail(
                    "UNSUPPORTED_LANGUAGE_PAIR",
                    "The job and resume language pair is unqualified.",
                    &candidates,
                ));
            }
        }
        return Ok(fail(
            "UNSUPPORTED_LANGUAGE",
            "The requested language is unqualified.",
            &candidates,
        ));
    }

    let job_segment = assess_segment(input.jd_text);
    let target = if input.segment == "auto" {
        job_segment.primary.clone()
    } else {
        input.segment.to_string()
    };
    if input.segment == "auto" && target == "unknown" && !input.allow_fallback {
        return Ok(fail(
            "SEGMENT_UNCERTAIN",
            "Select a segment or explicitly allow exploratory segment fallback.",
            &language_matches,
        ));
    }

    let exact: Vec<&AvailablePack> = if input.segment == "auto" && target == "unknown" {
        Vec::new()
    } else {
        language_matches
            .iter()
            .copied()
            .filter(|pack| pack.segments.contains(&target))
            .collect()
    };

    if exact.is_empty() && !input.allow_fallback {
        return Ok(fail(
            "UNSUPPORTED_SEGMENT",
            "The segment is unsupported. Enable allow_fallback for exploratory scoring.",
            &language_matches,
        ));
    }

    let pool = if exact.is_empty() {
        &language_matches
    } else {
        &exact
    };
    let chosen = pool
        .iter()
        .copied()
        .min_by(|a, b| b.priority.cmp(&a.priority).then_with(|| a.id.cmp(&b.id)))
        .unwrap();
    let fallback_used = exact.is_empty();

    let routing = RoutingDecision {
        router_version: data.router_version.clone(),
        job_language,
        resume_language,
        job_segment,
        effective_job_language: effective_job,
        effective_resume_language: effective_resume,
        target_segment: target,
        fallback_used,
        warning: if fallback_used {
            Some("This model is unbenchmarked outside its specialty.".to_string())
        } else {
            None
        },
    };

    Ok(RouteResolution::Ok {
        pack: Box::new(chosen.clone()),
        routing,
    })
}

/// Fail-closed JSON wire wrapper for [`resolve_model_pack`] that validates dynamic JSON types
/// (including rejecting non-boolean `allow_fallback` and non-string option values).
pub fn resolve_model_pack_json(input: &serde_json::Value) -> Result<RouteResolution> {
    let obj = input
        .as_object()
        .ok_or_else(|| LocalAtsError::InvalidInput("Routing input must be a JSON object".into()))?;
    let jd_text = obj
        .get("jdText")
        .and_then(serde_json::Value::as_str)
        .ok_or_else(|| LocalAtsError::InvalidInput("JD and resume text must be strings".into()))?;
    let resume_text = match obj.get("resumeText") {
        None | Some(serde_json::Value::Null) => None,
        Some(v) => Some(v.as_str().ok_or_else(|| {
            LocalAtsError::InvalidInput("JD and resume text must be strings".into())
        })?),
    };
    let custom_catalog: Option<Vec<PackDescriptor>> = match obj.get("catalog") {
        None | Some(serde_json::Value::Null) => None,
        Some(v) => Some(validate_pack_catalog_value(v)?),
    };
    let default_cat;
    let catalog: &[PackDescriptor] = match custom_catalog.as_deref() {
        Some(c) => c,
        None => {
            default_cat = default_pack_catalog();
            &default_cat
        }
    };
    validate_pack_catalog(catalog)?;
    let available: Vec<&AvailablePack> = catalog
        .iter()
        .filter_map(PackDescriptor::as_available)
        .collect();

    let fail_all = |code: &str, message: &str| -> RouteResolution {
        RouteResolution::Err(RoutingError {
            code: code.to_string(),
            message: message.to_string(),
            supported_languages: available
                .iter()
                .flat_map(|p| p.languages.iter().cloned())
                .collect::<BTreeSet<_>>()
                .into_iter()
                .collect(),
            supported_segments: available
                .iter()
                .flat_map(|p| p.segments.iter().cloned())
                .collect::<BTreeSet<_>>()
                .into_iter()
                .collect(),
            available_models: available
                .iter()
                .map(|p| p.id.clone())
                .collect::<BTreeSet<_>>()
                .into_iter()
                .collect(),
        })
    };

    let language = match obj.get("language") {
        None => "auto",
        Some(v) => match v.as_str() {
            Some(s) => s,
            None => {
                return Ok(fail_all(
                    "UNSUPPORTED_LANGUAGE",
                    "Choose a two-letter language code or auto.",
                ));
            }
        },
    };
    let segment = match obj.get("segment") {
        None => "auto",
        Some(v) => match v.as_str() {
            Some(s) => s,
            None => {
                return Ok(fail_all(
                    "UNSUPPORTED_SEGMENT",
                    "Choose a segment ID or auto.",
                ));
            }
        },
    };
    let model = match obj.get("model") {
        None => "auto",
        Some(v) => match v.as_str() {
            Some(s) => s,
            None => {
                return Ok(fail_all(
                    "UNSUPPORTED_MODEL",
                    "Choose a valid model and runtime, and a boolean allow_fallback.",
                ));
            }
        },
    };
    let allow_fallback = match obj.get("allow_fallback") {
        None => false,
        Some(v) => match v.as_bool() {
            Some(b) => b,
            None => {
                return Ok(fail_all(
                    "UNSUPPORTED_MODEL",
                    "Choose a valid model and runtime, and a boolean allow_fallback.",
                ));
            }
        },
    };
    let runtime = match obj.get("runtime").and_then(serde_json::Value::as_str) {
        Some(s) => s,
        None => {
            return Ok(fail_all(
                "UNSUPPORTED_MODEL",
                "Choose a valid model and runtime, and a boolean allow_fallback.",
            ));
        }
    };
    let custom_pipelines: Option<Vec<String>> = match obj.get("supportedPipelines") {
        None | Some(serde_json::Value::Null) => None,
        Some(v) => Some(serde_json::from_value(v.clone())?),
    };
    let pipe_refs: Option<Vec<&str>> = custom_pipelines
        .as_ref()
        .map(|v| v.iter().map(String::as_str).collect());

    resolve_model_pack(&RouteRequest {
        jd_text,
        resume_text,
        runtime,
        language,
        segment,
        model,
        allow_fallback,
        catalog: Some(catalog),
        supported_pipelines: pipe_refs.as_deref(),
    })
}
