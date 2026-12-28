//! Deterministic job-description requirement extractor, BIO span decoder, deduper, and token trimmer.

use std::collections::{BTreeSet, HashMap};
use std::sync::LazyLock;

use regex::Regex;
use serde::{Deserialize, Serialize};

use crate::guardrails::tenure_guard::minimum_years;
use crate::structure::tech_skills::match_tech_skills;
use crate::text::{is_unicode_lnm, is_unicode_number, is_unicode_word, TextIndex};
use crate::tokenizer::Token;
use crate::types::{Necessity, RequirementSpec, SkillRef};

/// Span decoded from the BIO tagging head over job-description tokens.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct DecodedRequirement {
    pub quote: String,
    pub char_start: usize,
    pub char_end: usize,
    pub necessity: Necessity,
}

/// Line heading span in char coordinates (used by `plan_job_batches`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HeadingSpan {
    pub char_start: usize,
    pub char_end: usize,
}

const QUALIFICATION: &str =
    r"(?:qualifications|qualfications|qualifcations|requirements|skills|experience)";

static HEADING_RE: LazyLock<Regex> = LazyLock::new(|| {
    let qualify = format!(
        r"(?:position(?: specific)?|job|role|skill|education) requirements|(?:specific|professional|technical and behavioral) qualifications|(?:basic|minimum|essential|required|mandatory|core|key|preferred|desired|desirable|bonus|plus|optional|additional|must[- ]have|nice[- ]to[- ]have|relevant|technical) {QUALIFICATION}(?:\s*(?:and|&|/)\s*{QUALIFICATION})*|{QUALIFICATION}(?:\s*/\s*{QUALIFICATION})*|required|preferred|must[- ]haves?|nice[- ]to[- ]haves?|bonus points|highly desirable|what you(?:['’]ll| will)? (?:bring|need|have)|what we (?:look for|(?:are )?looking for|expect of you)|what we['’]re looking for|what makes you a good fit|who you are|education|security clearance and export control|about you(?: and your skills)?|your (?:key |core |technical )?(?:skills|background|experience)(?:\s*/\s*(?:skills|background|experience))*|education\s*(?:and|&|/)\s*experience|(?:core|related|technical\s*(?:and|&)\s*behavioral) competencies|knowledge, skills and abilities"
    );
    let other = r"(?:(?:primary job duties and|primary|key|daily|main|role|roles and|role and|job) )?responsibilities(?: \([^()]+\))?|(?:typical )?duties|what (?:you(?:['’]ll| will) (?:do|be doing)|will i do)|about (?:the |this )?(?:job|role|position|team)|(?:role|position|job) summary|job description|description|position purpose|essential job functions|overview|(?:our )?tech stack(?: \([^()]+\))?|(?:position |postion |job |role )?summary|executive summary";
    let excluded = r"about (?:us|the company|[\w’'&-]+(?: [\w’'&-]+){0,5})|who we are(?:\s*&\s*what we care about)?|(?:business|company) overview|company (?:description|name|culture)|tech breakdown|physical/mental demands|working conditions|the offer|what we offer|you will receive(?: the following benefits|\.{3}|…)?|advantages|benefits(?: summary)?|perks|health and wellbeing|medical, dental, and vision insurance|vacation\s*/\s*sick time|pto|401\(k\)|(?:summary )?(?:compensation|salary|pay)(?:\s*(?:and|&|/)\s*benefits| (?:range|information|disclosure)(?: for [^:\r\n]+)?)?|hiring range|salary range|pay range|compensation range|pension(?: contribution| scheme| plan)?|life assurance|private medical(?: insurance| cover)?|how to apply|apply now|apply today|work authorization|comprehensive medical coverage(?: at a low cost)?|equal (?:employment )?opportunity(?: employer)?|commitment to diversity and inclusion|de&i commitment|fostering a (?:diverse )?workforce|(?:candidate |applicant )?(?:data )?privacy(?: policy| notice)?|accommodation and support|reasonable accommodation|drug[- ]free workplace|background check|drug screen|relocation|work shift|what(?:['’]s| is) in it for (?:you|me)|why work for [^:\r\n]+|hybrid work model|wellbeing|well-being|culture|learning\s*(?:&|and)\s*development|social impact|purpose driven work|accessibility|other important information(?: you should know)?|more information about [^:\r\n]+";

    // Lookahead-free equivalent of Python's _HEADING:
    // - Optional parenthetical is only permitted before a colon terminator.
    // - Trailing lookahead tokens (`trail1`, `trail2`) are subtracted from match end.
    let pattern = format!(
        r"(?i)(?:#{{1,6}}[^\S\r\n]+)?(?:\*\*)?(?:(?P<qualify>{qualify})|(?P<other>{other})|(?P<excluded>{excluded}))(?:(?:\s*\([^()\n]+\))?(?:\s*\*\*\s*:|\s*:\s*(?:\*\*)?)|\s*\*\*(?P<trail1>\s|$)|(?P<trail2>\s+[-*•–—]\s)|\s*(?:[?…]|\.{{3}})?(?:\s+#{{1,6}})?\s*$)"
    );
    Regex::new(&pattern).expect("heading regex must compile")
});

static COLONLESS_RE: LazyLock<Regex> = LazyLock::new(|| {
    let qualify = r"what you(?:['’]ll| will)? (?:bring|need|have)|what we (?:look for|(?:are )?looking for|expect of you)|what we['’]re looking for|what makes you a good fit|who you are|about you(?: and your skills)?|your (?:key |core |technical )?(?:skills|background|experience)(?:\s*/\s*(?:skills|background|experience))*|key qualifications|core qualifications|technical qualifications";
    let other = r"overview|role and responsibilities|roles and responsibilities|key responsibilities|responsibilities|about (?:the |this )?(?:job|role|position|team)|what you(?:['’]ll| will) do|typical duties|duties";
    let excluded = r"about us|about the company|who we are|benefits|perks|the offer|what we offer|equal opportunity(?: employer)?|tech breakdown|candidate privacy notice|applicant privacy notice|what(?:['’]s| is) in it for (?:you|me)|why work for [^:\r\n]+|hybrid work model|wellbeing|well-being|culture|learning\s*(?:&|and)\s*development|social impact|purpose driven work|accessibility|other important information(?: you should know)?";
    let pattern =
        format!(r"(?i)(?:(?P<qualify>{qualify})|(?P<other>{other})|(?P<excluded>{excluded}))");
    Regex::new(&pattern).expect("colonless heading regex must compile")
});

static PREFERRED_HEADER_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)^(?:preferred|desired|(?:highly )?desirable|bonus|plus|optional|additional|nice[- ]to[- ]have)\b").unwrap()
});
static PREFER_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(
        r"(?i)\b(?:preferred|optional|nice[- ]to[- ]have|desirable|a plus|bonus|not required)\b",
    )
    .unwrap()
});
static MANDATORY_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?i)\b(?:must|required|mandatory|minimum|at least)\b").unwrap());

static ADMIN_RE: LazyLock<Regex> = LazyLock::new(|| {
    let pat = concat!(
        r"(?i)",
        r"^(?:we (?:also )?(?:offer |provide |are an equal)|(?:our |the |actual |base |annual )*(?:salary|compensation|pay)\b|",
        r"the range below reflects\b|(?:job |work )?location\s*:|work schedules?\s*:|medical(?:, dental, and vision)? insurance|",
        r"(?:our |specific |comprehensive )benefits\b|at [^,\r\n]+,\s+we\b|",
        r"paid (?:time off|parental leave|holidays)|(?:vacation\s*/\s*sick time|pto)\b|401\(k\)|",
        r"equal opportunity\b|all qualified applicants will receive consideration\b|you will receive\b|[$€£]\s*[0-9])|",
        r"\b(?:equal (?:employment )?opportunity|affirmative action) (?:employer|commission|for (?:all|qualified) applicants)\b|",
        r"\bprovides? equal (?:employment )?opportunit(?:y|ies)\b|",
        r"\b(?:benefits? (?:package|plans|information)|total (?:rewards|compensation)|",
        r"salary range|sign-on payments|referral (?:bonus|award)|401\(k\)|company culture and benefits|what we offer\b|",
        r"incentive compensation programs?)|https?://\S+/employee-benefits\b|",
        r"\b(?:may be|are) eligible for (?:equity and |annual (?:short|long)-term )?(?:benefits|incentive compensation)\b|",
        r"\b(?:reasonable (?:accommodations?|adjustments?)|accommodations? (?:are |is )?(?:available|provided)|provide (?:reasonable )?accommodations?)\b|",
        r"\b(?:does not (?:unlawfully )?discriminate|discriminat(?:e|ion|ory)|without regard to (?:race|color|religion|sex|gender|national origin|age|disability|veteran|sexual orientation|gender identity)|protected veteran|fostering a (?:diverse )?workforce)\b|",
        r"\b(?:inclusive (?:and accessible )?(?:workplace|environment|employer|culture)|accessible workplace|welcoming (?:workplace|environment))\b|",
        r"\b(?:applicant|candidate) privacy\b|\bprivacy (?:notice|policy|statement)\b|\b(?:personal data (?:protection|processing|privacy)|data protection (?:notice|policy|statement)|(?:contact|reach|email)\s+(?:our|the)\s+data protection officer)\b|",
        r"\b(?:background|criminal|reference|credit) (?:check|screening|investigation)\b|\bdrug (?:screen(?:ing)?|test(?:ing)?)\b|\bpre-employment\b|",
        r"\b(?:hiring|pay|salary|compensation|base)\s+range\b|\b(?:pension|life assurance|private medical|annual leave|sick pay|cycle to work)\b|",
        r"\bapply (?:today|now|here)\b|\bvisit\s+https?://\S+|\bcontinuous education\b|\btraining budget\b|",
        r"^(?:we(?:['’]re|['’]ve)?\s+(?:are|offer|provide|believe|help|deliver|have|like|ask|know|want|also|consider|celebrate|recognize|strive|recruit|intend|maintain)|our\s+(?:people|mission|vision|values|employees|clients|customers|team|culture|industry|goal|flexible|comprehensive|benefits|company|client)|join|come join|founded in|for more than \d+|copyright|all rights reserved)\b|",
        r"\b(?:come join|join (?:us|our)|join the [\w ]+ team|founded in \d{4}|for more than \d+\s+years|",
        r"equal opportunity|affirmative action|diversity,?\s+equity|equity,\s+diversity|inclusion within the workplace|",
        r"committed to (?:building|fostering|creating|maintaining|developing|implementing|providing|ensuring|supporting)|",
        r"electronic employment verification|e-verify|background (?:check|investigation)|drug (?:screen|test)|fair chance|",
        r"reasonable accommodation|accommodation requirements?|request (?:for )?(?:assistance|accommodation)|accessibility@|",
        r"application window|expression of interest|unsolicited resumes?|employment agencies|rights reserved|copyright|registered trademark|trademark of|",
        r"pursuant to|protected veteran|qualified applicants regardless|without regard to|",
        r"autodidactic|self[- ]directed|self[- ]starter|self[- ]motivated|team player|",
        r"total rewards|incentive compensation|benefits package|employee resource groups|business resource groups|",
        r"paid time off|paid volunteer|parental leave|maternity leave|paternity leave|medical,? dental|health savings|flexible spending|401\(k\)|",
        r"competitive salary|salary range|base salary|hiring range|compensation range|sign-on bonus|sign-on payments|referral bonus|flex hours|flexible hybrid|work-life balance|annual leave|sick pay|cycle to work|",
        r"wellbeing|well-being|strives? to|best place to work|great place to work|rewards program|company culture|company summary|",
        r"recruits?,?\s+employs?|intends? to maintain|material on this site|has the capabilities)\b|",
        r"^\d+(?:\.\d+)*\s+is\s+required\b|",
        r"\b(?:the job entails|travel may be required|please advise us|please state your request|thank you for considering|",
        r"please click|should this match be identified|expression of interest|electronic employment verification|e-verify|",
        r"all rights reserved|copyright|registered trademark|material on this site|protect yourself from fraudulent|",
        r"more information about [^.!?]{0,80} can be found|applicants should apply|internal or external career site|",
        r"the well-being of [^.!?]{0,60} employees|well-being of [^.!?]{0,60} employees|through diverse networks|",
        r"this requisition|we are not able to sponsor|we are not accepting unsolicited|relocation assistance is available|",
        r"preference will be given|remote work considered|must be within commuting|those in [^.!?]{0,60} commuting|",
        r"pursuant to|fair chance ordinance|reasonable accommodations? for|disability that requires an accommodation|",
        r"accommodation in completing|accessible to all individuals|is committed to building|committed to creating|",
        r"committed to developing|salaries at the time|base salaries|comprehensive package of benefits|",
        r"eligible for (?:a )?comprehensive|equity \(stock\)|sign-on bonus|paid time off|401\(k\)|medical,? dental|",
        r"health savings|flexible spending|employee assistance|work-life balance|parental leave|tuition|",
        r"learning (?:&|and) development|linkedin learning access|autodidactic|self[- ]directed|self[- ]starter|",
        r"self[- ]motivated|eager to learn|passion for|motivated by|comfortable working towards|",
        r"energetic,? flexible|team player|excellent problem-solving skills|strong communication and presentation skills|",
        r"strong problem solving and troubleshooting skills|ability to work independently and part of a team|",
        r"ability to learn quickly|ability to work in (?:team|a fast-paced)|you['’]re collaborative|you love to code|",
        r"you like to ship|you make deadlines|you['’]re really smart|you['’]re curious|you['’]re scrappy|",
        r"you care about the product|you have good values|you want to build|you enjoy|you read and question|",
        r"people know they can count on you|is a leader in|is an award[- ]winning|has the capabilities|",
        r"recruits,?\s+employs?|intends? to maintain|strives? to provide|participates in the electronic)\b"
    );
    Regex::new(pat).expect("admin regex must compile")
});

static BENEFIT_START_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)^(?:(?:company |workplace |occupational |employer )?pension\b|life assurance\b|private medical\b|(?:maternity|paternity|parental) leave\b|annual leave\b|cycle to work\b|sick pay\b)").unwrap()
});
static STANDALONE_URL_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?i)^(?:https?://|www\.)\S+$").unwrap());
static EXPLICIT_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)\b(?:proficiency|familiarity|fluency|certification|clearance|degree|knowledge of|understanding of|experience (?:with|in|of|using)|[0-9]+\s*\+?\s*years?|(?:you|candidates?) (?:must|need to|should))\b").unwrap()
});
static BULLET_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"^(?:[-*+•◦▪▫‣⁃∙·●○–—\u{f0b7}]|\(?[0-9]+[.)])[^\S\r\n]+").unwrap()
});
static INLINE_BULLET_SAFE_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"\s+(?P<m>(?:[•◦▪▫‣⁃∙·●○])[^\S\r\n]+)").unwrap());
static INLINE_BULLET_ALL_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"\s+(?P<m>(?:[-*+•◦▪▫‣⁃∙·●○–—\u{f0b7}]|[0-9]+[.)])[^\S\r\n]+)").unwrap()
});
static DEPENDENT_DURATION_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)^(?:with|including|having|possessing|plus|preferably|ideally)\b").unwrap()
});
static DECORATION_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"^(?:#{1,6}\s+)?(?:\*\*)?|\*\*$").unwrap());
static BARE_HEADING_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)^(?:#{1,6}\s|[^.!?]{1,100}:$|^(?:summary|desired|preferred|required|qualifications?|requirements?|responsibilities|benefits|overview|here['’]s|other important information(?: you should know)?|list of deliverables|skills referential|behaviou?ral|transversal|company|great place to work|accessibility|wellbeing|well-being|culture|learning\s*(?:&|and)\s*development|social impact|purpose driven work|hybrid work model|position summary|postion summary|job summary|role summary|what(?:['’]s| is) in it for (?:you|me)\??|why work (?:for|at) [^.!?]{0,60}\??)$)").unwrap()
});
static SENTENCE_BREAK_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r#"[.!?]["')\]”’»]*\s+"#).unwrap());
static ABBREVIATION_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)(?:\b(?:(?:e\.g|i\.e|vs)\.|(?:[a-z]\.){2,}|(?:jan|feb|mar|apr|jun|jul|aug|sep|sept|oct|nov|dec)[a-z]*\.)|(?:[a-z]\.){2,}[a-z]?\.?)$").unwrap()
});
static CONTINUATION_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)^(?:must (?:also |include)|will also consider|or\b|this (?:includes|means)\b)")
        .unwrap()
});
static REQUIREMENT_START_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)^(?:(?:minimum |preferred |strong |hands[- ]on |working )?(?:experience|knowledge|understanding|familiarity|proficiency|ability|expertise|background)\b|(?:at least )?[0-9]+\s*\+?\s*years?\b|(?:bachelor|master)[’']?s\b|(?:good|solid|strong) (?:foundation|grounding)\b|(?:you (?:must|should|need to)|(?:candidates? )?(?:must|should) (?:have|be able to))\b)").unwrap()
});
static METADATA_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)^(?:(?:primary |other |work )?locations?(?:\s*&\s*hybrid office setup)?|hiring range|job title|(?:job )?schedule|organization|department|job id|job type|job category|experience level|business unit|career area|type|shift|relocation available|clearance level|education level|employment type|standard\s*/\s*permanent|full[- ]time|part[- ]time|in-[a-z]{2}-[a-z]+)(?:\s*:.*)?$").unwrap()
});
static DATE_BEFORE_RE: LazyLock<Regex> = LazyLock::new(|| {
    let m = r"(?:jan|feb|mar|apr|may|jun|jul|aug|sep|sept|oct|nov|dec)[a-z]*";
    Regex::new(&format!(
        r"(?i)(?:\d{{4}}|{m}[,]?[ \t]+\d{{2,4}}|[0-9]{{1,2}}[/.-]\d{{2,4}})$"
    ))
    .unwrap()
});
static DATE_AFTER_RE: LazyLock<Regex> = LazyLock::new(|| {
    let m = r"(?:jan|feb|mar|apr|may|jun|jul|aug|sep|sept|oct|nov|dec)[a-z]*";
    Regex::new(&format!(
        r"(?i)^(?:\d{{2,4}}|[0-9]{{1,2}}[/.-]\d{{2,4}}|{m}[,]?[ \t]+\d{{2,4}})"
    ))
    .unwrap()
});
static INLINE_DASH_QUALIFIER_AFTER_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)^(?:professional|associate|specialty|foundational|expert|master|practitioner|level\s*[0-9ivx]+|tier\s*[0-9ivx]+|part\s*[0-9ivx]+|track|edition|core|advanced)\b").unwrap()
});
static INLINE_DASH_QUALIFIER_BEFORE_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)\b(?:certified|certification|architect|developer|engineer|database|security|networking|learning|analytics|administrator|sysops|devops|practitioner|board|license|bar)$").unwrap()
});
static BLANK_LINE_RE: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"\n[^\S\n]*\n").unwrap());
static DURATION_START_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)^(?:(?:at least|minimum(?: of)?|over|more than|approx(?:imately)?)\s+)?(?:[0-9]+(?:\.[0-9]+)?|\(?[0-9]+\)?|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|thirteen|fourteen|fifteen|sixteen|seventeen|eighteen|nineteen|twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety)\b").unwrap()
});
static CLAUSE_SEP_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?i)[,;]|\b(?:and|or)\b").unwrap());
static OR_PREFIX_RE: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"(?i)^or\b").unwrap());
static AND_OR_PREFIX_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?i)^\s*(?:and|or)\b").unwrap());
static SENT_END_TRAIL_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r#"[.!?]["')\]”’»]*\s*$"#).unwrap());
static SENT_END_WS_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r#"[.!?]["')\]”’»]*\s+$"#).unwrap());
static WS_RUN_RE: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"\s+").unwrap());
static TRAIL_PUNCT_RE: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"[.!?]+$").unwrap());
static LINE_RE: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"[^\r\n]+").unwrap());

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Section {
    Open,
    Required,
    Preferred,
    Other,
    Excluded,
}

#[derive(Debug, Clone)]
struct CandidateItem {
    quote: String,
    char_start: usize,
    char_end: usize,
    section: Section,
    bullet: bool,
}

#[derive(Debug, Clone)]
struct TextSpan {
    quote: String,
    char_start: usize,
    char_end: usize,
}

#[derive(Debug, Clone)]
struct HeadingHit {
    byte_index: usize,
    byte_len: usize,
    qualify: Option<String>,
    excluded: bool,
}

fn overlap(a_start: usize, a_end: usize, b_start: usize, b_end: usize) -> usize {
    a_end.min(b_end).saturating_sub(a_start.max(b_start))
}

fn date_like_dash(text: &str, byte_pos: usize) -> bool {
    let Some(ch) = text[byte_pos..].chars().next() else {
        return false;
    };
    if !matches!(ch, '-' | '–' | '—') {
        return false;
    }
    let before = text[..byte_pos].trim_end();
    let after = text[byte_pos + ch.len_utf8()..].trim_start();
    if DATE_BEFORE_RE.is_match(before) && DATE_AFTER_RE.is_match(after) {
        return true;
    }
    if let Some(last) = before.chars().next_back() {
        if !matches!(last, '.' | '!' | '?' | ';' | ':')
            && INLINE_DASH_QUALIFIER_AFTER_RE.is_match(after)
            && INLINE_DASH_QUALIFIER_BEFORE_RE.is_match(before)
        {
            return true;
        }
    }
    false
}

fn collect_headings(line: &str, start_byte: usize) -> Vec<HeadingHit> {
    let mut hits: Vec<HeadingHit> = Vec::new();

    // _HEADING search
    let mut pos = start_byte;
    while pos < line.len() {
        let Some(cap) = HEADING_RE.captures_at(line, pos) else {
            break;
        };
        let whole = cap.get(0).unwrap();
        let m_start = whole.start();
        let mut m_end = whole.end();
        if let Some(t) = cap.name("trail1") {
            m_end -= t.as_str().len();
        }
        if let Some(t) = cap.name("trail2") {
            m_end -= t.as_str().len();
        }
        hits.push(HeadingHit {
            byte_index: m_start,
            byte_len: m_end - m_start,
            qualify: cap.name("qualify").map(|m| m.as_str().to_string()),
            excluded: cap.name("excluded").is_some(),
        });
        pos = m_end.max(
            line[m_start..]
                .chars()
                .next()
                .map_or(line.len(), |c| m_start + c.len_utf8()),
        );
    }

    // _COLONLESS search with manual `(?<!\w)` and `(?=\s+\S|\s*$)` checks
    let mut cpos = start_byte;
    while cpos < line.len() {
        let Some(cap) = COLONLESS_RE.captures_at(line, cpos) else {
            break;
        };
        let whole = cap.get(0).unwrap();
        let m_start = whole.start();
        let m_end = whole.end();
        let next_pos = line[m_start..]
            .chars()
            .next()
            .map_or(line.len(), |c| m_start + c.len_utf8());

        // `(?<!\w)`
        if m_start > 0
            && line[..m_start]
                .chars()
                .next_back()
                .is_some_and(is_unicode_word)
        {
            cpos = next_pos;
            continue;
        }
        // `(?=\s+\S|\s*$)`
        let rest = &line[m_end..];
        if !rest.is_empty() {
            let trimmed_rest = rest.trim_start();
            if trimmed_rest.len() == rest.len() {
                // No whitespace after match
                cpos = next_pos;
                continue;
            }
        }
        // Python checks: `line[index].isupper()`
        if !line[m_start..]
            .chars()
            .next()
            .is_some_and(char::is_uppercase)
        {
            cpos = next_pos;
            continue;
        }
        if !rest.is_empty() {
            let after = rest.trim_start();
            if let Some(next_char) = after.chars().next() {
                if !(next_char.is_uppercase()
                    || is_unicode_number(next_char)
                    || matches!(
                        next_char,
                        '•' | '◦'
                            | '▪'
                            | '▫'
                            | '‣'
                            | '⁃'
                            | '∙'
                            | '·'
                            | '●'
                            | '○'
                            | '('
                            | '"'
                            | '\''
                            | '“'
                            | '‘'
                            | '-'
                            | '*'
                    ))
                {
                    cpos = next_pos;
                    continue;
                }
            }
        }

        hits.push(HeadingHit {
            byte_index: m_start,
            byte_len: m_end - m_start,
            qualify: cap.name("qualify").map(|m| m.as_str().to_string()),
            excluded: cap.name("excluded").is_some(),
        });
        cpos = m_end.max(next_pos);
    }

    hits.sort_by(|a, b| {
        a.byte_index
            .cmp(&b.byte_index)
            .then_with(|| b.byte_len.cmp(&a.byte_len))
    });
    let mut kept = Vec::new();
    let mut last_end = 0usize;
    let mut has_any = false;
    for hit in hits {
        if has_any && hit.byte_index < last_end {
            continue;
        }
        last_end = hit.byte_index + hit.byte_len;
        has_any = true;
        kept.push(hit);
    }
    kept
}

fn find_inline_bullet_separators(text: &str, split_all: bool) -> Vec<usize> {
    let pattern = if split_all {
        &*INLINE_BULLET_ALL_RE
    } else {
        &*INLINE_BULLET_SAFE_RE
    };
    let mut seps = Vec::new();
    let mut pos = 0usize;
    while pos < text.len() {
        let Some(cap) = pattern.captures_at(text, pos) else {
            break;
        };
        let marker = cap.name("m").unwrap();
        let sep_byte = marker.start();
        if !date_like_dash(text, sep_byte) {
            seps.push(sep_byte);
        }
        pos = sep_byte.max(pos + 1);
        // Ensure forward progress on UTF-8 boundary
        if pos == sep_byte {
            pos = text[sep_byte..]
                .chars()
                .next()
                .map_or(text.len(), |c| sep_byte + c.len_utf8());
        }
    }
    seps
}

fn extract_items(job: &str, tindex: &TextIndex) -> Vec<CandidateItem> {
    let mut items: Vec<CandidateItem> = Vec::new();
    let mut section = Section::Open;
    let mut prev_idx: Option<usize> = None;

    let append = |items: &mut Vec<CandidateItem>,
                  prev_idx: &mut Option<usize>,
                  section: Section,
                  text: &str,
                  base_byte: usize,
                  inline: bool| {
        let starts_bullet = BULLET_RE.is_match(text.trim_start());
        let split_all = inline || starts_bullet;
        let seps = find_inline_bullet_separators(text, split_all);
        let mut bounds = Vec::with_capacity(seps.len() + 2);
        bounds.push(0);
        bounds.extend(seps);
        bounds.push(text.len());

        for pair in bounds.windows(2) {
            let (start_b, end_b) = (pair[0], pair[1]);
            let original = &text[start_b..end_b];
            let raw = original.trim();
            if raw.is_empty()
                || BARE_HEADING_RE.is_match(raw)
                || METADATA_RE.is_match(raw)
                || STANDALONE_URL_RE.is_match(raw)
            {
                *prev_idx = None;
                continue;
            }
            let marker = BULLET_RE.find(raw);
            let after_marker = marker.map_or(raw, |m| &raw[m.end()..]);
            let quote = DECORATION_RE
                .replace_all(after_marker, "")
                .trim()
                .to_string();
            if quote.is_empty() || BARE_HEADING_RE.is_match(&quote) || METADATA_RE.is_match(&quote)
            {
                *prev_idx = None;
                continue;
            }
            let rel_byte = original.find(&quote).unwrap_or(0);
            let abs_start_byte = base_byte + start_b + rel_byte;
            let abs_end_byte = abs_start_byte + quote.len();
            let char_start = tindex.byte_to_char(abs_start_byte);
            let char_end = tindex.byte_to_char(abs_end_byte);

            let can_merge = if marker.is_none() {
                if let Some(pidx) = *prev_idx {
                    let prev = &items[pidx];
                    prev.bullet
                        && quote.chars().next().is_some_and(char::is_lowercase)
                        && !prev.quote.ends_with(['.', '!', '?'])
                        && !ADMIN_RE.is_match(&quote)
                        && !BENEFIT_START_RE.is_match(&quote)
                        && !STANDALONE_URL_RE.is_match(&quote)
                        && !BLANK_LINE_RE.is_match(tindex.slice(job, prev.char_end, char_start))
                } else {
                    false
                }
            } else {
                false
            };

            if can_merge {
                let pidx = prev_idx.unwrap();
                let prev = &mut items[pidx];
                prev.char_end = char_end;
                prev.quote = tindex.slice(job, prev.char_start, char_end).to_string();
            } else {
                items.push(CandidateItem {
                    quote,
                    char_start,
                    char_end,
                    section,
                    bullet: marker.is_some(),
                });
                *prev_idx = Some(items.len() - 1);
            }
        }
    };

    for m in LINE_RE.find_iter(job) {
        let raw_line = m.as_str();
        let line = raw_line.trim_start();
        if line.is_empty() {
            continue;
        }
        let line_byte_offset = m.start() + (raw_line.len() - line.len());
        let marker = BULLET_RE.find(line);
        let heading_start = marker.map_or(0, |mm| mm.end());
        let mut cursor = 0usize;
        let mut inline = false;

        for header in collect_headings(line, heading_start) {
            let idx = header.byte_index;
            if idx < cursor {
                continue;
            }
            if idx != heading_start {
                let prev_ws = line[..idx]
                    .chars()
                    .next_back()
                    .is_some_and(char::is_whitespace);
                let start_ok = line[idx..]
                    .chars()
                    .next()
                    .is_some_and(|c| c.is_uppercase() || c == '#' || c == '*');
                if marker.is_some() || !prev_ws || !start_ok {
                    continue;
                }
            }
            if idx > cursor && idx != heading_start {
                append(
                    &mut items,
                    &mut prev_idx,
                    section,
                    &line[cursor..idx],
                    line_byte_offset + cursor,
                    inline,
                );
            }
            if let Some(ref qual) = header.qualify {
                section = if PREFERRED_HEADER_RE.is_match(qual) {
                    Section::Preferred
                } else {
                    Section::Required
                };
            } else if header.excluded {
                section = Section::Excluded;
            } else {
                section = Section::Other;
            }
            prev_idx = None;
            cursor = idx + header.byte_len;
            inline = true;
        }
        append(
            &mut items,
            &mut prev_idx,
            section,
            &line[cursor..],
            line_byte_offset + cursor,
            inline,
        );
    }

    items
}

/// Decode BIO requirement spans from model logits aligned with `tokens` (`logits[i + 1]` for token `i`).
#[must_use]
pub fn decode_bio(job: &str, tokens: &[Token], logits: &[[f64; 5]]) -> Vec<DecodedRequirement> {
    let tindex = TextIndex::new(job);
    let mut spans: Vec<DecodedRequirement> = Vec::new();
    let mut has_current = false;

    for (i, token) in tokens.iter().enumerate() {
        let Some(row) = logits.get(i + 1) else {
            break;
        };
        let mut tag = 0usize;
        let mut best_val = row[0];
        for (idx, &val) in row.iter().enumerate().skip(1) {
            if val > best_val {
                best_val = val;
                tag = idx;
            }
        }
        let necessity = if tag == 1 || tag == 2 {
            Necessity::Required
        } else {
            Necessity::Preferred
        };
        let token_text = tindex.slice(job, token.start, token.end);
        let (discontinuous, boundary, same_nec) = if has_current {
            let cur = spans.last().unwrap();
            let current_text = tindex.slice(job, cur.char_start, cur.char_end);
            let gap = if token.start >= cur.char_end {
                tindex.slice(job, cur.char_end, token.start)
            } else {
                ""
            };
            let disc = token.start > cur.char_end && !gap.trim().is_empty();
            let bnd = gap.contains(['\r', '\n'])
                || token_text.contains(['\r', '\n'])
                || SENT_END_TRAIL_RE.is_match(current_text)
                || SENT_END_WS_RE.is_match(gap);
            (disc, bnd, cur.necessity == necessity)
        } else {
            (false, false, false)
        };

        if tag == 0 || tag % 2 == 1 || discontinuous || boundary || !has_current || !same_nec {
            has_current = false;
        }
        if tag == 0 || token.start == token.end {
            continue;
        }
        if !has_current {
            spans.push(DecodedRequirement {
                quote: String::new(),
                char_start: token.start,
                char_end: token.end,
                necessity,
            });
            has_current = true;
        }
        let cur = spans.last_mut().unwrap();
        cur.char_end = cur.char_end.max(token.end);
        cur.quote = tindex.slice(job, cur.char_start, cur.char_end).to_string();
    }

    spans
}

fn make_span(job: &str, tindex: &TextIndex, start: usize, end: usize) -> TextSpan {
    let text = tindex.slice(job, start, end);
    let trimmed = text.trim();
    let lead_bytes = text.len() - text.trim_start().len();
    let lead_chars = text[..lead_bytes].chars().count();
    let new_start = start + lead_chars;
    let trimmed_chars = trimmed.chars().count();
    TextSpan {
        quote: trimmed.to_string(),
        char_start: new_start,
        char_end: new_start + trimmed_chars,
    }
}

fn word_char(c: char) -> bool {
    is_unicode_lnm(c) || matches!(c, '_' | '+' | '#')
}

fn in_word(chars: &[char], idx: usize, item: &CandidateItem) -> bool {
    let ch = chars[idx];
    word_char(ch)
        || (matches!(ch, '.' | '\'' | '’' | '-')
            && idx > item.char_start
            && idx + 1 < item.char_end
            && word_char(chars[idx - 1])
            && word_char(chars[idx + 1]))
}

fn model_spans(
    job: &str,
    chars: &[char],
    tindex: &TextIndex,
    item: &CandidateItem,
    decoded: &[DecodedRequirement],
) -> Vec<DecodedRequirement> {
    let mut hits: Vec<&DecodedRequirement> = decoded
        .iter()
        .filter(|hit| overlap(hit.char_start, hit.char_end, item.char_start, item.char_end) > 0)
        .collect();
    hits.sort_by_key(|row| row.char_start);
    let mut spans: Vec<DecodedRequirement> = Vec::new();
    for hit in hits {
        let mut start = item.char_start.max(hit.char_start);
        let mut end = item.char_end.min(hit.char_end);
        while start > item.char_start
            && in_word(chars, start, item)
            && in_word(chars, start - 1, item)
        {
            start -= 1;
        }
        while end < item.char_end
            && end > 0
            && in_word(chars, end - 1, item)
            && in_word(chars, end, item)
        {
            end += 1;
        }
        let sp = make_span(job, tindex, start, end);
        if !sp.quote.chars().any(char::is_alphabetic) {
            continue;
        }
        if let Some(last) = spans.last_mut() {
            if overlap(last.char_start, last.char_end, sp.char_start, sp.char_end) > 0 {
                let merged =
                    make_span(job, tindex, last.char_start, last.char_end.max(sp.char_end));
                last.quote = merged.quote;
                last.char_start = merged.char_start;
                last.char_end = merged.char_end;
                continue;
            }
        }
        spans.push(DecodedRequirement {
            quote: sp.quote,
            char_start: sp.char_start,
            char_end: sp.char_end,
            necessity: hit.necessity,
        });
    }
    spans
}

fn sentence_next(ch: Option<char>) -> bool {
    ch.is_some_and(|c| {
        c.is_uppercase()
            || is_unicode_number(c)
            || matches!(c, '(' | '[' | '{' | '"' | '\'' | '“' | '‘' | '«')
    })
}

fn has_repeated_colon_prefix(s: &str) -> bool {
    let Some((prefix, rest)) = s.split_once(':') else {
        return false;
    };
    if prefix.is_empty() || !prefix.chars().all(|c| is_unicode_word(c) || c == '-') {
        return false;
    }
    let trimmed = rest.trim_start();
    if trimmed.len() == rest.len() {
        return false;
    }
    let p_lower = prefix.to_lowercase();
    let r_lower = trimmed.to_lowercase();
    let Some(after) = r_lower.strip_prefix(&p_lower) else {
        return false;
    };
    after.chars().next().is_none_or(|c| !is_unicode_word(c))
}

fn split_sentences(job: &str, tindex: &TextIndex, item: &CandidateItem) -> Vec<TextSpan> {
    let quote = &item.quote;
    let qindex = TextIndex::new(quote);
    let mut start = item.char_start;
    let mut sentences = Vec::new();

    for m in SENTENCE_BREAK_RE.find_iter(quote) {
        let next_byte = m.end();
        let next_char = quote[next_byte..].chars().next();
        if !sentence_next(next_char) {
            continue;
        }
        let dot_end = m.start() + quote[m.start()..].chars().next().map_or(0, char::len_utf8);
        if ABBREVIATION_RE.is_match(&quote[..dot_end]) {
            continue;
        }
        let end = item.char_start + qindex.byte_to_char(next_byte);
        sentences.push(make_span(job, tindex, start, end));
        start = end;
    }
    sentences.push(make_span(job, tindex, start, item.char_end));

    let mut parts: Vec<TextSpan> = Vec::new();
    for (idx, sentence) in sentences.iter().enumerate() {
        let merge = !parts.is_empty()
            && (CONTINUATION_RE.is_match(&sentence.quote)
                || (idx > 0 && has_repeated_colon_prefix(&sentences[idx - 1].quote)));
        if merge {
            let last = parts.last_mut().unwrap();
            *last = make_span(job, tindex, last.char_start, sentence.char_end);
        } else {
            parts.push(sentence.clone());
        }
    }
    parts
}

fn necessity_kind(text: &str) -> Option<Necessity> {
    if PREFER_RE.is_match(text) {
        Some(Necessity::Preferred)
    } else if MANDATORY_RE.is_match(text) {
        Some(Necessity::Required)
    } else {
        None
    }
}

fn requirement_shaped(text: &str) -> bool {
    EXPLICIT_RE.is_match(text)
        || minimum_years(text).is_some()
        || REQUIREMENT_START_RE.is_match(text)
        || (MANDATORY_RE.is_match(text) && PREFER_RE.is_match(text))
}

fn starts_duration(text: &str) -> bool {
    let trimmed = text.trim();
    minimum_years(trimmed).is_some() && DURATION_START_RE.is_match(trimmed)
}

fn clause_parts(job: &str, tindex: &TextIndex, sentence: &TextSpan) -> (Vec<TextSpan>, bool) {
    let quote = &sentence.quote;
    let qindex = TextIndex::new(quote);
    let mut candidates: Vec<(usize, usize)> = Vec::new(); // (byte_index, byte_len)
    let mut depth = 0usize;
    let mut scanned = 0usize;

    for m in CLAUSE_SEP_RE.find_iter(quote) {
        let idx = m.start();
        for ch in quote[scanned..idx].chars() {
            if ch == '(' {
                depth += 1;
            } else if ch == ')' {
                depth = depth.saturating_sub(1);
            }
        }
        scanned = m.end();
        if depth > 0 {
            continue;
        }
        if m.as_str() == "," {
            let prev_digit = quote[..idx]
                .chars()
                .next_back()
                .is_some_and(|c| c.is_ascii_digit());
            let next_digit = quote[m.end()..]
                .chars()
                .next()
                .is_some_and(|c| c.is_ascii_digit());
            if prev_digit && next_digit {
                continue;
            }
        }
        candidates.push((idx, m.end() - idx));
    }

    let mut cut = 0usize;
    let mut result = Vec::new();
    for (i, &(idx, len)) in candidates.iter().enumerate() {
        if idx < cut {
            continue;
        }
        let left_text = &quote[cut..idx];
        let following = candidates[i + 1..]
            .iter()
            .find(|&&(c_idx, _)| c_idx >= idx + len)
            .copied();
        let right_end = following.map_or(quote.len(), |(c_idx, _)| c_idx);
        let right_text = &quote[idx + len..right_end];
        if left_text.trim().is_empty() || right_text.trim().is_empty() {
            continue;
        }
        let left_nec = necessity_kind(left_text);
        let right_nec = necessity_kind(right_text);
        let left_dur = minimum_years(left_text).is_some();
        let right_dur = minimum_years(right_text).is_some();
        let necessity_switch = left_nec.is_some() && right_nec.is_some() && left_nec != right_nec;
        let right_stripped = right_text.trim();
        let before_stripped = quote[..idx].trim_end();
        let sep_text = quote[idx..idx + len].to_lowercase();
        let first_sep_char = quote[idx..].chars().next().unwrap_or('\0');
        let duration_break = left_dur
            && right_dur
            && sep_text.trim() != "or"
            && !DEPENDENT_DURATION_RE.is_match(right_stripped)
            && !(matches!(first_sep_char, ',' | ';') && OR_PREFIX_RE.is_match(right_stripped))
            && !(sep_text.trim() == "and" && before_stripped.ends_with([';', ',']));
        let requirement_clause_break = first_sep_char == ';'
            && REQUIREMENT_START_RE.is_match(left_text)
            && REQUIREMENT_START_RE.is_match(right_text);
        let admin_break = ((ADMIN_RE.is_match(left_text)
            || BENEFIT_START_RE.is_match(left_text.trim()))
            && requirement_shaped(right_text))
            || ((ADMIN_RE.is_match(right_text) || BENEFIT_START_RE.is_match(right_text.trim()))
                && requirement_shaped(left_text));

        if necessity_switch || duration_break || requirement_clause_break || admin_break {
            result.push(make_span(
                job,
                tindex,
                sentence.char_start + qindex.byte_to_char(cut),
                sentence.char_start + qindex.byte_to_char(idx),
            ));
            cut = idx + len;
        }
    }
    result.push(make_span(
        job,
        tindex,
        sentence.char_start + qindex.byte_to_char(cut),
        sentence.char_end,
    ));
    let nonempty: Vec<TextSpan> = result
        .into_iter()
        .filter(|span| !span.quote.is_empty())
        .collect();
    if nonempty.len() > 1 {
        (nonempty, true)
    } else {
        (vec![sentence.clone()], false)
    }
}

fn split_sentence(
    job: &str,
    tindex: &TextIndex,
    sentence: &TextSpan,
    spans: &[&DecodedRequirement],
) -> Vec<TextSpan> {
    let mut groups: Vec<TextSpan> = Vec::new();
    for source in spans {
        let hit = make_span(
            job,
            tindex,
            sentence.char_start.max(source.char_start),
            sentence.char_end.min(source.char_end),
        );
        if !hit.quote.chars().any(char::is_alphabetic) {
            continue;
        }
        let Some(prev) = groups.last() else {
            groups.push(hit);
            continue;
        };
        let gap = if hit.char_start >= prev.char_end {
            tindex.slice(job, prev.char_end, hit.char_start)
        } else {
            ""
        };
        let separated = gap.contains([';', '|']) && !AND_OR_PREFIX_RE.is_match(&hit.quote);
        let boundary_char = hit.quote.chars().next();
        let substantial_gap = gap.contains(['.', ';', ':'])
            || gap.chars().count() >= 2
            || boundary_char.is_some_and(|c| {
                c.is_uppercase()
                    || c.is_ascii_digit()
                    || matches!(
                        c,
                        '•' | '◦'
                            | '▪'
                            | '▫'
                            | '‣'
                            | '⁃'
                            | '∙'
                            | '·'
                            | '●'
                            | '○'
                            | '-'
                            | '*'
                            | '('
                    )
            });
        let new_clause = REQUIREMENT_START_RE.is_match(&hit.quote)
            && substantial_gap
            && !gap.contains([',', '(', '/'])
            && hit.char_start > prev.char_end
            && prev.quote.split_whitespace().count() > 2;
        let prev_nec = necessity_kind(&prev.quote);
        let hit_nec = necessity_kind(&hit.quote);
        let comma_break = gap.contains(',')
            && !gap.contains(['/', '('])
            && (starts_duration(&hit.quote)
                || (minimum_years(&prev.quote).is_some() && minimum_years(&hit.quote).is_some())
                || (prev_nec.is_some() && hit_nec.is_some() && prev_nec != hit_nec));

        if separated || new_clause || comma_break {
            groups.push(hit);
        } else {
            let p_start = prev.char_start;
            let last = groups.last_mut().unwrap();
            *last = make_span(job, tindex, p_start, hit.char_end);
        }
    }
    if groups.len() > 1 {
        groups
    } else {
        vec![sentence.clone()]
    }
}

fn requirement_parts(
    job: &str,
    tindex: &TextIndex,
    item: &CandidateItem,
    spans: &[DecodedRequirement],
) -> Vec<TextSpan> {
    let sentences = split_sentences(job, tindex, item);
    let mut parts = Vec::new();
    let qualified_section = matches!(item.section, Section::Required | Section::Preferred);
    for sentence in &sentences {
        let (clauses, was_split) = clause_parts(job, tindex, sentence);
        for clause in clauses {
            let hits: Vec<&DecodedRequirement> = spans
                .iter()
                .filter(|hit| {
                    overlap(
                        clause.char_start,
                        clause.char_end,
                        hit.char_start,
                        hit.char_end,
                    ) > 0
                })
                .collect();
            let relevant = qualified_section
                || sentences.len() == 1
                || was_split
                || !hits.is_empty()
                || REQUIREMENT_START_RE.is_match(&clause.quote)
                || EXPLICIT_RE.is_match(&clause.quote)
                || minimum_years(&clause.quote).is_some()
                || (PREFER_RE.is_match(&clause.quote) && MANDATORY_RE.is_match(&clause.quote));
            if !relevant {
                continue;
            }
            if !hits.is_empty() {
                parts.extend(split_sentence(job, tindex, &clause, &hits));
            } else {
                parts.push(clause);
            }
        }
    }
    parts
}

/// Drop requirements whose char span is strictly contained within another requirement's span.
#[must_use]
pub fn drop_contained_requirements(requirements: Vec<RequirementSpec>) -> Vec<RequirementSpec> {
    let spans: Vec<(usize, usize)> = requirements
        .iter()
        .map(|r| (r.char_start, r.char_end))
        .collect();
    requirements
        .into_iter()
        .filter(|item| {
            !spans.iter().any(|&(os, oe)| {
                os <= item.char_start
                    && item.char_end <= oe
                    && (os, oe) != (item.char_start, item.char_end)
            })
        })
        .collect()
}

/// Resolve structured, deduplicated requirements from a job description and optional BIO spans.
#[must_use]
pub fn resolve_requirements(job: &str, decoded: &[DecodedRequirement]) -> Vec<RequirementSpec> {
    let tindex = TextIndex::new(job);
    let chars: Vec<char> = job.chars().collect();
    let mut found: HashMap<String, RequirementSpec> = HashMap::new();
    let candidates = extract_items(job, &tindex);
    let structured = candidates
        .iter()
        .any(|item| matches!(item.section, Section::Required | Section::Preferred));

    for item in &candidates {
        if !item.quote.chars().any(char::is_alphabetic) {
            continue;
        }
        let spans = model_spans(job, &chars, &tindex, item, decoded);
        let shaped = requirement_shaped(&item.quote);
        if item.section == Section::Excluded && spans.is_empty() && !shaped {
            continue;
        }
        if spans.is_empty() {
            if item.section == Section::Other && !REQUIREMENT_START_RE.is_match(&item.quote) {
                continue;
            }
            if item.section == Section::Open
                && !(EXPLICIT_RE.is_match(&item.quote)
                    || minimum_years(&item.quote).is_some()
                    || (MANDATORY_RE.is_match(&item.quote) && PREFER_RE.is_match(&item.quote)))
                && (structured || !item.bullet || match_tech_skills(&item.quote).is_empty())
            {
                continue;
            }
            if item.section == Section::Excluded && !shaped {
                continue;
            }
        }
        for part in requirement_parts(job, &tindex, item, &spans) {
            let quote = &part.quote;
            let trimmed = quote.trim();
            if ADMIN_RE.is_match(quote)
                || BENEFIT_START_RE.is_match(trimmed)
                || STANDALONE_URL_RE.is_match(trimmed)
                || BARE_HEADING_RE.is_match(quote)
                || METADATA_RE.is_match(quote)
                || !quote.chars().any(char::is_alphabetic)
            {
                continue;
            }
            let mut best: Option<&DecodedRequirement> = None;
            let mut best_overlap = 0usize;
            for span in &spans {
                let sz = overlap(
                    span.char_start,
                    span.char_end,
                    part.char_start,
                    part.char_end,
                );
                if sz > best_overlap {
                    best = Some(span);
                    best_overlap = sz;
                }
            }
            let necessity = if PREFER_RE.is_match(quote) {
                Necessity::Preferred
            } else if MANDATORY_RE.is_match(quote) || item.section == Section::Required {
                Necessity::Required
            } else if item.section == Section::Preferred {
                Necessity::Preferred
            } else if let Some(b) = best {
                b.necessity
            } else {
                Necessity::Required
            };

            let lowered = quote.to_lowercase();
            let collapsed = WS_RUN_RE.replace_all(&lowered, " ");
            let key = TRAIL_PUNCT_RE.replace(&collapsed, "").into_owned();
            let should_insert = match found.get(&key) {
                None => true,
                Some(existing) => {
                    existing.necessity == Necessity::Preferred && necessity == Necessity::Required
                }
            };
            if should_insert {
                let mut seen_skills = HashMap::new();
                let mut sub_skills = Vec::new();
                for hit in match_tech_skills(quote) {
                    if let Some(&idx) = seen_skills.get(&hit.id) {
                        sub_skills[idx] = SkillRef {
                            id: hit.id,
                            label: hit.canonical,
                        };
                    } else {
                        seen_skills.insert(hit.id.clone(), sub_skills.len());
                        sub_skills.push(SkillRef {
                            id: hit.id,
                            label: hit.canonical,
                        });
                    }
                }
                found.insert(
                    key,
                    RequirementSpec {
                        req_id: String::new(),
                        quote: quote.clone(),
                        char_start: part.char_start,
                        char_end: part.char_end,
                        necessity,
                        sub_skills,
                    },
                );
            }
        }
    }

    let mut kept = drop_contained_requirements(found.into_values().collect());
    kept.sort_by_key(|r| r.char_start);
    for (idx, item) in kept.iter_mut().enumerate() {
        item.req_id = format!("r{}", idx + 1);
    }
    kept
}

/// Return char ranges for every line starting with a recognized JD section heading.
#[must_use]
pub fn heading_lines(job: &str) -> Vec<HeadingSpan> {
    let tindex = TextIndex::new(job);
    let mut spans = Vec::new();
    for m in LINE_RE.find_iter(job) {
        let raw_line = m.as_str();
        let line = raw_line.trim_start();
        if line.is_empty() {
            continue;
        }
        let line_byte_offset = m.start() + (raw_line.len() - line.len());
        let marker = BULLET_RE.find(line);
        let heading_start = marker.map_or(0, |mm| mm.end());
        let hits = collect_headings(line, heading_start);
        if hits.iter().any(|hit| hit.byte_index == heading_start) {
            spans.push(HeadingSpan {
                char_start: tindex.byte_to_char(line_byte_offset),
                char_end: tindex.byte_to_char(line_byte_offset + line.len()),
            });
        }
    }
    spans
}

/// Select the highest-priority JD tokens within `limit`, preserving line breaks across gaps.
#[must_use]
pub fn trim_job(job: &str, tokens: &[Token], limit: usize) -> Vec<Token> {
    if tokens.len() <= limit {
        return tokens.to_vec();
    }
    let tindex = TextIndex::new(job);
    let mut selected: BTreeSet<usize> = BTreeSet::new();
    let mut units: Vec<(usize, usize, u8)> = Vec::new();
    let resolved = resolve_requirements(job, &[]);

    for req in &resolved {
        let req_start_b = tindex.char_to_byte(req.char_start);
        let req_end_b = tindex.char_to_byte(req.char_end);
        let line_start_b = job[..req_start_b].rfind('\n').map_or(0, |i| i + 1);
        let line_end_b = job[req_end_b..]
            .find('\n')
            .map_or(job.len(), |rel| req_end_b + rel);
        units.push((
            tindex.byte_to_char(line_start_b),
            tindex.byte_to_char(line_end_b),
            if req.necessity == Necessity::Required {
                4
            } else {
                3
            },
        ));
    }

    let covered = |us: usize, ue: usize| -> bool {
        resolved
            .iter()
            .any(|req| overlap(req.char_start, req.char_end, us, ue) > 0)
    };

    for item in extract_items(job, &tindex) {
        if covered(item.char_start, item.char_end) {
            continue;
        }
        let priority = match item.section {
            Section::Required | Section::Preferred => 2,
            Section::Open | Section::Other => u8::from(requirement_shaped(&item.quote)),
            Section::Excluded => 0,
        };
        units.push((item.char_start, item.char_end, priority));
    }

    units.sort_by(|a, b| b.2.cmp(&a.2).then_with(|| a.0.cmp(&b.0)));

    let is_nl_token =
        |tok: &Token| -> bool { tindex.slice(job, tok.start, tok.end).contains(['\n', '\r']) };
    let newline_template = tokens.iter().find(|t| is_nl_token(t));

    // Count how many output tokens `selected` + `fresh` will produce including inserted gap newlines.
    let output_len_with = |selected: &BTreeSet<usize>, fresh: &[usize]| -> usize {
        if fresh.is_empty() {
            return selected.len();
        }
        let mut combined: Vec<usize> = selected
            .iter()
            .copied()
            .chain(fresh.iter().copied())
            .collect();
        combined.sort_unstable();
        combined.dedup();
        let mut gaps = 0usize;
        for pair in combined.windows(2) {
            if pair[1] > pair[0] + 1 {
                let has_gap_nl = tokens[pair[0] + 1..pair[1]].iter().any(&is_nl_token);
                if has_gap_nl || newline_template.is_some() {
                    gaps += 1;
                }
            }
        }
        combined.len() + gaps
    };

    for (start, end, _) in units {
        let fresh: Vec<usize> = tokens
            .iter()
            .enumerate()
            .filter(|&(i, tok)| tok.start < end && tok.end > start && !selected.contains(&i))
            .map(|(i, _)| i)
            .collect();
        if output_len_with(&selected, &fresh) > limit {
            continue;
        }
        selected.extend(fresh);
    }

    if selected.is_empty() {
        return tokens[..limit].to_vec();
    }

    let mut result = Vec::new();
    let mut previous_index: Option<usize> = None;
    for index in selected {
        if let Some(prev) = previous_index {
            if index > prev + 1 {
                if let Some(gap_nl) = tokens[prev + 1..index].iter().find(|t| is_nl_token(t)) {
                    result.push(gap_nl.clone());
                } else if let Some(tmpl) = newline_template {
                    let prev_tok = &tokens[prev];
                    result.push(Token {
                        id: tmpl.id,
                        start: prev_tok.end,
                        end: prev_tok.end,
                        synthetic_text: Some("\n".to_string()),
                    });
                }
            }
        }
        result.push(tokens[index].clone());
        previous_index = Some(index);
    }
    result
}

/// Return contiguous token indices covering `requirement`, or empty if partially outside context.
#[must_use]
pub fn membership_indexes(requirement: &RequirementSpec, tokens: &[Token]) -> Vec<usize> {
    let (start, end) = (requirement.char_start, requirement.char_end);
    let indexes: Vec<usize> = tokens
        .iter()
        .enumerate()
        .filter(|(_, tok)| tok.start < end && tok.end > start)
        .map(|(i, _)| i)
        .collect();
    if indexes.is_empty() {
        return Vec::new();
    }
    if tokens[indexes[0]].start > start || tokens[*indexes.last().unwrap()].end < end {
        return Vec::new();
    }
    let mut covered = tokens[indexes[0]].start;
    for &idx in &indexes {
        let tok = &tokens[idx];
        if tok.start > covered && tok.end > tok.start {
            return Vec::new();
        }
        covered = covered.max(tok.end);
    }
    if covered >= end {
        indexes
    } else {
        Vec::new()
    }
}
