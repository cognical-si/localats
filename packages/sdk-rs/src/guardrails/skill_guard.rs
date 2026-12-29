//! Deterministic skill-scope, explicit-denial, production-scope, and implied-skill work guardrails.

use std::borrow::Cow;
use std::collections::{HashMap, HashSet};
use std::sync::LazyLock;

use regex::Regex;

use crate::guardrails::tenure_guard::{minimum_years, split_or_duration_branches};
use crate::structure::tech_skills::{
    expand_implied_skills_filtered, match_tech_skills_for_guardrails, TechSkillMatch,
};
use crate::structure::timeline::{
    classify_inline_section_prefix, classify_section_heading, has_genuine_role_title,
    is_skills_section_role_override, SectionCategory,
};
use crate::text::{is_unicode_word, TextIndex};
use crate::types::{EvidenceSource, EvidenceSpan, SubSkillStatus};

static SKILLS_HEADER_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)^(?:(?:technical|core|professional|key) )?(?:skills|competencies|technologies|tools|tech stack)(?:\s*:\s*(.*))?$").unwrap()
});
static END_SKILLS_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)^(?:experience|work experience|professional experience|education|employment|projects|summary|certifications|awards|languages|interests)\s*:?$").unwrap()
});
static WORK_SECTION_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)^(?:(?:professional|work|career|employment|relevant)\s+)?(?:experience|employment|work history|career history)$").unwrap()
});
static PROJECT_SECTION_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?i)^projects?$").unwrap());
static EDUCATION_SECTION_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?i)^(?:education|academic background)$").unwrap());
static SUMMARY_SECTION_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)^(?:(?:professional\s+)?summary|profile|objective|about(?:\s+me)?)$").unwrap()
});
static DATE_RANGE_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)\b(?:19|20)[0-9]{2}(?:[./-][0-9]{1,2}){0,2}\s*(?:[-–—−]|\bto\b)\s*(?:(?:(?:jan|feb|mar|apr|may|jun|jul|aug|sep|sept|oct|nov|dec)[a-z.]*\s+)?(?:19|20)[0-9]{2}(?:[./-][0-9]{1,2}){0,2}|[0-9]{1,2}[./-](?:19|20)[0-9]{2}|present|current|ongoing|now)\b|(?:present|ongoing)\b").unwrap()
});
static ROLE_DATE_RANGE_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)\b(?:19|20)[0-9]{2}(?:[./-][0-9]{1,2}){0,2}\s*(?:[-–—−]|\bto\b)\s*(?:(?:(?:jan|feb|mar|apr|may|jun|jul|aug|sep|sept|oct|nov|dec)[a-z.]*\s+)?(?:19|20)[0-9]{2}(?:[./-][0-9]{1,2}){0,2}|[0-9]{1,2}[./-](?:19|20)[0-9]{2}|present|current|ongoing|now)\b").unwrap()
});
static ROLE_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)\b(?:engineer|developer|manager|designer|analyst|consultant|trainee|lead|tester|specialist|instructor|professor|researcher|founder|director|officer|cto|staff|intern|associate|technician|architect)\b").unwrap()
});
static WORK_VERB_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)\b(?:built|build|building|maintained|maintain|operated|operate|deployed|deploy|managed|manage|led|lead|implemented|implement|shipped|ship|migrated|migrate|administered|administer|wrote|write|created|create|designed|design|engineered|architected|automated|automate|supported|support|ran|run|owned|own|hosted|host|delivered|deliver|configured|configure|integrated|integrate|optimized|optimize|reduced|reduce|improved|improve|scaled|scale|launched|launch|coded|code|programmed|program|developed|develop|tested|test|analyzed|analyze|consulted|consult|coordinated|coordinate|researched|research|taught|teach|used|use|using|debugged|debug|troubleshot|troubleshoot|monitored|monitor|benchmarked|benchmark|profiled|profile|refactored|refactor|provisioned|provision|orchestrated|orchestrate|containerized|containerize|authored|author|utilized|utilize|practiced|practice|installed|install|upgraded|upgrade|patched|patch|tuned|tune|secured|secure|audited|audit|evaluated|evaluate|published|publish|released|release)\b").unwrap()
});
static SANDBOX_CUE_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)\b(?:bootcamp|course(?:work)?|tutorial|class\s+project|capstone|practice\s+(?:project|exercise|run|session|cluster|environment)|sandbox|(?:staging|dev(?:elopment)?|local|qa|test(?:ing)?|sandbox)[\s\-\u{2010}-\u{2013}\u{2212}]only\b|(?:(?:unit|integration|qa|automated)\s+)?tests?\s+only\b|locally\s+only\b|(?:only|exclusively)\s+locally\b|(?:only|exclusively)\s+(?:for|in)\s+(?:a\s+|an\s+|the\s+)?(?:staging|dev(?:elopment)?|qa|(?:(?:unit|integration|qa|automated)\s+)?tests?(?:ing)?|sandbox|local|non[\s\-\u{2010}-\u{2013}\u{2212}]?prod(?:uction)?|pre[\s\-\u{2010}-\u{2013}\u{2212}]?prod(?:uction)?|uat|lab|course|class|school|bootcamp|tutorial|prototype)|qa\s+environment|hackathon|exercise|exercises|currently\s+learning|learning\s+the\s+basics|(?:self|online|classroom|internal|bootcamp)\s+training|(?:training|practice)\s+exercise|(?:home|school|class|university)\s+lab|lab\s+(?:assignment|exercise)|studying|study|school|university\s+project|personal\s+project|prototype|proof\s+of\s+concept|poc|shadow(?:ed|ing)?|assisted\s+(?:a|with\s+a|in\s+a)\s+(?:class|course|bootcamp|student|research)\s+project|workshop|(?:side|personal|class|school)\s+experiment(?:s)?|experimental\s+(?:setup|only|project)|academic|student)\b").unwrap()
});
static PAID_OR_EMPLOYMENT_REQ_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)\b(?:paid|salaried|professional|commercial|full[\s-]?time|employment|work\s+experience)\b").unwrap()
});
static NON_WORK_ROLE_CUE_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)\b(?:volunteer(?:ing)?|unpaid|community\s+service|extracurricular(?:s)?|career\s+break|sabbatical)\b").unwrap()
});
static PRODUCTION_CUE_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)\b(?:production|prod\b|customers?|customer-facing|live\s+(?:service|system|traffic|billing)|revenue|enterprise)\b").unwrap()
});
static SKILLS_COLON_PREFIX_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?i)^(?:skills?|tools?|technologies?)\s*:").unwrap());
static AT_WORD_RE: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"(?i)\bat\b").unwrap());
static COMMA_AND_SPLIT_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?i),|\b(?:and|while|but)\b").unwrap());
static NON_PROD_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)\b(?:non[\s\-\u{2010}-\u{2013}\u{2212}]?prod(?:uction)?|pre[\s\-\u{2010}-\u{2013}\u{2212}]?prod(?:uction)?)\b").unwrap()
});
static MIXED_SCOPE_SPLIT_CUE_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)\b(?:only\s+for\s+tests?|for\s+tests?|for\s+testing|unit\s+tests?|integration\s+tests?|testing|qa\b|dev(?:elopment)?\s+only|local(?:ly)?)\b").unwrap()
});
static NEW_VERB_CLAUSE_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(&format!(
        r"(?i)^(?:(?:and|then)\s+)?(?:(?:i|we)\s+(?:(?:have|had|am|are|was|were|will|would|can|do|did|been|also|now|then|today|recently|already|still|often|always|just|currently|directly|personally|actively|[a-z]+ly)\s+){{0,4}}|(?:(?:my|our|a|an|the|one|his|her|their)\s+)?(?:colleagues?|coworkers?|co[\s-]?workers?|teammates?|peers?|managers?|supervisors?|vendors?|contractors?|consultants?|partners?|clients?|another\s+team|other\s+team|their\s+team)\s+(?:(?:has|have|had|did|does|do|was|were|is|are|will|would|could|should|can|may|might|been|also|already|now|then|today|recently|just|still|often|always|directly|previously|actively|[a-z]+ly)\s+){{0,4}})?(?:{ACTION_VERB_FORMS_PAT})\b"
    ))
    .unwrap()
});
static NEGATION_BEFORE_YET_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)\b(?:not|never|no|nor|neither|cannot|can['’]t|haven['’]t|hasn['’]t|hadn['’]t|don['’]t|doesn['’]t|didn['’]t|won['’]t|wouldn['’]t|shouldn['’]t|couldn['’]t)\s+(?:as\s+)?$").unwrap()
});
static VERB_SERIES_TAIL_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)^(?:\s*,?\s*(?:(?:or|and|nor)\s+)?(?:ran|run|deployed|deploy|used|use|built|build|operated|operate|managed|manage|shipped|ship|wrote|write|written|maintained|maintain|configured|configure|owned|own|hosted|host|supported|support|developed|develop|implemented|implement|engineered|engineer|architected|architect|coded|code|programmed|program|touched|touch|administered|administer|tested|test|migrated|migrate|created|create|designed|design|automated|automate|delivered|deliver|integrated|integrate|optimized|optimize|reduced|reduce|improved|improve|scaled|scale|launched|launch|analyzed|analyze|consulted|consult|coordinated|coordinate|researched|research|taught|teach|led|lead|debugged|debug|troubleshot|troubleshoot|monitored|monitor|benchmarked|benchmark|profiled|profile|refactored|refactor|provisioned|provision|orchestrated|orchestrate|containerized|containerize|authored|author|utilized|utilize|practiced|practice|installed|install|upgraded|upgrade|patched|patch|tuned|tune|secured|secure|audited|audit|evaluated|evaluate|published|publish|released|release))*\s*$").unwrap()
});
static CONTRASTIVE_EXCLUSION_START_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)(?:,\s*|\(\s*|\s+)(?:(?:and\s+)?not|rather\s+than|instead\s+of)\s+").unwrap()
});
static CONTRASTIVE_ITEM_TOKEN_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)^([A-Za-z0-9_.+#-]+(?:\s+[0-9]+(?:\.[0-9]+)*\+?)?)").unwrap()
});
static CONTRASTIVE_LIST_SEP_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)^(?:\s*,\s*(?:(?:or|nor|and)\s+)?|\s+(?:or|nor|and)\s+|\s*/\s*)").unwrap()
});
static SUBJECT_APPOSITIVE_TAIL_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i),\s*(?:not\s+(?:me|us|myself|ourselves|i)|rather\s+than\s+(?:me|us)|instead\s+of\s+(?:me|us)|alone|only|exclusively|solely)\s*$").unwrap()
});
static AUX_BEFORE_NOT_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)\b(?:do|does|did|have|has|had|is|are|was|were|will|would|could|should|can|may|might|must)\s+$").unwrap()
});
static DEV_ENV_CUE_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)\b(?:(?:dev(?:elopment)?|test(?:ing)?|qa|local|staging|uat|sandbox)\s+(?:environment|cluster|server|instance|setup|tier|pipeline)|local\s+(?:dev(?:elopment)?|test(?:s|ing)?)\b|(?:in|to|on)\s+(?:a\s+|an\s+|the\s+)?(?:staging|uat|dev|local|qa)\b|in\s+development(?:\s*[,.;]|\s+(?:only|not|never)\b|$)|locally(?:\s+only)?\b|(?:only|exclusively)\s+locally\b|(?:unit|integration|qa|smoke|regression|e2e|end[\s-]to[\s-]end|automated)\s+test(?:s|ing)?\b)").unwrap()
});
static LEADING_OR_GAP_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?i)^\s*(?:,\s*)?\bor\b").unwrap());
static CLAUSE_BREAK_TOKEN_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)[.!?]|;|\b(?:but|however|yet)\b|\bwhile\s+(?:maintaining|building|running|operating|managing|developing|deploying|supporting|working|using|writing|leading|designing|engineering)\b").unwrap()
});
static BARE_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)^(?:(?:must have |(?:experience|proficiency|knowledge|familiarity) (?:with|in|of) ))?([^\W\d_][\w.+#-]*(?: [\w.+#-]+){0,2})[.!]?$").unwrap()
});
static PRODUCTION_REQUIREMENT_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?i)\b(?:production|commercial)\b").unwrap());
static OR_MORE_PHRASE_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(
        r"(?i)\b(?:\d+(?:\.\d+)?|[a-z]+(?:-[a-z]+)?)\s+or\s+more\s+(?:years?|yrs?|months?)\b",
    )
    .unwrap()
});
static CONJUNCT_GAP_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)\band\b|;|\+|\b(?:with|using|on|via|over|against|within|across)\b|\beither\b")
        .unwrap()
});
static ALTERNATIVE_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?i)\b(?:or|either|such as|one of|e\.g\.)\b").unwrap());
static DISJUNCT_GAP_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?i)\b(?:or|either)\b|/").unwrap());
static ALT_PREFIX_CUE_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?i)\b(?:either|such as|one of|e\.g\.)\b").unwrap());
static TRAILING_PROD_DENIAL_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)(?:,\s*|\s+)(?:never|not)\s+(?:(?:once|even|actually|really|ever|directly|personally|formally|professionally|commercially)\s+){0,2}(?:(?:used|deployed|run|ran|shipped|operated|maintained|worked|written|wrote|built)\s+(?:(?:it|them|this|that)\s+)?(?:in|to|for)\s+|in\s+)?(?:production|prod\b)")
        .unwrap()
});
static RESCUE_BLOCKING_SCOPE_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)\b(?:certified|certification|certificate|clearance|secret|ts/sci|degree|bachelor|master|mba|phd|doctorate|diploma|licen[cs]ed?|lead|leads|leading|principal|staff|senior|head\s+of|architect|ownership|owns?|own\s+the)\b").unwrap()
});
static PRODUCTION_BLOCKING_SCOPE_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)\b(?:certified|certification|certificate|clearance|secret|ts/sci|degree|bachelor|master|mba|phd|doctorate|diploma|licen[cs]ed?|lead|leads|leading|principal|staff|senior|head\s+of|architect(?:ing|ed)?|independently)\b").unwrap()
});
static STAGING_CUE_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)\b(?:staging|non[\s\-\u{2010}-\u{2013}\u{2212}]?prod(?:uction)?|pre[\s\-\u{2010}-\u{2013}\u{2212}]?prod(?:uction)?|uat)\b")
        .unwrap()
});
const ACTION_VERB_FORMS_PAT: &str = r"built|build(?:s|ing)?|deploy(?:ed|s|ing)?|ran|run(?:s|ning)?|us(?:ed|es|e|ing)|wrote|writ(?:e|es|ten|ing)|manag(?:ed|es|e|ing)|handl(?:ed|es|e|ing)|own(?:ed|s|ing)?|host(?:ed|s|ing)?|operat(?:ed|es|e|ing)|maintain(?:ed|s|ing)?|develop(?:ed|s|ing)?|implement(?:ed|s|ing)?|creat(?:ed|es|e|ing)|configur(?:ed|es|e|ing)|ship(?:ped|s|ping)?|engineer(?:ed|s|ing)?|architect(?:ed|s|ing)?|support(?:ed|s|ing)?|test(?:ed|s|ing)?|migrat(?:ed|es|e|ing)|design(?:ed|s|ing)?|launch(?:ed|es|ing)?|automat(?:ed|es|e|ing)|integrat(?:ed|es|e|ing)|optimiz(?:ed|es|e|ing)|scal(?:ed|es|e|ing)|deliver(?:ed|s|ing)?|refactor(?:ed|s|ing)?|provision(?:ed|s|ing)?|orchestrat(?:ed|es|e|ing)|containeriz(?:ed|es|e|ing)|monitor(?:ed|s|ing)?|debug(?:ged|s|ging)?|analyz(?:ed|es|e|ing)|author(?:ed|s|ing)?|utiliz(?:ed|es|e|ing)|install(?:ed|s|ing)?|upgrad(?:ed|es|e|ing)|patch(?:ed|es|ing)?|tun(?:ed|es|e|ing)|secur(?:ed|es|e|ing)|audit(?:ed|s|ing)?|evaluat(?:ed|es|e|ing)|publish(?:ed|es|ing)?|releas(?:ed|es|e|ing)|cod(?:ed|es|e|ing)|program(?:med|s|ming)?|administer(?:ed|s|ing)?|led|lead(?:s|ing)?|work(?:ed|s|ing)|reduc(?:ed|es|e|ing)|improv(?:ed|es|e|ing)|consult(?:ed|s|ing)?|coordinat(?:ed|es|e|ing)|research(?:ed|es|ing)?|taught|teach(?:es|ing)?|troubleshot|troubleshoot(?:s|ing)?|benchmark(?:ed|s|ing)?|profil(?:ed|es|e|ing)|practic(?:ed|es|e|ing)|participat(?:e|es|ed|ing)\s+(?:in|with)|contribut(?:e|es|ed|ing)\s+to|assist(?:s|ed|ing)?\s+(?:in|with)|engag(?:e|es|ed|ing)\s+(?:in|with)|help(?:s|ed|ing)?(?:\s+(?:to|in|with))?";
static THIRD_PARTY_ACTOR_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(&format!(
        r"(?i)\b(?:another\s+team|other\s+team|their\s+team|handled\s+by|managed\s+by\s+(?:the\s+)?(?:platform|infra|infrastructure|ops|devops|mlops|sre|security|another)\s+team|worked\s+alongside\s+(?:the\s+)?(?:[a-z]+\s+){{0,2}}team|collaborated\s+with\s+(?:the\s+)?(?:[a-z]+\s+){{0,2}}team\s+(?:that|who|which)|(?:the\s+)?(?:platform|infra|infrastructure|ops|devops|mlops|sre|security|data|cloud|backend|frontend|mobile|qa|release)\s+team(?:(?:,\s*|\s*\(\s*|\s*[—–-]\s*)(?:not\s+(?:me|us|myself|ourselves|i)|rather\s+than\s+(?:me|us)|instead\s+of\s+(?:me|us)|alone|only|exclusively|solely)(?:\s*,|\s*\)|\s*[—–-]))?\s+(?:(?:that|who|which)\s+)?(?:(?:has|have|had|did|does|do|was|were|is|are|will|would|could|should|can|may|might|been|alone|only|solely|exclusively|independently|personally|directly|primarily|mainly|mostly|largely|entirely|completely|also|already|now|then|today|recently|just|still|often|always|never|[a-z]+ly)\s+){{0,4}}(?:responsible\s+for\s+)?(?:{ACTION_VERB_FORMS_PAT})|handed\s+(?:off\s+)?to\s+(?:the\s+)?(?:[a-z]+\s+){{0,2}}team|exclusively\s+(?:handled|managed|owned|run)\s+by|(?:(?:my|our|his|her|their|another|other)\s+(?:(?:external|third[\s-]?party|outside|contracted|outsourced)\s+)?(?:boss(?:es)?|director(?:s)?|tech\s+lead|team\s+lead|lead(?:s)?|mentor(?:s)?|architect(?:s)?|engineer(?:s)?|developer(?:s)?|vp(?:s)?|cto|ciso)|(?:(?:my|our|a|an|the|one|his|her|their)\s+)?(?:(?:external|third[\s-]?party|outside|contracted|outsourced)\s+)?(?:colleagues?|coworkers?|co[\s-]?workers?|teammates?|peers?|managers?|supervisors?|boss(?:es)?|directors?|vendors?|contractors?|consultants?|partners?|clients?))(?:(?:,\s*|\s*\(\s*|\s*[—–-]\s*)(?:not\s+(?:me|us|myself|ourselves|i)|rather\s+than\s+(?:me|us)|instead\s+of\s+(?:me|us)|alone|only|exclusively|solely)(?:\s*,|\s*\)|\s*[—–-]))?\s+(?:(?:who|that)\s+)?(?:(?:has|have|had|did|does|do|was|were|is|are|will|would|could|should|can|may|might|been|alone|only|himself|herself|themselves|solely|exclusively|independently|personally|directly|primarily|mainly|mostly|largely|entirely|completely|[a-z]+ly|also|already|now|then|today|recently|just|still|often|always|never)\s+){{0,4}}(?:(?:the\s+(?:only|sole)\s+(?:one|person|member|engineer|developer|team)\s+(?:who|that)\s+)?|(?:responsible\s+for\s+)?)(?:{ACTION_VERB_FORMS_PAT})|(?:by\s+(?:my|our|a|an|the)\s+(?:(?:external|third[\s-]?party|outside)\s+)?(?:colleague|coworker|co[\s-]?worker|teammate|boss|manager|director|vendor|contractor)))\b"
    ))
    .unwrap()
});
static FIRST_PERSON_ROLE_BEFORE_ACTOR_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)(?:\b(?:i|we)\s+(?:am|was|were|are|have\s+been|had\s+been|worked\s+as|served\s+as|acted\s+as)|(?:^|[,;.]\s*|\band\s+)as)\s+(?:a\s+|an\s+|the\s+)?$").unwrap()
});
static PREP_BEFORE_ACTOR_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)\b(?:for|with|to|from|on|of|about|regarding|supporting|serving|assisting|helping)\s+(?:a\s+|an\s+|the\s+|our\s+|my\s+)?$").unwrap()
});
static UNCOMMAD_FRESH_SUBJECT_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(&format!(
        r"(?i)\s+\b(?:and|while|whereas)\s+((?:(?:i|we)\s+(?:(?:have|had|am|are|was|were|will|would|can|do|did|been|also|now|then|today|recently|already|still|often|always|just|currently|directly|personally|actively|[a-z]+ly)\s+){{0,4}}(?:{ACTION_VERB_FORMS_PAT})\b|(?:(?:my|our|a|an|the|one|his|her|their|another|other)\s+)(?:(?:external|third[\s-]?party|outside|contracted|outsourced)\s+)?(?:colleagues?|coworkers?|co[\s-]?workers?|teammates?|peers?|managers?|supervisors?|boss(?:es)?|directors?|leads?|tech\s+lead|team\s+lead|mentors?|vendors?|contractors?|consultants?|partners?|clients?|team|platform\s+team|infra(?:structure)?\s+team|ops\s+team|devops\s+team|security\s+team)\b))"
    ))
    .unwrap()
});

static LEADING_THIRD_PARTY_SUBJECT_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)^\s*(?:[-*•▪◦‣]\s*)?(?:(?:while|whereas|though|although|even\s+though)\s+)?(?:(?:my|our|his|her|their|another|other)\s+(?:(?:former|previous|current|senior|junior|lead|principal|staff|external|third[\s-]?party|outside|contracted|outsourced|direct|immediate|hiring|reporting)\s+){0,2}(?:boss(?:es)?|manager(?:s)?|supervisor(?:s)?|director(?:s)?|vp(?:s)?|vice\s+president|cto|ciso|cio|ceo|lead(?:s)?|tech\s+lead|team\s+lead|mentor(?:s)?|architect(?:s)?|engineer(?:s)?|developer(?:s)?|analyst(?:s)?|specialist(?:s)?|officer(?:s)?|colleague(?:s)?|coworker(?:s)?|co[\s-]?worker(?:s)?|teammate(?:s)?|team\s+member(?:s)?|peer(?:s)?|partner(?:s)?|vendor(?:s)?|contractor(?:s)?|consultant(?:s)?|client(?:s)?|customer(?:s)?|subordinate(?:s)?|report(?:s)?|intern(?:s)?|team(?:s)?|department|group)|(?:a|an|the|one|some|several|many)\s+(?:(?:external|third[\s-]?party|outside|contracted|outsourced)\s+)?(?:colleague(?:s)?|coworker(?:s)?|co[\s-]?worker(?:s)?|teammate(?:s)?|team\s+member(?:s)?|peer(?:s)?|manager(?:s)?|supervisor(?:s)?|boss(?:es)?|director(?:s)?|vendor(?:s)?|contractor(?:s)?|consultant(?:s)?|partner(?:s)?|client(?:s)?|customer(?:s)?)|(?:the\s+)?(?:platform|infra(?:structure)?|ops|devops|mlops|sre|security|infosec|cybersecurity|data|cloud|backend|frontend|mobile|qa|release|network|systems|support|it|product|analytics|research|compliance|legal)\s+team)\b").unwrap()
});
static COORDINATED_FIRST_PERSON_SUBJECT_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)^\s*(?:[-*•▪◦‣]\s*)?(?:(?:while|whereas|though|although)\s+)?[^.;,!?]{1,60}\band\s+(?:i|we)\b").unwrap()
});
static PASSIVE_THIRD_PARTY_DELEGATION_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)\b(?:handled|managed|owned|run|ran|built|deployed|maintained|operated|developed|written|implemented|administered|configured|held|possessed|earned|obtained|completed|performed|executed|done|led|driven|created|designed|supported)\s+(?:(?:exclusively|solely|entirely|only|primarily|mainly|directly)\s+)?by\s+(?:my|our|a|an|the|another|other|their|his|her)\s+(?:(?:external|third[\s-]?party|outside|contracted|outsourced)\s+)?(?:colleagues?|coworkers?|co[\s-]?workers?|teammates?|peers?|managers?|supervisors?|boss(?:es)?|directors?|leads?|mentors?|vendors?|contractors?|consultants?|partners?|clients?|team|department|group|[a-z]+\s+team)\b|\b(?:colleague|coworker|co[\s-]?worker|teammate|peer|manager|supervisor|boss|director|vendor|contractor|consultant|partner|client)['’]s\b").unwrap()
});

/// Returns `true` when `text` attributes work or possession to a third party (`"My manager
/// participated in deploying Python"`, `"My manager (not me) holds CISSP"`, `"My manager knows
/// Fortran"`, `"My manager has a valid passport"`, `"handled by the platform team"`), while
/// honoring first-person identity (`"I was a contractor working with Python"`), joint first-person
/// subjects (`"My manager and I deployed Python"`), and purpose/object clauses (`"I deployed
/// Python in production for client work"`).
pub(crate) fn has_third_party_actor(text: &str) -> bool {
    if LEADING_THIRD_PARTY_SUBJECT_RE.is_match(text)
        && !COORDINATED_FIRST_PERSON_SUBJECT_RE.is_match(text)
    {
        return true;
    }
    if PASSIVE_THIRD_PARTY_DELEGATION_RE.is_match(text) {
        return true;
    }
    for m in THIRD_PARTY_ACTOR_RE.find_iter(text) {
        let before = &text[..m.start()];
        let matched_lower = m.as_str().to_ascii_lowercase();
        let is_explicit_delegation = matched_lower.starts_with("another team")
            || matched_lower.starts_with("other team")
            || matched_lower.starts_with("their team")
            || matched_lower.starts_with("handled by")
            || matched_lower.starts_with("managed by")
            || matched_lower.starts_with("worked alongside")
            || matched_lower.starts_with("collaborated with")
            || matched_lower.starts_with("handed ")
            || matched_lower.starts_with("exclusively ")
            || matched_lower.starts_with("by ");
        if !is_explicit_delegation {
            if FIRST_PERSON_ROLE_BEFORE_ACTOR_RE.is_match(before) {
                continue;
            }
            if PREP_BEFORE_ACTOR_RE.is_match(before) {
                continue;
            }
        }
        return true;
    }
    false
}
static PROD_SCOPED_DENIAL_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)\b(?:no|not|never|zero|without)\s+(?:direct\s+|prior\s+|hands[\s-]?on\s+)?(?:production|commercial|enterprise)\b").unwrap()
});
static PURE_WORD_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"[a-z0-9]+(?:-[a-z0-9]+)*").unwrap());
static BEFORE_CUE_SEP_RE: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"^[\s:–—−(-]*$").unwrap());

// Denial cue component regexes (100% linear-time without lookarounds)
static NO_PREFIX_RE: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"(?i)\bno\s+").unwrap());
static NO_SUFFIX_1_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)^(?:(?:production|commercial|professional|enterprise|hands[\s-]?on|industry|practical|working)\s+)?(?:[A-Za-z0-9_.+#-]+\s+){0,4}(?:experience|background|exposure|knowledge|skills?|proficiency|familiarity|history|track\s+record|involvement|record)\b").unwrap()
});
static NO_SUFFIX_2_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)^(?:production|commercial|professional|enterprise|hands[\s-]?on|industry|practical|working)\b").unwrap()
});
static NO_PROD_INCIDENT_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)^(?:production|commercial|professional|enterprise|hands[\s-]?on|industry|practical|working)\s+(?:outages?|incidents?|downtime|bugs?|defects?|errors?|failures?|issues?|breaches?|regressions?|delays?|escalations?|tickets?|crashes?|leaks?|vulnerabilities|losses?|disruptions?|interruptions?|rollbacks?|hotfixes?|alerts?|pages?|sev[0-9])\b").unwrap()
});
static WITHOUT_PREFIX_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?i)\bwithout\s+").unwrap());
static LACK_PREFIX_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?i)\blacks?\s+(?:any\s+)?").unwrap());
static WITHOUT_SUFFIX_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)^(?:experience\b|(?:[A-Za-z0-9_.+#-]+\s+){0,3}(?:experience|background|exposure|knowledge|history|track\s+record|involvement)\b)").unwrap()
});
const DENIAL_ADVERB_PAT: &str = r"(?:(?:(?:as\s+)?yet|once|even|remotely|simply|merely|solely|strictly|actually|really|ever|directly|personally|formally|officially|professionally|commercially|actively|previously|independently|truly)\s+){0,3}";
const DENIAL_PARTICIPLE_PAT: &str = r"(?:(?:been\s+)?(?:(?:actively|directly|personally|formally|previously)\s+)?(?:involved\s+(?:in|with)|responsible\s+for|tasked\s+with|assigned\s+to|part\s+of|exposed\s+to)|participat(?:ed|ing)\s+(?:in|with)|contribut(?:ed|ing)\s+to|assist(?:ed|ing)\s+(?:in|with)|engag(?:ed|ing)\s+(?:in|with)|help(?:ed|ing)(?:\s+(?:to|in|with))?|used|worked(?:\s+(?:with|in|on))?|deployed|written|wrote|touched|shipped|built|programmed|coded|developed|implemented|engineered|architected|operated|maintained|managed|administered|configured|supported|ran|run|owned|hosted|tested|migrated|created|designed|automated|delivered|integrated|optimized|reduced|improved|scaled|launched|analyzed|consulted|coordinated|researched|taught|led|debugged|troubleshot|monitored|benchmarked|profiled|refactored|provisioned|orchestrated|containerized|authored|utilized|practiced|installed|upgraded|patched|tuned|secured|audited|evaluated|published|released|done(?:\s+any)?|had(?:\s+any)?|held|gained(?:\s+any)?|acquired(?:\s+any)?|obtained(?:\s+any)?|performed(?:\s+any)?|completed(?:\s+any)?)";
const DENIAL_BASE_PAT: &str = r"(?:(?:been\s+)?(?:(?:actively|directly|personally|formally|previously)\s+)?(?:involved\s+(?:in|with)|responsible\s+for|tasked\s+with|assigned\s+to|part\s+of|exposed\s+to)|participat(?:e|ed|ing)\s+(?:in|with)|contribut(?:e|ed|ing)\s+to|assist(?:ed|ing)?\s+(?:in|with)|engag(?:e|ed|ing)\s+(?:in|with)|help(?:ed|ing)?(?:\s+(?:to|in|with))?|used?|work(?:ed)?(?:\s+(?:with|in|on))?|deploy(?:ed)?|written|wrote|write|touch(?:ed)?|ship(?:ped)?|built|build|program(?:med)?|cod(?:ed|e)|develop(?:ed)?|implement(?:ed)?|engineer(?:ed)?|architect(?:ed)?|operat(?:ed|e)|maintain(?:ed)?|manag(?:ed|e)|administer(?:ed)?|configur(?:ed|e)|support(?:ed)?|run|ran|own(?:ed)?|host(?:ed)?|test(?:ed)?|migrat(?:ed|e)|creat(?:ed|e)|design(?:ed)?|automat(?:ed|e)|deliver(?:ed)?|integrat(?:ed|e)|optimiz(?:ed|e)|reduc(?:ed|e)|improv(?:ed|e)|scal(?:ed|e)|launch(?:ed)?|analyz(?:ed|e)|consult(?:ed)?|coordinat(?:ed|e)|research(?:ed)?|taught|teach|led|lead|debug(?:ged)?|troubleshoot|troubleshot|monitor(?:ed)?|benchmark(?:ed)?|profil(?:ed|e)|refactor(?:ed)?|provision(?:ed)?|orchestrat(?:ed|e)|containeriz(?:ed|e)|author(?:ed)?|utiliz(?:ed|e)|practic(?:ed|e)|install(?:ed)?|upgrad(?:ed|e)|patch(?:ed)?|tun(?:ed|e)|secur(?:ed|e)|audit(?:ed)?|evaluat(?:ed|e)|publish(?:ed)?|releas(?:ed|e)|do(?:ne)?(?:\s+any)?|have(?:\s+any)?|had(?:\s+any)?|hold|held|gain(?:ed)?(?:\s+any)?|acquir(?:ed|e)(?:\s+any)?|obtain(?:ed)?(?:\s+any)?|perform(?:ed)?(?:\s+any)?|complet(?:ed|e)(?:\s+any)?|experienced|proficient|familiar|skilled|comfortable)";
static NOTHING_TO_DO_DENIAL_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)\b(?:(?:(?:have|has|had|want(?:s|ed)?)\s+)?nothing\s+to\s+do\s+with|(?:(?:play(?:ed|s|ing)?|ha(?:d|ve|s)|took|tak(?:e|es|ing)|held|hold(?:s|ing)?)\s+)?no\s+(?:(?:direct|active|personal|hands[\s-]?on)\s+)?(?:part|role|hand|say|stake|share|involvement|responsibility|participation|contribution)(?:\s+(?:whatsoever|at\s+all|what\s+so\s+ever))?\s+(?:in|with|on|for|over|regarding|toward(?:s)?)\b|(?:has|have|had|am|is|are|was|were)\s+(?:still\s+)?yet\s+to|unfamiliar\s+with|inexperienced\s+(?:with|in)|untrained\s+(?:in|with|on)|uncertified\s+(?:in|on)|(?:am|was|were|been)\s+unable\s+to|failed\s+to|declined\s+to|refused\s+to|opted\s+out\s+of|abstained\s+from|avoided\s+(?:using|working|deploying|touching)?|stayed\s+away\s+from)\b").unwrap()
});
static GENERAL_VERBAL_DENIAL_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(&format!(
        r"(?i)\b(?:(?:do|does|did|have|has|had|will|would|could|should|can|['’]ve)\s+not|(?:don|doesn|didn|haven|hasn|hadn|won|wouldn|couldn|shouldn|can)['’]t|cannot|never|(?:i|we)\s+(?:am|was|were|are)\s+not|(?:i['’]m|we['’]re)\s+not|(?:i|we)\s+(?:wasn|weren|aren)['’]t)\s+{DENIAL_ADVERB_PAT}([a-z]+)\b"
    ))
    .unwrap()
});
static NON_DENIAL_NEGATED_WORD_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)^(?:only|just|merely|solely|simply|exclusively|limited|restricted|confined|bound|fail(?:s|ed|ing)?|break(?:s|ing)?|broke(?:n)?|crash(?:es|ed|ing)?|drop(?:s|ped|ping)?|los(?:e|es|t|ing)|miss(?:es|ed|ing)?|suffer(?:s|ed|ing)?|caus(?:e|es|ed|ing)|incur(?:s|red|ring)?|exceed(?:s|ed|ing)?|regress(?:es|ed|ing)?|leak(?:s|ed|ing)?|stall(?:s|ed|ing)?|hang(?:s|ing)?|hung|timeout|requir(?:e|es|ed|ing)|need(?:s|ed|ing)?|depend(?:s|ed|ing)?|rel(?:y|ies|ied|ying)|stop(?:s|ped|ping)?|ceas(?:e|es|ed|ing)|hesitat(?:e|es|ed|ing)|prevent(?:s|ed|ing)?|hinder(?:s|ed|ing)?|slow(?:s|ed|ing)?|delay(?:s|ed|ing)?|degrad(?:e|es|ed|ing)|hurt(?:s|ing)?|harm(?:s|ed|ing)?|forget(?:s|ting)?|forgot(?:ten)?|remov(?:e|es|ed|ing)|delet(?:e|es|ed|ing)|replac(?:e|es|ed|ing)|deprecat(?:e|es|ed|ing)|retir(?:e|es|ed|ing)|abandon(?:s|ed|ing)?|leav(?:e|es|ing)|left|quit(?:s|ting)?|avoid(?:s|ed|ing)?|skip(?:s|ped|ping)?|reject(?:s|ed|ing)?|disabl(?:e|es|ed|ing)|uninstall(?:s|ed|ing)?|ban(?:s|ned|ning)?|forbid(?:s|ding)?|forbade|prohibit(?:s|ed|ing)?|omit(?:s|ted|ting)?|exclud(?:e|es|ed|ing)|wait(?:s|ed|ing)?|block(?:s|ed|ing)?)$").unwrap()
});
static NEG_BEFORE_INDIRECT_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?i)\b(?:not|never|n['’]t)\s+(?:[a-z]+\s+){0,2}$").unwrap());

// H-R13-1: Accept both present-tense/base and past-participle forms after `never`
// (`"I never use Python"`, `"I never deploy Python"`, `"I never hosted Python"`, `"I never used Python"`).
static NEVER_DENIAL_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(&format!(
        r"(?i)\bnever\s+{DENIAL_ADVERB_PAT}(?:{DENIAL_PARTICIPLE_PAT}|{DENIAL_BASE_PAT})s?\b"
    ))
    .unwrap()
});
static HAVE_NOT_DENIAL_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(&format!(
        r"(?i)\b(?:(?:have|has|had|'ve|’ve)\s+not\s+{DENIAL_ADVERB_PAT}{DENIAL_PARTICIPLE_PAT}|(?:do|does|did)\s+not\s+{DENIAL_ADVERB_PAT}{DENIAL_BASE_PAT})\b"
    ))
    .unwrap()
});
static CONTRACTION_DENIAL_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(&format!(
        r"(?i)\b(?:haven|hasn|hadn|isn|aren|wasn|weren|don|doesn|didn)['’]t\s+{DENIAL_ADVERB_PAT}{DENIAL_BASE_PAT}\b"
    ))
    .unwrap()
});
static NOT_USED_DENIAL_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(&format!(
        r"(?i)\bnot\s+{DENIAL_ADVERB_PAT}(?:{DENIAL_PARTICIPLE_PAT}|experienced|proficient|familiar|skilled|comfortable)\b(?:\s+(?:with|in|using|of))?"
    ))
    .unwrap()
});
static ZERO_DURATION_DENIAL_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)(?:0(?:\.0+)?|zero\b)\s*(?:years?|yrs?|months?)\b(?:\s+(?:of|with|in|experience)(?:\s+(?:with|in))?)?").unwrap()
});
static ZERO_WORD_RE: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"(?i)\bzero\s+").unwrap());
static ZERO_BLOCKED_HYPHEN_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)^[-\s]+(?:trust|downtime|knowledge|copy|day|touch|latency|shot|footprint)")
        .unwrap()
});

// Header normalization regexes
static HDR_HASH_RE: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"^#{1,6}\s*").unwrap());
static HDR_LEAD_EMPH_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"^(?:\*\*|__|\*|_)\s*").unwrap());
static HDR_COLON_BEFORE_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"\s*(?:\*\*|__|\*|_)\s*:").unwrap());
static HDR_COLON_AFTER_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r":\s*(?:\*\*|__|\*|_)\s*").unwrap());
static HDR_TRAIL_EMPH_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"\s*(?:\*\*|__|\*|_)\s*$").unwrap());

static RESCUE_FILLER_WORDS: LazyLock<HashSet<&'static str>> = LazyLock::new(|| {
    [
        "a",
        "an",
        "and",
        "background",
        "commercial",
        "deep",
        "development",
        "engineering",
        "experience",
        "experienced",
        "expertise",
        "familiar",
        "familiarity",
        "for",
        "hands",
        "hands-on",
        "have",
        "in",
        "knowledge",
        "must",
        "of",
        "on",
        "or",
        "preferred",
        "production",
        "proficiency",
        "proficient",
        "programming",
        "proven",
        "required",
        "skill",
        "skills",
        "solid",
        "strong",
        "the",
        "using",
        "with",
        "work",
        "working",
    ]
    .into_iter()
    .collect()
});

/// Returns `true` for weak cross-platform child->parent edges that must not
/// auto-rescue or satisfy a parent skill requirement from child-only work evidence.
#[must_use]
pub fn is_blocked_implied_pair(child: &str, parent: &str) -> bool {
    matches!(
        (child, parent),
        ("mobile:react-native", "frontend:react")
            | ("mobile:react-native", "mobile:ios")
            | ("mobile:react-native", "mobile:android")
    )
}

/// Expand skill IDs for work/inventory/tenure verification while blocking weak cross-platform
/// edges during traversal (so both direct and transitive React Native -> React paths stay closed).
#[must_use]
pub fn expand_verified_skills<I, S>(ids: I) -> Vec<String>
where
    I: IntoIterator<Item = S>,
    S: AsRef<str>,
{
    expand_implied_skills_filtered(ids, |child, parent| !is_blocked_implied_pair(child, parent))
}

/// Shared production-clause evaluator used by both `skill_guard` and `tenure_guard`.
///
/// Explicit non-production, staging, sandbox, training, and test-only cues override weak
/// production cues (such as `enterprise` or `customer`) within the same unit, and third-party
/// actors are rejected.
#[must_use]
pub fn clause_has_affirmative_production(unit_text: &str) -> bool {
    !NON_PROD_RE.is_match(unit_text)
        && !STAGING_CUE_RE.is_match(unit_text)
        && !SANDBOX_CUE_RE.is_match(unit_text)
        && !DEV_ENV_CUE_RE.is_match(unit_text)
        && !MIXED_SCOPE_SPLIT_CUE_RE.is_match(unit_text)
        && PRODUCTION_CUE_RE.is_match(unit_text)
        && !has_third_party_actor(unit_text)
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub(crate) struct VersionedSkillItem {
    pub id: String,
    pub version_parts: Option<Vec<u32>>,
    pub at_least: bool,
}

/// Parse a numeric version string (e.g. `"3.10+"`, `"17+"`, `"3"`, `"3.8.2"`) into numeric
/// components so dotted minimum constraints (`Python 3.10+`) compare to full stated precision.
pub(crate) fn parse_version_parts(raw: &str) -> Option<Vec<u32>> {
    let trimmed = raw.trim().trim_end_matches('+');
    let parts: Vec<u32> = trimmed
        .split('.')
        .map(|seg| seg.parse::<u32>().ok())
        .collect::<Option<Vec<u32>>>()?;
    if parts.is_empty() {
        None
    } else {
        Some(parts)
    }
}

/// Compare an observed version tuple against a required version tuple (`M-R11-3`).
/// - Exact (`at_least == false`): compares up to the shared prefix precision.
/// - Minimum (`at_least == true`): lexicographical numeric comparison; when `require_precision`
///   is `true` (used for rescues) and `seen` is a strict prefix of `req` (e.g. `3` vs `3.10+`),
///   returns `false` because minor precision is unknown.
pub(crate) fn version_satisfies(
    seen: &[u32],
    req: &[u32],
    at_least: bool,
    require_precision: bool,
) -> bool {
    if seen.is_empty() || req.is_empty() {
        return true;
    }
    let len = seen.len().min(req.len());
    if !at_least {
        // M-R12-7: Require full stated precision on exact rescues too (`Python 3` must NOT
        // rescue `Python 3.10` when minor precision is unknown).
        if require_precision && seen.len() < req.len() {
            return false;
        }
        return seen[..len] == req[..len];
    }
    for i in 0..len {
        if seen[i] > req[i] {
            return true;
        }
        if seen[i] < req[i] {
            return false;
        }
    }
    if seen.len() >= req.len() {
        true
    } else {
        !require_precision
    }
}

/// Separate inline contrastive skill exclusions — including multi-word and coordinated skill lists
/// such as `"I deployed Python, not Spring Boot or Rust, in production."` (H-R11-2, H-R12-4) —
/// from an affirmative clause, returning `(cleaned_affirmative_text, excluded_skill_phrases)`
/// while preserving verb negations and `"not only"` / `"not in production"`.
pub(crate) fn split_contrastive_skill_exclusions(unit_text: &str) -> (Cow<'_, str>, Vec<String>) {
    let mut excluded_spans: Vec<(usize, usize, String)> = Vec::new();
    let mut search_from = 0usize;
    while search_from < unit_text.len() {
        let Some(m) = CONTRASTIVE_EXCLUSION_START_RE.find(&unit_text[search_from..]) else {
            break;
        };
        let span_start = search_from + m.start();
        let after_cue = search_from + m.end();
        let before_whole = &unit_text[..span_start];
        let cue_str = m.as_str();
        if !cue_str.trim_start().starts_with([',', '(']) && AUX_BEFORE_NOT_RE.is_match(before_whole)
        {
            search_from = after_cue;
            continue;
        }
        // H-R12-4 & H-R13-2: Walk a coordinated exclusion list right after `not` / `rather than` /
        // `instead of`, consuming BOTH recognized multi-word tech-skill spans (`Spring Boot`,
        // `Rust`, `Python 3.10+`) AND unrecognized technology nouns (`COBOL`, `Fortran`) separated
        // by `,`, `or`, `nor`, `and` so `"not COBOL or Rust"` still denies `Rust` cleanly.
        let rem = &unit_text[after_cue..];
        let rem_index = TextIndex::new(rem);
        let mut hits = match_tech_skills_for_guardrails(rem);
        hits.sort_by_key(|h| (h.start, h.end));
        let skill_spans: Vec<(usize, usize)> = hits
            .into_iter()
            .map(|h| {
                (
                    rem_index.char_to_byte(h.start),
                    rem_index.char_to_byte(h.end),
                )
            })
            .collect();
        let mut cursor_rel = 0usize;
        let mut saw_any_skill = false;
        let mut first_item = true;
        let is_contrastive_stopword = |w: &str| {
            matches!(
                w,
                "only"
                    | "just"
                    | "yet"
                    | "as"
                    | "in"
                    | "to"
                    | "for"
                    | "with"
                    | "at"
                    | "on"
                    | "ever"
                    | "from"
                    | "by"
                    | "of"
                    | "or"
                    | "nor"
                    | "and"
                    | "but"
                    | "the"
                    | "a"
                    | "an"
                    | "my"
                    | "our"
                    | "i"
                    | "we"
                    | "they"
                    | "he"
                    | "she"
                    | "it"
                    | "production"
                    | "staging"
                    | "development"
                    | "is"
                    | "are"
                    | "was"
                    | "were"
                    | "be"
                    | "been"
                    | "being"
                    | "have"
                    | "has"
                    | "had"
                    | "do"
                    | "does"
                    | "did"
                    | "used"
                    | "using"
                    | "built"
                    | "deployed"
                    | "written"
                    | "working"
            )
        };
        while cursor_rel < rem.len() {
            let item_start_before_sep = cursor_rel;
            if !first_item {
                let Some(sep) = CONTRASTIVE_LIST_SEP_RE.find(&rem[cursor_rel..]) else {
                    break;
                };
                cursor_rel += sep.end();
            } else {
                let trimmed = rem[cursor_rel..].trim_start();
                cursor_rel += rem[cursor_rel..].len() - trimmed.len();
            }
            if cursor_rel >= rem.len() {
                cursor_rel = item_start_before_sep;
                break;
            }
            // Prefer an intact recognized tech-skill span starting right at `cursor_rel`.
            if let Some(&(_, he)) = skill_spans.iter().find(|&&(hs, _)| hs == cursor_rel) {
                saw_any_skill = true;
                cursor_rel = he;
                first_item = false;
                continue;
            }
            // Otherwise allow a 1..=3 word unrecognized non-stopword technology phrase
            // (e.g. `COBOL`, `Fortran`, `Visual Basic`, `Visual Basic 6`) through the next list
            // separator (H-R13-2 & R14 `exclude6` / `excl0` / `excl1`).
            let mut words_consumed = 0usize;
            let mut local_cursor = cursor_rel;
            while words_consumed < 3 && local_cursor < rem.len() {
                let probe_start = if words_consumed == 0 {
                    local_cursor
                } else {
                    if CONTRASTIVE_LIST_SEP_RE.is_match(&rem[local_cursor..]) {
                        break;
                    }
                    let rest = &rem[local_cursor..];
                    let trimmed = rest.trim_start_matches([' ', '\t']);
                    let ws = rest.len() - trimmed.len();
                    if ws == 0 || trimmed.is_empty() {
                        break;
                    }
                    let next_pos = local_cursor + ws;
                    if skill_spans.iter().any(|&(hs, _)| hs == next_pos) {
                        break;
                    }
                    next_pos
                };
                let Some(cap) = CONTRASTIVE_ITEM_TOKEN_RE.captures(&rem[probe_start..]) else {
                    break;
                };
                let tok = cap.get(1).unwrap().as_str();
                let lower_t = tok.to_ascii_lowercase();
                if is_contrastive_stopword(&lower_t) {
                    break;
                }
                local_cursor = probe_start + cap.get(0).unwrap().end();
                words_consumed += 1;
            }
            if words_consumed == 0 {
                cursor_rel = item_start_before_sep;
                break;
            }
            cursor_rel = local_cursor;
            first_item = false;
        }
        if !saw_any_skill || cursor_rel == 0 {
            search_from = after_cue;
            continue;
        }
        let excluded_raw = rem[..cursor_rel].trim().to_string();
        let mut cursor = after_cue + cursor_rel;
        // Consume optional trailing closing comma or parenthesis of the parenthetical exclusion.
        let tail_rem = &unit_text[cursor..];
        let trimmed_tail = tail_rem.trim_start();
        let ws_len = tail_rem.len() - trimmed_tail.len();
        if trimmed_tail.starts_with([',', ')']) {
            cursor += ws_len + 1;
        }
        excluded_spans.push((span_start, cursor, excluded_raw));
        search_from = cursor;
    }
    if excluded_spans.is_empty() {
        return (Cow::Borrowed(unit_text), Vec::new());
    }
    let mut cleaned = String::with_capacity(unit_text.len());
    let mut cursor = 0usize;
    let mut excluded_texts = Vec::with_capacity(excluded_spans.len());
    for (s, e, text) in excluded_spans {
        if s >= cursor {
            cleaned.push_str(&unit_text[cursor..s]);
            cleaned.push(' ');
            cursor = e;
            excluded_texts.push(text);
        }
    }
    cleaned.push_str(&unit_text[cursor..]);
    (Cow::Owned(cleaned), excluded_texts)
}

/// Deduplicate identical CNF skill groups while preserving order (strictly O(G)).
pub(crate) fn dedup_skill_groups(
    groups: Vec<Vec<VersionedSkillItem>>,
) -> Vec<Vec<VersionedSkillItem>> {
    let mut out = Vec::with_capacity(groups.len());
    let mut seen: HashSet<Vec<VersionedSkillItem>> = HashSet::new();
    for g in groups {
        if seen.insert(g.clone()) {
            out.push(g);
        }
    }
    out
}

/// Parse `requirement` into CNF groups preserving version constraints on each alternative
/// independently (so `"Java 11 or Java 17"` keeps both versions in order-independent fashion).
pub(crate) fn required_skill_groups_versioned(requirement: &str) -> Vec<Vec<VersionedSkillItem>> {
    let peeled = peel_outer_parens(requirement);
    let clauses = crate::guardrails::credential_guard::split_mandatory_clause_boundaries(peeled);
    if clauses.len() >= 2 {
        let mut combined = Vec::new();
        for clause in clauses {
            combined.extend(required_skill_groups_versioned_clause(clause));
        }
        return dedup_skill_groups(combined);
    }
    required_skill_groups_versioned_clause(requirement)
}

fn required_skill_groups_versioned_clause(requirement: &str) -> Vec<Vec<VersionedSkillItem>> {
    let scrubbed = OR_MORE_PHRASE_RE.replace_all(requirement, "");
    let mut hits = match_tech_skills_for_guardrails(&scrubbed);
    if hits.is_empty() {
        return Vec::new();
    }
    hits.sort_by_key(|h| (h.start, h.end));
    let mut intact: Vec<TechSkillMatch> = Vec::with_capacity(hits.len());
    let mut prev_end = 0usize;
    for h in hits {
        if h.start >= prev_end {
            prev_end = h.end;
            intact.push(h);
        }
    }
    let sindex = TextIndex::new(&scrubbed);
    let mut groups: Vec<Vec<VersionedSkillItem>> = Vec::new();

    // Partition intact skill spans into conjunct chunks using ONLY inter-span gap text.
    // Top-level disjunctions starting with `or` (e.g. `" or 5 years of experience with "`)
    // remain disjunctive even when the second alternative contains `"with"` / `"using"`.
    let mut chunk_start = 0usize;
    let mut prefix_char_start = 0usize;
    for idx in 0..intact.len() {
        let is_last = idx + 1 == intact.len();
        let next_starts_conjunct = if is_last {
            true
        } else {
            let gap = sindex.slice(&scrubbed, intact[idx].end, intact[idx + 1].start);
            !LEADING_OR_GAP_RE.is_match(gap) && CONJUNCT_GAP_RE.is_match(gap)
        };
        if !next_starts_conjunct {
            continue;
        }
        let chunk = &intact[chunk_start..=idx];
        let mut items: Vec<VersionedSkillItem> = Vec::new();
        let mut seen: HashSet<(String, Option<Vec<u32>>, bool)> = HashSet::new();
        for h in chunk {
            let ver_parts = h.version.as_deref().and_then(parse_version_parts);
            let at_least = h.version.as_deref().is_some_and(|v| v.ends_with('+'));
            if seen.insert((h.id.clone(), ver_parts.clone(), at_least)) {
                items.push(VersionedSkillItem {
                    id: h.id.clone(),
                    version_parts: ver_parts,
                    at_least,
                });
            }
        }
        let mut has_disjunct = false;
        if items.len() > 1 {
            let prefix = sindex.slice(&scrubbed, prefix_char_start, chunk[0].start);
            if ALT_PREFIX_CUE_RE.is_match(prefix) {
                has_disjunct = true;
            } else {
                for pair in chunk.windows(2) {
                    let gap = sindex.slice(&scrubbed, pair[0].end, pair[1].start);
                    if DISJUNCT_GAP_RE.is_match(gap) {
                        has_disjunct = true;
                        break;
                    }
                }
                // Recognize trailing Oxford-comma disjunctions where the final `or` item is a
                // non-tech-skill credential/degree (`"Experience with Python, Java, or CISSP"`):
                // all comma-separated skills before `, or` are parallel alternatives.
                if !has_disjunct {
                    let tail = sindex.slice(&scrubbed, chunk[chunk.len() - 1].end, sindex.char_len());
                    let all_comma_gaps = chunk.windows(2).all(|pair| {
                        let gap = sindex.slice(&scrubbed, pair[0].end, pair[1].start).trim();
                        gap == ","
                    });
                    if all_comma_gaps && tail.trim_start().starts_with(',') {
                        let after_comma = tail.trim_start()[1..].trim_start();
                        if after_comma
                            .as_bytes()
                            .get(..2)
                            .is_some_and(|b| b.eq_ignore_ascii_case(b"or"))
                            && after_comma
                                .as_bytes()
                                .get(2)
                                .is_some_and(u8::is_ascii_whitespace)
                        {
                            has_disjunct = true;
                        }
                    }
                }
            }
        }
        if has_disjunct {
            groups.push(items);
        } else {
            for item in items {
                groups.push(vec![item]);
            }
        }
        if !is_last {
            prefix_char_start = intact[idx].end;
            chunk_start = idx + 1;
        }
    }
    dedup_skill_groups(groups)
}

/// Parse `requirement` into a conjunction of disjunctive skill-ID groups (CNF):
/// EVERY returned group must be satisfied by AT LEAST ONE skill in that group.
///
/// Identifies intact canonical skill spans FIRST and inspects conjunction/disjunction
/// operators ONLY in the gaps between intact spans, preserving punctuation inside skill
/// names such as `C++`, `C#`, and `CI/CD`.
#[must_use]
pub fn required_skill_groups(requirement: &str) -> Vec<Vec<String>> {
    required_skill_groups_versioned(requirement)
        .into_iter()
        .map(|g| {
            let mut ids = Vec::new();
            let mut seen = HashSet::new();
            for item in g {
                if seen.insert(item.id.clone()) {
                    ids.push(item.id);
                }
            }
            ids
        })
        .collect()
}

/// Shared predicate-level affirmative clause extractor used by `tenure_guard` so skill and tenure
/// evaluation share identical denial, training/tutorial, contrastive exclusion, and production-scope
/// semantics.
pub(crate) fn extract_affirmative_units_for_tenure<'a>(
    clause: &'a str,
    require_production: bool,
) -> Vec<Cow<'a, str>> {
    let mut out = Vec::new();
    for seg in split_independent_verb_predicates(clause) {
        if seg.is_empty() || has_third_party_actor(seg) {
            continue;
        }
        // Handle trailing production-only denial ("Used Python in development, not/never in production.")
        let effective_seg = if let Some(m) = TRAILING_PROD_DENIAL_RE.find(seg) {
            if require_production {
                continue;
            }
            let prefix = seg[..m.start()].trim();
            if prefix.is_empty() {
                continue;
            }
            prefix
        } else {
            seg
        };
        if denial_cue_bytes(effective_seg).is_some() {
            continue;
        }
        let units = if require_production {
            split_mixed_production_units(effective_seg)
        } else {
            vec![effective_seg]
        };
        for unit in units {
            if unit.is_empty() || denial_cue_bytes(unit).is_some() || has_third_party_actor(unit) {
                continue;
            }
            // H-R10-6: Exclude tutorial/coursework/sandbox-only units from professional work
            // tenure even when the requirement does not explicitly contain the word "production".
            if SANDBOX_CUE_RE.is_match(unit) {
                continue;
            }
            if require_production
                && (NON_PROD_RE.is_match(unit)
                    || STAGING_CUE_RE.is_match(unit)
                    || !clause_has_affirmative_production(unit))
            {
                continue;
            }
            // H-R10-2: Remove inline contrastive exclusions (e.g. "I deployed Python, not Java,
            // in production.") so excluded skills never earn dated work tenure.
            let (cleaned, _) = split_contrastive_skill_exclusions(unit);
            if !cleaned.trim().is_empty() {
                out.push(cleaned);
            }
        }
    }
    out
}

/// Split a clause on commas OR uncomma'd `and <subject> <verb>` boundaries that introduce an
/// independent predicate (`"Never used Python in staging, deployed Kafka in production."`,
/// `"I never used Rust and I deployed Python in production."`, `"I deployed Python and my
/// colleague deployed Rust"`, H-R12-5, H-R12-6, H-R13-3), while keeping coordinated negated verb
/// series (`"I have not yet deployed, operated, or maintained Python"`) intact.
#[must_use]
pub fn split_independent_verb_predicates(clause_text: &str) -> Vec<&str> {
    let mut comma_parts = Vec::new();
    if clause_text.contains(',') {
        let mut start = 0usize;
        let bytes = clause_text.as_bytes();
        let mut i = 0usize;
        while i < bytes.len() {
            if bytes[i] == b',' {
                let after = clause_text[i + 1..].trim_start();
                if NEW_VERB_CLAUSE_RE.is_match(after) {
                    let seg = clause_text[start..i].trim();
                    // H-R10-1: If `seg` is a negated verb series without any object yet (e.g.
                    // `"I have not yet deployed"` or `"I have never built, deployed"`), do NOT split
                    // before the next coordinated verb sharing the later object.
                    let is_open_negated_verb_series =
                        denial_cue_bytes(seg).is_some_and(|(_, eb)| {
                            let tail = seg[eb..].trim();
                            tail.is_empty() || VERB_SERIES_TAIL_RE.is_match(tail)
                        });
                    // R17 `extras/subject2`: Do NOT split parenthetical subject appositives
                    // (`"My manager, not me, deployed Python in production."`) away from their verb.
                    let is_subject_appositive = SUBJECT_APPOSITIVE_TAIL_RE.is_match(seg);
                    if !is_open_negated_verb_series && !is_subject_appositive && !seg.is_empty() {
                        comma_parts.push(seg);
                        start = i + 1;
                    }
                }
            }
            i += 1;
        }
        let tail = clause_text[start..].trim();
        if !tail.is_empty() {
            comma_parts.push(tail);
        }
    }
    if comma_parts.is_empty() {
        comma_parts.push(clause_text);
    }

    // H-R13-3: Also split uncomma'd `and <fresh subject> <verb>` predicates (e.g.
    // `"I never used Rust and I deployed Python in production."`) without touching shared
    // subjectless conjunctions (`"Never used Python in staging and Kafka in production."`).
    let mut out = Vec::new();
    for part in comma_parts {
        let mut pstart = 0usize;
        let mut split_any = false;
        while pstart < part.len() {
            let Some(cap) = UNCOMMAD_FRESH_SUBJECT_RE.captures(&part[pstart..]) else {
                break;
            };
            let whole = cap.get(0).unwrap();
            let subj = cap.get(1).unwrap();
            let split_end = pstart + whole.start();
            let next_start = pstart + subj.start();
            let left = part[pstart..split_end].trim();
            let is_open_negated = denial_cue_bytes(left).is_some_and(|(_, eb)| {
                let tail = left[eb..].trim();
                tail.is_empty() || VERB_SERIES_TAIL_RE.is_match(tail)
            });
            if !is_open_negated && !left.is_empty() {
                out.push(left);
                pstart = next_start;
                split_any = true;
            } else {
                break;
            }
        }
        let rem = part[pstart..].trim();
        if !rem.is_empty() {
            out.push(rem);
        } else if !split_any {
            out.push(part);
        }
    }
    if out.is_empty() {
        vec![clause_text]
    } else {
        out
    }
}

/// Returns `true` when `requirement` offers alternative skills (e.g. `Python or Rust`),
/// ignoring numeric or spelled-out quantity idioms such as `Twelve or more years`.
#[must_use]
pub fn has_skill_alternative(requirement: &str) -> bool {
    let scrubbed = OR_MORE_PHRASE_RE.replace_all(requirement, "");
    ALTERNATIVE_RE.is_match(&scrubbed)
}

/// Split a comma/conjunction-joined clause that mixes production and non-production/sandbox/test
/// scope or distinct verb phrases into independent sub-units so production cues never bleed across
/// unrelated skills, while preserving shared scopes like "Built Python and Go services in production."
#[must_use]
pub fn split_mixed_production_units(clause_text: &str) -> Vec<&str> {
    if !PRODUCTION_CUE_RE.is_match(clause_text) {
        return vec![clause_text];
    }
    let has_mixed_cue = SANDBOX_CUE_RE.is_match(clause_text)
        || STAGING_CUE_RE.is_match(clause_text)
        || NON_PROD_RE.is_match(clause_text)
        || MIXED_SCOPE_SPLIT_CUE_RE.is_match(clause_text);
    if !(clause_text.contains(',') || COMMA_AND_SPLIT_RE.is_match(clause_text)) {
        return vec![clause_text];
    }
    if has_mixed_cue {
        return COMMA_AND_SPLIT_RE
            .split(clause_text)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .collect();
    }
    let parts: Vec<&str> = COMMA_AND_SPLIT_RE
        .split(clause_text)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .collect();
    // Split on comma/conjunction when a subsequent sub-clause introduces its own action verb
    // (e.g. "Used Python locally, ran Kafka in production").
    if parts.len() > 1 && parts[1..].iter().any(|p| NEW_VERB_CLAUSE_RE.is_match(p)) {
        parts
    } else {
        vec![clause_text]
    }
}

/// Complete deterministic skill analysis used by the audit pipeline.
#[derive(Debug, Clone, PartialEq)]
pub struct SkillAnalysis {
    pub sub_skills: Vec<SubSkillStatus>,
    pub denials: Vec<EvidenceSpan>,
    pub rules: Vec<String>,
    pub production_affirmative: bool,
    pub implied_work_rescue: Vec<EvidenceSpan>,
    /// True when all required skill groups are affirmatively grounded in work (and production
    /// when required), zero required skills are denied, and the resume also contains a negated
    /// mention of a *different* skill that can confuse the neural cross-encoder into `Contradicted`.
    pub independent_affirmative_reconcile: bool,
    /// True on compound requirements (`>= 2` mandatory CNF skill groups) when at least one
    /// mandatory group has zero mentions anywhere in the resume while another group is present.
    pub missing_mandatory_skill_group: bool,
}

/// Public subset returned by [`skill_guard`].
#[derive(Debug, Clone, PartialEq)]
pub struct SkillGuardResult {
    pub sub_skills: Vec<SubSkillStatus>,
    pub denials: Vec<EvidenceSpan>,
    pub rules: Vec<String>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum MentionClass {
    Negated,
    Inventory,
    SandboxTraining,
    ExcludedNonWork,
    AffirmativeWork,
    Ambiguous,
}

#[derive(Debug, Clone)]
struct Mention {
    id: String,
    class_name: MentionClass,
    version: Option<String>,
    line_number: usize,
    production_clause: bool,
    non_prod_scoped: bool,
    third_party: bool,
    line_char_start: usize,
    line_char_end: usize,
}

fn is_pure_skill_requirement(requirement: &str, skills: &[TechSkillMatch]) -> bool {
    let mut chars: Vec<char> = requirement.chars().collect();
    for skill in skills {
        let s = skill.start.min(chars.len());
        let e = skill.end.min(chars.len());
        for ch in &mut chars[s..e] {
            *ch = ' ';
        }
    }
    let masked: String = chars.into_iter().collect::<String>().to_lowercase();
    let words: Vec<&str> = PURE_WORD_RE
        .find_iter(&masked)
        .map(|m| m.as_str())
        .collect();
    words.len() <= 8 && words.iter().all(|w| RESCUE_FILLER_WORDS.contains(w))
}

fn normalize_header(line: &str) -> String {
    let s = line.trim();
    let s = HDR_HASH_RE.replace(s, "");
    let s = HDR_LEAD_EMPH_RE.replace(&s, "");
    let s = HDR_COLON_BEFORE_RE.replace_all(&s, ":");
    let s = HDR_COLON_AFTER_RE.replace_all(&s, ": ");
    let s = HDR_TRAIL_EMPH_RE.replace(&s, "");
    let s = HDR_LEAD_EMPH_RE.replace(&s, "");
    let s = HDR_TRAIL_EMPH_RE.replace(&s, "");
    s.trim().to_string()
}

/// Returns `true` when `"yet"` at `match_start` is part of a negated verb phrase (`not yet`,
/// `haven't yet`, `never yet`) or an unrealized infinitive (`has yet to ...`, `yet to be ...`)
/// rather than an adversative clause separator.
pub(crate) fn is_negated_yet(text: &str, match_start: usize) -> bool {
    if NEGATION_BEFORE_YET_RE.is_match(&text[..match_start]) {
        return true;
    }
    let after = text.get(match_start + 3..).unwrap_or("").trim_start();
    after
        .as_bytes()
        .get(..2)
        .is_some_and(|b| b.eq_ignore_ascii_case(b"to"))
        && after
            .as_bytes()
            .get(2)
            .is_none_or(|b| !b.is_ascii_alphanumeric())
}

fn split_clauses(text: &str) -> Vec<&str> {
    let mut clauses = Vec::new();
    let mut start = 0usize;
    for m in CLAUSE_BREAK_TOKEN_RE.find_iter(text) {
        let tok = m.as_str();
        if tok.len() == 1 && matches!(tok.as_bytes()[0], b'.' | b'!' | b'?') {
            let after = &text[m.end()..];
            if !after.is_empty() && !after.chars().next().is_some_and(char::is_whitespace) {
                continue;
            }
        }
        if tok.eq_ignore_ascii_case("yet") && is_negated_yet(text, m.start()) {
            continue;
        }
        let clause = text[start..m.start()].trim();
        if !clause.is_empty() {
            clauses.push(clause);
        }
        start = m.end();
    }
    let tail = text[start..].trim();
    if !tail.is_empty() {
        clauses.push(tail);
    }
    clauses
}

/// Find the earliest denial cue in `text`, returning byte `(start, end)`.
pub(crate) fn denial_cue_bytes(text: &str) -> Option<(usize, usize)> {
    let mut best: Option<(usize, usize)> = None;
    let mut consider = |s: usize, e: usize| {
        if best.is_none_or(|(bs, _)| s < bs) {
            best = Some((s, e));
        }
    };

    for m in NO_PREFIX_RE.find_iter(text) {
        let rest = &text[m.end()..];
        if NO_PROD_INCIDENT_RE.is_match(rest) {
            continue;
        }
        if NO_SUFFIX_1_RE.is_match(rest) || NO_SUFFIX_2_RE.is_match(rest) {
            consider(m.start(), m.end());
            break;
        }
    }
    for m in WITHOUT_PREFIX_RE.find_iter(text) {
        if WITHOUT_SUFFIX_RE.is_match(&text[m.end()..]) {
            consider(m.start(), m.end());
            break;
        }
    }
    for m in LACK_PREFIX_RE.find_iter(text) {
        let rest = &text[m.end()..];
        if NO_SUFFIX_1_RE.is_match(rest) || NO_SUFFIX_2_RE.is_match(rest) {
            consider(m.start(), m.end());
            break;
        }
    }
    for rx in [
        &*NEVER_DENIAL_RE,
        &*HAVE_NOT_DENIAL_RE,
        &*CONTRACTION_DENIAL_RE,
        &*NOT_USED_DENIAL_RE,
    ] {
        if let Some(m) = rx.find(text) {
            consider(m.start(), m.end());
        }
    }
    for m in NOTHING_TO_DO_DENIAL_RE.find_iter(text) {
        if !NEG_BEFORE_INDIRECT_RE.is_match(&text[..m.start()]) {
            consider(m.start(), m.end());
            break;
        }
    }
    for cap in GENERAL_VERBAL_DENIAL_RE.captures_iter(text) {
        let Some(whole) = cap.get(0) else {
            continue;
        };
        let Some(verb) = cap.get(1) else {
            continue;
        };
        if NON_DENIAL_NEGATED_WORD_RE.is_match(verb.as_str()) {
            continue;
        }
        consider(whole.start(), whole.end());
        break;
    }
    // `(?<![0-9.])(?:0(?:\.0+)?(?![0-9.])|zero\b)\s*(?:years?|yrs?|months?)\b...`
    for m in ZERO_DURATION_DENIAL_RE.find_iter(text) {
        if m.start() > 0 {
            let prev = text.as_bytes()[m.start() - 1];
            if prev.is_ascii_digit() || prev == b'.' {
                continue;
            }
        }
        consider(m.start(), m.end());
        break;
    }
    // `\bzero(?![-\s]+(?:trust|...))\s+(?=(?:...)(?:experience|...)\b)`
    for m in ZERO_WORD_RE.find_iter(text) {
        let after_zero = &text[m.start() + 4..];
        if ZERO_BLOCKED_HYPHEN_RE.is_match(after_zero) {
            continue;
        }
        if NO_SUFFIX_1_RE.is_match(&text[m.end()..]) {
            consider(m.start(), m.end());
            break;
        }
    }

    best
}

fn find_literal_matches(
    unit_text: &str,
    uindex: &TextIndex,
    literal_rx: &Regex,
) -> Vec<(usize, usize)> {
    let mut hits = Vec::new();
    for m in literal_rx.find_iter(unit_text) {
        // `(?<![\w.+#-])`
        if m.start() > 0 {
            if let Some(prev) = unit_text[..m.start()].chars().next_back() {
                if is_unicode_word(prev) || matches!(prev, '.' | '+' | '#' | '-') {
                    continue;
                }
            }
        }
        // `(?![\w+#-]|\.[^\W_])`
        let after = &unit_text[m.end()..];
        let mut achars = after.chars();
        if let Some(first) = achars.next() {
            if is_unicode_word(first) || matches!(first, '+' | '#' | '-') {
                continue;
            }
            if first == '.'
                && achars
                    .next()
                    .is_some_and(|c| is_unicode_word(c) && c != '_')
            {
                continue;
            }
        }
        hits.push((uindex.byte_to_char(m.start()), uindex.byte_to_char(m.end())));
    }
    hits
}

/// Peel ALL redundant matching outer parentheses `( ... )` in ONE strictly O(N) stack pass
/// (R15 redundant skill-parentheses scaling).
pub(crate) fn peel_outer_parens(text: &str) -> &str {
    let cur = text.trim();
    if !(cur.starts_with('(') && cur.ends_with(')')) {
        return cur;
    }
    let bytes = cur.as_bytes();
    let mut opens = Vec::new();
    let mut p = 0usize;
    while p < bytes.len() {
        if bytes[p].is_ascii_whitespace() {
            p += 1;
        } else if bytes[p] == b'(' {
            opens.push(p);
            p += 1;
        } else {
            break;
        }
    }
    if opens.is_empty() {
        return cur;
    }
    let mut close_for: Vec<Option<usize>> = vec![None; opens.len()];
    let mut stack: Vec<Option<usize>> = Vec::with_capacity(opens.len());
    let mut open_cursor = 0usize;
    for (idx, &b) in bytes.iter().enumerate() {
        if b == b'(' {
            if open_cursor < opens.len() && opens[open_cursor] == idx {
                stack.push(Some(open_cursor));
                open_cursor += 1;
            } else {
                stack.push(None);
            }
        } else if b == b')' {
            if let Some(Some(oi)) = stack.pop() {
                close_for[oi] = Some(idx);
            }
        }
    }
    let mut lo = 0usize;
    let mut hi = bytes.len();
    for (oi, &open_idx) in opens.iter().enumerate() {
        let Some(close_idx) = close_for[oi] else {
            break;
        };
        if open_idx >= lo
            && close_idx < hi
            && bytes[lo..open_idx].iter().all(u8::is_ascii_whitespace)
            && bytes[close_idx + 1..hi].iter().all(u8::is_ascii_whitespace)
        {
            lo = open_idx + 1;
            hi = close_idx;
        } else {
            break;
        }
    }
    cur[lo..hi].trim()
}

/// Zero-copy representation of a parenthesized OR split (`prefix (b1 or b2 or ...) suffix`)
/// so common `prefix` and `suffix` context is parsed ONCE instead of allocated and re-parsed
/// O(branches) times (R15 quadratic grouped-skill allocation fix).
pub(crate) struct ParenthesizedOrSplit<'a> {
    pub prefix: &'a str,
    pub branches: Vec<&'a str>,
    pub suffix: &'a str,
}

fn split_depth_zero_or(text: &str) -> Vec<&str> {
    let bytes = text.as_bytes();
    let mut depth = 0i32;
    let mut cuts: Vec<(usize, usize)> = Vec::new();
    let mut i = 0usize;
    while i < bytes.len() {
        match bytes[i] {
            b'(' => {
                depth += 1;
                i += 1;
            }
            b')' => {
                depth = (depth - 1).max(0);
                i += 1;
            }
            b'o' | b'O'
                if depth == 0
                    && i + 2 <= bytes.len()
                    && matches!(bytes[i + 1], b'r' | b'R')
                    && (i == 0 || !bytes[i - 1].is_ascii_alphanumeric())
                    && (i + 2 == bytes.len() || !bytes[i + 2].is_ascii_alphanumeric()) =>
            {
                let after = text[i + 2..].trim_start();
                let is_more_or_higher = after
                    .as_bytes()
                    .get(..4)
                    .is_some_and(|b| b.eq_ignore_ascii_case(b"more"))
                    && after
                        .as_bytes()
                        .get(4)
                        .is_none_or(|b| !b.is_ascii_alphanumeric());
                if !is_more_or_higher {
                    cuts.push((i, i + 2));
                }
                i += 2;
            }
            _ => i += 1,
        }
    }
    if cuts.is_empty() {
        return Vec::new();
    }
    let mut out = Vec::new();
    let mut start = 0usize;
    for (s, e) in cuts {
        let seg = text[start..s].trim();
        if !seg.is_empty() {
            out.push(seg);
        }
        start = e;
    }
    let tail = text[start..].trim();
    if !tail.is_empty() {
        out.push(tail);
    }
    out
}

/// Split parenthesized skill OR alternatives (including outer-wrapped expressions such as
/// `"5 years of production experience with (Python or (Java and Rust))"`, H-R12-14 & R14
/// `followup/dnf2_0`, `dnf2_1`) without duplicating `prefix`/`suffix` per branch (R15 O(N) memory).
pub(crate) fn split_top_level_parenthesized_or_branches(
    requirement: &str,
) -> Option<ParenthesizedOrSplit<'_>> {
    if !requirement.contains('(') || !requirement.contains(')') {
        return None;
    }
    let top_or = split_depth_zero_or(requirement);
    if top_or.len() >= 2 && top_or.iter().any(|s| s.contains('(') && s.contains(')')) {
        return Some(ParenthesizedOrSplit {
            prefix: "",
            branches: top_or,
            suffix: "",
        });
    }
    if !top_or.is_empty() {
        return None;
    }
    // No depth-0 `or`: locate a top-level balanced `(...)` group whose interior splits into
    // grouped OR branches, keeping `prefix` and `suffix` borrowed once (zero O(N*B) allocation).
    let bytes = requirement.as_bytes();
    let mut depth = 0i32;
    let mut open_pos: Option<usize> = None;
    for (i, &b) in bytes.iter().enumerate() {
        match b {
            b'(' => {
                if depth == 0 {
                    open_pos = Some(i);
                }
                depth += 1;
            }
            b')' if depth > 0 => {
                depth -= 1;
                if depth == 0 {
                    if let Some(start) = open_pos.take() {
                        let inner = peel_outer_parens(&requirement[start + 1..i]);
                        let inner_or = split_depth_zero_or(inner);
                        if inner_or.len() >= 2
                            && (inner.contains('(')
                                || inner_or.iter().any(|seg| CONJUNCT_GAP_RE.is_match(seg)))
                        {
                            return Some(ParenthesizedOrSplit {
                                prefix: &requirement[..start],
                                branches: inner_or,
                                suffix: &requirement[i + 1..],
                            });
                        }
                    }
                }
            }
            _ => {}
        }
    }
    None
}

/// Run full deterministic skill-scope, denial, production-rescue, and implied-work analysis.
#[must_use]
pub fn analyze_skill(requirement: &str, resume: &str) -> SkillAnalysis {
    analyze_skill_inner(requirement, resume).0
}

pub(crate) type DeniedSkillItemKey = (String, Option<Vec<u32>>, bool);

/// Return versioned canonical skill items from `requirement` that have an unrepaired explicit
/// denial in `resume` (H-R11-3 & M-R12-6), preserving required version constraints so denying
/// `Java 8` never erases `Java 17`'s tenure while denying `REST` blocks `GraphQL -> REST`.
pub(crate) fn unrepaired_denied_skill_items(
    requirement: &str,
    resume: &str,
) -> HashSet<DeniedSkillItemKey> {
    analyze_skill_inner(requirement, resume).1
}

/// Return both the expanded affirmative work skill IDs and unrepaired denied skill items in ONE
/// `analyze_skill_inner` pass (eliminating repeated O(N) calls inside multi-branch tenure loops).
pub(crate) fn affirmative_work_and_denied_items(
    requirement: &str,
    resume: &str,
) -> (HashSet<String>, HashSet<DeniedSkillItemKey>) {
    let (analysis, denied) = analyze_skill_inner(requirement, resume);
    let work_ids = analysis
        .sub_skills
        .into_iter()
        .filter(|s| s.present_in_work)
        .map(|s| s.id)
        .collect();
    (work_ids, denied)
}

/// Return the expanded set of canonical tech-skill IDs affirmatively evidenced in work (`work_ids`)
/// across `resume`, excluding inventory-only (`Skills:`) and non-work mentions (H-R13-7).
pub(crate) fn affirmative_work_skill_ids(requirement: &str, resume: &str) -> HashSet<String> {
    affirmative_work_and_denied_items(requirement, resume).0
}

fn analyze_skill_inner(
    requirement: &str,
    resume: &str,
) -> (SkillAnalysis, HashSet<DeniedSkillItemKey>) {
    let required_matches = match_tech_skills_for_guardrails(requirement);
    let mut required_order: Vec<String> = Vec::new();
    let mut required_map: HashMap<String, TechSkillMatch> = HashMap::new();
    for skill in &required_matches {
        if !required_map.contains_key(&skill.id) {
            required_order.push(skill.id.clone());
        }
        required_map.insert(skill.id.clone(), skill.clone());
    }

    let literal_rx = if required_map.is_empty() {
        BARE_RE
            .captures(requirement)
            .and_then(|cap| Regex::new(&format!("(?i){}", regex::escape(&cap[1]))).ok())
    } else {
        None
    };

    struct DenialRecord {
        id: String,
        version_parts: Option<Vec<u32>>,
        prod_only: bool,
        line_number: usize,
        char_start: usize,
        char_end: usize,
    }

    let rindex = TextIndex::new(resume);
    let mut mentions: Vec<Mention> = Vec::new();
    let mut denial_records: Vec<DenialRecord> = Vec::new();
    let mut seen_denial_keys: HashSet<(String, Option<Vec<u32>>, bool, usize)> = HashSet::new();
    let mut push_denial = |id: String,
                           version_parts: Option<Vec<u32>>,
                           prod_only: bool,
                           line_number: usize,
                           char_start: usize,
                           char_end: usize| {
        if seen_denial_keys.insert((id.clone(), version_parts.clone(), prod_only, line_number)) {
            denial_records.push(DenialRecord {
                id,
                version_parts,
                prod_only,
                line_number,
                char_start,
                char_end,
            });
        }
    };
    let mut work_versions: HashMap<String, Vec<Vec<u32>>> = HashMap::new();
    let mut prod_versions: HashMap<String, Vec<Vec<u32>>> = HashMap::new();
    let mut non_work_versions: HashMap<String, Vec<Vec<u32>>> = HashMap::new();
    let mut in_skills = false;
    let mut in_non_work_role = false;
    let mut section = "other";
    let mut char_offset = 0usize;

    for (line_idx, raw) in resume.split('\n').enumerate() {
        let line_no = line_idx + 1;
        let line = raw.trim();
        let trimmed_start = raw.trim_start();
        let lead_chars = raw[..raw.len() - trimmed_start.len()].chars().count();
        let line_char_start = char_offset + lead_chars;
        let line_char_end = line_char_start + line.chars().count();
        let normalized = normalize_header(line);

        let mut body = line.to_string();
        if let Some(cap) = SKILLS_HEADER_RE.captures(&normalized) {
            in_skills = true;
            in_non_work_role = false;
            section = "skills";
            body = cap
                .get(1)
                .map_or_else(String::new, |m| m.as_str().to_string());
        } else if let Some(sec_cat) = classify_section_heading(line) {
            in_skills = sec_cat == SectionCategory::Skills;
            in_non_work_role = false;
            section = match sec_cat {
                SectionCategory::Work => "experience",
                SectionCategory::NonWork => "non_work",
                SectionCategory::Education => "education",
                SectionCategory::Certification => "certification",
                SectionCategory::Projects => "projects",
                SectionCategory::Skills => "skills",
                SectionCategory::Summary => "summary",
                SectionCategory::Other => "other",
            };
            body.clear();
        } else if let Some((sec_cat, inline_body)) = classify_inline_section_prefix(line) {
            in_skills = sec_cat == SectionCategory::Skills;
            in_non_work_role = false;
            section = match sec_cat {
                SectionCategory::Work => "experience",
                SectionCategory::NonWork => "non_work",
                SectionCategory::Education => "education",
                SectionCategory::Certification => "certification",
                SectionCategory::Projects => "projects",
                SectionCategory::Skills => "skills",
                SectionCategory::Summary => "summary",
                SectionCategory::Other => "other",
            };
            body = inline_body.to_string();
        } else if END_SKILLS_RE.is_match(&normalized) {
            in_skills = false;
            in_non_work_role = false;
            section = if WORK_SECTION_RE.is_match(&normalized) {
                "experience"
            } else if PROJECT_SECTION_RE.is_match(&normalized) {
                "projects"
            } else if EDUCATION_SECTION_RE.is_match(&normalized) {
                "education"
            } else if SUMMARY_SECTION_RE.is_match(&normalized) {
                "summary"
            } else {
                "other"
            };
            body.clear();
        } else if (!line.is_empty()
            && !SKILLS_COLON_PREFIX_RE.is_match(line)
            && if in_skills {
                ROLE_DATE_RANGE_RE
                    .find(line)
                    .is_some_and(|m| is_skills_section_role_override(line, m.start()))
            } else {
                (section == "other" || section == "summary")
                    && ROLE_DATE_RANGE_RE.is_match(line)
                    && (has_genuine_role_title(line)
                        || AT_WORD_RE.is_match(line)
                        || line.contains('|'))
            })
            || (in_skills && WORK_VERB_RE.is_match(line) && !SANDBOX_CUE_RE.is_match(line))
        {
            in_skills = false;
            section = "experience";
            in_non_work_role =
                ROLE_DATE_RANGE_RE.is_match(line) && NON_WORK_ROLE_CUE_RE.is_match(line);
        } else if section == "experience" {
            // Track role-level volunteer / non-work entries even when placed under `Experience`,
            // including multi-line role headers where the title line precedes a standalone date line.
            let is_role_header_line =
                has_genuine_role_title(line) || AT_WORD_RE.is_match(line) || line.contains('|');
            let is_bullet_or_desc = line.starts_with(['-', '*', '•', '▪', '◦', '‣'])
                || (WORK_VERB_RE.is_match(line) && !has_genuine_role_title(line));
            if NON_WORK_ROLE_CUE_RE.is_match(line)
                && (ROLE_DATE_RANGE_RE.is_match(line) || is_role_header_line)
            {
                in_non_work_role = true;
            } else if (ROLE_DATE_RANGE_RE.is_match(line) && is_role_header_line)
                || (in_non_work_role && is_role_header_line && !is_bullet_or_desc)
            {
                in_non_work_role = false;
            }
        }

        for raw_clause in split_clauses(&body) {
            for clause_text in split_independent_verb_predicates(raw_clause) {
                // H-R12-6: Bind third-party attribution per independent predicate (after splitting
                // `"I deployed Python in production, and my colleague deployed Rust in production"`),
                // never letting a colleague's clause taint an independent first-person clause.
                let clause_third_party = has_third_party_actor(clause_text);

                // Handle trailing production-only denial such as
                // "Used Python in development, not in production." / "..., never in production."
                // Keep any affirmative prefix as non-production evidence (so generic "Experience
                // with Python" is NOT falsely contradicted) while recording a production-only denial.
                if let Some(m) = TRAILING_PROD_DENIAL_RE.find(clause_text) {
                    let prefix = clause_text[..m.start()].trim();
                    let scan_text = if prefix.is_empty() {
                        clause_text
                    } else {
                        prefix
                    };
                    let sindex = TextIndex::new(scan_text);
                    let mut matches: Vec<(String, usize, usize, Option<String>)> =
                        match_tech_skills_for_guardrails(scan_text)
                            .into_iter()
                            .map(|h| (h.id, h.start, h.end, h.version))
                            .collect();
                    if let Some(ref lit_rx) = literal_rx {
                        for (s, e) in find_literal_matches(scan_text, &sindex, lit_rx) {
                            matches.push((String::new(), s, e, None));
                        }
                    }
                    let prefix_is_denied = !prefix.is_empty() && denial_cue_bytes(prefix).is_some();
                    for (mid, _, _, mver) in matches {
                        let is_req = required_map.contains_key(&mid) || mid.is_empty();
                        let vparts = mver.as_deref().and_then(parse_version_parts);
                        if !prefix.is_empty() && !prefix_is_denied {
                            let prefix_class = if in_skills {
                                MentionClass::Inventory
                            } else if in_non_work_role
                                || matches!(section, "non_work" | "education" | "certification")
                            {
                                MentionClass::ExcludedNonWork
                            } else if SANDBOX_CUE_RE.is_match(prefix)
                                || NON_PROD_RE.is_match(prefix)
                                || section == "projects"
                            {
                                MentionClass::SandboxTraining
                            } else if section == "experience" || WORK_VERB_RE.is_match(prefix) {
                                MentionClass::AffirmativeWork
                            } else {
                                MentionClass::Ambiguous
                            };
                            mentions.push(Mention {
                                id: mid.clone(),
                                class_name: prefix_class,
                                version: mver.clone(),
                                line_number: line_no,
                                production_clause: false,
                                non_prod_scoped: true,
                                third_party: clause_third_party,
                                line_char_start,
                                line_char_end,
                            });
                        } else {
                            mentions.push(Mention {
                                id: mid.clone(),
                                class_name: MentionClass::Negated,
                                version: mver,
                                line_number: line_no,
                                production_clause: false,
                                non_prod_scoped: true,
                                third_party: false,
                                line_char_start,
                                line_char_end,
                            });
                        }
                        if is_req {
                            push_denial(mid, vparts, true, line_no, line_char_start, line_char_end);
                        }
                    }
                    continue;
                }

                // Preserve shared leading negation (e.g. "Never used Python in staging and Kafka in production")
                // by skipping mixed-production splitting when a denial cue precedes the first skill in the clause.
                let shared_leading_denial = if let Some((cue_sb, _)) = denial_cue_bytes(clause_text)
                {
                    let cindex = TextIndex::new(clause_text);
                    let cue_char = cindex.byte_to_char(cue_sb);
                    let first_skill_char = match_tech_skills_for_guardrails(clause_text)
                        .into_iter()
                        .map(|h| h.start)
                        .min();
                    first_skill_char.is_none_or(|s| cue_char <= s)
                } else {
                    false
                };
                let units = if shared_leading_denial {
                    vec![clause_text]
                } else {
                    split_mixed_production_units(clause_text)
                };

                for raw_unit_text in units {
                    let (cleaned_unit_cow, excluded_contrast_texts) =
                        if denial_cue_bytes(raw_unit_text).is_none() {
                            split_contrastive_skill_exclusions(raw_unit_text)
                        } else {
                            (Cow::Borrowed(raw_unit_text), Vec::new())
                        };
                    // Record explicit denials for inline contrastive exclusions (H-R10-2:
                    // "I deployed Python, not Java, in production.").
                    if !excluded_contrast_texts.is_empty() {
                        let contrast_prod_only = PRODUCTION_CUE_RE.is_match(raw_unit_text);
                        for ex_text in &excluded_contrast_texts {
                            for h in match_tech_skills_for_guardrails(ex_text) {
                                let vparts = h.version.as_deref().and_then(parse_version_parts);
                                mentions.push(Mention {
                                    id: h.id.clone(),
                                    class_name: MentionClass::Negated,
                                    version: h.version,
                                    line_number: line_no,
                                    production_clause: false,
                                    non_prod_scoped: true,
                                    third_party: false,
                                    line_char_start,
                                    line_char_end,
                                });
                                if required_map.contains_key(&h.id) {
                                    push_denial(
                                        h.id,
                                        vparts,
                                        contrast_prod_only,
                                        line_no,
                                        line_char_start,
                                        line_char_end,
                                    );
                                }
                            }
                        }
                    }

                    let unit_text = cleaned_unit_cow.as_ref();
                    let uindex = TextIndex::new(unit_text);
                    let mut matches: Vec<(String, usize, usize, Option<String>)> =
                        match_tech_skills_for_guardrails(unit_text)
                            .into_iter()
                            .map(|h| (h.id, h.start, h.end, h.version))
                            .collect();
                    if let Some(ref lit_rx) = literal_rx {
                        for (s, e) in find_literal_matches(unit_text, &uindex, lit_rx) {
                            matches.push((String::new(), s, e, None));
                        }
                    }
                    if matches.is_empty() {
                        continue;
                    }
                    matches.sort_by_key(|item| item.1);

                    if let Some((cue_sb, cue_eb)) = denial_cue_bytes(unit_text) {
                        let cue_start = uindex.byte_to_char(cue_sb);
                        let cue_end = uindex.byte_to_char(cue_eb);
                        let is_prod_only_denial = PROD_SCOPED_DENIAL_RE.is_match(unit_text)
                            || PRODUCTION_CUE_RE.is_match(unit_text);
                        for (mid, mstart, mend, mver) in matches {
                            let after_cue = mstart >= cue_end;
                            let before_cue = mend <= cue_start
                                && BEFORE_CUE_SEP_RE
                                    .is_match(uindex.slice(unit_text, mend, cue_start));
                            if !after_cue && !before_cue {
                                continue;
                            }
                            let is_req = required_map.contains_key(&mid) || mid.is_empty();
                            let vparts = mver.as_deref().and_then(parse_version_parts);
                            mentions.push(Mention {
                                id: mid.clone(),
                                class_name: MentionClass::Negated,
                                version: mver,
                                line_number: line_no,
                                production_clause: false,
                                non_prod_scoped: true,
                                third_party: false,
                                line_char_start,
                                line_char_end,
                            });
                            if is_req {
                                push_denial(
                                    mid,
                                    vparts,
                                    is_prod_only_denial,
                                    line_no,
                                    line_char_start,
                                    line_char_end,
                                );
                            }
                        }
                        continue;
                    }

                    // H-R12-9: Treat `Personal Projects` (`section == "projects"`) as non-work
                    // (`ExcludedNonWork`) matching `timeline.rs`, so personal projects NEVER
                    // satisfy paid/professional employment requirements with or without "production".
                    let non_work_context = in_non_work_role
                        || matches!(
                            section,
                            "non_work" | "education" | "certification" | "projects"
                        );
                    let non_prod = NON_PROD_RE.is_match(unit_text);
                    let sandbox = SANDBOX_CUE_RE.is_match(unit_text) || non_prod;
                    let has_prod =
                        !non_work_context && clause_has_affirmative_production(unit_text);
                    let class_name = if in_skills {
                        MentionClass::Inventory
                    } else if non_work_context {
                        MentionClass::ExcludedNonWork
                    } else if sandbox {
                        MentionClass::SandboxTraining
                    } else if section == "experience"
                        || WORK_VERB_RE.is_match(unit_text)
                        || (ROLE_RE.is_match(unit_text)
                            && (DATE_RANGE_RE.is_match(unit_text)
                                || AT_WORD_RE.is_match(unit_text)))
                        || (DATE_RANGE_RE.is_match(unit_text) && AT_WORD_RE.is_match(unit_text))
                    {
                        MentionClass::AffirmativeWork
                    } else {
                        MentionClass::Ambiguous
                    };
                    let third_party = clause_third_party || has_third_party_actor(unit_text);
                    let production_clause = has_prod && !third_party;
                    let non_prod_scoped = class_name != MentionClass::AffirmativeWork
                        || STAGING_CUE_RE.is_match(unit_text)
                        || NON_PROD_RE.is_match(unit_text)
                        || SANDBOX_CUE_RE.is_match(unit_text)
                        || DEV_ENV_CUE_RE.is_match(unit_text)
                        || third_party;
                    for (mid, _, _, mver) in matches {
                        mentions.push(Mention {
                            id: mid,
                            class_name,
                            version: mver,
                            line_number: line_no,
                            production_clause,
                            non_prod_scoped,
                            third_party,
                            line_char_start,
                            line_char_end,
                        });
                    }
                }
            }
        }
        char_offset += raw.chars().count() + 1;
    }

    let work: HashSet<String> = mentions
        .iter()
        .filter(|m| {
            m.class_name == MentionClass::AffirmativeWork && !m.third_party && !m.id.is_empty()
        })
        .map(|m| m.id.clone())
        .collect();
    let inventory: HashSet<String> = mentions
        .iter()
        .filter(|m| m.class_name == MentionClass::Inventory && !m.id.is_empty())
        .map(|m| m.id.clone())
        .collect();

    for mention in &mentions {
        if mention.class_name == MentionClass::Negated || mention.id.is_empty() {
            continue;
        }
        if let Some(ref ver) = mention.version {
            if let Some(vparts) = parse_version_parts(ver) {
                if mention.class_name == MentionClass::AffirmativeWork && !mention.third_party {
                    work_versions
                        .entry(mention.id.clone())
                        .or_default()
                        .push(vparts.clone());
                    if mention.production_clause {
                        prod_versions
                            .entry(mention.id.clone())
                            .or_default()
                            .push(vparts.clone());
                    }
                }
                if mention.non_prod_scoped {
                    non_work_versions
                        .entry(mention.id.clone())
                        .or_default()
                        .push(vparts);
                }
            }
        }
    }

    let work_ids: HashSet<String> = expand_verified_skills(&work).into_iter().collect();
    let inventory_ids: HashSet<String> = expand_verified_skills(&inventory).into_iter().collect();

    let sub_skills: Vec<SubSkillStatus> = required_order
        .iter()
        .map(|key| {
            let skill = &required_map[key];
            SubSkillStatus {
                id: key.clone(),
                label: skill.canonical.clone(),
                present_in_work: work_ids.contains(key),
                present_in_skills_only: inventory_ids.contains(key) && !work_ids.contains(key),
            }
        })
        .collect();

    // H-R10-9, H-R12-13, H-R12-14, R16/R17 O(P + B) shared-prefix & nested-duration grouping:
    // Represent disjunctive multi-duration and parenthesized OR alternatives as DNF branches
    // where BOTH outermost shared groups (`shared_groups`) AND per-duration-branch sub-shared
    // groups (`branch_shared_sets[idx]`) are stored ONCE and NEVER cloned into each branch.
    struct SkillBranch {
        groups: Vec<Vec<VersionedSkillItem>>,
        shared_set_idx: Option<usize>,
        needs_prod: bool,
        needs_paid: bool,
        unrecognized_only: bool,
        unrecognized_present: bool,
    }

    static AFFIRM_WORD_DENIAL_RE: LazyLock<Regex> = LazyLock::new(|| {
        Regex::new(r"(?i)\b(?:no|not|never|none|neither|nor|without|lacks?|missing|expired|lapsed|inactive|revoked|suspended|denied|rejected|refused|declined|ineligible|disqualified|unqualified|failed|unsuccessful|pending|pursuing|studying|preparing|appl(?:ied|ying)|awaiting|waiting\s+(?:for|on)|seeking|planning\s+to|cannot|unable|unfamiliar|inexperienced|untrained|uncertified|(?:don|doesn|didn|haven|hasn|hadn|isn|aren|wasn|weren|won|wouldn|can|couldn|shouldn)['’]t)\b").unwrap()
    });
    static AFFIRM_NON_POSS_REQ_RE: LazyLock<Regex> = LazyLock::new(|| {
        Regex::new(r"(?i)\b(?:(?:role|job|position|title|project|team|company|client|employer|contract|agency|department|policy|compliance|program|regulation|law|standard|audit|work|assignment|posting|listing|description)\s+(?:also\s+)?(?:requires?|mandates?|demands?|needs?|expects?|recommends?|prefers?|calls?\s+for|mentions?|lists?|specifies?|asks?\s+for)|(?:am|is|are|was|were|be|been|['’]m|['’]re|['’]s)\s+(?:(?:also|still|currently)\s+)?(?:required|mandatory|needed|recommended|preferred|desired|expected|supposed|asked|told|instructed|obligated|mandated|encouraged|advised|slated|scheduled|due|eligible|qualified|able|willing|ready)\b|(?:need(?:s|ed)?|must|should|ought|have|had|has|want(?:s|ed)?|hope(?:s|d)?|plan(?:s|ned)?|intend(?:s|ed)?|aim(?:s|ed)?|expect(?:s|ed)?|wish(?:es|ed)?|try|tries|tried|attempt(?:s|ed)?|seek(?:s|ing)?|sought|look(?:s|ed|ing)?|would\s+like|will|shall|may|might|could|would)\s+(?:(?:also|still|soon|eventually)\s+)?(?:to\s+)?(?:be\s+)?(?:have|hold|possess|obtain|get|earn|acquire|maintain|know|learn|use|complete|pass|renew|apply|pursue|take|receive|grant(?:ed)?|award(?:ed)?|issue(?:d)?|approve(?:d)?|clear(?:ed)?|certif(?:y|ied))|required\s+(?:for|by|in|on|under)\b|yet\s+to\b|(?:discuss(?:ed|ing)?|mention(?:ed|ing)?|review(?:ed|ing)?|read(?:ing)?\s+about|heard\s+(?:of|about)|talk(?:ed|ing)?\s+about|spoke\s+about|speak(?:ing)?\s+about|ask(?:ed|ing)?\s+about|inquir(?:e|ed|ing)\s+about|familiariz(?:e|ed|ing)|explor(?:e|ed|ing)|research(?:ed|ing)?|evaluat(?:e|ed|ing)|compar(?:e|ed|ing)|consider(?:ed|ing)?|investigat(?:e|ed|ing)|learn(?:ed|ing)?\s+about|interested\s+in|curious\s+about|aware\s+of|on\s+my\s+(?:roadmap|radar|list)|target(?:s|ed|ing)?))\b").unwrap()
    });
    let mut lazy_affirmative_resume_words: Option<HashSet<String>> = None;
    let mut unrecognized_branch_status = |raw_branch: &str| -> (bool, bool) {
        let lower = raw_branch.to_lowercase();
        let tokens: Vec<&str> = PURE_WORD_RE
            .find_iter(&lower)
            .map(|m| m.as_str())
            .filter(|w| {
                !RESCUE_FILLER_WORDS.contains(*w)
                    && !matches!(
                        *w,
                        "active"
                            | "applicant"
                            | "applicants"
                            | "candidate"
                            | "candidates"
                            | "cert"
                            | "certificate"
                            | "certification"
                            | "certifications"
                            | "clearance"
                            | "clearances"
                            | "credential"
                            | "credentials"
                            | "current"
                            | "currently"
                            | "either"
                            | "hold"
                            | "holding"
                            | "maintain"
                            | "maintaining"
                            | "mandatory"
                            | "needed"
                            | "possess"
                            | "possessing"
                            | "valid"
                    )
            })
            .collect();
        if tokens.is_empty() {
            return (false, false);
        }
        // R18 `extras/mixed0_2`, `focus/must6`, `secondary/credit7_2`, `r18/alt2_0`,
        // R19 `r19/alt4`, `r19/alt7`, `r19/pass2`:
        // Verify credential requirements authoritatively via `credential_guard` first, then
        // verify all remaining substantive tokens appear in AFFIRMATIVE, non-denied, non-third-party,
        // non-obligation clauses of `resume`.
        if crate::guardrails::credential_guard::is_credential_requirement(raw_branch)
            && crate::guardrails::credential_guard::credential_guard(
                crate::types::Label::Supported,
                raw_branch,
                resume,
            )
            .label
                != crate::types::Label::Supported
        {
            return (true, false);
        }
        let words = lazy_affirmative_resume_words.get_or_insert_with(|| {
            // R21 `r21/b52`: Only treat a negated sentence as anaphoric to the immediately
            // preceding claim when `It/That/This/They/Both` is a STANDALONE pronoun subject
            // (`"It expired last year."`, `"That has been revoked."`), NOT a determiner before a
            // different named noun (`"That visa expired last year."`).
            static ANAPHORIC_NEG_START_RE: LazyLock<Regex> = LazyLock::new(|| {
                Regex::new(r"(?i)^(?:it|that|this|they|both)(?:['’](?:s|ve|d|re))?\s+(?:(?:has|have|had|is|are|was|were|did|do|does|will|would|been|recently|already|since|also|still|just|now|both|all|[a-z]+ly)\s+){0,3}(?:expired|lapsed|revoked|suspended|denied|rejected|cancell?ed|invalid(?:ated)?|inactive|void|missing|lost|stolen|not\b|never\b|no\s+longer\b)").unwrap()
            });
            let mut set = HashSet::new();
            let mut prev_tokens: Vec<String> = Vec::new();
            let mut pred_token_groups: Vec<Vec<String>> = Vec::new();
            for line in resume.lines() {
                for raw_clause in split_clauses(line) {
                    for pred in split_independent_verb_predicates(raw_clause) {
                        let p = pred.trim();
                        if p.is_empty() {
                            continue;
                        }
                        let is_neg_or_denied =
                            denial_cue_bytes(p).is_some() || AFFIRM_WORD_DENIAL_RE.is_match(p);
                        if is_neg_or_denied && ANAPHORIC_NEG_START_RE.is_match(p) {
                            // R20 `r19/pass2_14`: An anaphoric expiration/denial sentence
                            // (`"I have a passport. It expired last year."`) invalidates the
                            // immediately preceding predicate's tokens.
                            prev_tokens.clear();
                            continue;
                        }
                        if !prev_tokens.is_empty() {
                            pred_token_groups.push(std::mem::take(&mut prev_tokens));
                        }
                        if is_neg_or_denied
                            || has_third_party_actor(p)
                            || AFFIRM_NON_POSS_REQ_RE.is_match(p)
                        {
                            continue;
                        }
                        let (cleaned, _) = split_contrastive_skill_exclusions(p);
                        let cl = cleaned.to_lowercase();
                        prev_tokens = PURE_WORD_RE
                            .find_iter(&cl)
                            .map(|m| m.as_str().to_string())
                            .collect();
                    }
                }
            }
            if !prev_tokens.is_empty() {
                pred_token_groups.push(prev_tokens);
            }
            for grp in pred_token_groups {
                for tok in grp {
                    set.insert(tok);
                }
            }
            set
        });
        let all_in_resume = tokens.iter().all(|t| words.contains(*t));
        (true, all_in_resume)
    };

    let req_needs_prod = PRODUCTION_REQUIREMENT_RE.is_match(requirement);
    let req_needs_paid_or_work_tenure =
        PAID_OR_EMPLOYMENT_REQ_RE.is_match(requirement) || minimum_years(requirement).is_some();

    // Preserve top-level mandatory conjunct clauses BEFORE choosing any OR parsing strategy
    // (duration OR, parenthesized OR, or plain OR), so a mandatory skill clause such as
    // `"Python required, Rust or Go is required."` or `"Besides the mandatory 8 years of Python
    // experience, CISSP or 5 years of Rust is required."` can never be merged into an optional
    // alternative branch.
    let peeled_req = peel_outer_parens(requirement);
    let mandatory_clauses =
        crate::guardrails::credential_guard::split_mandatory_clause_boundaries(peeled_req);
    let mut mandatory_shared: Vec<Vec<VersionedSkillItem>> = Vec::new();
    let mut or_clause_candidates: Vec<&str> = Vec::new();
    if mandatory_clauses.len() >= 2 {
        for clause in mandatory_clauses {
            let clause_or = split_depth_zero_or(peel_outer_parens(clause));
            if clause_or.len() >= 2 || split_top_level_parenthesized_or_branches(clause).is_some() {
                or_clause_candidates.push(clause);
            } else {
                mandatory_shared.extend(required_skill_groups_versioned(clause));
            }
        }
    } else {
        or_clause_candidates.push(peeled_req);
    }
    let deduped_mandatory_shared = dedup_skill_groups(mandatory_shared);
    let active_or_target = if or_clause_candidates.len() == 1 {
        Some(or_clause_candidates[0])
    } else {
        None
    };

    let duration_split = active_or_target.and_then(split_or_duration_branches);
    let paren_or_split = if duration_split.is_some() {
        None
    } else {
        active_or_target.and_then(split_top_level_parenthesized_or_branches)
    };
    let mut shared_groups: Vec<Vec<VersionedSkillItem>> = Vec::new();
    let mut branch_shared_sets: Vec<Vec<Vec<VersionedSkillItem>>> = Vec::new();
    let req_branches: Vec<SkillBranch> = if let Some(dsplit) = duration_split {
        let outer_needs_prod = PRODUCTION_REQUIREMENT_RE.is_match(dsplit.prefix)
            || PRODUCTION_REQUIREMENT_RE.is_match(dsplit.suffix);
        let outer_needs_paid = PAID_OR_EMPLOYMENT_REQ_RE.is_match(dsplit.prefix)
            || PAID_OR_EMPLOYMENT_REQ_RE.is_match(dsplit.suffix);
        let mut combined_shared = deduped_mandatory_shared.clone();
        if !dsplit.prefix.is_empty() {
            combined_shared.extend(required_skill_groups_versioned(dsplit.prefix));
        }
        if !dsplit.suffix.is_empty() {
            combined_shared.extend(required_skill_groups_versioned(dsplit.suffix));
        }
        let deduped_shared = dedup_skill_groups(combined_shared);
        let mut parsed: Vec<SkillBranch> = Vec::new();
        for b in dsplit.branches {
            let b_needs_prod = outer_needs_prod || PRODUCTION_REQUIREMENT_RE.is_match(b);
            let b_needs_paid = outer_needs_paid
                || PAID_OR_EMPLOYMENT_REQ_RE.is_match(b)
                || minimum_years(b).is_some();
            // R16 `logic7_2,8_2` & R17 Inner O(P + B) memory: Preserve nested parenthesized OR
            // grouping inside a duration branch WITHOUT cloning `sub_prefix`/`sub_suffix` per arm.
            if let Some(sub_split) = split_top_level_parenthesized_or_branches(b) {
                let mut sub_shared = Vec::new();
                if !sub_split.prefix.is_empty() {
                    sub_shared.extend(required_skill_groups_versioned(sub_split.prefix));
                }
                if !sub_split.suffix.is_empty() {
                    sub_shared.extend(required_skill_groups_versioned(sub_split.suffix));
                }
                let sub_shared = dedup_skill_groups(sub_shared);
                let shared_set_idx = if sub_shared.is_empty() {
                    None
                } else {
                    let idx = branch_shared_sets.len();
                    branch_shared_sets.push(sub_shared);
                    Some(idx)
                };
                for sb in sub_split.branches {
                    let sb_groups = required_skill_groups_versioned(sb);
                    if sb_groups.is_empty() {
                        let (unrec, unrec_present) = unrecognized_branch_status(sb);
                        if unrec {
                            parsed.push(SkillBranch {
                                groups: Vec::new(),
                                shared_set_idx,
                                needs_prod: b_needs_prod,
                                needs_paid: b_needs_paid,
                                unrecognized_only: true,
                                unrecognized_present: unrec_present,
                            });
                        }
                    } else {
                        parsed.push(SkillBranch {
                            groups: sb_groups,
                            shared_set_idx,
                            needs_prod: b_needs_prod,
                            needs_paid: b_needs_paid,
                            unrecognized_only: false,
                            unrecognized_present: false,
                        });
                    }
                }
            } else {
                let groups = required_skill_groups_versioned(b);
                if groups.is_empty() {
                    let (unrec, unrec_present) = unrecognized_branch_status(b);
                    if unrec {
                        parsed.push(SkillBranch {
                            groups: Vec::new(),
                            shared_set_idx: None,
                            needs_prod: b_needs_prod,
                            needs_paid: b_needs_paid,
                            unrecognized_only: true,
                            unrecognized_present: unrec_present,
                        });
                    }
                } else {
                    parsed.push(SkillBranch {
                        groups,
                        shared_set_idx: None,
                        needs_prod: b_needs_prod,
                        needs_paid: b_needs_paid,
                        unrecognized_only: false,
                        unrecognized_present: false,
                    });
                }
            }
        }
        if parsed.len() >= 2 {
            shared_groups = deduped_shared;
            parsed
        } else {
            branch_shared_sets.clear();
            let single = required_skill_groups_versioned(requirement);
            if single.is_empty() {
                Vec::new()
            } else {
                vec![SkillBranch {
                    groups: single,
                    shared_set_idx: None,
                    needs_prod: req_needs_prod,
                    needs_paid: req_needs_paid_or_work_tenure,
                    unrecognized_only: false,
                    unrecognized_present: false,
                }]
            }
        }
    } else if let Some(split) = paren_or_split {
        // Store shared prefix and suffix groups ONCE in `shared_groups` (NEVER cloned per arm).
        let mut combined_shared = deduped_mandatory_shared.clone();
        if !split.prefix.is_empty() {
            combined_shared.extend(required_skill_groups_versioned(split.prefix));
        }
        if !split.suffix.is_empty() {
            combined_shared.extend(required_skill_groups_versioned(split.suffix));
        }
        let deduped_shared = dedup_skill_groups(combined_shared);
        let parsed: Vec<SkillBranch> = split
            .branches
            .iter()
            .filter_map(|b| {
                let groups = required_skill_groups_versioned(b);
                let b_needs_prod = req_needs_prod || PRODUCTION_REQUIREMENT_RE.is_match(b);
                let b_needs_paid = req_needs_paid_or_work_tenure
                    || PAID_OR_EMPLOYMENT_REQ_RE.is_match(b)
                    || minimum_years(b).is_some();
                if groups.is_empty() {
                    let (unrec, unrec_present) = unrecognized_branch_status(b);
                    if unrec {
                        Some(SkillBranch {
                            groups: Vec::new(),
                            shared_set_idx: None,
                            needs_prod: b_needs_prod,
                            needs_paid: b_needs_paid,
                            unrecognized_only: true,
                            unrecognized_present: unrec_present,
                        })
                    } else {
                        None
                    }
                } else {
                    Some(SkillBranch {
                        groups,
                        shared_set_idx: None,
                        needs_prod: b_needs_prod,
                        needs_paid: b_needs_paid,
                        unrecognized_only: false,
                        unrecognized_present: false,
                    })
                }
            })
            .collect();
        if parsed.len() >= 2 {
            shared_groups = deduped_shared;
            parsed
        } else {
            let single = required_skill_groups_versioned(requirement);
            if single.is_empty() {
                Vec::new()
            } else {
                vec![SkillBranch {
                    groups: single,
                    shared_set_idx: None,
                    needs_prod: req_needs_prod,
                    needs_paid: req_needs_paid_or_work_tenure,
                    unrecognized_only: false,
                    unrecognized_present: false,
                }]
            }
        }
    } else {
        // Handle unparenthesized mixed recognized + unrecognized OR alternatives (e.g.,
        // `"Experience with Python or COBOL"`) consistently with parenthesized OR branches
        // while keeping pure recognized OR requirements (`"Python or Rust"`) on the single-branch path.
        let mut mixed_parsed: Vec<SkillBranch> = Vec::new();
        let mut saw_recognized = false;
        let mut saw_unrecognized = false;
        if let Some(or_clause) = active_or_target {
            if has_skill_alternative(or_clause) {
                let plain_or = split_depth_zero_or(peel_outer_parens(or_clause));
                if plain_or.len() >= 2 {
                    for raw_arm in plain_or {
                        let arm_parts: Vec<&str> = if raw_arm.trim_end().ends_with(',') {
                            raw_arm
                                .split(',')
                                .map(str::trim)
                                .filter(|s| !s.is_empty())
                                .collect()
                        } else {
                            vec![raw_arm]
                        };
                        for b in arm_parts {
                            let groups = required_skill_groups_versioned(b);
                            let b_needs_prod =
                                req_needs_prod || PRODUCTION_REQUIREMENT_RE.is_match(b);
                            let b_needs_paid = req_needs_paid_or_work_tenure
                                || PAID_OR_EMPLOYMENT_REQ_RE.is_match(b)
                                || minimum_years(b).is_some();
                            if groups.is_empty() {
                                let (unrec, unrec_present) = unrecognized_branch_status(b);
                                if unrec {
                                    saw_unrecognized = true;
                                    mixed_parsed.push(SkillBranch {
                                        groups: Vec::new(),
                                        shared_set_idx: None,
                                        needs_prod: b_needs_prod,
                                        needs_paid: b_needs_paid,
                                        unrecognized_only: true,
                                        unrecognized_present: unrec_present,
                                    });
                                }
                            } else {
                                saw_recognized = true;
                                mixed_parsed.push(SkillBranch {
                                    groups,
                                    shared_set_idx: None,
                                    needs_prod: b_needs_prod,
                                    needs_paid: b_needs_paid,
                                    unrecognized_only: false,
                                    unrecognized_present: false,
                                });
                            }
                        }
                    }
                }
            }
        }
        if saw_recognized && saw_unrecognized && mixed_parsed.len() >= 2 {
            shared_groups = deduped_mandatory_shared;
            mixed_parsed
        } else {
            let single = required_skill_groups_versioned(requirement);
            if single.is_empty() {
                Vec::new()
            } else {
                vec![SkillBranch {
                    groups: single,
                    shared_set_idx: None,
                    needs_prod: req_needs_prod,
                    needs_paid: req_needs_paid_or_work_tenure,
                    unrecognized_only: false,
                    unrecognized_present: false,
                }]
            }
        }
    };

    let req_groups_versioned: Vec<Vec<VersionedSkillItem>> =
        if req_branches.len() == 1 && shared_groups.is_empty() && branch_shared_sets.is_empty() {
            req_branches[0].groups.clone()
        } else {
            required_skill_groups_versioned(requirement)
        };
    let req_groups: Vec<Vec<String>> = req_groups_versioned
        .iter()
        .map(|g| {
            let mut ids = Vec::new();
            let mut seen = HashSet::new();
            for item in g {
                if seen.insert(item.id.clone()) {
                    ids.push(item.id.clone());
                }
            }
            ids
        })
        .collect();

    let non_negated_any: HashSet<String> = mentions
        .iter()
        .filter(|m| m.class_name != MentionClass::Negated && !m.id.is_empty())
        .map(|m| m.id.clone())
        .collect();
    let non_negated_ids: HashSet<String> = expand_verified_skills(&non_negated_any)
        .into_iter()
        .collect();

    let prod_work: HashSet<String> = mentions
        .iter()
        .filter(|m| {
            m.class_name == MentionClass::AffirmativeWork
                && m.production_clause
                && !m.third_party
                && !m.id.is_empty()
        })
        .map(|m| m.id.clone())
        .collect();
    let prod_work_ids: HashSet<String> = expand_verified_skills(&prod_work).into_iter().collect();

    // M-R10-3, H-R11-3, H-R12-13: Filter denials by compatible required version and branch scope.
    // Only DIRECT affirmative evidence (`work` / `prod_work`, NOT implied children such as
    // `GraphQL -> REST` or `C# -> C`) can repair an explicit denial of a parent skill.
    let denial_matches_item =
        |rec: &DenialRecord, item: &VersionedSkillItem, needs_prod: bool| -> bool {
            if rec.id != item.id {
                return false;
            }
            let scope_applies = needs_prod
                || !rec.prod_only
                || (!rec.id.is_empty() && !non_negated_any.contains(&rec.id));
            if !scope_applies {
                return false;
            }
            match (&rec.version_parts, &item.version_parts) {
                (Some(d_ver), Some(r_ver)) => version_satisfies(d_ver, r_ver, item.at_least, false),
                _ => true,
            }
        };
    let item_has_any_applicable_denial = |item: &VersionedSkillItem, needs_prod: bool| -> bool {
        denial_records
            .iter()
            .any(|rec| denial_matches_item(rec, item, needs_prod))
    };
    let item_has_unrepaired_denial = |item: &VersionedSkillItem, needs_prod: bool| -> bool {
        let mut saw_prod_only = false;
        let mut saw_general = false;
        for rec in &denial_records {
            if denial_matches_item(rec, item, needs_prod) {
                if rec.prod_only {
                    saw_prod_only = true;
                } else {
                    saw_general = true;
                }
            }
        }
        if !saw_prod_only && !saw_general {
            return false;
        }
        let has_direct_affirmative_match = |check_prod: bool| -> bool {
            let base = if check_prod {
                prod_work.contains(&item.id)
            } else {
                work.contains(&item.id)
            };
            if !base {
                return false;
            }
            if let Some(ref req_ver) = item.version_parts {
                let ver_list = if check_prod {
                    prod_versions.get(&item.id)
                } else {
                    work_versions.get(&item.id)
                };
                ver_list.is_some_and(|vs| {
                    vs.iter()
                        .any(|v| version_satisfies(v, req_ver, item.at_least, true))
                })
            } else {
                true
            }
        };
        if needs_prod && saw_prod_only && !saw_general {
            !has_direct_affirmative_match(true)
        } else {
            !has_direct_affirmative_match(false)
        }
    };

    // H-R10-3, M-R11-3, R14 & R15 Version precision: Separate qualifying work/production versions
    // from hobby/education/inventory/staging versions. Non-work versions NEVER satisfy a
    // production, paid, or duration-scoped version requirement (`focus/version0_1`, `version0_4`).
    let item_has_version_mismatch =
        |item: &VersionedSkillItem, needs_prod: bool, needs_paid: bool| -> bool {
            let Some(ref req_ver) = item.version_parts else {
                return false;
            };
            let req_minor_precision = req_ver.len() >= 2;
            let satisfies_any = |vs: &[Vec<u32>]| {
                vs.iter()
                    .any(|v| version_satisfies(v, req_ver, item.at_least, req_minor_precision))
            };
            if needs_prod {
                if let Some(pvs) = prod_versions.get(&item.id) {
                    if !pvs.is_empty() {
                        return !satisfies_any(pvs);
                    }
                }
                if let Some(wvs) = work_versions.get(&item.id) {
                    if !wvs.is_empty() {
                        return !satisfies_any(wvs);
                    }
                }
                work_ids.contains(&item.id) || non_negated_ids.contains(&item.id)
            } else if needs_paid {
                if let Some(wvs) = work_versions.get(&item.id) {
                    if !wvs.is_empty() {
                        return !satisfies_any(wvs);
                    }
                }
                work_ids.contains(&item.id) || non_negated_ids.contains(&item.id)
            } else if let Some(wvs) = work_versions.get(&item.id) {
                !wvs.is_empty() && !satisfies_any(wvs)
            } else if non_work_versions
                .get(&item.id)
                .is_some_and(|nvs| !nvs.is_empty())
            {
                !satisfies_any(&non_work_versions[&item.id])
            } else {
                work_ids.contains(&item.id) || non_negated_ids.contains(&item.id)
            }
        };
    let item_only_non_prod_version = |item: &VersionedSkillItem, needs_prod: bool| -> bool {
        let Some(ref req_ver) = item.version_parts else {
            return false;
        };
        if !needs_prod {
            return false;
        }
        let prod_matches = prod_versions.get(&item.id).is_some_and(|pvs| {
            pvs.iter()
                .any(|v| version_satisfies(v, req_ver, item.at_least, true))
        });
        let non_work_has_version = non_work_versions
            .get(&item.id)
            .is_some_and(|nvs| !nvs.is_empty());
        !prod_matches && non_work_has_version
    };
    // H-R11-10 & R14 `env13..17`: Treat explicit non-production environment mentions (staging,
    // UAT, dev environment, local testing/dev, unit tests, sandbox, inventory) consistently for
    // production branches — including through skill implications (`Django in staging` -> `Python`)
    // — while keeping `present_in_work` intact for generic work branches.
    let mention_covers_skill = |m: &Mention, skill_id: &str| -> bool {
        !m.id.is_empty()
            && (m.id == skill_id
                || expand_verified_skills([m.id.as_str()])
                    .iter()
                    .any(|exp| exp == skill_id))
    };
    let item_is_non_prod_only = |skill_id: &str| -> bool {
        let skill_mentions: Vec<&Mention> = mentions
            .iter()
            .filter(|m| m.class_name != MentionClass::Negated && mention_covers_skill(m, skill_id))
            .collect();
        !skill_mentions.is_empty()
            && skill_mentions.iter().all(|m| m.non_prod_scoped)
            && !prod_work_ids.contains(skill_id)
    };
    let item_eligible_for_group = |item: &VersionedSkillItem,
                                   group_has_any_prod: bool,
                                   needs_prod: bool,
                                   needs_paid: bool|
     -> bool {
        if item_has_unrepaired_denial(item, needs_prod) {
            return false;
        }
        if needs_prod {
            if item_is_non_prod_only(&item.id) || item_only_non_prod_version(item, true) {
                return false;
            }
            let item_prod_denied = denial_records
                .iter()
                .any(|rec| rec.prod_only && denial_matches_item(rec, item, true));
            if item_prod_denied || group_has_any_prod {
                prod_work_ids.contains(&item.id)
            } else {
                work_ids.contains(&item.id)
            }
        } else if needs_paid {
            // H-R11-4: Paid/employment/duration branches MUST have qualifying work evidence
            // (`work_ids`), never accepting ExcludedNonWork or Inventory as satisfying a branch.
            work_ids.contains(&item.id)
        } else {
            work_ids.contains(&item.id) || non_negated_ids.contains(&item.id)
        }
    };

    let group_cleanly_satisfied =
        |group: &[VersionedSkillItem], needs_prod: bool, needs_paid: bool| -> bool {
            let group_has_any_prod = group.iter().any(|it| prod_work_ids.contains(&it.id));
            group.iter().any(|item| {
                item_eligible_for_group(item, group_has_any_prod, needs_prod, needs_paid)
                    && !item_has_version_mismatch(item, needs_prod, needs_paid)
            })
        };
    // Precompute satisfaction ONCE for `shared_groups` and each `branch_shared_sets[idx]` across
    // all 4 `(needs_prod, needs_paid)` states so evaluating B branches never repeats O(P) work.
    let eval_sat_table = |groups: &[Vec<VersionedSkillItem>]| -> [bool; 4] {
        [
            groups
                .iter()
                .all(|g| group_cleanly_satisfied(g, false, false)),
            groups
                .iter()
                .all(|g| group_cleanly_satisfied(g, false, true)),
            groups
                .iter()
                .all(|g| group_cleanly_satisfied(g, true, false)),
            groups
                .iter()
                .all(|g| group_cleanly_satisfied(g, true, true)),
        ]
    };
    let shared_sat_table = eval_sat_table(&shared_groups);
    let sub_shared_sat_tables: Vec<[bool; 4]> = branch_shared_sets
        .iter()
        .map(|s| eval_sat_table(s))
        .collect();
    let branch_shared_satisfied = |branch: &SkillBranch| -> bool {
        let idx = (usize::from(branch.needs_prod) << 1) | usize::from(branch.needs_paid);
        shared_sat_table[idx]
            && branch
                .shared_set_idx
                .is_none_or(|si| sub_shared_sat_tables[si][idx])
    };

    let branch_cleanly_satisfied = |branch: &SkillBranch| -> bool {
        if branch.unrecognized_only || branch.groups.is_empty() {
            return false;
        }
        branch_shared_satisfied(branch)
            && branch
                .groups
                .iter()
                .all(|group| group_cleanly_satisfied(group, branch.needs_prod, branch.needs_paid))
    };
    let any_branch_cleanly_satisfied = req_branches.iter().any(branch_cleanly_satisfied);

    let mut rules: Vec<String> = Vec::new();
    let mut emitted_ver_mismatch: HashSet<String> = HashSet::new();
    if !any_branch_cleanly_satisfied {
        let mut checked_shared_ver = [false; 4];
        let mut checked_sub_shared_ver: Vec<[bool; 4]> = vec![[false; 4]; branch_shared_sets.len()];
        for branch in &req_branches {
            let mode_idx = (usize::from(branch.needs_prod) << 1) | usize::from(branch.needs_paid);
            if !checked_shared_ver[mode_idx] {
                checked_shared_ver[mode_idx] = true;
                for group in &shared_groups {
                    if group_cleanly_satisfied(group, branch.needs_prod, branch.needs_paid) {
                        continue;
                    }
                    for item in group {
                        if item_has_version_mismatch(item, branch.needs_prod, branch.needs_paid)
                            && emitted_ver_mismatch.insert(item.id.clone())
                        {
                            rules.push(format!("major_version_mismatch:{}", item.id));
                        }
                    }
                }
            }
            if let Some(si) = branch.shared_set_idx {
                if !checked_sub_shared_ver[si][mode_idx] {
                    checked_sub_shared_ver[si][mode_idx] = true;
                    for group in &branch_shared_sets[si] {
                        if group_cleanly_satisfied(group, branch.needs_prod, branch.needs_paid) {
                            continue;
                        }
                        for item in group {
                            if item_has_version_mismatch(item, branch.needs_prod, branch.needs_paid)
                                && emitted_ver_mismatch.insert(item.id.clone())
                            {
                                rules.push(format!("major_version_mismatch:{}", item.id));
                            }
                        }
                    }
                }
            }
            for group in &branch.groups {
                if group_cleanly_satisfied(group, branch.needs_prod, branch.needs_paid) {
                    continue;
                }
                for item in group {
                    if item_has_version_mismatch(item, branch.needs_prod, branch.needs_paid)
                        && emitted_ver_mismatch.insert(item.id.clone())
                    {
                        rules.push(format!("major_version_mismatch:{}", item.id));
                    }
                }
            }
        }
    }

    // H-R9-6, H-R10-7, H-R11-4, H-R12-9, H-R13-8: For paid/professional/employment or
    // duration-scoped branches, cap when NO branch is cleanly satisfied and all mentions
    // (including implied children like `Django -> Python`) of any mandatory group appear ONLY in
    // `{ExcludedNonWork, Inventory}` (including `Personal Projects`).
    if req_branches.iter().any(|b| b.needs_paid) {
        let group_is_non_work_only = |group: &[VersionedSkillItem]| -> bool {
            let group_mentions: Vec<&Mention> = mentions
                .iter()
                .filter(|m| {
                    !m.id.is_empty()
                        && (group.iter().any(|it| it.id == m.id)
                            || expand_verified_skills([m.id.as_str()])
                                .iter()
                                .any(|exp| group.iter().any(|it| it.id == *exp)))
                })
                .collect();
            !group_mentions.is_empty()
                && group_mentions
                    .iter()
                    .any(|m| m.class_name == MentionClass::ExcludedNonWork)
                && group_mentions.iter().all(|m| {
                    matches!(
                        m.class_name,
                        MentionClass::ExcludedNonWork | MentionClass::Inventory
                    )
                })
                && !group.iter().any(|it| work_ids.contains(&it.id))
        };
        let shared_non_work_only = shared_groups.iter().any(|g| group_is_non_work_only(g));
        let sub_shared_non_work_only: Vec<bool> = branch_shared_sets
            .iter()
            .map(|s| s.iter().any(|g| group_is_non_work_only(g)))
            .collect();
        let branch_has_non_work_only_group = |branch: &SkillBranch| -> bool {
            branch.needs_paid
                && (shared_non_work_only
                    || branch
                        .shared_set_idx
                        .is_some_and(|si| sub_shared_non_work_only[si])
                    || branch.groups.iter().any(|g| group_is_non_work_only(g)))
        };
        if !any_branch_cleanly_satisfied && req_branches.iter().any(branch_has_non_work_only_group)
        {
            rules.push("non_work_only_scope_cap".to_string());
        }
    }

    // Group-aware & branch-aware negation: a mandatory group fires explicit denial when every
    // alternative in that group has an unrepaired compatible denial; in multi-branch DNF,
    // explicit denial fires only when EVERY skill-bearing branch has a denied group and no branch
    // is satisfied (an `unrecognized_only` credential/non-skill arm such as `(CISSP and an active
    // passport)` in `focus/must6` or `(CISSP and PMP)` in `secondary/credit7_2` cannot suppress
    // explicit skill denial — `pipeline.rs` overrides it only when `satisfied_by_credential_alternative`
    // proves the credential arm!).
    let group_has_explicit_denial = |group: &[VersionedSkillItem], needs_prod: bool| -> bool {
        if group.len() == 1 {
            item_has_unrepaired_denial(&group[0], needs_prod)
        } else {
            group
                .iter()
                .all(|it| item_has_unrepaired_denial(it, needs_prod))
        }
    };
    let shared_explicit_denial = [
        shared_groups
            .iter()
            .any(|g| group_has_explicit_denial(g, false)),
        shared_groups
            .iter()
            .any(|g| group_has_explicit_denial(g, true)),
    ];
    let sub_shared_explicit_denial: Vec<[bool; 2]> = branch_shared_sets
        .iter()
        .map(|s| {
            [
                s.iter().any(|g| group_has_explicit_denial(g, false)),
                s.iter().any(|g| group_has_explicit_denial(g, true)),
            ]
        })
        .collect();

    let mut production_affirmative = false;
    if req_branches.iter().any(|b| b.needs_prod) {
        // H-R11-10 & H-R12-13: Apply `non_production_scope_cap` ONLY when NO branch (including
        // non-production OR branches) is cleanly satisfied AND a production-requiring branch has
        // only non-production-scoped mentions or non-production version evidence.
        let group_is_non_prod = |group: &[VersionedSkillItem]| -> bool {
            let group_mentions: Vec<&Mention> = mentions
                .iter()
                .filter(|m| {
                    m.class_name != MentionClass::Negated
                        && group.iter().any(|it| mention_covers_skill(m, &it.id))
                })
                .collect();
            let all_non_prod_scoped = !group_mentions.is_empty()
                && group_mentions.iter().all(|m| m.non_prod_scoped)
                && !group.iter().any(|it| prod_work_ids.contains(&it.id));
            let only_non_prod_ver = group.iter().all(|it| item_only_non_prod_version(it, true));
            all_non_prod_scoped || only_non_prod_ver
        };
        let shared_non_prod = shared_groups.iter().any(|g| group_is_non_prod(g));
        let sub_shared_non_prod: Vec<bool> = branch_shared_sets
            .iter()
            .map(|s| s.iter().any(|g| group_is_non_prod(g)))
            .collect();
        let branch_has_non_prod_group = |branch: &SkillBranch| -> bool {
            branch.needs_prod
                && (shared_non_prod
                    || branch
                        .shared_set_idx
                        .is_some_and(|si| sub_shared_non_prod[si])
                    || branch.groups.iter().any(|g| group_is_non_prod(g)))
        };
        if !any_branch_cleanly_satisfied && req_branches.iter().any(branch_has_non_prod_group) {
            rules.push("non_production_scope_cap".to_string());
        }
        let blocked_by_scope = rules.iter().any(|r| {
            r.starts_with("major_version_mismatch:")
                || r == "non_production_scope_cap"
                || r == "non_work_only_scope_cap"
        });
        let scope_blocked = minimum_years(requirement).is_some()
            || PRODUCTION_BLOCKING_SCOPE_RE.is_match(requirement);
        if !blocked_by_scope && !scope_blocked {
            let affirmative_item = |item: &VersionedSkillItem| {
                !item_has_any_applicable_denial(item, true)
                    && !item_has_version_mismatch(item, true, false)
                    && !item_only_non_prod_version(item, true)
                    && mentions.iter().any(|m| {
                        if m.id != item.id
                            || m.class_name != MentionClass::AffirmativeWork
                            || !m.production_clause
                            || m.third_party
                        {
                            return false;
                        }
                        if let Some(ref req_ver) = item.version_parts {
                            m.version
                                .as_deref()
                                .and_then(parse_version_parts)
                                .is_some_and(|obs| {
                                    version_satisfies(&obs, req_ver, item.at_least, true)
                                })
                        } else {
                            true
                        }
                    })
            };
            let shared_affirmative = shared_groups
                .iter()
                .all(|group| group.iter().any(affirmative_item));
            let sub_shared_affirmative: Vec<bool> = branch_shared_sets
                .iter()
                .map(|s| s.iter().all(|group| group.iter().any(affirmative_item)))
                .collect();
            production_affirmative = shared_affirmative
                && req_branches.iter().any(|branch| {
                    branch.needs_prod
                        && !branch.unrecognized_only
                        && !branch.groups.is_empty()
                        && branch
                            .shared_set_idx
                            .is_none_or(|si| sub_shared_affirmative[si])
                        && branch
                            .groups
                            .iter()
                            .all(|group| group.iter().any(affirmative_item))
                });
        }
    }

    let any_unrecognized_branch_present = req_branches.iter().any(|b| {
        b.unrecognized_only
            && b.unrecognized_present
            && !shared_explicit_denial[usize::from(b.needs_prod)]
            && !b
                .shared_set_idx
                .is_some_and(|si| sub_shared_explicit_denial[si][usize::from(b.needs_prod)])
    });
    let skill_bearing_branches = req_branches.iter().any(|b| !b.unrecognized_only);
    let explicit = if skill_bearing_branches {
        !any_branch_cleanly_satisfied
            && !any_unrecognized_branch_present
            && req_branches
                .iter()
                .filter(|b| !b.unrecognized_only)
                .all(|b| {
                    shared_explicit_denial[usize::from(b.needs_prod)]
                        || b.shared_set_idx.is_some_and(|si| {
                            sub_shared_explicit_denial[si][usize::from(b.needs_prod)]
                        })
                        || b.groups
                            .iter()
                            .any(|g| group_has_explicit_denial(g, b.needs_prod))
                })
    } else if !required_map.is_empty() {
        !has_skill_alternative(requirement)
            && required_order.iter().any(|id| {
                item_has_unrepaired_denial(
                    &VersionedSkillItem {
                        id: id.clone(),
                        version_parts: None,
                        at_least: false,
                    },
                    req_needs_prod,
                )
            })
    } else {
        denial_records
            .iter()
            .any(|rec| rec.id.is_empty() && (req_needs_prod || !rec.prod_only))
    };

    let mut implied_rescue: Vec<EvidenceSpan> = Vec::new();
    let any_required_group_denied = req_groups_versioned.iter().any(|g| {
        g.iter()
            .any(|it| item_has_any_applicable_denial(it, req_needs_prod))
            && !g.iter().any(|it| {
                !item_has_any_applicable_denial(it, req_needs_prod)
                    && if req_needs_prod {
                        prod_work_ids.contains(&it.id)
                    } else {
                        work_ids.contains(&it.id)
                    }
            })
    });
    // H-R12-16: Never fire child->parent implied rescue (`Spring Boot -> Java`, `Django -> Python`)
    // when the requirement specifies a parent version (`Java 17`, `Python 3.10+`) because a child
    // mention without an explicit parent version cannot prove the required version.
    let any_required_version_constraint = req_groups_versioned
        .iter()
        .flatten()
        .any(|it| it.version_parts.is_some());
    let rescue_blocked = req_groups.is_empty()
        || req_branches.len() >= 2
        || any_required_group_denied
        || any_required_version_constraint
        || !is_pure_skill_requirement(requirement, &required_matches)
        || minimum_years(requirement).is_some()
        || RESCUE_BLOCKING_SCOPE_RE.is_match(requirement)
        || rules
            .iter()
            .any(|r| r.starts_with("major_version_mismatch:") || r == "non_production_scope_cap");

    if !rescue_blocked {
        let work_mentions: Vec<&Mention> = mentions
            .iter()
            .filter(|m| {
                m.class_name == MentionClass::AffirmativeWork && !m.id.is_empty() && !m.third_party
            })
            .collect();
        let mut coverage: HashMap<&str, Vec<&Mention>> = HashMap::new();
        for pid in &required_order {
            let covers: Vec<&Mention> = work_mentions
                .iter()
                .copied()
                .filter(|m| {
                    let expanded = expand_verified_skills([m.id.as_str()]);
                    expanded.iter().any(|e| e == pid) && (!req_needs_prod || m.production_clause)
                })
                .collect();
            coverage.insert(pid.as_str(), covers);
        }
        let all_satisfied = req_groups.iter().all(|group| {
            group
                .iter()
                .any(|pid| coverage.get(pid.as_str()).is_some_and(|v| !v.is_empty()))
        });
        let satisfied: Vec<&str> = required_order
            .iter()
            .map(String::as_str)
            .filter(|pid| coverage.get(pid).is_some_and(|v| !v.is_empty()))
            .collect();
        let via_child = satisfied
            .iter()
            .any(|&pid| coverage[pid].iter().any(|m| m.id != pid));
        if all_satisfied && via_child {
            let mut all_cov: Vec<&Mention> = satisfied
                .iter()
                .flat_map(|&pid| coverage[pid].iter().copied())
                .collect();
            all_cov.sort_by_key(|m| (m.line_char_start, m.line_char_end));
            let mut seen = HashSet::new();
            for mention in all_cov {
                if seen.insert((mention.line_char_start, mention.line_char_end)) {
                    implied_rescue.push(EvidenceSpan {
                        quote: rindex
                            .slice(resume, mention.line_char_start, mention.line_char_end)
                            .to_string(),
                        char_start: mention.line_char_start,
                        char_end: mention.line_char_end,
                        line_number: mention.line_number,
                        attention_mass: 0.0,
                        source: EvidenceSource::Neural,
                    });
                    if implied_rescue.len() == 3 {
                        break;
                    }
                }
            }
        }
    }

    let any_branch_needs_prod = req_branches.iter().any(|b| b.needs_prod);
    let any_branch_non_prod = req_branches.iter().any(|b| !b.needs_prod);
    let out_denials: Vec<EvidenceSpan> = if explicit {
        let mut seen_lines = HashSet::new();
        let mut spans = Vec::new();
        for rec in &denial_records {
            let relevant = if !req_branches.is_empty() {
                shared_groups.iter().flatten().any(|it| {
                    (any_branch_needs_prod && denial_matches_item(rec, it, true))
                        || (any_branch_non_prod && denial_matches_item(rec, it, false))
                }) || branch_shared_sets.iter().flatten().flatten().any(|it| {
                    (any_branch_needs_prod && denial_matches_item(rec, it, true))
                        || (any_branch_non_prod && denial_matches_item(rec, it, false))
                }) || req_branches.iter().any(|b| {
                    b.groups
                        .iter()
                        .flatten()
                        .any(|it| denial_matches_item(rec, it, b.needs_prod))
                })
            } else {
                rec.id.is_empty() || required_map.contains_key(&rec.id)
            };
            if relevant && seen_lines.insert(rec.line_number) {
                spans.push(EvidenceSpan {
                    quote: rindex
                        .slice(resume, rec.char_start, rec.char_end)
                        .to_string(),
                    char_start: rec.char_start,
                    char_end: rec.char_end,
                    line_number: rec.line_number,
                    attention_mass: 0.0,
                    source: EvidenceSource::ExplicitDenial,
                });
                if spans.len() == 3 {
                    break;
                }
            }
        }
        spans
    } else {
        Vec::new()
    };

    // Detect when all required skill groups are affirmatively satisfied in work (and production
    // when required), zero required skills are denied, AND the resume contains a negated mention
    // of a different (non-required) skill that can mislead a neural model into `Contradicted`.
    let has_other_skill_negation = mentions.iter().any(|m| {
        m.class_name == MentionClass::Negated
            && !m.id.is_empty()
            && !required_map.contains_key(&m.id)
    });
    let shared_work_sat = [
        shared_groups
            .iter()
            .all(|g| g.iter().any(|it| work_ids.contains(&it.id))),
        shared_groups
            .iter()
            .all(|g| g.iter().any(|it| prod_work_ids.contains(&it.id))),
    ];
    let sub_shared_work_sat: Vec<[bool; 2]> = branch_shared_sets
        .iter()
        .map(|s| {
            [
                s.iter()
                    .all(|g| g.iter().any(|it| work_ids.contains(&it.id))),
                s.iter()
                    .all(|g| g.iter().any(|it| prod_work_ids.contains(&it.id))),
            ]
        })
        .collect();
    let all_groups_affirmatively_satisfied = !req_branches.is_empty()
        && req_branches.iter().any(|b| {
            !b.unrecognized_only
                && !b.groups.is_empty()
                && shared_work_sat[usize::from(b.needs_prod)]
                && b.shared_set_idx
                    .is_none_or(|si| sub_shared_work_sat[si][usize::from(b.needs_prod)])
                && b.groups.iter().all(|g| {
                    g.iter().any(|it| {
                        if b.needs_prod {
                            prod_work_ids.contains(&it.id)
                        } else {
                            work_ids.contains(&it.id)
                        }
                    })
                })
        });
    let independent_affirmative_reconcile = has_other_skill_negation
        && all_groups_affirmatively_satisfied
        && out_denials.is_empty()
        && !any_required_group_denied
        && minimum_years(requirement).is_none()
        && !PRODUCTION_BLOCKING_SCOPE_RE.is_match(requirement)
        && !rules
            .iter()
            .any(|r| r.starts_with("major_version_mismatch:") || r == "non_production_scope_cap");

    // H-R10-9, H-R12-14, R16 `logic0_0..2_3`, `logic9_2`, R17 O(P + B): Evaluate `shared_groups`
    // and each `branch_shared_sets[idx]` ONCE and combine with each branch's own groups; do NOT
    // flag `missing_mandatory_skill_group` when ANY branch (including shared groups) is complete.
    let missing_mandatory_skill_group = if req_branches.len() >= 2 {
        let shared_all_present = shared_groups
            .iter()
            .all(|g| g.iter().any(|it| non_negated_ids.contains(&it.id)));
        let shared_any_present = shared_groups
            .iter()
            .any(|g| g.iter().any(|it| non_negated_ids.contains(&it.id)));
        let shared_any_missing = !shared_all_present;
        let sub_shared_pres: Vec<(bool, bool, usize)> = branch_shared_sets
            .iter()
            .map(|s| {
                let all_p = s
                    .iter()
                    .all(|g| g.iter().any(|it| non_negated_ids.contains(&it.id)));
                let any_p = s
                    .iter()
                    .any(|g| g.iter().any(|it| non_negated_ids.contains(&it.id)));
                (all_p, any_p, s.len())
            })
            .collect();
        let any_branch_complete = shared_all_present
            && req_branches.iter().any(|branch| {
                let sub_all_p = branch.shared_set_idx.is_none_or(|si| sub_shared_pres[si].0);
                if !sub_all_p {
                    return false;
                }
                if branch.unrecognized_only {
                    branch.unrecognized_present
                } else {
                    !branch.groups.is_empty()
                        && branch
                            .groups
                            .iter()
                            .all(|g| g.iter().any(|it| non_negated_ids.contains(&it.id)))
                }
            });
        let any_branch_partial = req_branches.iter().any(|branch| {
            let (sub_all_p, sub_any_p, sub_len) = branch
                .shared_set_idx
                .map_or((true, false, 0), |si| sub_shared_pres[si]);
            let total_groups = shared_groups.len()
                + sub_len
                + branch.groups.len()
                + usize::from(branch.unrecognized_only);
            if total_groups < 2 {
                return false;
            }
            let branch_any_missing = !sub_all_p
                || (branch.unrecognized_only && !branch.unrecognized_present)
                || branch
                    .groups
                    .iter()
                    .any(|g| g.iter().all(|it| !non_negated_ids.contains(&it.id)));
            let branch_any_present = sub_any_p
                || (branch.unrecognized_only && branch.unrecognized_present)
                || branch
                    .groups
                    .iter()
                    .any(|g| g.iter().any(|it| non_negated_ids.contains(&it.id)));
            (shared_any_missing || branch_any_missing) && (shared_any_present || branch_any_present)
        });
        !any_branch_complete && any_branch_partial
    } else {
        req_groups.len() >= 2
            && req_groups
                .iter()
                .any(|g| g.iter().all(|id| !non_negated_ids.contains(id)))
            && req_groups
                .iter()
                .any(|g| g.iter().any(|id| non_negated_ids.contains(id)))
    };

    let mut unrepaired_denied_items: HashSet<(String, Option<Vec<u32>>, bool)> = req_branches
        .iter()
        .flat_map(|b| {
            b.groups
                .iter()
                .flatten()
                .filter(move |item| item_has_unrepaired_denial(item, b.needs_prod))
                .map(|item| (item.id.clone(), item.version_parts.clone(), item.at_least))
        })
        .collect();
    for item in shared_groups
        .iter()
        .flatten()
        .chain(branch_shared_sets.iter().flatten().flatten())
    {
        if (any_branch_needs_prod && item_has_unrepaired_denial(item, true))
            || (any_branch_non_prod && item_has_unrepaired_denial(item, false))
        {
            unrepaired_denied_items.insert((
                item.id.clone(),
                item.version_parts.clone(),
                item.at_least,
            ));
        }
    }

    (
        SkillAnalysis {
            sub_skills,
            denials: out_denials,
            rules,
            production_affirmative,
            implied_work_rescue: implied_rescue,
            independent_affirmative_reconcile,
            missing_mandatory_skill_group,
        },
        unrepaired_denied_items,
    )
}

/// Deterministic skill guardrail returning sub-skill status, denials, and rules.
#[must_use]
pub fn skill_guard(requirement: &str, resume: &str) -> SkillGuardResult {
    let res = analyze_skill(requirement, resume);
    SkillGuardResult {
        sub_skills: res.sub_skills,
        denials: res.denials,
        rules: res.rules,
    }
}

/// Returns `true` when a production-scoped requirement has affirmative production evidence.
#[must_use]
pub fn production_scope_rescue(requirement: &str, resume: &str) -> bool {
    analyze_skill(requirement, resume).production_affirmative
}

/// Returns grounded work evidence spans for a one-way child->parent implied-skill rescue.
#[must_use]
pub fn implied_skill_work_rescue(requirement: &str, resume: &str) -> Vec<EvidenceSpan> {
    analyze_skill(requirement, resume).implied_work_rescue
}
