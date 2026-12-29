//! Deterministic security-clearance and named-certification precision guardrail.

use std::borrow::Cow;
use std::collections::HashSet;
use std::sync::LazyLock;

use regex::Regex;

use crate::types::Label;

static OBTAIN_AND_MAINTAIN_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?i)\bobtain\s+and\s+maintain\b").unwrap());
static OBTAIN_CUE_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)\b(?:able\s+to\s+obtain|ability\s+to\s+obtain|eligible\s+(?:for|to\s+(?:obtain|pursue))|willing(?:ness)?\s+to\s+(?:obtain|consent|undergo|pursue)|consent\s+to|obtain\s+(?:and\s+maintain\s+)?(?:a|an)?|within\s+\d+\s+(?:days?|months?)|u\.?s\.?\s+citizenship\s+is\s+required)\b").unwrap()
});
static NEGATED_DENIAL_WORD_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)\b(?:not\s+(?:yet\s+)?|never\s+|non[\s-]?)(?:expired|lapsed|revoked|denied|inactive)\b")
        .unwrap()
});
static EXPIRED_OR_DENIED_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)\b(?:expired|lapsed|inactive|revoked|revocation|denied|rejected|refused|declined|forfeited|skipped|withdrew\s+from|ineligible|not\s+eligible|disqualified|unqualified|suspended|withdrawn|terminated|cancell?ed|no\s+longer\s+(?:active|current|valid|held|maintained|certified|possessed)\b|used\s+to\s+(?:hold|have|possess|maintain|carry|be)\b|(?:have|has|had|hold|holds|possess(?:es)?)\s+no\s+(?:active\s+|current\s+)?(?:(?:dod|top\s+secret|ts/sci|ts\s*/\s*sci|ts|secret|confidential|public\s+trust|security)\s+)*clearance\b|(?:have|has|had|hold|holds|possess(?:es)?)\s+no\s+(?:active\s+|current\s+)?(?:(?:cissp|cism|cisa|oscp|ceh|cka|ckad|cks|pmp|gcda|gcih|gpen|gcia|gsec|gcfa|grem|gmon|gwapt|gdat|gced|gcld|gfact|gpyc|gxpn)\b|(?:comptia\s+)?security\s*\+|[a-z0-9+.#-]+\s+(?:cert(?:ification|ified)?s?|credentials?)\b)|no\s+(?:active\s+|current\s+)?(?:(?:dod|top\s+secret|ts/sci|ts\s*/\s*sci|ts|secret|confidential|public\s+trust|security)\s+)*clearance\b|no\s+(?:active\s+|current\s+)?(?:dod\s+)?(?:ts\s*/\s*sci|top\s+secret\s*/\s*sci|top\s+secret|ts|secret|confidential|public\s+trust)\b|no\s+(?:active\s+|current\s+)?(?:[a-z0-9+.#-]+\s+){0,4}(?:cert(?:ification|ified)?s?|credentials?)\b|no\s+(?:active\s+|current\s+)?(?:(?:cissp|cism|cisa|oscp|ceh|cka|ckad|cks|pmp|gcda|gcih|gpen|gcia|gsec|gcfa|grem|gmon|gwapt|gdat|gced|gcld|gfact|gpyc|gxpn)\b|(?:comptia\s+)?security\s*\+)|not\s+(?:a\s+|an\s+|active\s+|current\s+)?(?:(?:cissp|cism|cisa|oscp|ceh|cka|ckad|cks|pmp|gcda|gcih|gpen|gcia|gsec|gcfa|grem|gmon|gwapt|gdat|gced|gcld|gfact|gpyc|gxpn)\b|(?:comptia\s+)?security\s*\+|(?:dod\s+)?(?:ts\s*/\s*sci|top\s+secret\s*/\s*sci|top\s+secret|secret|confidential|public\s+trust)\b)|(?:do|does|did)\s+not\s+(?:(?:yet|currently|presently|actively|now|actually|personally|ever)\s+){0,2}(?:hold|possess|have|pass|clear|complete|obtain|earn|maintain|take|use|qualify(?:\s+for)?|sit(?:\s+for)?|meet)\b|(?:don|doesn|didn)['’]t\s+(?:(?:yet|currently|presently|actively|now|actually|personally|ever)\s+){0,2}(?:hold|possess|have|pass|clear|complete|obtain|earn|maintain|take|use|qualify(?:\s+for)?|sit(?:\s+for)?|meet)\b|(?:have|has|had|was|were|['’]ve)\s+not\s+(?:(?:yet|currently|presently|actively|ever|been)\s+){0,3}(?:had|held|obtained|earned|passed|completed|received|achieved|attained|cleared|maintained|taken|used|granted|approved|awarded|issued|conferred|sat(?:\s+for)?|qualified(?:\s+for)?)\b|(?:haven|hasn|hadn|wasn|weren)['’]t\s+(?:(?:yet|currently|presently|actively|ever|been)\s+){0,3}(?:had|held|obtained|earned|passed|completed|received|achieved|attained|cleared|maintained|taken|used|granted|approved|awarded|issued|conferred|sat(?:\s+for)?|qualified(?:\s+for)?)\b|(?:cannot|can['’]t|could\s+not|couldn['’]t|(?:am|is|are|was|were)\s+unable\s+to)\s+(?:hold|possess|have|obtain|earn|pass|clear|get|maintain)\b|not\s+(?:(?:yet|currently|presently|actively|been)\s+){0,3}(?:held|active|obtained|earned|passed|completed|certified|possessed|achieved|attained|cleared|taken|used|granted|approved|awarded|issued|qualified(?:\s+for)?|sitting(?:\s+for)?)\b|failed(?:\s+(?:to\s+(?:pass|obtain|earn|complete|clear|achieve|qualify)|the|my|an?))?\b|unsuccessful(?:\s+(?:on|in|at))?\b|lacks?\s+(?:a\s+|an\s+|any\s+)?(?:(?:active|current|security|top\s+secret|ts|secret|ts/sci)\s+)*clearance\b|without\s+(?:a\s+|an\s+|any\s+)?(?:(?:active|current|security|top\s+secret|ts|secret|ts/sci)\s+)*clearance\b|without\s+(?:a\s+|an\s+|any\s+)?(?:active\s+|current\s+)?(?:dod\s+)?(?:ts\s*/\s*sci|top\s+secret|ts|secret|confidential|public\s+trust)\b|without\s+(?:a\s+|an\s+|any\s+)?(?:[a-z0-9+.#-]+\s+){0,3}(?:cert(?:ification|ified)?s?)\b|(?:(?:have|has|had|was|were)\s+)?never\s+(?:(?:once|even|actually|personally|formally|been)\s+){0,2}(?:had|held|obtained|earned|passed|completed|achieved|attained|received|cleared|certified|taken|used|granted|approved|awarded|issued|conferred|sat(?:\s+for)?|qualified(?:\s+for)?)\b|previously\s+held\b|former(?:ly)?\s+held\b|neither\b)").unwrap()
});
static LEADING_SHARED_DENIAL_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)^\s*(?:[-*•▪◦‣]\s*)?(?:[^:]{0,40}:\s*)?(?:(?:i|we)(?:['’](?:ve|m|re|d))?\s+|candidate\s+)?(?:used\s+to\s+(?:hold|have|possess|maintain|carry|be)\b|(?:do|does|did)\s+not\s+(?:(?:yet|currently|presently|actively|now|actually|personally|ever)\s+){0,2}(?:hold|possess|have|pass|clear|complete|obtain|earn|maintain|take|use|qualify(?:\s+for)?|sit(?:\s+for)?|meet)|(?:don|doesn|didn)['’]t\s+(?:(?:yet|currently|presently|actively|now|actually|personally|ever)\s+){0,2}(?:hold|possess|have|pass|clear|complete|obtain|earn|maintain|take|use|qualify(?:\s+for)?|sit(?:\s+for)?|meet)|(?:have|has|had|was|were|['’]ve)\s+not\s+(?:(?:yet|currently|presently|actively|ever|been)\s+){0,3}(?:had|held|obtained|earned|passed|completed|received|achieved|attained|cleared|maintained|taken|used|granted|approved|awarded|issued|conferred|sat(?:\s+for)?|qualified(?:\s+for)?)|(?:haven|hasn|hadn|wasn|weren)['’]t\s+(?:(?:yet|currently|presently|actively|ever|been)\s+){0,3}(?:had|held|obtained|earned|passed|completed|received|achieved|attained|cleared|maintained|taken|used|granted|approved|awarded|issued|conferred|sat(?:\s+for)?|qualified(?:\s+for)?)|(?:cannot|can['’]t|could\s+not|couldn['’]t|(?:am|is|are|was|were)\s+unable\s+to)\s+(?:hold|possess|have|obtain|earn|pass|clear|get|maintain)|(?:declined|refused|forfeited|skipped|withdrew\s+from)\b|failed(?:\s+(?:to\s+(?:pass|obtain|earn|complete|clear|achieve|qualify)|the|my|an?))?|(?:am\s+|is\s+|are\s+|was\s+|were\s+)?(?:ineligible|not\s+(?:eligible|qualified)|disqualified|unqualified|refused|rejected)|(?:have|has|had|hold|holds|possess(?:es)?)\s+no\s+(?:active\s+|current\s+)?|(?:(?:hold|holds|have|has|possess(?:es)?)\s+)?neither\b|lacks?\s+(?:a\s+|an\s+|any\s+)?|(?:(?:have|has|had|was|were)\s+)?never\s+(?:(?:once|even|actually|personally|formally|been)\s+){0,2}(?:had|held|obtained|earned|passed|completed|achieved|attained|received|cleared|certified|taken|used|granted|approved|awarded|issued|conferred|sat(?:\s+for)?|qualified(?:\s+for)?)|no\s+(?:active\s+|current\s+)?|without\s+(?:a\s+|an\s+|any\s+)?)\b").unwrap()
});
static CRED_THIRD_PARTY_ACTOR_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)\b(?:(?:my|our|his|her|their|another|other)\s+(?:boss(?:es)?|director(?:s)?|vp(?:s)?|vice\s+president|cto|ciso|cio|ceo|lead(?:s)?|architect(?:s)?|engineer(?:s)?|analyst(?:s)?|specialist(?:s)?|officer(?:s)?)|(?:(?:my|our|a|an|the|one|his|her|their)\s+)?(?:colleagues?|coworkers?|co[\s-]?workers?|teammates?|team\s+members?|peers?|managers?|supervisors?|boss(?:es)?|directors?|vendors?|contractors?|consultants?|partners?|clients?|other\s+team|another\s+team|their\s+team))(?:(?:,\s*|\s*\(\s*|\s*[—–-]\s*)(?:not\s+(?:me|us|myself|ourselves|i)|rather\s+than\s+(?:me|us)|instead\s+of\s+(?:me|us)|alone|only|exclusively|solely)(?:\s*,|\s*\)|\s*[—–-]))?\s+(?:(?:who|that)\s+)?(?:(?:has|have|had|did|does|do|was|were|is|are|will|would|could|should|can|may|might|also|alone|only|himself|herself|themselves|currently|presently|actively|[a-z]+ly)\s+){0,3}(?:holds?|held|holding|has|have|had|possess(?:es|ed|ing)?|earns?|earned|obtains?|obtained|maintains?|maintained|passes?|passed|carries?|carried|(?:(?:a|an|active|current)\s+)?(?:[a-z0-9+.#/-]+\s+){0,3}certified)\b|\b(?:colleague|coworker|co[\s-]?worker|teammate|peer|manager|supervisor|boss|director|vendor|contractor|consultant|partner|client)['’]s\b|\b(?:worked\s+(?:with|alongside|under)|reported\s+to|supervised\s+by|mentored\s+by)\s+(?:a\s+|an\s+|the\s+)?(?:(?:cissp|cism|cisa|pmp|oscp|ceh|cka|ckad|cks)\b|(?:active\s+|certified\s+)?(?:cissp|cism|cisa|pmp|oscp)\s+holder\b)|\b(?:trained|coached|mentored|taught|tutored|instructed|supervised|managed|hired|recruited|evaluated|interviewed|audited)\s+(?:a\s+|an\s+|the\s+|my\s+|our\s+|several\s+|multiple\s+|many\s+|other\s+)?(?:[a-z0-9+.#/-]+\s+){0,3}(?:holders?|candidates?|professionals?|students?|engineers?|teams?|staff|personnel)\b|\b(?:paid\s+for|sponsored|reimbursed)\s+(?:a\s+|an\s+|the\s+|my\s+|our\s+)?(?:[a-z0-9+.#/'’ -]{1,40}\s+)?(?:exam|certification|credential)\b").unwrap()
});
static NON_POSSESSION_REQUIREMENT_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)\b(?:(?:am|is|are|was|were|be|been|['’]m|['’]re|['’]s)\s+(?:(?:also|still|currently|[a-z]+ly)\s+){0,2}(?:required|mandatory|needed|recommended|preferred|desired|expected|supposed|asked|told|instructed|obligated|mandated|encouraged|advised|slated|scheduled|due|eligible|qualified|able|willing|ready)\b|(?:i|we)\s+(?:(?:also|still|currently)\s+)?(?:need|want|require|seek)\s+(?:(?:a|an|the|my|active|current|valid)\s+){0,2}(?:(?:cissp|cism|cisa|oscp|ceh|cka|ckad|cks|pmp|gcda|gcih|gpen|gcia|gsec|gcfa|grem|gmon|gwapt|gdat|gced|gcld|gfact|gpyc|gxpn)\b|(?:(?:dod|top\s+secret|ts/sci|ts\s*/\s*sci|secret|security)\s+)*clearance\b|[a-z0-9+.#-]+\s+cert(?:ification)?s?\b)|(?:need(?:s|ed)?|must|should|ought|have|had|has|want(?:s|ed)?|hope(?:s|d)?|plan(?:s|ned)?|intend(?:s|ed)?|aim(?:s|ed)?|expect(?:s|ed)?|wish(?:es|ed)?|try|tries|tried|attempt(?:s|ed)?|seek(?:s|ing)?|sought|look(?:s|ed|ing)?|would\s+like|will|shall|may|might|could|would)\s+(?:(?:also|still|soon|eventually|finally|[a-z]+ly)\s+){0,2}(?:to\s+)?(?:be\s+)?(?:hold|have|possess|obtain|get|earn|acquire|maintain|pass|complete|take|sit|pursue|apply|receive|grant(?:ed)?|award(?:ed)?|issue(?:d)?|approve(?:d)?|clear(?:ed)?|certif(?:y|ied)|renew(?:ed)?)\b|(?:required|mandatory|needed|recommended|preferred|desired|requested|asked)\s+(?:for|by|in|on|under)\b|(?:my|our|this|the|a|an|current|next|new|future|target|desired)?\s*(?:role|job|position|title|team|project|company|employer|client|contract|agency|department|org(?:anization)?|policy|compliance|program|regulation|law|standard|audit|work|assignment|engagement|posting|listing|description)\s+(?:(?:also|[a-z]+ly)\s+){0,2}(?:requires?|needs?|mandates?|demands?|expects?|recommends?|prefers?|calls?\s+for|mentions?|lists?|specifies?|asks?(?:\s+(?:for|that))?)\b)").unwrap()
});
static SUBORDINATE_REQ_THAT_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)\b(?:requires?|mandates?|demands?|expects?|asks?|insists?|specifies?|recommends?|prefers?)\s+that\b").unwrap()
});
static INDEPENDENT_ACTIVE_PRED_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)\b(?:(?:i|we|candidate)(?:['’](?:ve|d))?\s+(?:(?:currently|actively|already|personally|do)\s+){0,2}(?:hold|held|have|possess(?:ed)?|earned|obtained|passed|renewed|maintained)|(?:is|are)\s+(?:currently\s+)?(?:active|current|valid|in\s+good\s+standing)|(?:hold|holds|held|earned|obtained|passed|renewed|maintained)\b)").unwrap()
});
static NON_POSSESSION_ACTION_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)\b(?:discuss(?:ed|ing)?|mention(?:ed|ing)?|talk(?:ed|ing)?\s+about|spoke\s+about|speak(?:ing)?\s+about|ask(?:ed|ing)?\s+about|inquir(?:e|ed|ing)\s+about|read(?:ing)?\s+about|heard\s+(?:of|about)|research(?:ed|ing)?|explor(?:e|ed|ing)|learn(?:ed|ing)?\s+about|review(?:ed|ing)?|evaluat(?:e|ed|ing)|compar(?:e|ed|ing)|interested\s+in|curious\s+about|aware\s+of|on\s+my\s+(?:roadmap|radar|list)|goal\s+(?:is|of))\b").unwrap()
});
static FIRST_PERSON_POSSESSION_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)(?:^|\b(?:i|we)(?:['’](?:ve|d))?\s+(?:(?:currently|actively|already|personally|do)\s+){0,2})(?:hold|held|possess(?:ed)?|earned|obtained|passed|renewed|maintained|have\s+(?:a\s+|an\s+|my\s+|our\s+|the\s+|active\s+|current\s+|valid\s+|full\s+|dod\s+|top\s+|secret\s+|ts|cissp|cism|cisa|pmp|oscp|ceh|cka|ckad|cks|aws|gcp|terraform|comptia|security|g[a-z]{3}\b))\b").unwrap()
});
static FIRST_PERSON_POSSESSIVE_CRED_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?i)^\s*(?:my|our)\s+").unwrap());
static SEPARATE_CRED_SUBJECT_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)\b(?:my|our)\s+(?:security\s+)?clearances?\b|\bother\s+(?:cert(?:ification)?s?|credentials?|clearances?)\b").unwrap()
});
static FIRST_PERSON_CRED_SUBJECT_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?i)^\s*(?:i|we)\s+").unwrap());
static INDEPENDENT_SUBJECT_AND_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)\s+\band\s+(?:(?:i|we|candidate)\s+|(?:(?:my|our|a|an|the|one|his|her|their)\s+)?(?:colleagues?|coworkers?|co[\s-]?workers?|teammates?|peers?|managers?|supervisors?|boss(?:es)?|directors?|vendors?|contractors?|consultants?|partners?|clients?)\b)").unwrap()
});
static ANAPHORIC_GROUP_REF_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)\b(?:both|all|they|neither|none|those|these|them)\b").unwrap()
});
static ANAPHORIC_SINGULAR_REF_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?i)\b(?:it|that|this)\b").unwrap());
static OTHER_CRED_REF_RE: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"(?i)\bother\b").unwrap());
static CRED_FRAGMENT_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)\b(?:active|current|valid|expired|lapsed|inactive|revoked|suspended|withdrawn|terminated|cancell?ed|denied|rejected|refused|ineligible|pending|in\s+progress|pursuing|studying|preparing|both|all|neither|polygraph|poly\b|fsp\b|good\s+standing|interim)\b").unwrap()
});
static UNRELATED_ACTION_CLAUSE_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)^(?:worked|working|taught|teaching|instructed|instructing|led|leading|hosted|hosting|facilitated|facilitating|built|building|developed|developing|designed|designing|deployed|deploying|managed|managing|mentored|mentoring|collaborated|collaborating|partnered|partnering|presented|presenting|spoke|speaking)\b").unwrap()
});
static CONTRAST_WORD_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?i)\b(?:but|however|yet|whereas|while)\b").unwrap());
static LEADING_UNIT_DENIAL_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)^\s*(?:[-*•▪◦‣]\s*)?(?:[^:]{0,40}:\s*)?(?:(?:i|we)(?:['’](?:ve|m|re|d))?\s+|candidate\s+)?(?:used\s+to\s+(?:hold|have|possess|maintain|carry|be)\b|(?:do|does|did)\s+not\s+(?:(?:yet|currently|presently|actively|now|actually|personally|ever)\s+){0,2}(?:hold|possess|have|pass|clear|complete|obtain|earn|maintain|take|use|qualify(?:\s+for)?|sit(?:\s+for)?|meet)|(?:don|doesn|didn)['’]t\s+(?:(?:yet|currently|presently|actively|now|actually|personally|ever)\s+){0,2}(?:hold|possess|have|pass|clear|complete|obtain|earn|maintain|take|use|qualify(?:\s+for)?|sit(?:\s+for)?|meet)|(?:have|has|had|was|were|['’]ve)\s+not\s+(?:(?:yet|currently|presently|actively|ever|been)\s+){0,3}(?:had|held|obtained|earned|passed|completed|received|achieved|attained|cleared|maintained|taken|used|granted|approved|awarded|issued|conferred|sat(?:\s+for)?|qualified(?:\s+for)?)|(?:haven|hasn|hadn|wasn|weren)['’]t\s+(?:(?:yet|currently|presently|actively|ever|been)\s+){0,3}(?:had|held|obtained|earned|passed|completed|received|achieved|attained|cleared|maintained|taken|used|granted|approved|awarded|issued|conferred|sat(?:\s+for)?|qualified(?:\s+for)?)|(?:cannot|can['’]t|could\s+not|couldn['’]t|(?:am|is|are|was|were)\s+unable\s+to)\s+(?:hold|possess|have|obtain|earn|pass|clear|get|maintain)|(?:(?:have|has|had|was|were)\s+)?never\s+(?:(?:once|even|actually|personally|formally|been)\s+){0,2}(?:had|held|obtained|earned|certified|passed|completed|taken|used|granted|approved|awarded|issued|conferred)|(?:have|has|had|hold|holds|possess(?:es)?)\s+no\s+(?:active\s+|current\s+)?|no\s+(?:active\s+|current\s+)?|without\s+(?:a\s+|an\s+|any\s+)?|lacks?\s+(?:a\s+|an\s+|any\s+)?|previously\s+held|former(?:ly)?\s+held|expired|lapsed|inactive|revoked|suspended)\b").unwrap()
});
static LEADING_UNIT_PENDING_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)^\s*(?:[-*•▪◦‣]\s*)?(?:[^:]{0,40}:\s*)?(?:(?:i|we)(?:['’](?:ve|m|re))?\s+|candidate\s+)?(?:(?:am|is|are|was|were|have|has|had|been|still|currently|presently|recently|already|now)\s+){0,3}(?:studying\s+for|preparing\s+for|pursuing|appl(?:ied|ying)\s+for|awaiting|waiting\s+(?:for|on)|working\s+towards?|planning\s+to\s+(?:take|obtain|earn|pursue)|registered\s+for|scheduled\s+to\s+take|seeking|pending|in\s+progress|candidate\s+for|eligible\s+for|yet\s+to\b)\b").unwrap()
});
static CONTRAST_SPLIT_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?i)(?:,\s*)?\b(?:but|however|yet|whereas|while)\b").unwrap());
static LEADING_SUBORDINATE_CONTRAST_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?i)^\s*(?:although|though|even\s+though)\b").unwrap());
// M-R11-5 & M-R12-4: Split fresh affirmative predicates after `,` or `and` for verb forms (`I hold`),
// independent named active predicates (`CISSP is active` / `my CISSP is active`), and leading-active
// assertions (`No PMP, active CISSP.`).
static FRESH_AFFIRMATIVE_COMMA_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)(?:,\s*|\band\s+)(?:(?:i|we|candidate)\s+(?:currently\s+)?(?:do\s+)?(?:hold|have|possess|earned|obtained|maintain)|(?:currently\s+)?(?:hold|holds|have|has|earned|obtained|maintain|maintains)\b|(?:(?:my|the)\s+)?[a-z0-9+.#/\s-]{1,40}\b(?:is|are)\s+(?:active|current|valid)\b|(?:active|current|valid|currently\s+active)\s+)").unwrap()
});
static SHARED_PLURAL_STATUS_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)\b(?:are|were|both|all)\b|\b(?:have|had)\s+(?:(?:both|all|since|now|already|just|been|[a-z]+ly)\s+){0,3}(?:expired|lapsed|revoked|suspended|withdrawn|terminated|cancell?ed|denied|inactive)\b").unwrap()
});
static SHARED_PLURAL_QUANT_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?i)\b(?:both|all)\b").unwrap());
static EXPLICIT_PRESENT_ACTIVE_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)\b(?:active|current|currently\s+(?:hold|holding|active|valid)|valid|in\s+good\s+standing|interim)\b").unwrap()
});
static EXPLICIT_ACTIVE_STATUS_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)\b(?:active|current|currently\s+(?:hold|holding|active|valid)|valid|hold|holds|held|earned|obtained|passed|renewed|maintained|in\s+good\s+standing|interim)\b").unwrap()
});
static POLY_DENIED_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)\b(?:(?:without|no|lacks?|do(?:es)?\s+not\s+(?:have|hold)|don['’]t\s+(?:have|hold)|have\s+no|has\s+no|never\s+(?:had|held|passed|completed|taken|cleared)|(?:did\s+not|didn['’]t|have\s+not|haven['’]t)\s+(?:pass(?:ed)?|clear(?:ed)?|complete(?:d)?|obtain(?:ed)?|hold|held)|failed)\s+(?:a\s+|an\s+|the\s+|my\s+|any\s+|active\s+|current\s+)?(?:(?:full[\s-]*scope|ci|counterintelligence|lifestyle)\s+)?(?:polygraph|poly\b|fsp\b)|(?:(?:full[\s-]*scope|ci|counterintelligence|lifestyle)\s+)?(?:polygraph|poly\b|fsp\b)\s+(?:not\s+(?:held|active|completed|passed|cleared)|expired|lapsed|inactive|denied|revoked|failed))").unwrap()
});
static IN_PROGRESS_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)\b(?:pending|in\s+progress|in\s+(?:the\s+)?(?:process|pipeline|queue)\b|pursuing|studying\s+for|preparing\s+for|working\s+towards?|aiming\s+for|appl(?:ied|ying)\s+for|application\s+for|submitted\s+(?:an?\s+|my\s+)?application|awaiting\b|(?:(?:still|currently|presently|been)\s+){0,2}waiting\s+(?:for|on)\b|(?:has|have|had|is|are|am|was|were|['’]ve|['’]m|['’]re)\s+(?:(?:still|been)\s+){0,2}yet\s+to\b|under\s+(?:review|adjudication|investigation)|seeking\s+(?:a\s+|an\s+)?|planning\s+to\s+(?:take|obtain|earn|pursue)|plan\s+to\s+(?:take|obtain|earn|pursue)|hop(?:e|ing)\s+to\s+(?:take|obtain|earn|pass|pursue)|want(?:s|ing)?\s+to\s+(?:take|obtain|earn|pass|pursue)|intend(?:s|ing)?\s+to\s+(?:take|obtain|earn|pass|pursue)|scheduled\s+to\s+take|registered\s+for|attempting|considering|expected|planned|candidate\s+for|eligible\s+for|prep(?:aration)?\s+(?:course|class|bootcamp|materials?|guide|book)|study\s+(?:guide|materials?|group)|attended\s+(?:a\s+|an\s+|the\s+)?(?:[a-z0-9+.#/-]+\s+){0,2}(?:bootcamp|workshop|course|training)|took\s+(?:a\s+|an\s+|the\s+)?(?:[a-z0-9+.#/-]+\s+){0,2}(?:bootcamp|workshop|course|training|prep)|training\s+(?:course|class|session))\b").unwrap()
});
static NON_CERT_BAIL_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)\b(?:diploma|ged|certificate\s+services|ssl\s+cert|tls\s+cert|x\.509|pki\b)\b")
        .unwrap()
});
static EQUIV_BRANCH_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)\b(?:or\s+equivalent|or\s+relevant|or\s+similar|equivalent|similar|relevant\s+cert|such\s+as|e\.g\.|for\s+example)\b")
        .unwrap()
});
static MANDATORY_SEP_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(
        r"(?i);+|\band\b|(?:,\s*|\s+)(?:plus|along\s+with|as\s+well\s+as|in\s+addition\s+to)\b",
    )
    .unwrap()
});
static CLAUSE_MANDATORY_SEP_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i);+|(?:,\s*|\s+)(?:plus|along\s+with|as\s+well\s+as|in\s+addition\s+to)\b")
        .unwrap()
});
static COMMA_EITHER_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?i),\s*\beither\b").unwrap());
static ENDS_WITH_OBLIGATION_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)\b(?:also\s+)?(?:required|mandatory|needed|must\s+have)(?:\s+(?:for|by|upon|at|to|in|on|prior\s+to|within)\b[^,.;!?()]{0,60})?[.!]?\s*$").unwrap()
});
static CONTAINS_OBLIGATION_MODAL_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)\b(?:must\s+(?:also\s+)?(?:have|hold|possess|maintain|be|obtain|pass|complete|undergo)|requires?|required|mandatory|needed)\b").unwrap()
});
static LEADING_PAREN_OBLIGATION_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)^(?:(?:candidates?\s+|applicants?\s+)?(?:must\s+(?:currently\s+)?(?:hold|have|possess|maintain)|should\s+(?:hold|have|possess|maintain)|requires?|required(?:\s+to\s+(?:hold|have|possess))?|hold(?:ing)?|possess(?:ing)?|maintain(?:ing)?|have)\s+|(?:a|an|the|active|current(?:ly)?|valid|either)\s+)+(?::\s*)?").unwrap()
});
static TRAILING_PAREN_OBLIGATION_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)\s+(?:(?:certifications?|credentials?|clearances?)\s+)?(?:(?:is|are)\s+)?(?:also\s+)?(?:required|mandatory|needed|preferred|desired)(?:\s+(?:for|by|upon|at|to|in|on|prior\s+to|within)\b[^,.;!?()]{0,60})?[.!]?\s*$|\s+(?:certifications?|credentials?)[.!]?\s*$").unwrap()
});
static NON_CRED_ALT_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)\b(?:experience|years?|yrs?|months?|degree|bachelor|master|phd|doctorate|background|proficiency|familiarity|knowledge|skills?|engineering|development|software)\b").unwrap()
});
static OR_WORD_RE: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"(?i)\bor\b").unwrap());
static CLEARANCE_CTX_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)\b(?:clearance|ts/sci|ts\s*/\s*sci|ts\s+clearance|polygraph)\b").unwrap()
});
static CLEARANCE_CLAUSE_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)\b(?:clearance|top\s+secret|ts/sci|ts\s*/\s*sci|ts\s+clearance|(?:active|current|dod)\s+ts\b|secret|public\s+trust|polygraph|fsp|doe\s+[ql])\b").unwrap()
});
static TS_SCI_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(
        r"(?i)\bts\s*/\s*sci\b|\btop\s+secret\s*/\s*sci\b|\btop\s+secret\s+(?:with\s+)?sci\b",
    )
    .unwrap()
});
static TOP_SECRET_REQ_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(
        r"(?i)\btop\s+secret\b|\bts\s*\(\s*top\s+secret\s*\)|\b(?:active|current|dod)\s+ts\b|\bts\s+clearance\b",
    )
    .unwrap()
});
static TOP_SECRET_RES_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)\btop\s+secret\b|\bts\s*\(\s*top\s+secret\s*\)|\b(?:active|current|dod)\s+ts\b|\bts\s+clearance\b|\bdoe\s+q\b|\bq\s+clearance\b").unwrap()
});
static SECRET_REQ_RE: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"(?i)\bsecret\b").unwrap());
static SECRET_RES_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?i)\bsecret\b|\bdoe\s+l\b|\bl\s+clearance\b").unwrap());
static CONFIDENTIAL_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?i)\bconfidential\b").unwrap());
static PUBLIC_TRUST_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?i)\bpublic\s+trust\b").unwrap());
static POLY_FULL_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)\bfull[\s-]*scope\s+poly|\bfsp\b|\blifestyle\s+poly").unwrap()
});
static POLY_CI_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)\bci\s+poly|\bcounterintelligence\s+poly|\bpolygraph\b").unwrap()
});

static RESUME_CLEARANCE_CTX_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)\b(?:clearance|ts/sci|ts\s*/\s*sci|polygraph|dod\s+(?:top\s+)?secret|(?:active|current|interim)\s+(?:dod\s+)?(?:top\s+)?secret|(?:active|current|dod)\s+ts\b|top\s+secret|public\s+trust|doe\s+[ql]|security\s+cleared|cleared)\b").unwrap()
});
static OR_HIGHER_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?i)\bor\s+higher\b").unwrap());
static CRED_UNIT_SPLIT_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?i)[,|]+|\band\b|\s+\+\s+").unwrap());
static CERT_LINE_SPLIT_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"[\n;]+|\.(?:\s+|$)").unwrap());

static AWS_CERT_SPAN_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?i)\baws\s+certified\s+([^\n.,;()/|+]{3,70})").unwrap());
static STRIP_CERT_EMBEDDED_SKILLS_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)\b(?:aws\s+certified\s+(?:solutions?\s+architect|devops(?:\s+engineer)?|developer|sysops(?:\s+administrator)?|database|data\s+engineer|data\s+analytics|machine\s+learning|security|advanced\s+networking|cloud\s+practitioner|ai\s+practitioner|sap\s+on\s+aws)(?:\s*[-–—]\s*(?:associate|professional|specialty)|\s+(?:associate|professional|specialty))?|(?:google\s+cloud|gcp)\s+professional\s+(?:cloud\s+architect|data\s+engineer|machine\s+learning\s+engineer)|certified\s+kubernetes\s+(?:administrator|application\s+developer|security\s+specialist)|terraform\s+associate|comptia\s+security\s*\+|security\s*\+|(?:active|current|interim|dod)\s+(?:dod\s+)?(?:ts\s*/\s*sci|top\s+secret(?:\s*/\s*sci)?|secret|confidential|public\s+trust)(?:\s+security)?\s+clearance(?:\s+with\s+(?:(?:full[\s-]*scope|ci|counterintelligence|lifestyle)\s+)?polygraph)?|(?:ts\s*/\s*sci|top\s+secret(?:\s*/\s*sci)?|secret|confidential|public\s+trust)\s+clearance)\b").unwrap()
});
static AWS_TRACKS: LazyLock<Vec<(&'static str, Regex)>> = LazyLock::new(|| {
    vec![
        (
            "solutions_architect",
            Regex::new(r"(?i)solutions?\s+architect").unwrap(),
        ),
        ("devops", Regex::new(r"(?i)devops(?:\s+engineer)?").unwrap()),
        ("developer", Regex::new(r"(?i)developer").unwrap()),
        (
            "sysops",
            Regex::new(r"(?i)sysops(?:\s+administrator)?").unwrap(),
        ),
        ("database", Regex::new(r"(?i)database").unwrap()),
        ("data_engineer", Regex::new(r"(?i)data\s+engineer").unwrap()),
        (
            "data_analytics",
            Regex::new(r"(?i)data\s+analytics").unwrap(),
        ),
        (
            "machine_learning",
            Regex::new(r"(?i)machine\s+learning").unwrap(),
        ),
        ("security", Regex::new(r"(?i)security").unwrap()),
        (
            "networking",
            Regex::new(r"(?i)advanced\s+networking").unwrap(),
        ),
        (
            "cloud_practitioner",
            Regex::new(r"(?i)cloud\s+practitioner").unwrap(),
        ),
        (
            "ai_practitioner",
            Regex::new(r"(?i)ai\s+practitioner").unwrap(),
        ),
        ("sap", Regex::new(r"(?i)sap\s+on\s+aws").unwrap()),
    ]
});
static TIER_PRO_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?i)\bprofessional\b").unwrap());
static TIER_SPEC_RE: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"(?i)\bspecialty\b").unwrap());
static TIER_ASSOC_RE: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"(?i)\bassociate\b").unwrap());

static NAMED_CERTS: LazyLock<Vec<(&'static str, Regex)>> = LazyLock::new(|| {
    vec![
        (
            "cissp",
            Regex::new(
                r"(?i)\bcissp\b|certified\s+information\s+systems\s+security\s+professional",
            )
            .unwrap(),
        ),
        (
            "cism",
            Regex::new(r"(?i)\bcism\b|certified\s+information\s+security\s+manager").unwrap(),
        ),
        (
            "cisa",
            Regex::new(r"(?i)\bcisa\b|certified\s+information\s+systems\s+auditor").unwrap(),
        ),
        (
            "oscp",
            Regex::new(r"(?i)\boscp\b|offensive\s+security\s+certified\s+professional").unwrap(),
        ),
        (
            "ceh",
            Regex::new(r"(?i)\bceh\b|certified\s+ethical\s+hacker").unwrap(),
        ),
        (
            "security_plus",
            Regex::new(r"(?i)\bsecurity\s*\+|comptia\s+security\s*\+").unwrap(),
        ),
        (
            "cka",
            Regex::new(r"(?i)\bcka\b|certified\s+kubernetes\s+administrator").unwrap(),
        ),
        (
            "ckad",
            Regex::new(r"(?i)\bckad\b|certified\s+kubernetes\s+application\s+developer").unwrap(),
        ),
        (
            "cks",
            Regex::new(r"(?i)\bcks\b|certified\s+kubernetes\s+security\s+specialist").unwrap(),
        ),
        (
            "pmp",
            Regex::new(r"(?i)\bpmp\b|project\s+management\s+professional").unwrap(),
        ),
        (
            "terraform_associate",
            Regex::new(r"(?i)terraform\s+associate").unwrap(),
        ),
        (
            "gcp_pca",
            Regex::new(r"(?i)(?:google\s+cloud|gcp)\s+professional\s+cloud\s+architect").unwrap(),
        ),
        (
            "gcp_pde",
            Regex::new(r"(?i)(?:google\s+cloud|gcp)\s+professional\s+data\s+engineer").unwrap(),
        ),
        (
            "gcp_pmle",
            Regex::new(
                r"(?i)(?:google\s+cloud|gcp)\s+professional\s+machine\s+learning\s+engineer",
            )
            .unwrap(),
        ),
    ]
});
static GIAC_CODE_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(
        r"(?i)\b(gcda|gcih|gpen|gcia|gsec|gcfa|grem|gmon|gwapt|gdat|gced|gcld|gfact|gpyc|gxpn)\b",
    )
    .unwrap()
});

/// Output of [`credential_guard`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CredentialGuardResult {
    pub label: Label,
    pub rule: Option<String>,
}

fn req_clearance_tier(text: &str) -> u8 {
    if TS_SCI_RE.is_match(text) {
        5
    } else if TOP_SECRET_REQ_RE.is_match(text) {
        4
    } else if SECRET_REQ_RE.is_match(text) {
        3
    } else if CONFIDENTIAL_RE.is_match(text) {
        2
    } else if PUBLIC_TRUST_RE.is_match(text) {
        1
    } else {
        0
    }
}

fn res_clearance_tier(text: &str) -> u8 {
    if TS_SCI_RE.is_match(text) {
        5
    } else if TOP_SECRET_RES_RE.is_match(text) {
        4
    } else if SECRET_RES_RE.is_match(text) {
        3
    } else if CONFIDENTIAL_RE.is_match(text) {
        2
    } else if PUBLIC_TRUST_RE.is_match(text) {
        1
    } else {
        0
    }
}

fn req_poly_level(text: &str) -> u8 {
    if POLY_FULL_RE.is_match(text) {
        2
    } else if POLY_CI_RE.is_match(text) {
        1
    } else {
        0
    }
}

fn parse_aws_certs(text: &str) -> Vec<(&'static str, u8)> {
    let mut found = Vec::new();
    for cap in AWS_CERT_SPAN_RE.captures_iter(text) {
        let span = &cap[1];
        let Some(&(track, _)) = AWS_TRACKS.iter().find(|(_, rx)| rx.is_match(span)) else {
            continue;
        };
        let tier = if TIER_PRO_RE.is_match(span) || TIER_SPEC_RE.is_match(span) {
            3
        } else if TIER_ASSOC_RE.is_match(span) {
            2
        } else if matches!(track, "cloud_practitioner" | "ai_practitioner") {
            1
        } else {
            0
        };
        found.push((track, tier));
    }
    found
}

fn extract_certs(text: &str) -> (Vec<(&'static str, u8)>, Vec<usize>, Vec<String>) {
    let aws = parse_aws_certs(text);
    let named: Vec<usize> = NAMED_CERTS
        .iter()
        .enumerate()
        .filter(|(_, (_, rx))| rx.is_match(text))
        .map(|(idx, _)| idx)
        .collect();
    let giac: Vec<String> = GIAC_CODE_RE
        .captures_iter(text)
        .map(|cap| cap[1].to_lowercase())
        .collect();
    (aws, named, giac)
}

fn extract_giac_set(text: &str) -> HashSet<String> {
    GIAC_CODE_RE
        .captures_iter(text)
        .map(|cap| cap[1].to_lowercase())
        .collect()
}

fn has_any_named_clearance_res(text: &str) -> bool {
    res_clearance_tier(text) > 0 || POLY_FULL_RE.is_match(text) || POLY_CI_RE.is_match(text)
}

fn has_any_named_clearance_req(text: &str) -> bool {
    CLEARANCE_CLAUSE_RE.is_match(text) && (req_clearance_tier(text) > 0 || req_poly_level(text) > 0)
}

fn has_any_named_cert(text: &str) -> bool {
    let (a, n, g) = extract_certs(text);
    !a.is_empty() || !n.is_empty() || !g.is_empty()
}

fn piece_has_any_credential(text: &str, line_has_clearance_ctx: bool) -> bool {
    (line_has_clearance_ctx && has_any_named_clearance_res(text)) || has_any_named_cert(text)
}

/// Returns `true` when `requirement_quote` specifies a security clearance or named certification
/// governed by [`credential_guard`].
pub(crate) fn is_credential_requirement(requirement_quote: &str) -> bool {
    if CLEARANCE_CTX_RE.is_match(requirement_quote) && req_clearance_tier(requirement_quote) > 0 {
        return true;
    }
    if NON_CERT_BAIL_RE.is_match(requirement_quote) {
        return false;
    }
    has_any_named_cert(requirement_quote)
}

/// Strip recognized certification and clearance phrases from a requirement before running generic
/// skill coverage/denial checks in `pipeline.rs` (H-R12-19), while preserving independent tech
/// work obligations (`"Experience with Python, and either AWS Certified Solutions Architect or CISSP"`).
pub(crate) fn strip_credential_obligations(requirement_quote: &str) -> Cow<'_, str> {
    if !is_credential_requirement(requirement_quote) {
        return Cow::Borrowed(requirement_quote);
    }
    STRIP_CERT_EMBEDDED_SKILLS_RE.replace_all(requirement_quote, " ")
}

/// Returns `true` when the ENTIRE requirement consists solely of credential/clearance obligations
/// (excluding technology tokens embedded inside recognized certification names like
/// `"AWS Certified Solutions Architect or CISSP"`, M-R11-7), so `pipeline.rs` delegates it
/// authoritatively to [`credential_guard`] instead of generic skill-denial fallback.
pub(crate) fn is_pure_credential_requirement(requirement_quote: &str) -> bool {
    if !is_credential_requirement(requirement_quote) {
        return false;
    }
    let stripped = STRIP_CERT_EMBEDDED_SKILLS_RE.replace_all(requirement_quote, " ");
    crate::guardrails::skill_guard::required_skill_groups(&stripped).is_empty()
}

/// Split a credential predicate into unit segments across `,`, `|`, `and`, ` + `, AND `/`
/// (preserving `TS/SCI` and `Top Secret/SCI` as intact clearance tokens, H-R13-16, M-R13-4, R14 `ts0`).
fn split_cred_units(predicate: &str) -> Vec<&str> {
    let mut out = Vec::new();
    for chunk in CRED_UNIT_SPLIT_RE.split(predicate) {
        let mut start = 0usize;
        let bytes = chunk.as_bytes();
        for (i, &b) in bytes.iter().enumerate() {
            if b == b'/' {
                let after = chunk[i + 1..].trim_start();
                let is_sci_suffix = after
                    .as_bytes()
                    .get(..3)
                    .is_some_and(|s| s.eq_ignore_ascii_case(b"sci"))
                    && after
                        .as_bytes()
                        .get(3)
                        .is_none_or(|b| !b.is_ascii_alphanumeric());
                if !is_sci_suffix {
                    let seg = chunk[start..i].trim();
                    if !seg.is_empty() {
                        out.push(seg);
                    }
                    start = i + 1;
                }
            }
        }
        let tail = chunk[start..].trim();
        if !tail.is_empty() {
            out.push(tail);
        }
    }
    out
}

static PURE_CRED_WORD_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"[a-z0-9]+(?:-[a-z0-9]+)*").unwrap());
static PURE_CRED_FILLER_WORDS: LazyLock<HashSet<&'static str>> = LazyLock::new(|| {
    [
        "a",
        "active",
        "also",
        "an",
        "and",
        "applicant",
        "applicants",
        "are",
        "associate",
        "be",
        "candidate",
        "candidates",
        "cert",
        "certificate",
        "certification",
        "certifications",
        "certified",
        "ci",
        "clearance",
        "clearances",
        "confidential",
        "counterintelligence",
        "credential",
        "credentials",
        "current",
        "currently",
        "desired",
        "dod",
        "doe",
        "either",
        "for",
        "fsp",
        "full",
        "full-scope",
        "good",
        "have",
        "higher",
        "hold",
        "holding",
        "in",
        "interim",
        "is",
        "l",
        "level",
        "lifestyle",
        "maintain",
        "maintaining",
        "mandatory",
        "must",
        "needed",
        "obtain",
        "of",
        "or",
        "poly",
        "polygraph",
        "possess",
        "possessing",
        "preferred",
        "professional",
        "public",
        "q",
        "required",
        "requires",
        "sci",
        "scope",
        "secret",
        "security",
        "should",
        "specialty",
        "standing",
        "status",
        "the",
        "tier",
        "to",
        "top",
        "trust",
        "ts",
        "valid",
        "with",
    ]
    .into_iter()
    .collect()
});

/// Returns `true` when `branch` is a PURE, single-clause credential obligation containing ZERO
/// unrecognized substantive terms (no skills, durations, waivers, citizenship, passport, license,
/// or unevaluable requirements — R15 `focus/must0..7`).
fn is_pure_credential_branch(branch: &str) -> bool {
    let cleaned = strip_outer_parens(branch);
    if cleaned.is_empty()
        || EQUIV_BRANCH_RE.is_match(cleaned)
        || NON_CRED_ALT_RE.is_match(cleaned)
        || crate::guardrails::tenure_guard::minimum_years(cleaned).is_some()
        || split_mandatory_clauses(cleaned).len() > 1
    {
        return false;
    }
    if !is_pure_credential_requirement(cleaned) {
        return false;
    }
    // Strip all recognized certification and clearance names, then reject if ANY unrecognized
    // substantive word remains (`citizenship`, `passport`, `license`, `visa`, etc.).
    let mut scrubbed = STRIP_CERT_EMBEDDED_SKILLS_RE
        .replace_all(cleaned, " ")
        .into_owned();
    for (_, rx) in NAMED_CERTS.iter() {
        scrubbed = rx.replace_all(&scrubbed, " ").into_owned();
    }
    scrubbed = GIAC_CODE_RE.replace_all(&scrubbed, " ").into_owned();
    scrubbed = AWS_CERT_SPAN_RE.replace_all(&scrubbed, " ").into_owned();
    let lowered = scrubbed.to_lowercase();
    PURE_CRED_WORD_RE
        .find_iter(&lowered)
        .all(|m| PURE_CRED_FILLER_WORDS.contains(m.as_str()))
}

/// Recursively verify that EVERY mandatory clause of `expr` is satisfied by a PROVEN,
/// applicant-held active credential on a PURE credential branch (`CredOutcome::Ok`, NEVER
/// `CredOutcome::Waived` and NEVER dropping non-credential conjuncts like `8 years of Rust`,
/// `US citizenship`, or `passport`, fixing R14 `credAlt0/1/2/10`, `mixed5_0`, `mixed0_0`,
/// `waived1`, `nest0`, and R15 `focus/must0..7`).
fn expr_satisfied_by_proven_pure_credentials(
    expr: &str,
    res: &ResumeCredentials,
    depth: usize,
) -> bool {
    if depth > 8 {
        return false;
    }
    // Split top-level mandatory clauses BEFORE stripping wrapper prose so `"An active (CISSP or
    // CISM) certification is required in addition to 8 years of Python experience."` keeps BOTH
    // mandatory clauses intact (`focus/must1`, `must0`, `must3`).
    let top_clauses = split_mandatory_clauses(expr.trim());
    if top_clauses.len() > 1 {
        return top_clauses
            .iter()
            .all(|c| expr_satisfied_by_proven_pure_credentials(c, res, depth + 1));
    }
    let stripped = strip_outer_parens(expr);
    if stripped.is_empty() {
        return false;
    }
    let clauses = split_mandatory_clauses(stripped);
    if clauses.len() > 1 {
        return clauses
            .iter()
            .all(|c| expr_satisfied_by_proven_pure_credentials(c, res, depth + 1));
    }
    if is_pure_credential_branch(stripped) {
        return eval_expr(stripped, res, depth + 1) == Some(CredOutcome::Ok);
    }
    let clause = clauses.first().copied().unwrap_or(stripped);
    let or_branches = split_top_level_or_branches(clause);
    if or_branches.len() >= 2 {
        return or_branches.iter().any(|(b, _)| {
            let b_clean = b
                .trim_start_matches(|c: char| c == ',' || c.is_whitespace())
                .trim();
            expr_satisfied_by_proven_pure_credentials(b_clean, res, depth + 1)
        });
    }
    false
}

/// Returns `true` when a mixed requirement (`"Python experience or CISSP"`,
/// `"PMP and (Python experience or CISSP)"`) is COMPLETELY satisfied by proven applicant-held
/// active credentials across every mandatory clause (never via waiver or partial conjunct match).
pub(crate) fn satisfied_by_credential_alternative(requirement_quote: &str, resume: &str) -> bool {
    if !is_credential_requirement(requirement_quote) {
        return false;
    }
    let cleaned_or = OR_HIGHER_RE.replace_all(requirement_quote, "");
    let cleaned = OBTAIN_AND_MAINTAIN_RE.replace_all(&cleaned_or, "obtain");
    let res = extract_resume_credentials(resume);
    expr_satisfied_by_proven_pure_credentials(&cleaned, &res, 0)
}

/// Test whether `text` contains an expired/denied credential status after removing negated-denial
/// affirmations (`not expired`, `never revoked`, `non-expired`, M-R12-4).
fn has_expired_or_denied(text: &str) -> bool {
    let cleaned = NEGATED_DENIAL_WORD_RE.replace_all(text, " ");
    EXPIRED_OR_DENIED_RE.is_match(&cleaned)
}

/// Split a credential sentence into independent predicates across contrast conjunctions
/// (`but`, `however`, adversative `yet`, `whereas`, `while`), subordinate `although`/`though`,
/// independent subjects after `and` (`"I hold CISSP and I have no PMP"`, R14 `status2`), and
/// fresh affirmative predicates after `,` or `and` (M-R11-5), while keeping anaphoric group-status
/// contrast clauses (`"I hold CISSP and CISM, but both expired last year"`, R14 `status8`/`status9`)
/// attached to the credentials they negate.
fn split_credential_predicates(text: &str) -> Vec<&str> {
    let mut contrast_cuts: Vec<(usize, usize)> = Vec::new();
    for m in CONTRAST_SPLIT_RE.find_iter(text) {
        let matched = m.as_str();
        if matched.to_ascii_lowercase().ends_with("yet") {
            let yet_pos = m.end().saturating_sub(3);
            if crate::guardrails::skill_guard::is_negated_yet(text, yet_pos) {
                continue;
            }
        }
        contrast_cuts.push((m.start(), m.end()));
    }
    let mut contrast_parts = Vec::new();
    let mut start = 0usize;
    for (idx, &(cs, ce)) in contrast_cuts.iter().enumerate() {
        let next_end = contrast_cuts.get(idx + 1).map_or(text.len(), |&(ns, _)| ns);
        let after_contrast = text[ce..next_end].trim();
        // R14 `round13/status8`, `status9`, R15 `alt0`, `cert5`: keep anaphoric expiry/denial
        // contrast tails (`"but both expired last year"`, `"but it expired last year"`) attached
        // to the preceding credential(s), EXCEPT when the tail explicitly refers to `"other"`
        // credentials (`"but both of my other certifications expired"`).
        let is_anaphoric_tail = !OTHER_CRED_REF_RE.is_match(after_contrast)
            && (ANAPHORIC_GROUP_REF_RE.is_match(after_contrast)
                || ANAPHORIC_SINGULAR_REF_RE.is_match(after_contrast))
            && (has_expired_or_denied(after_contrast) || IN_PROGRESS_RE.is_match(after_contrast))
            && !has_any_named_cert(after_contrast)
            && !has_any_named_clearance_res(after_contrast);
        if is_anaphoric_tail {
            continue;
        }
        let seg = text[start..cs].trim();
        if !seg.is_empty() {
            contrast_parts.push(seg);
        }
        start = ce;
    }
    let tail = text[start..].trim();
    if !tail.is_empty() {
        contrast_parts.push(tail);
    }

    let mut out = Vec::new();
    for part in contrast_parts {
        let stripped = LEADING_SUBORDINATE_CONTRAST_RE.replace(part, "");
        let working = if stripped.len() != part.len() {
            part[part.len() - stripped.len()..].trim()
        } else {
            part
        };
        // R14 `status2` & `credAlt0`: split independent subject predicates joined by `and`
        // (`"I hold CISSP and I have no PMP"`, `"I hold PMP and my colleague holds CISSP"`).
        let mut subj_parts = Vec::new();
        let mut s_start = 0usize;
        for m in INDEPENDENT_SUBJECT_AND_RE.find_iter(working) {
            let left = working[s_start..m.start()].trim();
            // Advance past ` and ` while keeping the new subject (`I`, `my colleague`, etc.).
            let matched = m.as_str();
            let and_rel = matched
                .to_ascii_lowercase()
                .find("and")
                .map_or(0, |p| p + 3);
            if !left.is_empty() {
                subj_parts.push(left);
            }
            s_start = m.start() + and_rel;
        }
        let s_tail = working[s_start..].trim();
        if !s_tail.is_empty() {
            subj_parts.push(s_tail);
        }
        for sub in subj_parts {
            if LEADING_SHARED_DENIAL_RE.is_match(sub) {
                if let Some(m) = FRESH_AFFIRMATIVE_COMMA_RE.find(sub) {
                    let left = sub[..m.start()].trim();
                    let right_raw = sub[m.start()..].trim();
                    let right = right_raw
                        .strip_prefix(',')
                        .map(str::trim)
                        .or_else(|| {
                            if right_raw
                                .as_bytes()
                                .get(..3)
                                .is_some_and(|b| b.eq_ignore_ascii_case(b"and"))
                                && right_raw
                                    .as_bytes()
                                    .get(3)
                                    .is_some_and(u8::is_ascii_whitespace)
                            {
                                Some(right_raw[3..].trim())
                            } else {
                                None
                            }
                        })
                        .unwrap_or(right_raw);
                    if !left.is_empty() {
                        out.push(left);
                    }
                    if !right.is_empty() {
                        out.push(right);
                    }
                    continue;
                }
            }
            if !sub.is_empty() {
                out.push(sub);
            }
        }
    }
    out
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum UnitStatus {
    Active,
    Pending,
    Denied,
}

struct ResumeCredentials {
    max_tier: u8,
    max_poly: u8,
    pending_tier: u8,
    denied_or_expired: bool,
    poly_denied: bool,
    active_text: String,
    prog_text: String,
    exp_text: String,
    res_aws_active: Vec<(&'static str, u8)>,
    res_aws_prog: Vec<(&'static str, u8)>,
    res_aws_exp: Vec<(&'static str, u8)>,
    active_giac: HashSet<String>,
    prog_giac: HashSet<String>,
    exp_giac: HashSet<String>,
    named_cert_cache: std::cell::RefCell<std::collections::HashMap<usize, u8>>,
}

/// Extract clearances and named certifications in ONE unified ordered pass per predicate so
/// shared plural and leading statuses propagate across credential categories (`Secret clearance
/// and PMP have expired`, `Previously held Secret clearance and CISSP`, H-R11-12), parenthetical
/// aliases inherit leading qualified statuses (`Expired Top Secret clearance (TS/SCI)`, H-R11-13),
/// and polygraph-only pending notes never cancel an active clearance tier (M-R11-6).
fn extract_resume_credentials(resume: &str) -> ResumeCredentials {
    let mut max_tier = 0u8;
    let mut max_poly = 0u8;
    let mut pending_tier = 0u8;
    let mut denied_or_expired = false;
    let mut poly_denied = false;
    let mut active_lines = Vec::new();
    let mut prog_lines = Vec::new();
    let mut exp_lines = Vec::new();

    for line_seg in CERT_LINE_SPLIT_RE.split(resume) {
        let line_has_clearance_ctx = RESUME_CLEARANCE_CTX_RE.is_match(line_seg);
        for predicate in split_credential_predicates(line_seg) {
            // R14 `credAlt0`, R15 `cert2/4/9`, R20 `r19/cred7`: Never credit third-party
            // credentials even when comma-separated appositives (`"My manager, not me, holds CISSP."`)
            // split the predicate into multiple raw units; only continue if a separate unit
            // explicitly introduces a first-person subject/possessive (`I hold`, `my CISSP`).
            let units_raw = split_cred_units(predicate);
            let predicate_is_third_party = CRED_THIRD_PARTY_ACTOR_RE.is_match(predicate)
                || crate::guardrails::skill_guard::has_third_party_actor(predicate);
            let has_first_person_unit = units_raw.iter().any(|u| {
                FIRST_PERSON_CRED_SUBJECT_RE.is_match(u)
                    || (FIRST_PERSON_POSSESSIVE_CRED_RE.is_match(u)
                        && !CRED_THIRD_PARTY_ACTOR_RE.is_match(u)
                        && !crate::guardrails::skill_guard::has_third_party_actor(u))
            });
            if predicate_is_third_party && !has_first_person_unit {
                continue;
            }
            if LEADING_SHARED_DENIAL_RE.is_match(predicate) {
                exp_lines.push(predicate.to_string());
                if has_any_named_clearance_res(predicate)
                    || RESUME_CLEARANCE_CTX_RE.is_match(predicate)
                {
                    denied_or_expired = true;
                    if POLY_FULL_RE.is_match(predicate) || POLY_CI_RE.is_match(predicate) {
                        poly_denied = true;
                    }
                }
                continue;
            }
            let mut raw_units: Vec<String> = Vec::new();
            for piece in units_raw {
                let trimmed = piece.trim();
                if trimmed.is_empty() {
                    continue;
                }
                if !piece_has_any_credential(trimmed, line_has_clearance_ctx) {
                    // R15 `cert2`, `cert4`, `cert7`: Only attach a credential-free piece to the
                    // previous credential unit if it is a status/anaphoric/polygraph modifier,
                    // NOT an unrelated action clause (`"worked with a security engineer"`,
                    // `"taught a workshop"`).
                    if !UNRELATED_ACTION_CLAUSE_RE.is_match(trimmed)
                        && !OTHER_CRED_REF_RE.is_match(trimmed)
                        && !SEPARATE_CRED_SUBJECT_RE.is_match(trimmed)
                        && CRED_FRAGMENT_RE.is_match(trimmed)
                    {
                        if let Some(prev) = raw_units.last_mut() {
                            prev.push_str(", ");
                            prev.push_str(trimmed);
                        }
                    }
                    continue;
                }
                raw_units.push(trimmed.to_string());
            }

            struct UnifiedUnit {
                text: String,
                has_clearance: bool,
                has_cert: bool,
                tier: u8,
                poly: u8,
                pending: u8,
                denied: bool,
                poly_denied: bool,
                status: UnitStatus,
                bare: bool,
                present_active: bool,
                has_plural_status: bool,
                has_plural_quant: bool,
                has_contrast_plural: bool,
                leading_shared_status: Option<UnitStatus>,
            }

            let mut evaluated: Vec<UnifiedUnit> = Vec::with_capacity(raw_units.len());
            let mut leading_third_party = false;
            let mut leading_non_possession = false;
            for seg in raw_units {
                if CRED_THIRD_PARTY_ACTOR_RE.is_match(&seg)
                    || crate::guardrails::skill_guard::has_third_party_actor(&seg)
                {
                    // R16 `cred0,1,7,8,9,10`: Carry third-party ownership across coordinated bare
                    // siblings (`"My manager holds PMP and CISSP"`, `"Our director holds CISM and
                    // CISSP"`) regardless of order.
                    leading_third_party = true;
                    continue;
                }
                if leading_third_party {
                    // R17 `extras/cred0..3`: Adjectives like `"a valid CISSP"` or `"active CISSP"`
                    // after `"My manager holds PMP and ..."` still belong to the third-party actor.
                    // Only an explicit first-person subject/possessive (`I hold`, `my CISSP is active`)
                    // breaks third-party ownership within a single predicate.
                    let starts_first_person = FIRST_PERSON_CRED_SUBJECT_RE.is_match(&seg)
                        || (FIRST_PERSON_POSSESSIVE_CRED_RE.is_match(&seg)
                            && !CRED_THIRD_PARTY_ACTOR_RE.is_match(&seg));
                    if !starts_first_person {
                        continue;
                    }
                    leading_third_party = false;
                }
                let is_non_poss_stmt = (NON_POSSESSION_REQUIREMENT_RE.is_match(&seg)
                    || NON_POSSESSION_ACTION_RE.is_match(&seg))
                    && (SUBORDINATE_REQ_THAT_RE.is_match(&seg)
                        || !FIRST_PERSON_POSSESSION_RE.is_match(&seg))
                    && !has_expired_or_denied(&seg);
                if is_non_poss_stmt {
                    // R18 `r18/cred5,9`, `extras/cred4`: Carry non-possession requirement/discussion
                    // scope across coordinated bare siblings (`"My role requires CISM and CISSP."`,
                    // `"My manager and I discussed CISSP."`).
                    leading_non_possession = true;
                    continue;
                }
                if leading_non_possession {
                    let starts_first_person = FIRST_PERSON_CRED_SUBJECT_RE.is_match(&seg)
                        || (FIRST_PERSON_POSSESSIVE_CRED_RE.is_match(&seg)
                            && !NON_POSSESSION_REQUIREMENT_RE.is_match(&seg)
                            && !CRED_THIRD_PARTY_ACTOR_RE.is_match(&seg));
                    if !starts_first_person {
                        continue;
                    }
                    leading_non_possession = false;
                }
                let has_cert = has_any_named_cert(&seg);
                let has_clearance = line_has_clearance_ctx
                    && (has_any_named_clearance_res(&seg)
                        || (!has_cert && RESUME_CLEARANCE_CTX_RE.is_match(&seg)));

                // Parse clearance tier/polygraph/parenthetical modifiers accurately.
                let mut seg_tier = 0u8;
                let mut seg_poly = 0u8;
                let mut seg_pending = 0u8;
                let mut seg_denied = false;
                let mut seg_poly_denied = false;
                let mut seg_explicit_status: Option<UnitStatus> = None;
                let mut leading_denied = false;
                let mut leading_pending = false;

                if has_clearance {
                    let subs: Vec<&str> = seg
                        .split(['(', ')'])
                        .map(str::trim)
                        .filter(|s| !s.is_empty())
                        .collect();
                    for sub in subs {
                        let sub_has_poly_denial = POLY_DENIED_RE.is_match(sub);
                        let cleaned_sub_cow = if sub_has_poly_denial {
                            seg_poly_denied = true;
                            POLY_DENIED_RE.replace_all(sub, " ")
                        } else {
                            std::borrow::Cow::Borrowed(sub)
                        };
                        let cleaned_sub = cleaned_sub_cow.as_ref();
                        let tier = res_clearance_tier(cleaned_sub);
                        let poly = req_poly_level(cleaned_sub);
                        let is_poly_only = tier == 0 && poly > 0;

                        if has_expired_or_denied(cleaned_sub) {
                            if is_poly_only {
                                seg_poly_denied = true;
                                seg_poly = 0;
                                continue;
                            }
                            // H-R13-13: Zero `seg_tier`/`seg_poly` FIRST when a tierless status
                            // fragment (`(both expired)`, `(expired)`) applies to the whole unit so
                            // `seg_explicit_status = Some(UnitStatus::Denied)` is set and shared
                            // plural expiration propagates to earlier siblings (`CISSP and TS/SCI
                            // clearance (both expired)`).
                            if tier == 0 {
                                seg_tier = 0;
                                seg_poly = 0;
                            }
                            seg_denied = true;
                            if seg_tier == 0 {
                                seg_explicit_status = Some(UnitStatus::Denied);
                            }
                            // H-R11-13: Bind leading denial to parenthetical aliases even when
                            // the leading name already carried a tier ("Expired Top Secret (TS/SCI)").
                            leading_denied = true;
                            continue;
                        }
                        if IN_PROGRESS_RE.is_match(cleaned_sub)
                            || OBTAIN_CUE_RE.is_match(cleaned_sub)
                        {
                            // M-R11-6: "(polygraph pending)" affects polygraph ONLY, never
                            // cancelling an independently active clearance tier.
                            if is_poly_only {
                                seg_poly = 0;
                                continue;
                            }
                            let effective_pending = if tier > 0 { tier } else { seg_tier };
                            seg_pending = seg_pending.max(effective_pending);
                            if tier == 0 {
                                seg_tier = 0;
                                seg_poly = 0;
                            }
                            if seg_tier == 0 && seg_explicit_status != Some(UnitStatus::Denied) {
                                seg_explicit_status = Some(UnitStatus::Pending);
                            }
                            // H-R11-13: Bind leading pending status to parenthetical aliases
                            // ("Pending Top Secret clearance (TS/SCI).").
                            leading_pending = true;
                            continue;
                        }
                        if leading_denied && !EXPLICIT_ACTIVE_STATUS_RE.is_match(cleaned_sub) {
                            continue;
                        }
                        if leading_pending && !EXPLICIT_ACTIVE_STATUS_RE.is_match(cleaned_sub) {
                            seg_pending = seg_pending.max(tier);
                            continue;
                        }
                        seg_tier = seg_tier.max(tier);
                        seg_poly = seg_poly.max(poly);
                    }
                } else if has_expired_or_denied(&seg) {
                    seg_denied = true;
                    seg_explicit_status = Some(UnitStatus::Denied);
                } else if IN_PROGRESS_RE.is_match(&seg) {
                    seg_explicit_status = Some(UnitStatus::Pending);
                }

                let has_explicit_active = EXPLICIT_ACTIVE_STATUS_RE.is_match(&seg);
                let present_active = EXPLICIT_PRESENT_ACTIVE_RE.is_match(&seg);
                let status = seg_explicit_status.unwrap_or(UnitStatus::Active);
                let bare = seg_explicit_status.is_none() && !has_explicit_active;
                let leading_shared_status = if LEADING_UNIT_DENIAL_RE.is_match(&seg) {
                    Some(UnitStatus::Denied)
                } else if LEADING_UNIT_PENDING_RE.is_match(&seg) {
                    Some(UnitStatus::Pending)
                } else {
                    None
                };
                evaluated.push(UnifiedUnit {
                    text: seg,
                    has_clearance,
                    has_cert,
                    tier: seg_tier,
                    poly: seg_poly,
                    pending: seg_pending,
                    denied: seg_denied,
                    poly_denied: seg_poly_denied,
                    status,
                    bare,
                    present_active,
                    has_plural_status: false,
                    has_plural_quant: false,
                    has_contrast_plural: false,
                    leading_shared_status,
                });
                let last = evaluated.last_mut().unwrap();
                last.has_plural_status = SHARED_PLURAL_STATUS_RE.is_match(&last.text);
                last.has_plural_quant = SHARED_PLURAL_QUANT_RE.is_match(&last.text)
                    || ANAPHORIC_GROUP_REF_RE.is_match(&last.text);
                last.has_contrast_plural =
                    CONTRAST_WORD_RE.is_match(&last.text) && last.has_plural_quant;
            }

            // Backward propagation across ALL credential categories for shared plural predicates
            // ("Secret clearance and PMP have expired", "I earned CISSP and CISM, both now expired",
            // "I hold CISSP and CISM, but both expired last year", H-R11-12, H-R12-17, R14).
            // Runs in strictly O(N) total time: tracks `active_plural_quant` in a single forward
            // sweep and stops backward walks at units already propagated to the same status.
            let mut active_plural_quant = false;
            for idx in 0..evaluated.len() {
                if !evaluated[idx].bare && evaluated[idx].present_active {
                    active_plural_quant = false;
                }
                let status = evaluated[idx].status;
                let cur_plural_quant = evaluated[idx].has_plural_quant;
                let explicit_plural_quant = cur_plural_quant || active_plural_quant;
                if cur_plural_quant {
                    active_plural_quant = true;
                }
                if !matches!(status, UnitStatus::Denied | UnitStatus::Pending) {
                    continue;
                }
                if !evaluated[idx].has_plural_status && !explicit_plural_quant {
                    continue;
                }
                let has_plural_override = explicit_plural_quant || evaluated[idx].has_plural_status;
                let force_contrast_override = evaluated[idx].has_contrast_plural;
                let both_covers_entire_pair =
                    evaluated.len() == 2 && idx == 1 && explicit_plural_quant;
                for prev in evaluated[..idx].iter_mut().rev() {
                    // R15 alternating-status O(N) guarantee: Once a prior unit already carries an
                    // explicit or propagated `Denied`/`Pending` status, stop walking immediately so
                    // alternating `PMP are expired, CKA are pending` chains never revisit prefixes
                    // and never corrupt an already-resolved status.
                    if matches!(prev.status, UnitStatus::Denied | UnitStatus::Pending) {
                        break;
                    }
                    let can_override = prev.bare
                        || force_contrast_override
                        || both_covers_entire_pair
                        || (has_plural_override && !prev.present_active);
                    if !can_override {
                        break;
                    }
                    prev.status = status;
                    prev.bare = false;
                    match status {
                        UnitStatus::Denied => {
                            prev.tier = 0;
                            prev.poly = 0;
                            prev.pending = 0;
                            prev.denied = true;
                        }
                        UnitStatus::Pending => {
                            prev.pending = prev.pending.max(prev.tier);
                            prev.tier = 0;
                            prev.poly = 0;
                        }
                        UnitStatus::Active => {}
                    }
                }
            }
            // Forward propagation across ALL credential categories for leading shared predicates
            // ("Previously held Secret clearance and CISSP", "Currently studying for CISSP and CISM",
            // "I have applied for CISM and an active CISSP.", R20 `r18/cred31`).
            for idx in 0..evaluated.len() {
                let Some(status) = evaluated[idx].leading_shared_status else {
                    continue;
                };
                for next in &mut evaluated[idx + 1..] {
                    let is_adjectival_np = next.status == UnitStatus::Active
                        && !INDEPENDENT_ACTIVE_PRED_RE.is_match(&next.text);
                    if !next.bare && !is_adjectival_np {
                        break;
                    }
                    next.status = status;
                    next.bare = false;
                    match status {
                        UnitStatus::Denied => {
                            next.tier = 0;
                            next.poly = 0;
                            next.pending = 0;
                            next.denied = true;
                        }
                        UnitStatus::Pending => {
                            next.pending = next.pending.max(next.tier);
                            next.tier = 0;
                            next.poly = 0;
                        }
                        UnitStatus::Active => {}
                    }
                }
            }

            for unit in evaluated {
                if unit.has_clearance {
                    max_tier = max_tier.max(unit.tier);
                    max_poly = max_poly.max(unit.poly);
                    pending_tier = pending_tier.max(unit.pending);
                    denied_or_expired |= unit.denied;
                    poly_denied |= unit.poly_denied;
                }
                if unit.has_cert {
                    match unit.status {
                        UnitStatus::Denied => exp_lines.push(unit.text),
                        UnitStatus::Pending => prog_lines.push(unit.text),
                        UnitStatus::Active => active_lines.push(unit.text),
                    }
                }
            }
        }
    }

    let active_text = active_lines.join("\n");
    let prog_text = prog_lines.join("\n");
    let exp_text = exp_lines.join("\n");
    let res_aws_active = parse_aws_certs(&active_text);
    let res_aws_prog = parse_aws_certs(&prog_text);
    let res_aws_exp = parse_aws_certs(&exp_text);
    let active_giac = extract_giac_set(&active_text);
    let prog_giac = extract_giac_set(&prog_text);
    let exp_giac = extract_giac_set(&exp_text);

    ResumeCredentials {
        max_tier,
        max_poly,
        pending_tier,
        denied_or_expired,
        poly_denied,
        active_text,
        prog_text,
        exp_text,
        res_aws_active,
        res_aws_prog,
        res_aws_exp,
        active_giac,
        prog_giac,
        exp_giac,
        named_cert_cache: std::cell::RefCell::new(std::collections::HashMap::new()),
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum CredOutcome {
    Ok,
    Waived,
    Partial(&'static str),
    Contradicted(&'static str),
    NotEvidenced(&'static str),
}

impl CredOutcome {
    fn or_rank(&self) -> u8 {
        match self {
            Self::Ok => 4,
            Self::Waived => 3,
            Self::Partial(_) => 2,
            Self::Contradicted(_) => 1,
            Self::NotEvidenced(_) => 0,
        }
    }

    fn and_severity(&self) -> u8 {
        match self {
            Self::Contradicted(_) => 4,
            Self::NotEvidenced(_) => 3,
            Self::Partial(_) => 2,
            Self::Waived => 1,
            Self::Ok => 0,
        }
    }
}

/// Strip leading `"either "` (Unicode boundary-safe, H-R12-1), leading obligation/status prefixes
/// directly preceding a parenthesized choice (`"Must hold (CISSP or CISM)"`, R14 `mand0_0` /
/// `followup/hold0..2`), trailing obligation words following a closing parenthesis, and ALL
/// redundant matching outer parentheses in a single O(N) linear pass (R14 nested-paren scaling).
fn strip_outer_parens(text: &str) -> &str {
    let mut cur = text.trim();
    if cur
        .as_bytes()
        .get(..6)
        .is_some_and(|b| b.eq_ignore_ascii_case(b"either"))
        && cur.as_bytes().get(6).is_some_and(u8::is_ascii_whitespace)
    {
        cur = cur[6..].trim();
    }
    if let Some(m) = LEADING_PAREN_OBLIGATION_RE.find(cur) {
        let rest = cur[m.end()..].trim_start();
        if rest.starts_with('(') {
            cur = rest;
        }
    }
    if cur.starts_with('(') && !cur.ends_with(')') {
        let trimmed_punct = cur.trim_end_matches(['.', '!', ';']);
        if trimmed_punct.ends_with(')') {
            cur = trimmed_punct.trim();
        } else if let Some(m) = TRAILING_PAREN_OBLIGATION_RE.find(cur) {
            let candidate = cur[..m.start()].trim();
            let trailing = &cur[m.start()..];
            if candidate.ends_with(')') && !MANDATORY_SEP_RE.is_match(trailing) {
                cur = candidate;
            }
        }
    }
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
    let inner = cur[lo..hi].trim();
    if inner
        .as_bytes()
        .get(..6)
        .is_some_and(|b| b.eq_ignore_ascii_case(b"either"))
        && inner.as_bytes().get(6).is_some_and(u8::is_ascii_whitespace)
    {
        inner[6..].trim()
    } else {
        inner
    }
}

/// Precompute per-byte parenthesis depth in ONE O(N) linear pass (M-R12-12).
fn compute_paren_depths(text: &str) -> Vec<i32> {
    let mut depths = Vec::with_capacity(text.len());
    let mut d = 0i32;
    for b in text.bytes() {
        depths.push(d);
        match b {
            b'(' => d += 1,
            b')' => d = (d - 1).max(0),
            _ => {}
        }
    }
    depths
}

static BENIGN_AUDIENCE_PREAMBLE_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(concat!(
        r"(?i)^(?:for|as\s+an?|within)\s+(?:the\s+|our\s+|this\s+|all\s+)?",
        r"(?:(?:senior|junior|staff|principal|lead|mid-level|entry-level|associate|cloud|platform|",
        r"backend|frontend|full-stack|devops|security|systems|software|data|ml|ai|",
        r"site\s+reliability|network|infrastructure|enterprise|federal|government|defense|dod|",
        r"public\s+sector|commercial|internal|external)\s+)*",
        r"(?:software|systems|security|platform|cloud|backend|frontend|devops|data|network|",
        r"site\s+reliability|application|infrastructure|product|qa|test)?\s*",
        r"(?:engineers?|developers?|architects?|analysts?|administrators?|specialists?|",
        r"consultants?|managers?|leads?|directors?|scientists?|practitioners?|professionals?|",
        r"candidates?|applicants?|roles?|positions?|teams?|tracks?|organizations?|departments?|",
        r"environments?)$"
    ))
    .unwrap()
});
static ADDITIVE_MANDATORY_PREFIX_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)^(?:besides|in\s+addition\s+to|on\s+top\s+of|apart\s+from|along\s+with|as\s+well\s+as)\b")
        .unwrap()
});
static STARTS_WITH_OR_WORD_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?i)^or\b").unwrap());

/// Strict complete-expression allowlist for benign non-obligation audience/context preambles
/// before a credential alternation (`"For software engineers, CISSP or CISM"`). Any clause that
/// fails this check (including eligibility phrases such as `"For US citizens only"`) is preserved
/// as a mandatory obligation rather than dropped.
fn is_benign_audience_preamble(piece: &str) -> bool {
    let trimmed = piece.trim();
    !trimmed.is_empty()
        && BENIGN_AUDIENCE_PREAMBLE_RE.is_match(trimmed)
        && !has_any_named_cert(trimmed)
        && !has_any_named_clearance_req(trimmed)
        && crate::structure::tech_skills::match_tech_skills(trimmed).is_empty()
        && crate::guardrails::tenure_guard::minimum_years(trimmed).is_none()
}

/// Split a requirement expression into top-level mandatory conjunct clauses respecting parenthesis
/// depth in strictly O(N) time (`"Either (CISSP and CISM) or PMP"` stays intact at top level while
/// `"PMP required, either CISSP or CISM required"` and `"Either CISSP or CISM, PMP also required"`
/// split into two mandatory clauses, H-R11-14, H-R12-18, H-R13-14, M-R12-12, M-R13-10).
pub(crate) fn split_mandatory_clauses(text: &str) -> Vec<&str> {
    split_mandatory_clauses_with_sep(text, &MANDATORY_SEP_RE)
}

/// Clause-level mandatory splitter for `skill_guard`: preserves higher-precedence inline `and`
/// inside duration OR branches (`"3 years of Python and Java or 5 years of Rust"`) while still
/// splitting semicolons, additive phrases, and mandatory comma-separated clauses (`"Python
/// required, Rust or Go is required."`, `"Besides mandatory Python, CISSP or 5 years of Rust"`).
pub(crate) fn split_mandatory_clause_boundaries(text: &str) -> Vec<&str> {
    split_mandatory_clauses_with_sep(text, &CLAUSE_MANDATORY_SEP_RE)
}

fn split_mandatory_clauses_with_sep<'a>(text: &'a str, sep_re: &Regex) -> Vec<&'a str> {
    let depths = compute_paren_depths(text);
    let mut cuts: Vec<(usize, usize)> = Vec::new();
    for m in sep_re.find_iter(text) {
        if depths.get(m.start()).copied().unwrap_or(0) == 0 {
            cuts.push((m.start(), m.end()));
        }
    }
    for m in COMMA_EITHER_RE.find_iter(text) {
        if depths.get(m.start()).copied().unwrap_or(0) == 0 {
            // Keep `"either"` at the start of the right clause.
            cuts.push((m.start(), m.start() + 1));
        }
    }
    // Precompute top-level OR positions, comma offsets, and per-segment credential presence ONCE
    // so every byte of `text` is scanned O(1) times regardless of how many commas appear.
    let mut first_top_or: Option<usize> = None;
    let mut last_top_or: Option<usize> = None;
    for m in OR_WORD_RE.find_iter(text) {
        if depths.get(m.start()).copied().unwrap_or(0) == 0 {
            if first_top_or.is_none() {
                first_top_or = Some(m.start());
            }
            last_top_or = Some(m.start());
        }
    }
    let top_commas: Vec<usize> = text
        .bytes()
        .enumerate()
        .filter_map(|(idx, b)| (b == b',' && depths[idx] == 0).then_some(idx))
        .collect();
    if !top_commas.is_empty() {
        let text_ends_with_obligation = ENDS_WITH_OBLIGATION_RE.is_match(text);
        let mut segments: Vec<&str> = Vec::with_capacity(top_commas.len() + 1);
        let mut seg_start = 0usize;
        for &cidx in &top_commas {
            segments.push(text[seg_start..cidx].trim());
            seg_start = cidx + 1;
        }
        segments.push(text[seg_start..].trim());

        let seg_has_cred: Vec<bool> = segments
            .iter()
            .map(|s| has_any_named_cert(s) || has_any_named_clearance_req(s))
            .collect();
        let mut suffix_has_cred = vec![false; top_commas.len()];
        let mut seen_cred = *seg_has_cred.last().unwrap_or(&false);
        for k in (0..top_commas.len()).rev() {
            suffix_has_cred[k] = seen_cred;
            seen_cred |= seg_has_cred[k];
        }

        // Identify Oxford-comma serial disjunctions (`"A, B, or CISSP"`) in one O(K) reverse pass
        // so serial alternatives are NOT shattered into mandatory AND clauses, while explicit
        // mandatory/additive lead-ins before the list (`"Besides Python, CISSP, CISM, or CISA"`)
        // still split cleanly.
        let mut comma_in_oxford_or = vec![false; top_commas.len()];
        let mut in_oxford = false;
        for k in (0..top_commas.len()).rev() {
            if STARTS_WITH_OR_WORD_RE.is_match(segments[k + 1]) {
                in_oxford = true;
            }
            let seg_is_explicit_boundary = ENDS_WITH_OBLIGATION_RE.is_match(segments[k])
                || ADDITIVE_MANDATORY_PREFIX_RE.is_match(segments[k]);
            if seg_is_explicit_boundary {
                comma_in_oxford_or[k] = false;
                in_oxford = false;
            } else {
                comma_in_oxford_or[k] = in_oxford;
            }
        }

        for (k, &idx) in top_commas.iter().enumerate() {
            let seg_left = segments[k];
            let right_seg = segments[k + 1];
            let left_obligation = ENDS_WITH_OBLIGATION_RE.is_match(seg_left);
            let is_last_comma = k + 1 == top_commas.len();
            // Additive mandatory lead-ins (`"Besides the mandatory 8 years of Python experience
            // under TS/SCI clearance, CISSP or CISM is required."`) ALWAYS open a mandatory clause.
            let left_additive_prefix =
                ADDITIVE_MANDATORY_PREFIX_RE.is_match(seg_left) && !right_seg.is_empty();
            // Outside an Oxford-comma serial disjunction (`A, B, or C`), preserve BOTH:
            // (a) non-credential prefixes that are not benign audience preambles (`"For US
            //     citizens only, CISSP or Python"`, `"US citizenship, CISSP or Python"`), AND
            // (b) credential-bearing prefixes that ALSO carry non-credential obligations or
            //     independent obligation modals (`"Mandatory 8 years of Python experience under
            //     TS/SCI clearance, CISSP or CISM is required."`).
            let left_mandatory_prefix = !comma_in_oxford_or[k]
                && suffix_has_cred[k]
                && ((!seg_has_cred[k] && !is_benign_audience_preamble(seg_left))
                    || (seg_has_cred[k]
                        && (!is_pure_credential_branch(seg_left)
                            || (CONTAINS_OBLIGATION_MODAL_RE.is_match(seg_left)
                                && CONTAINS_OBLIGATION_MODAL_RE.is_match(right_seg)))));
            let right_trailing_mandatory = is_last_comma
                && first_top_or.is_some_and(|p| p < idx)
                && last_top_or.is_none_or(|p| p < idx)
                && ((text_ends_with_obligation && ENDS_WITH_OBLIGATION_RE.is_match(right_seg))
                    || CONTAINS_OBLIGATION_MODAL_RE.is_match(right_seg));
            // Check parenthesized OR group immediately after the comma in O(paren-group len).
            let right_paren_group = if seg_has_cred[k] && right_seg.starts_with('(') {
                let tail = &text[idx + 1..];
                let trimmed_offset = tail.len() - tail.trim_start().len();
                let open_pos = idx + 1 + trimmed_offset;
                let mut close_pos = None;
                let mut d = 0i32;
                for (off, b) in text[open_pos..].bytes().enumerate() {
                    match b {
                        b'(' => d += 1,
                        b')' => {
                            d -= 1;
                            if d == 0 {
                                close_pos = Some(open_pos + off);
                                break;
                            }
                        }
                        _ => {}
                    }
                }
                close_pos.is_some_and(|cp| OR_WORD_RE.is_match(&text[open_pos..=cp]))
            } else {
                false
            };
            if left_obligation
                || left_additive_prefix
                || left_mandatory_prefix
                || right_trailing_mandatory
                || right_paren_group
            {
                cuts.push((idx, idx + 1));
            }
        }
    }
    // R16 `both0_0,1_0`: When a comma cut and a longer `, plus` / `, along with` separator start
    // at the exact same byte offset, prefer the longer cut so `"plus "` is consumed cleanly.
    cuts.sort_by_key(|&(s, e)| (s, std::cmp::Reverse(e)));
    let mut out = Vec::new();
    let mut start = 0usize;
    for (s, e) in cuts {
        if s < start {
            continue;
        }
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

/// Split a clause at top-level `or` (paren depth == 0) in O(N) time, also splitting Oxford-list
/// commas BEFORE an `or` (`"CISSP, CISM, or CISA"`) without misreading leading preambles
/// (`"For software engineers, CISSP or CISM"`, M-R13-3) or trailing non-credential prose after the
/// last `or` as alternative waivers (H-R11-14, M-R12-12).
fn split_top_level_or_branches(clause: &str) -> Vec<(&str, bool)> {
    let depths = compute_paren_depths(clause);
    let mut or_cuts: Vec<(usize, usize)> = Vec::new();
    for m in OR_WORD_RE.find_iter(clause) {
        if depths.get(m.start()).copied().unwrap_or(0) == 0 {
            or_cuts.push((m.start(), m.end()));
        }
    }
    if or_cuts.is_empty() {
        return Vec::new();
    }
    // Collect `(slice, directly_introduced_by_or, had_oxford_comma)` segments.
    let mut raw_or_segs: Vec<(&str, bool, bool)> = Vec::new();
    let mut start = 0usize;
    for (idx, &(s, e)) in or_cuts.iter().enumerate() {
        let raw_before = clause[start..s].trim();
        let had_oxford_comma = raw_before.ends_with(',');
        let seg = raw_before.trim_end_matches(',').trim();
        if !seg.is_empty() {
            raw_or_segs.push((seg, idx > 0, had_oxford_comma));
        }
        start = e;
    }
    let tail = clause[start..].trim();
    if !tail.is_empty() {
        raw_or_segs.push((tail, true, false));
    }

    let mut out: Vec<(&str, bool)> = Vec::new();
    for (seg_idx, (seg, after_or, had_oxford_comma)) in raw_or_segs.into_iter().enumerate() {
        // Expand comma-separated list items in the segment BEFORE the first `or`:
        // - For explicit Oxford-comma serial disjunctions (`"Bachelor's degree, 5 years of
        //   experience, or CISSP"`), emit all non-preamble serial items as parallel OR branches.
        // - Without an Oxford comma, expand ONLY pure credential items after benign audience
        //   preambles (`"For software engineers, CISSP or CISM"`, `"CISSP, CISM or CISA"`),
        //   never splitting mixed mandatory prefixes like `"Mandatory 8 years of Python under
        //   TS/SCI clearance, CISSP"`.
        if seg_idx == 0 {
            let seg_depths = compute_paren_depths(seg);
            let mut comma_cuts = Vec::new();
            for (bidx, b) in seg.bytes().enumerate() {
                if b == b',' && seg_depths[bidx] == 0 {
                    comma_cuts.push(bidx);
                }
            }
            if !comma_cuts.is_empty() {
                let mut pieces = Vec::new();
                let mut cstart = 0usize;
                for c in comma_cuts {
                    let piece = seg[cstart..c].trim();
                    if !piece.is_empty() {
                        pieces.push(piece);
                    }
                    cstart = c + 1;
                }
                let last_piece = seg[cstart..].trim();
                if !last_piece.is_empty() {
                    pieces.push(last_piece);
                }
                if had_oxford_comma {
                    let start_idx = pieces
                        .iter()
                        .position(|p| !is_benign_audience_preamble(p))
                        .unwrap_or(0);
                    for piece in &pieces[start_idx..] {
                        out.push((piece, false));
                    }
                } else {
                    let first_cred_idx = pieces
                        .iter()
                        .position(|p| has_any_named_cert(p) || has_any_named_clearance_req(p));
                    let can_expand = first_cred_idx.is_some_and(|fidx| {
                        pieces[..fidx].iter().all(|p| is_benign_audience_preamble(p))
                            && pieces[fidx..].iter().all(|p| is_pure_credential_branch(p))
                    });
                    if let Some(fidx) = first_cred_idx {
                        if can_expand {
                            for piece in &pieces[fidx..] {
                                out.push((piece, false));
                            }
                        } else {
                            out.push((seg, false));
                        }
                    } else {
                        out.push((seg, false));
                    }
                }
                continue;
            }
        }
        // For the trailing segment after `or`, strip non-credential trailing prose after a top-level
        // comma (e.g. `"CISM, strong communication skills"`) so prose does not waive the requirement.
        let cleaned_seg = if after_or {
            let seg_depths = compute_paren_depths(seg);
            if let Some(comma_pos) = seg
                .bytes()
                .enumerate()
                .find(|&(i, b)| b == b',' && seg_depths[i] == 0)
                .map(|(i, _)| i)
            {
                let right = seg[comma_pos + 1..].trim();
                let right_has_cred =
                    has_any_named_cert(right) || has_any_named_clearance_req(right);
                let right_has_obligation = ENDS_WITH_OBLIGATION_RE.is_match(right)
                    || CONTAINS_OBLIGATION_MODAL_RE.is_match(right)
                    || crate::guardrails::tenure_guard::minimum_years(right).is_some()
                    || !crate::structure::tech_skills::match_tech_skills_for_guardrails(right)
                        .is_empty();
                if !right_has_cred && !right_has_obligation && !EQUIV_BRANCH_RE.is_match(right) {
                    seg[..comma_pos].trim()
                } else {
                    seg
                }
            } else {
                seg
            }
        } else {
            seg
        };
        if !cleaned_seg.is_empty() {
            out.push((cleaned_seg, after_or));
        }
    }
    out
}

fn eval_clearance_atom(clause: &str, res: &ResumeCredentials) -> Option<CredOutcome> {
    if !has_any_named_clearance_req(clause) || OBTAIN_CUE_RE.is_match(clause) {
        return None;
    }
    let req_tier = req_clearance_tier(clause);
    let req_poly = req_poly_level(clause);
    if req_tier == 0 && req_poly == 0 {
        return None;
    }
    // M-R12-1: Enforce standalone polygraph conjuncts (`"Active TS/SCI clearance and a full-scope
    // polygraph required"` where the second conjunct carries `req_poly > 0` and `req_tier == 0`).
    if req_tier == 0 {
        if res.max_poly >= req_poly {
            return Some(CredOutcome::Ok);
        }
        if res.max_poly > 0 {
            return Some(CredOutcome::Contradicted("clearance_polygraph_mismatch"));
        }
        if res.poly_denied {
            return Some(CredOutcome::Contradicted("clearance_polygraph_denied"));
        }
        return Some(CredOutcome::Partial("clearance_polygraph_missing"));
    }
    if res.max_tier >= req_tier && res.max_poly >= req_poly {
        return Some(CredOutcome::Ok);
    }
    if res.max_tier >= req_tier && req_poly > 0 && res.max_poly < req_poly {
        if res.max_poly > 0 {
            return Some(CredOutcome::Contradicted("clearance_polygraph_mismatch"));
        }
        if res.poly_denied {
            return Some(CredOutcome::Contradicted("clearance_polygraph_denied"));
        }
        return Some(CredOutcome::Partial("clearance_polygraph_missing"));
    }
    if res.pending_tier >= req_tier {
        return Some(CredOutcome::Partial("clearance_tier_pending"));
    }
    if res.max_tier > 0 && res.max_tier < req_tier {
        return Some(CredOutcome::Contradicted("clearance_tier_below_required"));
    }
    if res.denied_or_expired {
        return Some(CredOutcome::Contradicted("clearance_expired_or_denied"));
    }
    Some(CredOutcome::NotEvidenced("clearance_absent"))
}

fn eval_cert_atom(clause: &str, res: &ResumeCredentials) -> Option<CredOutcome> {
    if NON_CERT_BAIL_RE.is_match(clause) || OBTAIN_CUE_RE.is_match(clause) {
        return None;
    }
    let (b_aws, b_named, b_giac) = extract_certs(clause);
    if b_aws.is_empty() && b_named.is_empty() && b_giac.is_empty() {
        return None;
    }
    let mut outcomes: Vec<CredOutcome> = Vec::new();
    for (r_track, r_tier) in b_aws {
        if res.res_aws_active.iter().any(|&(t, ti)| {
            t == r_track && (r_tier == 0 || ti >= r_tier || (ti == 0 && r_tier <= 2))
        }) {
            outcomes.push(CredOutcome::Ok);
        } else if res
            .res_aws_active
            .iter()
            .any(|&(t, ti)| t == r_track && ti > 0 && ti < r_tier)
            || res.res_aws_prog.iter().any(|&(t, _)| t == r_track)
        {
            outcomes.push(CredOutcome::Partial(
                "certification_lower_tier_or_in_progress",
            ));
        } else if res.res_aws_exp.iter().any(|&(t, _)| t == r_track) {
            outcomes.push(CredOutcome::Contradicted("certification_expired"));
        } else {
            outcomes.push(CredOutcome::NotEvidenced("certification_absent"));
        }
    }
    for cid_idx in b_named {
        let status = {
            let mut cache = res.named_cert_cache.borrow_mut();
            *cache.entry(cid_idx).or_insert_with(|| {
                let rx = &NAMED_CERTS[cid_idx].1;
                if rx.is_match(&res.active_text) {
                    3
                } else if rx.is_match(&res.prog_text) {
                    2
                } else if rx.is_match(&res.exp_text) {
                    1
                } else {
                    0
                }
            })
        };
        match status {
            3 => outcomes.push(CredOutcome::Ok),
            2 => outcomes.push(CredOutcome::Partial(
                "certification_lower_tier_or_in_progress",
            )),
            1 => outcomes.push(CredOutcome::Contradicted("certification_expired")),
            _ => outcomes.push(CredOutcome::NotEvidenced("certification_absent")),
        }
    }
    for code in b_giac {
        if res.active_giac.contains(&code) {
            outcomes.push(CredOutcome::Ok);
        } else if res.prog_giac.contains(&code) {
            outcomes.push(CredOutcome::Partial(
                "certification_lower_tier_or_in_progress",
            ));
        } else if res.exp_giac.contains(&code) {
            outcomes.push(CredOutcome::Contradicted("certification_expired"));
        } else {
            outcomes.push(CredOutcome::NotEvidenced("certification_absent"));
        }
    }
    combine_mandatory(outcomes)
}

fn combine_mandatory(outcomes: Vec<CredOutcome>) -> Option<CredOutcome> {
    outcomes.into_iter().max_by_key(CredOutcome::and_severity)
}

fn combine_or(outcomes: Vec<CredOutcome>, waived: bool) -> Option<CredOutcome> {
    if outcomes.iter().any(|o| matches!(o, CredOutcome::Ok)) {
        return Some(CredOutcome::Ok);
    }
    if waived {
        return Some(CredOutcome::Waived);
    }
    outcomes.into_iter().max_by_key(CredOutcome::or_rank)
}

/// Recursively evaluate a credential requirement expression combining clearance tier, polygraph,
/// and certification obligations inside each OR alternative before enforcing mandatory clauses
/// (H-R11-14, H-R11-15, M-R10-4).
fn eval_expr(expr: &str, res: &ResumeCredentials, depth: usize) -> Option<CredOutcome> {
    if depth > 8 {
        return None;
    }
    let stripped = strip_outer_parens(expr);
    if stripped.is_empty() {
        return None;
    }

    let clauses = split_mandatory_clauses(stripped);
    if clauses.len() > 1 {
        let mut results = Vec::new();
        for c in clauses {
            if let Some(o) = eval_expr(c, res, depth + 1) {
                results.push(o);
            }
        }
        return combine_mandatory(results);
    }

    let clause = clauses.first().copied().unwrap_or(stripped);
    if OBTAIN_CUE_RE.is_match(clause) && !OR_WORD_RE.is_match(clause) {
        return None;
    }

    let or_branches = split_top_level_or_branches(clause);
    if or_branches.len() >= 2 {
        let clause_waived = EQUIV_BRANCH_RE.is_match(clause);
        let mut branch_results = Vec::new();
        let mut waived = clause_waived;
        for (branch, after_or) in or_branches {
            let b_clean = strip_outer_parens(
                branch
                    .trim_start_matches(|c: char| c == ',' || c.is_whitespace())
                    .trim(),
            );
            if EQUIV_BRANCH_RE.is_match(b_clean) {
                waived = true;
                continue;
            }
            if let Some(o) = eval_expr(b_clean, res, depth + 1) {
                branch_results.push(o);
            } else if after_or
                || NON_CRED_ALT_RE.is_match(b_clean)
                || !crate::structure::tech_skills::match_tech_skills_for_guardrails(b_clean)
                    .is_empty()
            {
                // M-R12-3: Explicit non-credential alternative on EITHER side of `or`
                // (`"Python experience or CISSP certification required"` / `"CISSP or 5 years experience"`).
                waived = true;
            }
        }
        return combine_or(branch_results, waived);
    }

    if EQUIV_BRANCH_RE.is_match(clause) {
        return Some(CredOutcome::Waived);
    }

    // Single mandatory clause without top-level `or`: handle comma-separated mandatory items
    // (`CISSP, PMP`) and slash-separated cert alternatives (`CISSP/CISM`) in O(N) time (M-R12-12).
    let mut atom_results = Vec::new();
    let mut any_comma_split = false;
    let mut comma_parts = Vec::new();
    let mut cstart = 0usize;
    let clause_depths = compute_paren_depths(clause);
    for (idx, b) in clause.bytes().enumerate() {
        if b == b',' && clause_depths[idx] == 0 {
            comma_parts.push(clause[cstart..idx].trim());
            cstart = idx + 1;
            any_comma_split = true;
        }
    }
    if any_comma_split {
        comma_parts.push(clause[cstart..].trim());
        for sub in comma_parts {
            if sub.is_empty() || OBTAIN_CUE_RE.is_match(sub) {
                continue;
            }
            if let Some(o) = eval_single_atom(sub, res) {
                atom_results.push(o);
            }
        }
        return combine_mandatory(atom_results);
    }

    eval_single_atom(clause, res)
}

fn eval_single_atom(atom: &str, res: &ResumeCredentials) -> Option<CredOutcome> {
    let mut results = Vec::new();
    if let Some(cl) = eval_clearance_atom(atom, res) {
        results.push(cl);
    }
    // Support slash-separated certification alternatives (`CISSP/CISM`) without splitting `TS/SCI`.
    let slash_cert_branches: Vec<&str> =
        atom.split('/').filter(|b| has_any_named_cert(b)).collect();
    if slash_cert_branches.len() > 1 {
        let br: Vec<CredOutcome> = slash_cert_branches
            .into_iter()
            .filter_map(|b| eval_cert_atom(b, res))
            .collect();
        if let Some(o) = combine_or(br, false) {
            results.push(o);
        }
    } else if let Some(cert) = eval_cert_atom(atom, res) {
        results.push(cert);
    }
    combine_mandatory(results)
}

/// Cap unsupported security-clearance or named-certification claims.
///
/// Runs on both `Label::Supported` and `Label::Partial` (monotonic: `Partial` is only downgraded
/// to `Contradicted` when explicitly denied, expired, or mismatched, never upgraded to `Supported`).
#[must_use]
pub fn credential_guard(
    label: Label,
    requirement_quote: &str,
    resume: &str,
) -> CredentialGuardResult {
    if !matches!(label, Label::Supported | Label::Partial) {
        return CredentialGuardResult { label, rule: None };
    }
    if !is_credential_requirement(requirement_quote) {
        return CredentialGuardResult { label, rule: None };
    }
    let only_contradict = label == Label::Partial;
    let cleaned_or = OR_HIGHER_RE.replace_all(requirement_quote, "");
    let cleaned = OBTAIN_AND_MAINTAIN_RE.replace_all(&cleaned_or, "obtain");
    let res = extract_resume_credentials(resume);

    match eval_expr(&cleaned, &res, 0) {
        None | Some(CredOutcome::Ok | CredOutcome::Waived) => {
            CredentialGuardResult { label, rule: None }
        }
        Some(CredOutcome::Contradicted(rule)) => CredentialGuardResult {
            label: Label::Contradicted,
            rule: Some(rule.to_string()),
        },
        Some(CredOutcome::Partial(rule)) => {
            if only_contradict {
                CredentialGuardResult { label, rule: None }
            } else {
                CredentialGuardResult {
                    label: Label::Partial,
                    rule: Some(rule.to_string()),
                }
            }
        }
        Some(CredOutcome::NotEvidenced(rule)) => {
            if only_contradict {
                CredentialGuardResult { label, rule: None }
            } else {
                CredentialGuardResult {
                    label: Label::NotEvidenced,
                    rule: Some(rule.to_string()),
                }
            }
        }
    }
}
