import json

from .. import _localats_core as _core


def audit_copy(resume: str, job: str, requirements, findings) -> dict:
    return json.loads(
        _core.audit_copy_json(resume, job, json.dumps(list(requirements)), json.dumps(list(findings)))
    )


def flagged_copy_has_independent_evidence(evidence_spans, copied_spans) -> bool:
    return _core.flagged_copy_has_independent_evidence_json(
        json.dumps(list(evidence_spans)), json.dumps(list(copied_spans))
    )


def word_count(text: str) -> int:
    return _core.word_count_py(text)
