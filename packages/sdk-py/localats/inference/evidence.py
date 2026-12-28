import json

from .. import _localats_core as _core

EVIDENCE_MASS_THRESHOLD = 0.5


def _serialize_tokens(tokens) -> str:
    return json.dumps([
        {"id": int(getattr(t, "id", 0)), "start": int(t.start), "end": int(t.end)}
        for t in tokens
    ])


def _line_segments(text: str, content_start: int, content_end: int) -> list[tuple[int, int]]:
    return _core.line_segments_py(text, int(content_start), int(content_end))


def _project_spans(text: str, tokens, weights) -> list[dict]:
    return json.loads(_core.project_spans_json(text, _serialize_tokens(tokens), [float(v) for v in weights]))


def project_evidence_details(text: str, tokens, logits, null_logit=None, null_probability=None) -> dict:
    return json.loads(
        _core.project_evidence_details_json(
            text,
            _serialize_tokens(tokens),
            [float(v) for v in logits],
            None if null_logit is None else float(null_logit),
            None if null_probability is None else float(null_probability),
        )
    )


def project_evidence(text: str, tokens, logits, null_logit=None, null_probability=None) -> list[dict]:
    return project_evidence_details(text, tokens, logits, null_logit=null_logit,
                                    null_probability=null_probability)["spans"]


def select_evidence(spans, skill_ids) -> list[dict]:
    return json.loads(_core.select_evidence_json(json.dumps(list(spans)), list(skill_ids)))


def merge_predictions(predictions, skill_ids) -> dict:
    return json.loads(_core.merge_predictions_json(json.dumps(list(predictions)), list(skill_ids)))
