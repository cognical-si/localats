import array
import json
from math import isfinite
import sys

from . import _localats_core as _core
from .bpe_tokenizer import ByteLevelBpeTokenizer, Token
from .types import AuditReportV1, Finding, ReaderInput, Score

_IS_LITTLE = sys.byteorder == "little"


class ExtractedJobRequirements(list):
    """Resolved requirements list carrying JD extraction diagnostics and a bound PreparedJob handle."""

    def __init__(self, requirements, diagnostics, prepared_job=None):
        super().__init__(requirements)
        self._diagnostics = diagnostics
        self._prepared_job = prepared_job

    def _invalidate(self):
        self._prepared_job = None

    def __setitem__(self, index, value):
        self._invalidate()
        return super().__setitem__(index, value)

    def __delitem__(self, index):
        self._invalidate()
        return super().__delitem__(index)

    def append(self, value):
        self._invalidate()
        return super().append(value)

    def extend(self, values):
        self._invalidate()
        return super().extend(values)

    def insert(self, index, value):
        self._invalidate()
        return super().insert(index, value)

    def pop(self, index=-1):
        self._invalidate()
        return super().pop(index)

    def remove(self, value):
        self._invalidate()
        return super().remove(value)

    def clear(self):
        self._invalidate()
        return super().clear()

    def reverse(self):
        self._invalidate()
        return super().reverse()

    def sort(self, *args, **kwargs):
        self._invalidate()
        return super().sort(*args, **kwargs)

    def __iadd__(self, other):
        self._invalidate()
        return super().__iadd__(other)

    def __imul__(self, count):
        self._invalidate()
        return super().__imul__(count)

    @property
    def requirements(self):
        return self

    @property
    def diagnostics(self):
        return self._diagnostics

    @property
    def prepared_job(self):
        return self._prepared_job

    def __getitem__(self, key):
        if isinstance(key, str):
            if key == "requirements":
                return self
            if key == "diagnostics":
                return self._diagnostics
            raise KeyError(key)
        return super().__getitem__(key)


def plan_job_batches(job: str, tokens, limit: int) -> list[dict]:
    wire = [{"id": int(t.id), "start": int(t.start), "end": int(t.end)} for t in tokens]
    batches = json.loads(_core.plan_job_batches_json(job, json.dumps(wire), max(1, int(limit))))
    return [{"tokens": [Token(t["id"], t["start"], t["end"]) for t in batch["tokens"]]} for batch in batches]


def _unpack_u32_le(data: bytes) -> list[int]:
    arr = array.array("I")
    arr.frombytes(data)
    if not _IS_LITTLE:
        arr.byteswap()
    return arr.tolist()


def _unpack_f32_matrix(data: bytes, rows: int, cols: int) -> list[list[float]]:
    if rows == 0:
        return []
    arr = array.array("f")
    arr.frombytes(data)
    if not _IS_LITTLE:
        arr.byteswap()
    vals = arr.tolist()
    return [vals[r * cols:(r + 1) * cols] for r in range(rows)]


def _pack_f64_le(values: list[float]) -> bytes:
    arr = array.array("d", values)
    if not _IS_LITTLE:
        arr.byteswap()
    return arr.tobytes()


def _pack_reader_output(output, request: ReaderInput):
    n = len(request.input_ids)
    r = len(request.membership)
    bio = getattr(output, "bio", None)
    support = getattr(output, "support", None)
    evidence = getattr(output, "evidence", None)
    null_prob = getattr(output, "null_evidence_prob", None)
    null_logit = getattr(output, "evidence_null_logits", None)

    if not isinstance(bio, (list, tuple)) or len(bio) != n:
        raise ValueError("Reader returned invalid BIO, support, or evidence logits")
    bio_flat: list[float] = []
    for row in bio:
        if not isinstance(row, (list, tuple)) or len(row) != 5:
            raise ValueError("Reader returned invalid BIO, support, or evidence logits")
        for v in row:
            fv = float(v)
            if not isfinite(fv):
                raise ValueError("Reader returned invalid BIO, support, or evidence logits")
            bio_flat.append(fv)

    if not isinstance(support, (list, tuple)) or not isinstance(evidence, (list, tuple)):
        raise ValueError("Reader returned invalid BIO, support, or evidence logits")
    valid_rows = (lambda count: count in (0, 1)) if r == 0 else (lambda count: count == r)
    if not valid_rows(len(support)) or not valid_rows(len(evidence)) or len(support) != len(evidence):
        raise ValueError("Reader returned invalid BIO, support, or evidence logits")

    n_reqs = len(support)
    support_flat: list[float] = []
    for row in support:
        if not isinstance(row, (list, tuple)) or len(row) != 4:
            raise ValueError("Reader returned invalid BIO, support, or evidence logits")
        for v in row:
            fv = float(v)
            if not isfinite(fv):
                raise ValueError("Reader returned invalid BIO, support, or evidence logits")
            support_flat.append(fv)

    evidence_cols = 0 if n_reqs == 0 else len(evidence[0])
    if n_reqs > 0 and evidence_cols not in (n, n + 1):
        raise ValueError("Reader returned invalid BIO, support, or evidence logits")
    evidence_flat: list[float] = []
    for row in evidence:
        if not isinstance(row, (list, tuple)) or len(row) != evidence_cols:
            raise ValueError("Reader returned invalid BIO, support, or evidence logits")
        for v in row:
            fv = float(v)
            if not isfinite(fv):
                raise ValueError("Reader returned invalid BIO, support, or evidence logits")
            evidence_flat.append(fv)

    null_prob_bytes = None
    null_prob_len = 0
    if null_prob is not None:
        if not isinstance(null_prob, (list, tuple)) or len(null_prob) != r:
            raise ValueError("Reader returned invalid BIO, support, or evidence logits")
        np_flat: list[float] = []
        for v in null_prob:
            fv = float(v)
            if not isfinite(fv) or fv < 0.0 or fv > 1.0:
                raise ValueError("Reader returned invalid BIO, support, or evidence logits")
            np_flat.append(fv)
        null_prob_bytes = _pack_f64_le(np_flat)
        null_prob_len = r

    null_logit_bytes = None
    null_logit_len = 0
    if null_logit is not None:
        if not isinstance(null_logit, (list, tuple)) or len(null_logit) != r:
            raise ValueError("Reader returned invalid BIO, support, or evidence logits")
        nl_flat: list[float] = []
        for v in null_logit:
            fv = float(v)
            if not isfinite(fv):
                raise ValueError("Reader returned invalid BIO, support, or evidence logits")
            nl_flat.append(fv)
        null_logit_bytes = _pack_f64_le(nl_flat)
        null_logit_len = r

    return (
        _pack_f64_le(bio_flat),
        n,
        _pack_f64_le(support_flat),
        n_reqs,
        _pack_f64_le(evidence_flat),
        evidence_cols,
        null_prob_bytes,
        null_prob_len,
        null_logit_bytes,
        null_logit_len,
    )


def _backend_jd_only_bio(backend) -> bool:
    return bool(
        getattr(backend, "jd_only_bio", False)
        or getattr(backend, "jd_only_bio_pass", False)
        or getattr(backend, "supports_jd_only_bio", False)
    )


def _get_core_tokenizer(tokenizer) -> _core.Tokenizer:
    core_tok = getattr(tokenizer, "_core", None)
    if isinstance(core_tok, _core.Tokenizer):
        return core_tok
    raise TypeError("tokenizer must be an instance of ByteLevelBpeTokenizer")


def _select_provided_requirements(annotated_requirements, pre_extracted_requirements, requirements, prepared_job):
    provided = [
        value for value in (annotated_requirements, pre_extracted_requirements, requirements, prepared_job)
        if value is not None
    ]
    if len(provided) > 1:
        raise ValueError("Provide only one requirements input")
    return provided[0] if provided else None


def _decode_resume(resume) -> str:
    if isinstance(resume, (bytes, bytearray, memoryview)):
        try:
            return bytes(resume).decode("utf-8")
        except UnicodeDecodeError as exc:
            raise ValueError("Resume bytes must be valid UTF-8") from exc
    if not isinstance(resume, str):
        raise TypeError("Resume must be a UTF-8 string or bytes")
    return resume


def _report_from_dict(raw: dict) -> AuditReportV1:
    s = raw["score"]
    score = Score(
        s["matchScore"],
        s["verdict"],
        s["earnedPoints"],
        s["maxPoints"],
        s["requiredSupported"],
        s["requiredTotal"],
        s["preferredSupported"],
        s["preferredTotal"],
        s["mandatoryGaps"],
    )
    findings = [
        Finding(
            reqId=f["reqId"],
            text=f["text"],
            necessity=f["necessity"],
            label=f["label"],
            probabilities=f["probabilities"],
            confidence=f["confidence"],
            entropy=f["entropy"],
            evidenceSpans=f["evidenceSpans"],
            subSkills=f["subSkills"],
            trace=f["trace"],
            duration=f.get("duration"),
        )
        for f in raw["findings"]
    ]
    return AuditReportV1(
        model=raw["model"],
        evaluation_date=raw["evaluationDate"],
        document_diagnostics=raw["documentDiagnostics"],
        timeline=raw["timeline"],
        copy_audit=raw["copyAudit"],
        score=score,
        findings=findings,
    )


def _bind_cancellation(cancellation):
    if isinstance(cancellation, _core.CancellationToken):
        cancel_token = cancellation

        def check():
            if cancel_token.is_cancelled():
                raise InterruptedError("LocalATS audit cancelled")

        return cancel_token, check

    cancel_token = _core.CancellationToken()

    def check():
        if cancellation is not None:
            try:
                cancelled = cancellation()
            except InterruptedError:
                cancel_token.cancel()
                raise
            if cancelled:
                cancel_token.cancel()
                raise InterruptedError("LocalATS audit cancelled")

    return cancel_token, check


def extract_job_requirements(job: str, backend, tokenizer=None, *, cancellation=None, **_options) -> ExtractedJobRequirements:
    """Run the JD-only BIO extraction pass and return resolved requirements with diagnostics."""
    cancel_token, check = _bind_cancellation(cancellation)
    check()
    active_tokenizer = backend.tokenizer if tokenizer is None else tokenizer
    try:
        info = backend.get_info()
    except AttributeError:
        info = {
            "id": "localats-unloaded",
            "version": "0.0.0",
            "backend": "unknown",
            "runtime": "unknown",
            "sha256": "0" * 64,
        }
    session = _core.ExtractJobSession(
        _get_core_tokenizer(active_tokenizer),
        int(backend.max_tokens),
        json.dumps(info),
        job,
        cancellation=cancel_token,
    )
    while True:
        check()
        step = json.loads(session.next_step_json())
        check()
        if step["kind"] == "complete":
            prepared = session.take_prepared_job()
            reqs = json.loads(prepared.requirements_json())
            diags = json.loads(prepared.diagnostics_json())
            check()
            return ExtractedJobRequirements(reqs, diags, prepared_job=prepared)
        input_ids = _unpack_u32_le(session.take_input_ids_bytes())
        membership = _unpack_f32_matrix(
            session.take_membership_f32_bytes(),
            int(step["membershipRows"]),
            int(step["seqLen"]),
        )
        request = ReaderInput(input_ids, int(step["resumeStart"]), membership)
        check()
        output = backend.score(request)
        check()
        packed = _pack_reader_output(output, request)
        session.submit(int(step["requestId"]), *packed)


def audit(
    backend,
    resume,
    job: str,
    evaluation_date: str,
    policy: str,
    cancellation,
    *,
    annotated_requirements=None,
    requirements=None,
    pre_extracted_requirements=None,
    prepared_job=None,
    jd_only_bio_pass=None,
) -> AuditReportV1:
    if policy not in ("strict", "balanced"):
        raise ValueError("Unknown LocalATS scoring policy")
    if jd_only_bio_pass is not None and type(jd_only_bio_pass) is not bool:
        raise ValueError("jd_only_bio_pass must be a boolean")

    cancel_token, check = _bind_cancellation(cancellation)
    check()
    resume_text = _decode_resume(resume)
    provided = _select_provided_requirements(
        annotated_requirements, pre_extracted_requirements, requirements, prepared_job
    )
    bound_prepared = None
    pre_extracted_json = None
    if isinstance(provided, _core.PreparedJob):
        bound_prepared = provided
    elif isinstance(provided, ExtractedJobRequirements) and isinstance(provided.prepared_job, _core.PreparedJob):
        if list(provided) == json.loads(provided.prepared_job.requirements_json()):
            bound_prepared = provided.prepared_job
        else:
            pre_extracted_json = json.dumps(list(provided))
    elif provided is not None:
        pre_extracted_json = json.dumps(list(provided))

    jd_only = (
        bound_prepared is None
        and pre_extracted_json is None
        and (_backend_jd_only_bio(backend) if jd_only_bio_pass is None else jd_only_bio_pass)
    )
    window_max = getattr(backend, "window_max_tokens", None)
    if window_max is None:
        window_max = getattr(backend, "windowMaxTokens", None)
    window_overlap = getattr(backend, "window_overlap_tokens", None)
    if window_overlap is None:
        window_overlap = getattr(backend, "windowOverlapTokens", None)
    config = {
        "modelInfo": backend.get_info(),
        "maxTokens": int(backend.max_tokens),
        **({"windowMaxTokens": int(window_max)} if window_max is not None else {}),
        **({"windowOverlapTokens": int(window_overlap)} if window_overlap is not None else {}),
        "jdOnlyBio": bool(jd_only),
        "independentBio": bool(getattr(backend, "independent_bio", False)),
        "calibration": backend.calibration,
        "policy": policy,
    }
    session = _core.AuditSession(
        _get_core_tokenizer(backend.tokenizer),
        json.dumps(config),
        resume_text,
        job,
        evaluation_date,
        prepared_job=bound_prepared,
        pre_extracted_json=pre_extracted_json,
        cancellation=cancel_token,
    )
    while True:
        check()
        step = json.loads(session.next_step_json())
        check()
        if step["kind"] == "complete":
            report = _report_from_dict(step["report"])
            check()
            return report
        input_ids = _unpack_u32_le(session.take_input_ids_bytes())
        membership = _unpack_f32_matrix(
            session.take_membership_f32_bytes(),
            int(step["membershipRows"]),
            int(step["seqLen"]),
        )
        request = ReaderInput(input_ids, int(step["resumeStart"]), membership)
        check()
        output = backend.score(request)
        check()
        packed = _pack_reader_output(output, request)
        session.submit(int(step["requestId"]), *packed)


def audit_preview(resume: str, job_description: str, evaluation_date: str,
                  *, metadata=None, uncertain_layout_override=None) -> dict:
    """Deterministic rule-based preview audit powered by the canonical Rust core."""
    return json.loads(
        _core.audit_preview_json(
            _decode_resume(resume),
            job_description,
            evaluation_date,
            json.dumps(metadata) if metadata is not None else None,
            uncertain_layout_override,
        )
    )


def audit_resume(backend, resume, job, evaluation_date, policy="strict", cancellation=None, **options) -> AuditReportV1:
    return audit(backend, resume, job, evaluation_date, policy, cancellation, **options)
