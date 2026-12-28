"""Offline LocalATS v2 SDK."""
from threading import RLock

from . import _localats_core as _core  # noqa: F401
from .types import AuditReportV1, Policy, ReaderBackend
from .pipeline import audit as _audit, audit_preview, audit_resume, extract_job_requirements
from .bpe_tokenizer import ByteLevelBpeTokenizer

__version__ = "2.0.0"
__all__ = ["LocalATS", "AuditReportV1", "ReaderBackend", "ByteLevelBpeTokenizer",
           "extract_job_requirements", "audit_resume", "audit_preview"]


class LocalATS:
    def __init__(self, *, backend: ReaderBackend, policy: Policy = "strict",
                 jd_only_bio_pass: bool | None = None):
        if policy not in ("strict", "balanced"):
            raise ValueError("Unknown LocalATS scoring policy")
        if jd_only_bio_pass is not None and type(jd_only_bio_pass) is not bool:
            raise ValueError("jd_only_bio_pass must be a boolean")
        self._backend = backend
        self._policy = policy
        self._jd_only_bio_pass = jd_only_bio_pass
        self._lock = RLock()
        self._closed = False
        try:
            backend.load()
        except Exception:
            backend.dispose()
            raise

    @classmethod
    def from_onnx(cls, path, *, policy: Policy = "strict", jd_only_bio_pass: bool | None = None, **options):
        from .backends.onnx_backend import OnnxBackend
        return cls(backend=OnnxBackend(path, **options), policy=policy, jd_only_bio_pass=jd_only_bio_pass)

    @classmethod
    def from_local(cls, directory, *, backend="torch", policy: Policy = "strict",
                   jd_only_bio_pass: bool | None = None, **options):
        if backend == "torch":
            from .backends.torch_backend import Torch1BBackend
            return cls(backend=Torch1BBackend(directory, **options), policy=policy,
                       jd_only_bio_pass=jd_only_bio_pass)
        if backend == "onnx":
            return cls.from_onnx(directory, policy=policy, jd_only_bio_pass=jd_only_bio_pass, **options)
        raise ValueError("Backend must be torch or onnx")

    def audit(self, *, resume: str | bytes, job_description: str, evaluation_date: str,
              cancellation=None, policy: Policy | None = None, jd_only_bio_pass: bool | None = None,
              annotated_requirements=None, requirements=None, pre_extracted_requirements=None,
              prepared_job=None) -> AuditReportV1:
        if jd_only_bio_pass is not None and type(jd_only_bio_pass) is not bool:
            raise ValueError("jd_only_bio_pass must be a boolean")

        def check():
            if cancellation is not None and cancellation():
                raise InterruptedError("LocalATS audit cancelled")

        flag = self._jd_only_bio_pass if jd_only_bio_pass is None else jd_only_bio_pass
        with self._lock:
            if self._closed:
                raise RuntimeError("LocalATS is disposed")
            check()
            return _audit(self._backend, resume, job_description, evaluation_date,
                          self._policy if policy is None else policy, check,
                          annotated_requirements=annotated_requirements, requirements=requirements,
                          pre_extracted_requirements=pre_extracted_requirements,
                          prepared_job=prepared_job,
                          jd_only_bio_pass=flag)

    def audit_resume(self, **kwargs) -> AuditReportV1:
        return self.audit(**kwargs)

    def dispose(self):
        with self._lock:
            if not self._closed:
                self._closed = True
                self._backend.dispose()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.dispose()
