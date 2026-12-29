from math import exp, isfinite
from pathlib import Path

from ..types import ReaderOutput
from .pack import manifest_jd_only_bio, read_manifest, read_pack, read_verified_bytes, model_info
from ..router import DEFAULT_PACK_CATALOG, LOCALATS_V1_EXECUTION_PROFILE, V2_PACK_CATALOG


def _verify_known_catalog_pin(manifest):
    for catalog in (V2_PACK_CATALOG, DEFAULT_PACK_CATALOG):
        for entry in catalog:
            if (entry.get("status") == "available"
                    and entry.get("id") == manifest.get("id")
                    and entry.get("version") == manifest.get("version")):
                pinned = entry["manifest"]
                if (manifest.get("sha256") != pinned["sha256"]
                        or manifest.get("bytes") != pinned["bytes"]
                        or manifest.get("filename") != pinned["filename"]
                        or (pinned.get("tokenizerSha256") is not None
                            and manifest.get("tokenizerSha256") != pinned["tokenizerSha256"])):
                    raise ValueError(f"Manifest for known model {manifest.get('id')}@{manifest.get('version')} does not match pinned catalog digest")
                return


def _check_matrix_shape(tensor, height, width, name, *, allow_batch_1=True):
    shape = getattr(tensor, "shape", None)
    if shape is not None:
        dims = tuple(int(d) for d in shape)
        valid_2d = dims == (height, width)
        valid_3d = allow_batch_1 and dims == (1, height, width)
        if not (valid_2d or valid_3d):
            raise ValueError(f"Unexpected ONNX {name} dimensions")
    nested = _nested_list(tensor)
    if allow_batch_1 and isinstance(nested, list) and len(nested) == 1 and isinstance(nested[0], list) and (
        not nested[0] or isinstance(nested[0][0], list)
    ):
        nested = nested[0]
    if not isinstance(nested, list) or len(nested) != height:
        raise ValueError(f"Unexpected ONNX {name} dimensions")
    for row in nested:
        if not isinstance(row, list) or len(row) != width:
            raise ValueError(f"Unexpected ONNX {name} dimensions")
    return nested


def _check_vector_shape(tensor, length, name):
    shape = getattr(tensor, "shape", None)
    if shape is not None:
        dims = tuple(int(d) for d in shape)
        if dims not in ((length,), (1, length), (length, 1)):
            raise ValueError(f"Unexpected ONNX {name} dimensions")
    parsed = _flat_values(tensor)
    if len(parsed) != length:
        raise ValueError(f"Unexpected ONNX {name} dimensions")
    return parsed


def _null_probability_for_row(row, resume_start, input_length):
    values = list(row[resume_start:input_length - 1]) + [row[input_length]]
    if not all(map(isfinite, values)):
        raise ValueError("ONNX returned non-finite logits")
    peak = max(values)
    exps = [exp(value - peak) for value in values]
    total = sum(exps)
    return exps[-1] / total


def _nested_list(value):
    if hasattr(value, "tolist"):
        value = value.tolist()
    if isinstance(value, (list, tuple)):
        return [_nested_list(item) for item in value]
    return value


def _flat_values(tensor):
    result = []

    def visit(item):
        if isinstance(item, (list, tuple)):
            for entry in item:
                visit(entry)
        else:
            result.append(float(item))

    visit(_nested_list(tensor))
    return result


class OnnxBackend:
    def __init__(self, path, *, manifest=None, tokenizer=None, providers=("CPUExecutionProvider",),
                 max_tokens=None, window_max_tokens=None, window_overlap_tokens=None,
                 maxTokens=None, windowMaxTokens=None, windowOverlapTokens=None, tokenizer_bytes=None):
        self.path = Path(path)
        self.manifest_source = manifest
        self.tokenizer_path = Path(tokenizer) if tokenizer is not None else None
        self._tokenizer_bytes = tokenizer_bytes
        self.providers = tuple(providers)
        self.session = None
        self._max_tokens_option = max_tokens if max_tokens is not None else maxTokens
        self._window_max_tokens_option = window_max_tokens if window_max_tokens is not None else windowMaxTokens
        self._window_overlap_tokens_option = (window_overlap_tokens if window_overlap_tokens is not None
                                              else windowOverlapTokens)
        self.window_max_tokens = self._window_max_tokens_option
        self.window_overlap_tokens = self._window_overlap_tokens_option
        for name, value, low, high in (
            ("max_tokens", self._max_tokens_option, 8, 7999),
            ("window_max_tokens", self._window_max_tokens_option, 8, 7999),
            ("window_overlap_tokens", self._window_overlap_tokens_option, 0, 7999),
        ):
            if value is not None and (type(value) is not int or not low <= value <= high):
                raise ValueError(f"{name} must be an integer between {low} and {high}")

    @property
    def jd_only_bio(self):
        manifest = getattr(self, "manifest", None)
        return manifest_jd_only_bio(manifest) if manifest else False

    @property
    def jd_only_bio_pass(self):
        return self.jd_only_bio

    def load(self):
        if self.session is not None:
            return
        directory = self.path if self.path.is_dir() else self.path.parent
        manifest = read_manifest(directory, self.manifest_source)
        if self.manifest_source is None:
            _verify_known_catalog_pin(manifest)
        self.manifest, self.tokenizer = read_pack(
            directory, manifest, self.tokenizer_path or directory / "tokenizer.json", tokenizer_bytes=self._tokenizer_bytes)
        if not self.manifest["filename"].endswith(".onnx"):
            raise ValueError("Expected an ONNX model manifest")
        model_path = directory / manifest["filename"] if self.path == directory else self.path
        raw = read_verified_bytes(model_path, self.manifest)
        import onnxruntime as ort

        profile = LOCALATS_V1_EXECUTION_PROFILE
        self.max_tokens = min(self.manifest["maxTokens"], self._max_tokens_option or profile["maxTokens"])
        self.window_max_tokens = self._window_max_tokens_option or profile["windowMaxTokens"]
        self.window_overlap_tokens = (self._window_overlap_tokens_option if self._window_overlap_tokens_option is not None
                                      else profile["windowOverlapTokens"])
        self.calibration = self.manifest["calibration"]
        self.session = ort.InferenceSession(raw, providers=list(self.providers))

    def score(self, request):
        if self.session is None:
            raise RuntimeError("Load the LocalATS reader first")
        ids, start = request.input_ids, request.resume_start
        length = len(ids)
        placeholder = len(request.membership) == 0
        membership = [[0.0] * length] if placeholder else request.membership
        output_names = ["req_bio_logits", "support_logits", "evidence_logits"]
        get_outputs = getattr(self.session, "get_outputs", None)
        if callable(get_outputs):
            try:
                available = {row.name for row in get_outputs()}
            except Exception:
                available = set()
            for name in ("null_evidence_prob", "evidence_null_logits"):
                if name in available:
                    output_names.append(name)
        raw = self.session.run(
            output_names,
            {"input_ids": [ids], "attention_mask": [[1] * length],
             "resume_mask": [[float(start <= i < length - 1) for i in range(length)]],
             "req_membership": membership},
        )
        if isinstance(raw, dict):
            results = raw
        else:
            results = dict(zip(output_names, raw))
        bio = _check_matrix_shape(results["req_bio_logits"], length, 5, "req_bio_logits")
        if placeholder:
            return ReaderOutput(bio, [], [])
        r = len(membership)
        support = _check_matrix_shape(results["support_logits"], r, 4, "support_logits")
        raw_ev = results["evidence_logits"]
        ev_shape = getattr(raw_ev, "shape", None)
        ev_nested = _nested_list(raw_ev)
        if isinstance(ev_nested, list) and len(ev_nested) == 1 and isinstance(ev_nested[0], list) and (
            not ev_nested[0] or isinstance(ev_nested[0][0], list)
        ):
            ev_nested = ev_nested[0]
        if not isinstance(ev_nested, list) or len(ev_nested) != r:
            raise ValueError("Unexpected ONNX evidence_logits dimensions")
        ev_width = len(ev_nested[0]) if r > 0 and isinstance(ev_nested[0], list) else 0
        if ev_width not in (length, length + 1) or any(not isinstance(row, list) or len(row) != ev_width for row in ev_nested):
            raise ValueError("Unexpected ONNX evidence_logits dimensions")
        if ev_shape is not None and tuple(int(d) for d in ev_shape) not in ((r, ev_width), (1, r, ev_width)):
            raise ValueError("Unexpected ONNX evidence_logits dimensions")
        evidence = ev_nested
        null_probability = None
        if ev_width == length + 1:
            null_probability = [_null_probability_for_row(row, start, length) for row in evidence]
        elif "null_evidence_prob" in results:
            parsed = _check_vector_shape(results["null_evidence_prob"], r, "null_evidence_prob")
            if not all(isfinite(value) and 0.0 <= value <= 1.0 for value in parsed):
                raise ValueError("ONNX returned invalid null evidence probability")
            null_probability = parsed
        null_logits = None
        if "evidence_null_logits" in results:
            parsed = _check_vector_shape(results["evidence_null_logits"], r, "evidence_null_logits")
            if not all(map(isfinite, parsed)):
                raise ValueError("ONNX returned non-finite logits")
            null_logits = parsed
        manifest = getattr(self, "manifest", None)
        if isinstance(manifest, dict) and manifest.get("includeNullSlot") is True:
            if null_probability is None and null_logits is None:
                raise ValueError("ONNX model omitted required null evidence signal")
        return ReaderOutput(bio, support, evidence,
                            null_evidence_prob=null_probability,
                            evidence_null_logits=null_logits)

    def get_info(self):
        if self.session is None:
            raise RuntimeError("Load the LocalATS reader first")
        return model_info(self.manifest, "onnx", self.session.get_providers()[0])

    def dispose(self):
        self.session = None
