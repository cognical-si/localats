"""Local manifest validation and integrity checks shared by the optional runtimes."""
from contextlib import contextmanager
from hashlib import sha256
import json
from math import isfinite
import os
import re
from stat import S_ISREG


@contextmanager
def open_regular_file(path):
    """Read only regular files. On POSIX, opening a FIFO cannot block."""
    fd = os.open(path, os.O_RDONLY | getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_BINARY", 0))
    try:
        info = os.fstat(fd)
        if not S_ISREG(info.st_mode):
            raise ValueError("Expected a regular file")
        with os.fdopen(fd, "rb", closefd=False) as handle:
            yield handle, info
    finally:
        os.close(fd)


_MANIFEST_KEYS = frozenset({
    "schemaVersion", "id", "version", "filename", "bytes", "sha256", "tokenizerSha256",
    "maxTokens", "windowMaxTokens", "windowOverlapTokens", "reduce_range",
    "jdOnlyBio", "jdOnlyBioPass", "includeNullSlot", "supportHeadType", "calibration",
})
_CALIBRATION_KEYS = frozenset({"temperature", "classBias"})


def validate_manifest(m):
    if not isinstance(m, dict) or set(m.keys()) - _MANIFEST_KEYS:
        raise ValueError("Invalid LocalATS v1 model manifest")
    calibration = m.get("calibration")
    if not isinstance(calibration, dict) or set(calibration.keys()) - _CALIBRATION_KEYS:
        raise ValueError("Invalid LocalATS v1 model manifest")
    temperature = calibration.get("temperature")
    bias = calibration.get("classBias")
    valid_number = lambda value: type(value) in (int, float) and isfinite(value)
    model_id = m.get("id")
    valid_id = type(model_id) is str and bool(re.fullmatch(r"localats-v[12]-[a-z0-9]+(?:-[a-z0-9]+)*", model_id))
    valid_window = ("windowMaxTokens" not in m or (type(m["windowMaxTokens"]) is int and 8 <= m["windowMaxTokens"] <= 7999))
    valid_overlap = ("windowOverlapTokens" not in m or (type(m["windowOverlapTokens"]) is int and 0 <= m["windowOverlapTokens"] <= 7999))
    if (m.get("schemaVersion") != "localats.model.v1" or not valid_id
            or type(m.get("version")) is not str
            or not re.fullmatch(r"[12]\.(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)", m["version"])
            or m.get("filename") not in (f"{model_id}.onnx", f"{model_id}.safetensors")
            or type(m.get("sha256")) is not str
            or not re.fullmatch(r"[0-9a-f]{64}", m["sha256"])
            or type(m.get("bytes")) is not int or not 1 <= m["bytes"] < 2**53
            or ("tokenizerSha256" in m and (type(m["tokenizerSha256"]) is not str
                                            or not re.fullmatch(r"[0-9a-f]{64}", m["tokenizerSha256"])))
            or type(m.get("maxTokens")) is not int or not 8 <= m["maxTokens"] <= 7999
            or not valid_window or not valid_overlap
            or ("reduce_range" in m and type(m["reduce_range"]) is not bool)
            or ("jdOnlyBioPass" in m and type(m["jdOnlyBioPass"]) is not bool)
            or ("jdOnlyBio" in m and type(m["jdOnlyBio"]) is not bool)
            or ("includeNullSlot" in m and type(m["includeNullSlot"]) is not bool)
            or ("supportHeadType" in m and (type(m["supportHeadType"]) is not str
                                            or m["supportHeadType"] not in ("flat", "factored")))
            or not valid_number(temperature) or temperature <= 0
            or not isinstance(bias, list) or len(bias) != 4 or not all(map(valid_number, bias))
            or not all(-0.75 <= value <= 0.75 for value in bias)):
        raise ValueError("Invalid LocalATS v1 model manifest")
    return m


def manifest_jd_only_bio(manifest):
    if not isinstance(manifest, dict):
        return False
    capabilities = manifest.get("capabilities")
    return (manifest.get("jdOnlyBioPass") is True or manifest.get("jdOnlyBio") is True
            or (isinstance(capabilities, dict) and (
                capabilities.get("jdOnlyBioPass") is True or capabilities.get("jdOnlyBio") is True)))


MAX_MANIFEST_BYTES = 1 * 1024 * 1024
MAX_TOKENIZER_BYTES = 32 * 1024 * 1024
MAX_CONFIG_BYTES = 1 * 1024 * 1024


def read_bounded_bytes(path, max_bytes, label="Model pack file"):
    with open_regular_file(path) as (handle, info):
        if info.st_size > max_bytes:
            raise ValueError(f"{label} exceeds its size limit")
        data = handle.read(max_bytes + 1)
    if len(data) > max_bytes:
        raise ValueError(f"{label} exceeds its size limit")
    return data


def read_manifest(directory, manifest=None):
    if manifest is None:
        manifest = directory / "model_manifest.json"
    if not isinstance(manifest, dict):
        from pathlib import Path
        raw = read_bounded_bytes(Path(manifest), MAX_MANIFEST_BYTES, "Model manifest")
        manifest = json.loads(raw)
    return validate_manifest(manifest)


def verify_reserved_catalog_manifest(manifest, *, from_disk: bool):
    """Enforce exact canonical manifest pinning for reserved catalog model IDs loaded from disk.

    Uses the immutable private shipped catalog snapshot so mutating exported catalog variables
    cannot weaken integrity verification. Returns the matched available catalog entry when
    present, or ``None`` for non-catalog models and custom in-memory manifest dicts.
    """
    from ..router import canonical_pack_catalog

    catalog = canonical_pack_catalog()
    model_id = manifest.get("id")
    version = manifest.get("version")
    reserved_ids = {entry.get("id") for entry in catalog if isinstance(entry.get("id"), str)}
    available_match = next(
        (entry for entry in catalog
         if entry.get("status") == "available"
         and entry.get("id") == model_id
         and entry.get("version") == version),
        None,
    )

    if from_disk and model_id in reserved_ids:
        if available_match is None:
            raise ValueError(
                f"Unrecognized or unpinned version for reserved catalog model {model_id}@{version}"
            )
        if manifest != available_match["manifest"]:
            raise ValueError(
                f"Manifest for known model {model_id}@{version} does not match pinned catalog manifest"
            )
        return available_match

    if available_match is not None and manifest == available_match["manifest"]:
        return available_match
    return None


def find_canonical_catalog_entry_for_weights(model_id: str, weights_sha256: str):
    """Look up an immutable shipped catalog entry matching a known model ID and weights SHA-256."""
    from ..router import canonical_pack_catalog

    return next(
        (entry for entry in canonical_pack_catalog()
         if entry.get("status") == "available"
         and entry.get("id") == model_id
         and entry.get("manifest", {}).get("sha256") == weights_sha256),
        None,
    )


def read_pack(directory, manifest, tokenizer_path, *, tokenizer_bytes=None):
    manifest = read_manifest(directory, manifest)
    if tokenizer_bytes is None:
        raw = read_bounded_bytes(tokenizer_path, MAX_TOKENIZER_BYTES, "Tokenizer")
        if manifest.get("tokenizerSha256") and sha256(raw).hexdigest() != manifest["tokenizerSha256"]:
            raise ValueError("Tokenizer SHA-256 mismatch")
    else:
        raw = read_verified_bytes(tokenizer_path, {"bytes": tokenizer_bytes, "sha256": manifest["tokenizerSha256"]})
    from ..bpe_tokenizer import ByteLevelBpeTokenizer
    return manifest, ByteLevelBpeTokenizer(json.loads(raw))


def verify_bytes(data, manifest):
    if len(data) != manifest["bytes"] or sha256(data).hexdigest() != manifest["sha256"]:
        raise ValueError("Model SHA-256 or size mismatch")


def read_verified_bytes(path, manifest):
    size = manifest["bytes"]
    with open_regular_file(path) as (handle, info):
        if info.st_size != size:
            raise ValueError("Model SHA-256 or size mismatch")
        data = handle.read(size + 1)
    verify_bytes(data, manifest)
    return data


def read_pack_record(path):
    limit = 64 * 1024
    with open_regular_file(path) as (handle, info):
        if info.st_size > limit:
            raise ValueError("Model pack metadata exceeds its size limit")
        data = handle.read(limit + 1)
    if len(data) > limit:
        raise ValueError("Model pack metadata exceeds its size limit")
    record = json.loads(data)
    if not isinstance(record, dict):
        raise ValueError("Invalid model pack metadata")
    return record


def verify_pinned_manifest(directory, expected):
    manifest = read_pack_record(directory / "model_manifest.json")
    if manifest != expected:
        raise ValueError("Model manifest does not match the pinned release")
    validate_manifest(manifest)


def verify_file(path, manifest):
    digest = sha256()
    size = manifest["bytes"]
    length = 0
    with open_regular_file(path) as (handle, info):
        if info.st_size != size:
            raise ValueError("Model SHA-256 or size mismatch")
        for chunk in iter(lambda: handle.read(min(1 << 20, size + 1 - length)), b""):
            length += len(chunk)
            if length > size:
                raise ValueError("Model SHA-256 or size mismatch")
            digest.update(chunk)
    if length != size or digest.hexdigest() != manifest["sha256"]:
        raise ValueError("Model SHA-256 or size mismatch")


def model_info(manifest, backend, runtime):
    return dict(id=manifest["id"], version=manifest["version"], sha256=manifest["sha256"],
                backend=backend, runtime=runtime)
