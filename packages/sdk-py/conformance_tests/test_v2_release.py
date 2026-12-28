"""Unit tests for LocalATS v2 manifests, catalog tiers, and router parity."""
import unittest

from localats.backends.pack import validate_manifest
from localats.router import LOCALATS_V1_EXECUTION_PROFILE, V2_PACK_CATALOG, resolve_model_pack, validate_pack_catalog

_HEX64 = "a" * 64
_TOK64 = "b" * 64
_EN_JD = (
    "We are hiring a senior backend software engineer who has built production APIs with Python, "
    "PostgreSQL, Docker, and Kubernetes. You will design distributed services, maintain CI/CD pipelines, "
    "write automated tests, and collaborate with product and infrastructure engineers on our platform."
)
_EN_CV = (
    "Senior software engineer with six years of experience building distributed backend services and "
    "production APIs in Python, PostgreSQL, Docker, and Kubernetes. Maintained CI/CD pipelines, wrote "
    "comprehensive automated tests, and led platform reliability initiatives for engineering teams."
)


def _v2_manifest(model_id: str, *, ext: str = ".onnx", extra: dict | None = None) -> dict:
    m = {
        "schemaVersion": "localats.model.v1",
        "id": model_id,
        "version": "2.0.0",
        "filename": f"{model_id}{ext}",
        "bytes": 38_000_000 if ext == ".onnx" else 2_000_000_000,
        "sha256": _HEX64,
        "tokenizerSha256": _TOK64,
        "maxTokens": 7999,
        "windowMaxTokens": 4096,
        "windowOverlapTokens": 256,
        "calibration": {"temperature": 1.0, "classBias": [0.0, 0.0, 0.0, 0.0]},
        "jdOnlyBio": True,
        "includeNullSlot": True,
    }
    if ext == ".safetensors":
        m["supportHeadType"] = "factored"
    if extra:
        m.update(extra)
    return m


def _v2_pack(model_id: str, tier: str, runtimes: list[str], priority: int, *, ext: str = ".onnx") -> dict:
    return {
        "status": "available",
        "id": model_id,
        "version": "2.0.0",
        "languages": ["en"],
        "segments": ["tech"],
        "tier": tier,
        "priority": priority,
        "manifest": _v2_manifest(model_id, ext=ext),
        "tokenizerBytes": 1_570_000,
        "executionProfile": dict(LOCALATS_V1_EXECUTION_PROFILE),
        "capabilities": {
            "runtimes": runtimes,
            "languagePairs": [{"job": "en", "resume": "en"}],
            "pipeline": {"pipelineId": "tech-en-v2", "rulesetVersion": "2.0.0"},
        },
        "downloadBaseUrl": "https://models.localats.com",
    }


class V2ReleaseContractsTest(unittest.TestCase):
    def test_v2_manifests_valid_for_all_tiers(self):
        for mid, ext in (
            ("localats-v2-24m-tech-en", ".onnx"),
            ("localats-v2-68m-tech-en", ".onnx"),
            ("localats-v2-1b-tech-en", ".safetensors"),
        ):
            m = validate_manifest(_v2_manifest(mid, ext=ext))
            self.assertEqual(m["id"], mid)
            self.assertEqual(m["version"], "2.0.0")

    def test_v2_manifest_rejects_invalid_v2_fields(self):
        with self.assertRaises(ValueError):
            validate_manifest(_v2_manifest("localats-v2-24m-tech-en", extra={"includeNullSlot": "yes"}))
        with self.assertRaises(ValueError):
            validate_manifest(_v2_manifest("localats-v2-1b-tech-en", ext=".safetensors", extra={"supportHeadType": "unknown"}))

    def test_v2_catalog_routes_browser_cpu_pro_and_torch_server(self):
        catalog = [
            _v2_pack("localats-v2-24m-tech-en", "browser-24m", ["browser-wasm", "node-cpu", "python-onnx"], 120),
            _v2_pack("localats-v2-68m-tech-en", "pro-68m", ["node-cpu", "python-onnx"], 110),
            _v2_pack("localats-v2-1b-tech-en", "server-1b", ["python-torch"], 200, ext=".safetensors"),
        ]
        validate_pack_catalog(catalog)

        res_browser = resolve_model_pack({"jdText": _EN_JD, "resumeText": _EN_CV, "runtime": "browser-wasm", "catalog": catalog})
        self.assertTrue(res_browser["ok"])
        self.assertEqual(res_browser["pack"]["id"], "localats-v2-24m-tech-en")

        res_pro = resolve_model_pack({
            "jdText": _EN_JD, "resumeText": _EN_CV, "runtime": "python-onnx",
            "model": "localats-v2-68m-tech-en", "catalog": catalog,
        })
        self.assertTrue(res_pro["ok"])
        self.assertEqual(res_pro["pack"]["id"], "localats-v2-68m-tech-en")

        res_torch = resolve_model_pack({"jdText": _EN_JD, "resumeText": _EN_CV, "runtime": "python-torch", "catalog": catalog})
        self.assertTrue(res_torch["ok"])
        self.assertEqual(res_torch["pack"]["id"], "localats-v2-1b-tech-en")

        res_bad = resolve_model_pack({
            "jdText": _EN_JD, "resumeText": _EN_CV, "runtime": "browser-wasm",
            "model": "localats-v2-1b-tech-en", "catalog": catalog,
        })
        self.assertFalse(res_bad["ok"])
        self.assertEqual(res_bad["error"]["code"], "UNSUPPORTED_MODEL")

    def test_frozen_v2_pack_catalog_routes_all_tiers(self):
        validate_pack_catalog(V2_PACK_CATALOG)
        res_browser = resolve_model_pack({"jdText": _EN_JD, "resumeText": _EN_CV, "runtime": "browser-wasm", "catalog": V2_PACK_CATALOG})
        self.assertTrue(res_browser["ok"])
        self.assertEqual(res_browser["pack"]["id"], "localats-v2-24m-tech-en")
        self.assertLess(res_browser["pack"]["manifest"]["bytes"] + res_browser["pack"]["tokenizerBytes"], 40_000_000)

        res_68m = resolve_model_pack({
            "jdText": _EN_JD, "resumeText": _EN_CV, "runtime": "python-onnx",
            "model": "localats-v2-68m-tech-en", "catalog": V2_PACK_CATALOG,
        })
        self.assertTrue(res_68m["ok"])
        self.assertEqual(res_68m["pack"]["id"], "localats-v2-68m-tech-en")

        res_1b = resolve_model_pack({"jdText": _EN_JD, "resumeText": _EN_CV, "runtime": "python-torch", "catalog": V2_PACK_CATALOG})
        self.assertTrue(res_1b["ok"])
        self.assertEqual(res_1b["pack"]["id"], "localats-v2-1b-tech-en")


if __name__ == "__main__":
    unittest.main()
