import base64
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np
import onnxruntime as ort

from localats import LocalATS
from localats.backends.onnx_backend import OnnxBackend
from localats.router import LOCALATS_V1_EXECUTION_PROFILE as PROFILE


def observe(pack, inputs, threads):
    assert threads in (1, 4)
    original_session = ort.InferenceSession
    tensor_types = (
        ("input_ids", "int64", "<i8"), ("attention_mask", "int64", "<i8"),
        ("resume_mask", "float32", "<f4"), ("req_membership", "float32", "<f4"),
    )
    input_hash = None

    class ParitySession(original_session):
        def __init__(self, payload, *, providers):
            options = ort.SessionOptions()
            options.intra_op_num_threads = threads
            options.inter_op_num_threads = 1
            options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
            options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            options.enable_cpu_mem_arena = True
            options.enable_mem_pattern = True
            super().__init__(payload, sess_options=options, providers=providers)

        def run(self, output_names, feeds):
            nonlocal input_hash
            digest = sha256()
            arrays = {}
            for name, kind, dtype in tensor_types:
                array = np.ascontiguousarray(feeds[name], dtype=dtype)
                digest.update(json.dumps([name, kind, array.shape], separators=(",", ":")).encode())
                digest.update(array.tobytes())
                arrays[name] = array
            input_hash = digest.hexdigest()
            return super().run(output_names, arrays)

    ort.InferenceSession = ParitySession
    backend = OnnxBackend(pack, max_tokens=PROFILE["maxTokens"], window_max_tokens=PROFILE["windowMaxTokens"],
                          window_overlap_tokens=PROFILE["windowOverlapTokens"])
    score = backend.score
    observations = []
    calls = []

    def captured(request):
        nonlocal input_hash
        input_hash = None
        result = score(request)
        assert input_hash, "Missing ONNX input tensor fingerprint"
        calls.append({
            "inputHash": input_hash,
            "logits": {
                name: base64.b64encode(np.asarray(getattr(result, name), dtype="<f4").tobytes()).decode()
                for name in ("bio", "support", "evidence")
            },
        })
        return result

    backend.score = captured
    with LocalATS(backend=backend, policy=PROFILE["policy"]) as engine:
        provider = backend.session.get_providers()[0]
        options = backend.session.get_session_options()
        assert options.execution_mode == ort.ExecutionMode.ORT_SEQUENTIAL
        assert options.graph_optimization_level == ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        session_options = {
            "intraOpNumThreads": options.intra_op_num_threads,
            "interOpNumThreads": options.inter_op_num_threads,
            "executionMode": "sequential", "graphOptimizationLevel": "all",
            "enableCpuMemArena": options.enable_cpu_mem_arena,
            "enableMemPattern": options.enable_mem_pattern,
        }
        for row in inputs:
            calls = []
            report = engine.audit(resume=row["resume"], job_description=row["jobDescription"],
                                  policy=row["policy"], evaluation_date=row["evaluationDate"]).to_dict()
            observations.append({"id": row["id"], "policy": row["policy"], "report": report, "calls": calls})
    return {"ort": ort.__version__, "provider": provider, "sessionOptions": session_options, "observations": observations}


if __name__ == "__main__":
    pack, inputs, output = map(Path, sys.argv[1:4])
    threads = int(sys.argv[4])
    output.write_text(json.dumps(observe(pack, json.loads(inputs.read_text()), threads)))
