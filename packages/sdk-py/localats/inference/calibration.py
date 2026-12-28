import json

from .. import _localats_core as _core


def softmax(values) -> list[float]:
    return _core.softmax_py([float(v) for v in values])


def calibrate(logits, calibration: dict) -> dict:
    return json.loads(_core.calibrate_json([float(v) for v in logits], json.dumps(calibration)))
