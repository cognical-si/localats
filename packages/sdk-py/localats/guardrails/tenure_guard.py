import json

from .. import _localats_core as _core


def minimum_years(text: str):
    return _core.minimum_years_py(text)


def alternative(text: str) -> bool:
    return _core.alternative_py(text)


def tenure_guard(label: str, requirement: str, timeline: dict, context=None) -> dict:
    return json.loads(
        _core.tenure_guard_json(
            json.dumps(label),
            requirement,
            json.dumps(timeline),
            json.dumps(context or {}),
        )
    )
