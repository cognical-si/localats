import json

from .. import _localats_core as _core


def analyze_skill(requirement: str, resume: str) -> dict:
    return json.loads(_core.analyze_skill_json(requirement, resume))


def skill_guard(requirement: str, resume: str) -> dict:
    return json.loads(_core.skill_guard_json(requirement, resume))


def production_scope_rescue(requirement: str, resume: str) -> bool:
    return _core.production_scope_rescue_py(requirement, resume)


def implied_skill_work_rescue(requirement: str, resume: str) -> list[dict]:
    return json.loads(_core.implied_skill_work_rescue_json(requirement, resume))
