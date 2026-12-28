import json

from .. import _localats_core as _core


def credential_guard(label: str, requirement_text: str, resume_text: str) -> dict:
    return json.loads(
        _core.credential_guard_json(json.dumps(label), requirement_text, resume_text)
    )
