import json

from .. import _localats_core as _core


def plan_windows(text: str, tokens, capacity: int, overlap: int = 256) -> list[dict]:
    wire = [{"id": int(t.id), "start": int(t.start), "end": int(t.end)} for t in tokens]
    return json.loads(_core.plan_windows_json(text, json.dumps(wire), int(capacity), int(overlap)))
