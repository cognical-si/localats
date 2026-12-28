import json

from .. import _localats_core as _core


def parse_timeline(text: str, date: str, uncertain_layout: bool = False) -> dict:
    return json.loads(_core.parse_timeline_json(text, date, bool(uncertain_layout)))
