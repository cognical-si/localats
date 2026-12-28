import json

from .. import _localats_core as _core


def evaluation_month(date: str) -> int:
    return _core.evaluation_month_py(date)


def parse_date_ranges(text: str, date: str) -> dict:
    return json.loads(_core.parse_date_ranges_json(text, date))
