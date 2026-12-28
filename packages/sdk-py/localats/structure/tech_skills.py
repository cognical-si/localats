from collections.abc import Iterable, Sequence
import json
from typing import Any

from .. import _localats_core as _core


def validate_implication_graph(skills: Sequence[dict[str, Any]]) -> dict[str, int]:
    return json.loads(_core.validate_implication_graph_json(json.dumps(list(skills))))


def match_tech_skills(text: str) -> list[dict[str, Any]]:
    return json.loads(_core.match_tech_skills_json(text))


def expand_implied_skills(ids: Iterable[str]) -> list[str]:
    return _core.expand_implied_skills_py(list(ids))
