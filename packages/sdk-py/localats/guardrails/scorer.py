import json

from .. import _localats_core as _core
from ..types import Score

NECESSITY_WEIGHTS = {"required": 2, "preferred": 1}


def requirement_points(row: dict, policy: str = "strict") -> dict:
    if policy not in ("strict", "balanced"):
        raise ValueError("Unknown LocalATS scoring policy")
    return json.loads(
        _core.requirement_points_json(
            json.dumps(row["necessity"]),
            json.dumps(row["label"]),
            row["text"],
            bool(row.get("duration")),
            json.dumps(policy),
        )
    )


def score_coverage(findings, policy: str = "strict", coverage=None) -> Score:
    if policy not in ("strict", "balanced"):
        raise ValueError("Unknown LocalATS scoring policy")
    raw = json.loads(
        _core.score_coverage_json(
            json.dumps(list(findings)),
            json.dumps(policy),
            json.dumps(coverage) if coverage is not None else None,
        )
    )
    return Score(
        raw["matchScore"],
        raw["verdict"],
        raw["earnedPoints"],
        raw["maxPoints"],
        raw["requiredSupported"],
        raw["requiredTotal"],
        raw["preferredSupported"],
        raw["preferredTotal"],
        raw["mandatoryGaps"],
    )
