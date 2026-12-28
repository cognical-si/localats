import array
import json

from .. import _localats_core as _core
from ..bpe_tokenizer import Token


class _SyntheticToken:
    __slots__ = ("id", "start", "end", "text")

    def __init__(self, token_id: int, start: int, end: int, text: str):
        self.id = token_id
        self.start = start
        self.end = end
        self.text = text


def _serialize_tokens(tokens) -> str:
    wire = []
    for tok in tokens:
        entry = {"id": int(tok.id), "start": int(tok.start), "end": int(tok.end)}
        text = getattr(tok, "text", None)
        if text is not None:
            entry["text"] = text
        wire.append(entry)
    return json.dumps(wire)


def _deserialize_tokens(items):
    out = []
    for item in items:
        if "text" in item and item["text"] is not None:
            out.append(_SyntheticToken(item["id"], item["start"], item["end"], item["text"]))
        else:
            out.append(Token(item["id"], item["start"], item["end"]))
    return out


def decode_bio(job: str, tokens, logits):
    flat = array.array("d")
    for row in logits:
        if len(row) != 5:
            raise ValueError("BIO logits rows must each have length 5")
        flat.extend(float(v) for v in row)
    if flat.itemsize != 8:
        raise RuntimeError("Unexpected float64 itemsize")
    if __import__("sys").byteorder != "little":
        flat.byteswap()
    return json.loads(_core.decode_bio_json(job, _serialize_tokens(tokens), flat.tobytes(), len(logits)))


def resolve_requirements(job: str, decoded=None):
    return json.loads(_core.resolve_requirements_json(job, json.dumps(list(decoded or []))))


def drop_contained_requirements(requirements):
    specs = [
        {
            "reqId": f"r{index}",
            "necessity": "required",
            "quote": req["quote"],
            "charStart": req["charStart"],
            "charEnd": req["charEnd"],
            "subSkills": [],
        }
        for index, req in enumerate(requirements)
    ]
    kept = json.loads(_core.drop_contained_requirements_json(json.dumps(specs)))
    kept_indices = {int(item["reqId"][1:]) for item in kept}
    return [req for index, req in enumerate(requirements) if index in kept_indices]


def heading_lines(job: str):
    return json.loads(_core.heading_lines_json(job))


def trim_job(job: str, tokens, limit: int):
    raw = json.loads(_core.trim_job_json(job, _serialize_tokens(tokens), int(limit)))
    return _deserialize_tokens(raw)


def membership_indexes(requirement: dict, tokens) -> list[int]:
    return _core.membership_indexes_json(json.dumps(requirement), _serialize_tokens(tokens))
