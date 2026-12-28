from dataclasses import dataclass
import json

from . import _localats_core as _core


@dataclass(frozen=True)
class Token:
    id: int
    start: int
    end: int


class ByteLevelBpeTokenizer:
    def __init__(self, raw):
        if isinstance(raw, str):
            raw_json = raw
        elif isinstance(raw, dict):
            raw_json = json.dumps(raw)
        else:
            raise ValueError("Expected a ByteLevel BPE tokenizer")
        self._core = _core.Tokenizer(raw_json)
        self.cls_id = self._core.cls_id
        self.sep_id = self._core.sep_id
        self.unk_id = self._core.unk_id
        self.vocab_size = self._core.vocab_size
        self.add_prefix_space = self._core.add_prefix_space

    def tokenize(self, source: str) -> list[Token]:
        return [Token(tid, start, end) for tid, start, end in self._core.tokenize(source)]

    def encode(self, source: str) -> list[int]:
        return self._core.encode(source)

    def encode_with_offsets(self, source: str) -> list[dict]:
        return json.loads(self._core.encode_with_offsets_json(source))
