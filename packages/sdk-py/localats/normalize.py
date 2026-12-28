from . import _localats_core as _core


def normalize_text(text: str) -> str:
    return _core.normalize_text_py(text)


def normalize_with_offsets(text: str):
    """Return NFC-normalized text and, per normalized code point, its raw [start, end) span."""
    return _core.normalize_with_offsets_py(text)


def utf16_offsets(text: str) -> list[int]:
    return _core.utf16_offsets_py(text)


def wire_spans(value, offsets):
    """Convert internal code-point indexes to the wire format's UTF-16 indexes."""
    if isinstance(value, list):
        return [wire_spans(entry, offsets) for entry in value]
    if isinstance(value, dict):
        return {key: offsets[item] if key in ("charStart", "charEnd") else wire_spans(item, offsets)
                for key, item in value.items()}
    return value
