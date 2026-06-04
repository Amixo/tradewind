from tradewind.ai.client import _extract_json


def test_extract_plain_object():
    assert _extract_json('here {"a": 1, "b": 2} there') == {"a": 1, "b": 2}


def test_extract_brace_inside_string():
    # a literal '}' inside a string value must not terminate the object early
    txt = 'noise {"rationale": "use the } and { chars", "confidence": 0.7} tail'
    out = _extract_json(txt)
    assert out == {"rationale": "use the } and { chars", "confidence": 0.7}


def test_extract_after_stray_close_brace():
    # a stray '}' in prose before the JSON must not poison detection
    txt = 'the close } brace appears, then {"action": "long", "confidence": 0.6}'
    out = _extract_json(txt)
    assert out == {"action": "long", "confidence": 0.6}


def test_extract_fenced():
    txt = 'reasoning...\n```json\n{"action": "short", "confidence": 0.5}\n```'
    assert _extract_json(txt) == {"action": "short", "confidence": 0.5}


def test_extract_none_on_garbage():
    assert _extract_json("no json here at all") is None
    assert _extract_json("") is None
