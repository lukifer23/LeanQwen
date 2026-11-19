"""Pinned Qwen chat-channel markers, built from codepoints.

The markers contain angle brackets, which some editing pipelines normalize.
Constructing them from codepoints keeps this one source of truth byte-exact and
readable; tests assert their identity against the pinned tokenizer.
"""

_CHAR_CODES = {
    'THINKING_OPEN': (60, 116, 104, 105, 110, 107, 62),
    'THINKING_CLOSE': (60, 47, 116, 104, 105, 110, 107, 62),
    'TURN_END': (60, 124, 105, 109, 95, 101, 110, 100, 124, 62),
    'TURN_START': (60, 124, 105, 109, 95, 115, 116, 97, 114, 116, 124, 62),
}

THINKING_OPEN = ''.join(map(chr, _CHAR_CODES['THINKING_OPEN']))
THINKING_CLOSE = ''.join(map(chr, _CHAR_CODES['THINKING_CLOSE']))
TURN_END = ''.join(map(chr, _CHAR_CODES['TURN_END']))
TURN_START = ''.join(map(chr, _CHAR_CODES['TURN_START']))
THINKING_PREFILL = THINKING_OPEN + '\n'
