"""Bit-exact dictionary-free UTF-8 normalizer and FNV-1a signed n-gram hasher.

Designed to match `runtime/mcu-esp32/src/lite_mcu_tok.c` byte-for-byte with zero
external dictionaries and zero dynamic memory allocations on ESP32 / ESP32-S3.
"""

from __future__ import annotations

FNV1A_32_OFFSET_BASIS: int = 0x811C9DC5
FNV1A_32_PRIME: int = 0x01000193
MAX_NORM_BYTES: int = 512

# Exact mapping of UTF-8 2-byte Latin-1 Supplement (lead byte 0xC3, trail 0x80..0xBF)
# to lowercase ASCII base letter (covers all PT-BR diacritics: áàâãéêíóôõúüç + uppercase).
_LATIN1_C3_TO_ASCII: dict[int, int] = {
    # Uppercase À-Å -> 'a'
    0x80: ord("a"),
    0x81: ord("a"),
    0x82: ord("a"),
    0x83: ord("a"),
    0x84: ord("a"),
    0x85: ord("a"),
    # Ç -> 'c'
    0x87: ord("c"),
    # È-Ë -> 'e'
    0x88: ord("e"),
    0x89: ord("e"),
    0x8A: ord("e"),
    0x8B: ord("e"),
    # Ì-Ï -> 'i'
    0x8C: ord("i"),
    0x8D: ord("i"),
    0x8E: ord("i"),
    0x8F: ord("i"),
    # Ñ -> 'n'
    0x91: ord("n"),
    # Ò-Ö -> 'o'
    0x92: ord("o"),
    0x93: ord("o"),
    0x94: ord("o"),
    0x95: ord("o"),
    0x96: ord("o"),
    # Ù-Ü -> 'u'
    0x99: ord("u"),
    0x9A: ord("u"),
    0x9B: ord("u"),
    0x9C: ord("u"),
    # Ý -> 'y'
    0x9D: ord("y"),
    # Lowercase à-å -> 'a'
    0xA0: ord("a"),
    0xA1: ord("a"),
    0xA2: ord("a"),
    0xA3: ord("a"),
    0xA4: ord("a"),
    0xA5: ord("a"),
    # ç -> 'c'
    0xA7: ord("c"),
    # è-ë -> 'e'
    0xA8: ord("e"),
    0xA9: ord("e"),
    0xAA: ord("e"),
    0xAB: ord("e"),
    # ì-ï -> 'i'
    0xAC: ord("i"),
    0xAD: ord("i"),
    0xAE: ord("i"),
    0xAF: ord("i"),
    # ñ -> 'n'
    0xB1: ord("n"),
    # ò-ö -> 'o'
    0xB2: ord("o"),
    0xB3: ord("o"),
    0xB4: ord("o"),
    0xB5: ord("o"),
    0xB6: ord("o"),
    # ù-ü -> 'u'
    0xB9: ord("u"),
    0xBA: ord("u"),
    0xBB: ord("u"),
    0xBC: ord("u"),
    # ý, ÿ -> 'y'
    0xBD: ord("y"),
    0xBF: ord("y"),
}


def fnv1a_32_bytes(data: bytes, prefix_tag: int) -> int:
    """Compute FNV-1a 32-bit hash over `(prefix_tag, data)` identically to C11."""
    h = FNV1A_32_OFFSET_BASIS
    h ^= prefix_tag & 0xFF
    h = (h * FNV1A_32_PRIME) & 0xFFFFFFFF
    for b in data:
        h ^= b
        h = (h * FNV1A_32_PRIME) & 0xFFFFFFFF
    return h


def normalize_utf8_bytes(raw_utf8: bytes, max_len: int = MAX_NORM_BYTES) -> bytes:
    """Deterministically fold UTF-8 PT-BR/ASCII bytes into clean lowercase alphanumeric tokens.

    Output has at most `max_len - 1` bytes, single ASCII spaces between tokens, and no
    leading/trailing spaces. Matches `lite_mcu_normalize_utf8()` in C byte-for-byte.
    """
    limit = max(0, max_len - 1)
    out = bytearray()
    n = len(raw_utf8)
    i = 0
    pending_space = False

    while i < n and len(out) < limit:
        b = raw_utf8[i]
        ch = 0
        if 0x41 <= b <= 0x5A:  # 'A'..'Z'
            ch = b + 32
            i += 1
        elif (0x61 <= b <= 0x7A) or (0x30 <= b <= 0x39):  # 'a'..'z' or '0'..'9'
            ch = b
            i += 1
        elif b == 0xC3 and (i + 1) < n:
            mapped = _LATIN1_C3_TO_ASCII.get(raw_utf8[i + 1], 0)
            ch = mapped
            i += 2
        else:
            # Skip remaining multi-byte UTF-8 continuation bytes or treat ASCII punct as space
            i += 1
            if (b & 0xC0) == 0x80:
                continue
            ch = 0

        if ch != 0:
            if pending_space and out:
                if len(out) + 1 >= limit:
                    break
                out.append(0x20)
            out.append(ch)
            pending_space = False
        else:
            if out:
                pending_space = True

    return bytes(out)


def extract_hashed_features(
    text: str | bytes,
    *,
    num_buckets: int = 8192,
    max_norm_len: int = MAX_NORM_BYTES,
) -> tuple[list[int], list[int]]:
    """Extract `(bucket_ids, signs)` matching `lite_mcu_hash_text()` in C bit-for-bit.

    Features extracted from normalized byte buffer `norm`:
      - Tag `ord('3')`: character 3-grams over `" " + norm + " "`
      - Tag `ord('4')`: character 4-grams over `" " + norm + " "`
      - Tag `ord('w')`: word unigrams (len >= 2)
      - Tag `ord('b')`: adjacent word bigrams (`w_prev + "_" + w_curr`, each len >= 2)
    """
    if num_buckets <= 0 or (num_buckets & (num_buckets - 1)) != 0:
        raise ValueError(f"num_buckets must be a positive power of two, got {num_buckets}")

    raw = text.encode("utf-8", errors="ignore") if isinstance(text, str) else text
    norm = normalize_utf8_bytes(raw, max_len=max_norm_len)
    if not norm:
        return [], []

    mask = num_buckets - 1
    buckets: list[int] = []
    signs: list[int] = []

    def _emit(h: int) -> None:
        buckets.append(h & mask)
        signs.append(-1 if ((h >> 31) & 1) else 1)

    # Pad with single boundary spaces for word-edge char n-grams
    padded = b" " + norm + b" "
    plen = len(padded)

    # 1. Character 3-grams
    for pos in range(plen - 2):
        _emit(fnv1a_32_bytes(padded[pos : pos + 3], 0x33))  # '3'

    # 2. Character 4-grams
    for pos in range(plen - 3):
        _emit(fnv1a_32_bytes(padded[pos : pos + 4], 0x34))  # '4'

    # 3. Word unigrams (2x weight) & 4. Word bigrams (2x weight) so short polarity words
    #    ("on", "off", "dim", "lock", "apaga", "acende") aren't drowned by char n-grams!
    words: list[bytes] = []
    w_start = 0
    n_norm = len(norm)
    for pos in range(n_norm + 1):
        if pos == n_norm or norm[pos] == 0x20:
            if pos > w_start:
                w = norm[w_start:pos]
                if len(w) >= 2:
                    hw = fnv1a_32_bytes(w, 0x77)  # 'w'
                    _emit(hw)
                    _emit(hw)
                    if words:
                        hb = fnv1a_32_bytes(words[-1] + b"_" + w, 0x62)  # 'b'
                        _emit(hb)
                        _emit(hb)
                    words.append(w)
            w_start = pos + 1

    return buckets, signs
