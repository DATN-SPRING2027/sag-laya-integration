"""文本文件编码识别与 UTF-8 规范化。

浏览器 ``Response.text()`` 和 zleap-sag 的 Markdown loader 都以 UTF-8 为边界；
上传文件本身则可能来自 GBK/GB18030、Big5、Shift-JIS、Windows-1258 或 Windows-1252。
这里保留原始字节，只为解析与预览生成可靠的 Unicode 文本。
"""

from __future__ import annotations

import codecs
import os
import unicodedata
from dataclasses import dataclass

from charset_normalizer import from_bytes

_PLAIN_TEXT_SUFFIXES = {
    ".txt",
    ".text",
    ".log",
    ".json",
    ".yaml",
    ".yml",
    ".sql",
    ".drawio",
}
_TEXT_PREVIEW_SUFFIXES = _PLAIN_TEXT_SUFFIXES | {
    ".csv",
    ".json",
    ".tsv",
    ".xml",
    ".yaml",
    ".yml",
}
_TEXT_APPLICATION_TYPES = {
    "application/csv",
    "application/json",
    "application/ld+json",
    "application/xml",
    "application/x-ndjson",
    "application/yaml",
}
_MEANINGLESS_MARKDOWN_SENTINELS = frozenset(
    {
        "none",
        "null",
        "undefined",
        "nan",
        "{}",
        "[]",
    }
)
_EAST_ASIAN_ENCODINGS = frozenset(
    {
        "gb18030",
        "gbk",
        "gb2312",
        "big5",
        "big5hkscs",
        "shift_jis",
        "cp932",
        "shift_jis_2004",
        "shift_jisx0213",
        "euc_jp",
        "euc_jis_2004",
        "euc_jisx0213",
        "euc_kr",
        "cp949",
        "johab",
    }
)
_LATIN_TIE_ENCODINGS = frozenset(
    {
        "cp1250",
        "cp1252",
        "cp1254",
        "cp1257",
        "latin_1",
        "iso8859_1",
        "iso8859_2",
        "iso8859_3",
        "iso8859_4",
        "iso8859_9",
        "iso8859_10",
        "iso8859_13",
        "iso8859_14",
        "iso8859_15",
        "iso8859_16",
    }
)
_CP1258_COMBINING_MARKS = frozenset({"\u0300", "\u0301", "\u0303", "\u0309", "\u0323"})
_VI_BASE_VOWELS = frozenset("aăâeêioôơuưyAĂÂEÊIOÔƠUƯY")


class TextDecodingError(ValueError):
    """文件字节无法被可靠地识别为文本。"""


@dataclass(frozen=True, slots=True)
class DecodedText:
    text: str
    encoding: str
    replacement_count: int = 0


def is_meaningful_markdown(markdown: str) -> bool:
    """Return True when extracted/parsed Markdown has substantive non-sentinel content."""
    normalized = markdown.strip().casefold()
    return bool(normalized) and normalized not in _MEANINGLESS_MARKDOWN_SENTINELS


def is_plain_text_path(path: str) -> bool:
    return os.path.splitext(path)[1].lower() in _PLAIN_TEXT_SUFFIXES


def is_text_preview(filename: str, content_type: str | None) -> bool:
    media_type = (content_type or "").partition(";")[0].strip().lower()
    suffix = os.path.splitext(filename)[1].lower()
    if suffix == ".rtf" or media_type in {"text/rtf", "application/rtf"}:
        return False
    return (
        media_type.startswith("text/")
        or media_type in _TEXT_APPLICATION_TYPES
        or suffix in _TEXT_PREVIEW_SUFFIXES
    )


def read_text_file(path: str) -> DecodedText:
    with open(path, "rb") as source:
        return decode_text_bytes(source.read())


def decode_text_bytes(data: bytes) -> DecodedText:
    if not data:
        return DecodedText("", "utf-8")

    bom_encoding = _bom_encoding(data)
    if bom_encoding:
        return _decode_candidate(data, bom_encoding, strict=True)

    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError:
        pass
    else:
        _assert_text_quality(text)
        return DecodedText(text, "utf-8")

    try:
        matches = from_bytes(data)
        best = matches.best()
    except (LookupError, UnicodeError):
        matches = None
        best = None

    strict_gb2312 = _is_strict_gb2312(data)
    high_high_pairs, isolated_high_bytes = _high_byte_pair_stats(data)

    # 1. Windows-1258 Vietnamese combining-tone signature (never matches strict GB2312
    #    or Western single-byte text where tone bytes do not follow Vietnamese base vowels).
    if not strict_gb2312:
        cp1258_text = _decode_cp1258_if_vietnamese(data)
        if cp1258_text is not None:
            try:
                _assert_text_quality(cp1258_text)
            except TextDecodingError:
                pass
            else:
                return DecodedText(cp1258_text, "cp1258", cp1258_text.count("\ufffd"))

    # 2. Trust confident charset-normalizer detection before tolerant East-Asian probing so
    #    accented Western/Vietnamese single-byte text (cp1252/cp1258/iso8859) and Shift-JIS
    #    are never silently turned into GB18030 Chinese mojibake.
    if best is not None and best.encoding:
        best_enc = best.encoding.lower()
        if best_enc not in _EAST_ASIAN_ENCODINGS:
            if not (strict_gb2312 and isolated_high_bytes == 0 and best.coherence < 0.25):
                chosen = best
                if best_enc == "cp1258":
                    nfc_text = unicodedata.normalize("NFC", str(best))
                    try:
                        _assert_text_quality(nfc_text)
                    except TextDecodingError:
                        pass
                    else:
                        return DecodedText(nfc_text, "cp1258", nfc_text.count("\ufffd"))
                else:
                    if (
                        best_enc in _LATIN_TIE_ENCODINGS
                        and best_enc != "cp1252"
                        and matches is not None
                    ):
                        for cand in matches:
                            if cand.encoding.lower() == "cp1252":
                                if (
                                    cand.chaos <= best.chaos + 0.04
                                    and cand.coherence >= best.coherence
                                ):
                                    chosen = cand
                                break
                    text = str(chosen)
                    try:
                        _assert_text_quality(text)
                    except TextDecodingError:
                        pass
                    else:
                        return DecodedText(text, chosen.encoding, text.count("\ufffd"))
        else:
            # Break exact chaos ties in favor of gb18030 for short strict-GB2312 Chinese
            # where charset-normalizer otherwise ranks cp949/big5 first alphabetically.
            if strict_gb2312 and isolated_high_bytes == 0:
                prefer_gb18030 = False
                if best_enc in {"cp949", "euc_kr", "johab"} and matches is not None:
                    for cand in matches:
                        if cand.encoding.lower() == "gb18030" and cand.chaos <= best.chaos:
                            prefer_gb18030 = True
                            break
                elif best_enc in {"big5", "big5hkscs"} and best.coherence == 0.0 and len(data) <= 16:
                    prefer_gb18030 = True
                if prefer_gb18030:
                    try:
                        return _decode_candidate(data, "gb18030", strict=True)
                    except TextDecodingError:
                        pass
            if best.chaos <= 0.15:
                text = str(best)
                try:
                    _assert_text_quality(text)
                except TextDecodingError:
                    pass
                else:
                    return DecodedText(text, best.encoding, text.count("\ufffd"))

    # 3. Strict East-Asian fallback for short GBK/GB18030/Big5/Shift-JIS snippets where
    #    charset-normalizer had low confidence; require genuine CJK/Kana dominance and
    #    high-high byte pairing for GBK/GB18030 so Western accented + ASCII pairs fail closed.
    strict_candidates: list[tuple[float, DecodedText]] = []
    for encoding in ("gb18030", "gbk", "big5", "shift_jis"):
        try:
            decoded = _decode_candidate(data, encoding, strict=True)
        except TextDecodingError:
            continue
        text_length = max(1, len(decoded.text))
        east_asian_ratio = _east_asian_count(decoded.text) / text_length
        if encoding in {"gb18030", "gbk"} and not strict_gb2312:
            if east_asian_ratio < 0.25 or isolated_high_bytes > high_high_pairs:
                continue
        elif east_asian_ratio < 0.25:
            continue
        strict_candidates.append((-east_asian_ratio, decoded))
    if strict_candidates:
        return min(strict_candidates, key=lambda item: item[0])[1]

    # 4. Tolerant East-Asian fallback only for genuinely multi-byte East-Asian payloads
    #    with minor corruption (dominant CJK/Kana >= 25% and high-high pairs > isolated high bytes).
    if high_high_pairs > isolated_high_bytes:
        tolerant_candidates: list[tuple[float, DecodedText]] = []
        for encoding in ("gb18030", "gbk", "big5", "shift_jis"):
            try:
                decoded = _decode_candidate(data, encoding, strict=False)
            except TextDecodingError:
                continue
            text_length = max(1, len(decoded.text))
            replacement_ratio = decoded.replacement_count / text_length
            east_asian_ratio = _east_asian_count(decoded.text) / text_length
            if east_asian_ratio < 0.25 or decoded.replacement_count > max(
                2, text_length // 100
            ):
                continue
            score = replacement_ratio * 100 - east_asian_ratio
            tolerant_candidates.append((score, decoded))
        if tolerant_candidates:
            return min(tolerant_candidates, key=lambda item: item[0])[1]

    if best is not None and best.encoding:
        text = str(best)
        try:
            _assert_text_quality(text)
        except TextDecodingError:
            pass
        else:
            return DecodedText(text, best.encoding, text.count("\ufffd"))

    for encoding in ("cp1252", "latin-1"):
        try:
            decoded = _decode_candidate(data, encoding, strict=False)
        except TextDecodingError:
            continue
        if decoded.replacement_count > max(2, len(decoded.text) // 1000):
            continue
        return decoded

    raise TextDecodingError("无法可靠识别文本编码")


def _bom_encoding(data: bytes) -> str | None:
    # Longest BOM first because UTF-32-LE begins with the UTF-16-LE marker.
    for marker, encoding in (
        (codecs.BOM_UTF32_BE, "utf-32"),
        (codecs.BOM_UTF32_LE, "utf-32"),
        (codecs.BOM_UTF8, "utf-8-sig"),
        (codecs.BOM_UTF16_BE, "utf-16"),
        (codecs.BOM_UTF16_LE, "utf-16"),
    ):
        if data.startswith(marker):
            return encoding
    return None


def _decode_candidate(data: bytes, encoding: str, *, strict: bool) -> DecodedText:
    errors = "strict" if strict else "replace"
    try:
        text = data.decode(encoding, errors=errors)
    except UnicodeDecodeError as error:
        raise TextDecodingError(f"文本不是有效的 {encoding} 编码") from error
    _assert_text_quality(text)
    return DecodedText(text, encoding, text.count("\ufffd"))


def _assert_text_quality(text: str) -> None:
    if not text:
        return
    if "\x00" in text:
        raise TextDecodingError("文件包含 NUL 字节，不像文本")
    controls = sum(
        1
        for char in text
        if char not in "\t\n\r" and unicodedata.category(char) in {"Cc", "Cs"}
    )
    if controls > max(2, len(text) // 100):
        raise TextDecodingError("文件包含过多控制字符，不像文本")
    if text.count("\ufffd") > max(8, len(text) // 100):
        raise TextDecodingError("文本解码损坏比例过高")


def _east_asian_count(text: str) -> int:
    return sum(
        1
        for char in text
        if "\u3400" <= char <= "\u9fff"
        or "\u3040" <= char <= "\u30ff"
        or "\uac00" <= char <= "\ud7af"
    )


def _is_strict_gb2312(data: bytes) -> bool:
    try:
        decoded = data.decode("gb2312", errors="strict")
    except UnicodeDecodeError:
        return False
    han_count = sum(1 for char in decoded if "\u3400" <= char <= "\u9fff")
    return han_count >= 2


def _high_byte_pair_stats(data: bytes) -> tuple[int, int]:
    """Count adjacent high-byte pairs (>=0x80,>=0x80) vs isolated high bytes followed by ASCII/EOF."""
    idx = 0
    high_high = 0
    isolated_high = 0
    length = len(data)
    while idx < length:
        if data[idx] >= 0x80:
            if idx + 1 < length and data[idx + 1] >= 0x80:
                high_high += 1
                idx += 2
            else:
                isolated_high += 1
                idx += 1
        else:
            idx += 1
    return high_high, isolated_high


def _decode_cp1258_if_vietnamese(data: bytes) -> str | None:
    """Detect Windows-1258 Vietnamese combining tone sequences without false positives on cp1252."""
    try:
        decoded = data.decode("cp1258", errors="strict")
    except UnicodeDecodeError:
        return None
    valid_combining = 0
    invalid_combining = 0
    for idx, ch in enumerate(decoded):
        if ch in _CP1258_COMBINING_MARKS:
            if idx > 0 and decoded[idx - 1] in _VI_BASE_VOWELS:
                if len(unicodedata.normalize("NFC", decoded[idx - 1 : idx + 1])) == 1:
                    valid_combining += 1
                else:
                    invalid_combining += 1
            else:
                invalid_combining += 1
    if valid_combining >= 2 and invalid_combining == 0:
        return unicodedata.normalize("NFC", decoded)
    return None
