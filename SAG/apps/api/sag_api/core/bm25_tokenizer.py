"""Unified Unicode BM25 tokenizer shared across index, query, and session memory."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass

import regex

from sag_api.core.text_utils import normalize_text

BM25_STEM_WEIGHT: float = 0.55

COMMON_STOPWORDS: frozenset[str] = frozenset(
    {
        # English function words & question particles
        "a", "an", "the", "and", "or", "but", "in", "on", "at", "to", "for", "of", "with",
        "by", "from", "up", "about", "into", "over", "after", "is", "are", "was", "were",
        "be", "been", "being", "have", "has", "had", "do", "does", "did", "can", "could",
        "this", "that", "these", "those", "it", "its", "as",
        "what", "when", "where", "who", "whom", "whose", "which", "why", "how",
        # Vietnamese function words, prepositions, conjunctions & question particles
        # Productive compound syllables ("ra", "vào", "chỉ", "sao", "từ", "lên", "xuống", "bao", "thế")
        # are intentionally excluded so compounds like "đầu vào"/"đầu ra", "chỉ số", "sao lưu", "từ khóa",
        # and "tải lên" retain full lexical discrimination.
        "là", "và", "của", "cho", "với", "trong", "được", "có", "đã", "đang", "sẽ",
        "các", "những", "một", "này", "đó", "tại", "về", "theo", "khi", "như",
        "bởi", "vì", "nếu", "thì", "mà", "để", "đến", "tới",
        "cũng", "vẫn", "đều", "rất", "quá", "lắm", "rồi", "hay", "hoặc", "nhưng",
        "gì", "nào", "ai", "đâu", "nhiêu",
    }
)

# Sentence-initial query-framing starters that should not be treated as proper nouns solely
# because they are capitalized at token position 0.
_SENTENCE_INITIAL_FRAMING_STARTERS: frozenset[str] = frozenset(
    {
        "please", "explain", "describe", "tell", "give", "show", "find", "list",
        "compare", "summarize", "provide", "discuss", "check", "verify", "count",
        "open", "read", "hãy", "vui", "liệt", "tóm", "mở", "tìm", "cho", "giải",
    }
)
_ASCII_VOWELS: frozenset[str] = frozenset("aeiouy")

_UNICODE_TOKEN_RE = regex.compile(r"[\p{L}\p{M}\d]+")
_GLUED_ALNUM_SPLIT_RE = regex.compile(r"[\p{L}\p{M}]+|\d+")
_GRAPHEME_CLUSTER_RE = regex.compile(r"\X")
_CONTINUOUS_SCRIPT_RUN_RE = regex.compile(
    r"[\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff"
    r"\u0e00-\u0e7f\u0e80-\u0eff\u1780-\u17ff\u1000-\u109f]+"
)


@dataclass(frozen=True, slots=True)
class BM25TokenResult:
    tokens: list[str]
    expanded_tokens: list[str]
    proper_tokens: frozenset[str]


def expand_continuous_script_tokens(tokens: list[str]) -> list[str]:
    """Split unspaced CJK/Kana/Thai/Lao/Khmer/Myanmar runs into grapheme-cluster bigrams."""
    out: list[str] = []
    for tok in tokens:
        if not _CONTINUOUS_SCRIPT_RUN_RE.search(tok):
            out.append(tok)
            continue
        last_end = 0
        for match in _CONTINUOUS_SCRIPT_RUN_RE.finditer(tok):
            if match.start() > last_end:
                prefix = tok[last_end : match.start()]
                if prefix:
                    out.append(prefix)
            run = match.group(0)
            clusters = _GRAPHEME_CLUSTER_RE.findall(run)
            if len(clusters) == 1:
                out.append(clusters[0])
            else:
                for pos in range(len(clusters) - 1):
                    out.append(clusters[pos] + clusters[pos + 1])
            last_end = match.end()
        if last_end < len(tok):
            suffix = tok[last_end:]
            if suffix:
                out.append(suffix)
    return out


def token_hash_bucket(token: str) -> int:
    """Deterministic 1M-bucket MD5 hash index for Qdrant sparse vectors."""
    return int(hashlib.md5(token.encode("utf-8")).hexdigest()[:8], 16) % 1_000_000


def english_stem(word: str) -> str | None:
    """Safe secondary ASCII English stemmer aligned across index and query."""
    if not (word.isascii() and word.isalpha()):
        return None
    stem: str | None = None
    if len(word) >= 6 and word.endswith("ies"):
        stem = word[:-3] + "y"
    elif len(word) >= 7 and word.endswith("ing"):
        base = word[:-3]
        if len(base) >= 5 and base[-1] == base[-2] and base[-1] not in "lsz":
            base = base[:-1]
        stem = base
    elif len(word) >= 6 and word.endswith("ed") and not word.endswith("eed"):
        base = word[:-2]
        if len(base) >= 5 and base[-1] == base[-2] and base[-1] not in "lsz":
            base = base[:-1]
        stem = base
    elif len(word) >= 6 and word.endswith("es") and word[-3] not in _ASCII_VOWELS:
        stem = word[:-2]
    elif len(word) >= 5 and word.endswith("s") and not word.endswith(("ss", "us", "is")):
        stem = word[:-1]
    elif len(word) >= 5 and word.endswith("e") and word[-2] not in _ASCII_VOWELS:
        stem = word[:-1]
    return stem if stem and len(stem) >= 4 else None


def _is_all_caps_acronym(tok: str) -> bool:
    return len(tok) >= 2 and any(ch.isalpha() for ch in tok) and tok.isupper()


def tokenize_bm25_tokens(
    text: str,
    *,
    filter_stopwords: bool = True,
) -> BM25TokenResult:
    """Tokenize NFC Unicode text for BM25 index, query, and session scoring.

    - Preserves Vietnamese/Unicode diacritics via NFC normalization before regex matching.
    - Preserves all-caps technical acronyms (AI, IT, US, AWS, ...) BEFORE stopword filtering.
    - Does NOT rewrite R&D -> rd and does NOT strip commas in 1,500 (protects Vietnamese decimals).
    - Splits glued Unicode alphanumeric tokens (điều15 -> điều, 15; tầng2 -> tầng, 2; v2 -> v, 2).
    - Applies unified COMMON_STOPWORDS filtering (falling back to raw tokens if all are stopwords).
    """
    nfc_text = normalize_text(text or "", preserve_code=True)
    if not nfc_text:
        return BM25TokenResult(tokens=[], expanded_tokens=[], proper_tokens=frozenset())

    orig_tokens = _UNICODE_TOKEN_RE.findall(nfc_text)
    if not orig_tokens:
        return BM25TokenResult(tokens=[], expanded_tokens=[], proper_tokens=frozenset())

    proper_set: set[str] = set()
    for idx, tok in enumerate(orig_tokens):
        if len(tok) < 2:
            continue
        low = tok.lower()
        if idx > 0:
            if any(ch.isupper() for ch in tok):
                proper_set.add(low)
        else:
            is_acr = _is_all_caps_acronym(tok)
            is_camel_or_multicap = sum(1 for ch in tok if ch.isupper()) >= 2 or any(
                ch.isupper() for ch in tok[1:]
            )
            is_sentence_initial_proper = (
                tok[0].isupper()
                and low not in COMMON_STOPWORDS
                and low not in _SENTENCE_INITIAL_FRAMING_STARTERS
            )
            if is_acr or is_camel_or_multicap or is_sentence_initial_proper:
                proper_set.add(low)
    proper_tokens = frozenset(proper_set)

    token_pairs: list[tuple[str, bool]] = []
    has_continuous = bool(_CONTINUOUS_SCRIPT_RUN_RE.search(nfc_text))
    for tok in orig_tokens:
        is_acr = _is_all_caps_acronym(tok)
        lower_tok = tok.lower()
        if has_continuous and _CONTINUOUS_SCRIPT_RUN_RE.search(tok):
            for exp in expand_continuous_script_tokens([lower_tok]):
                token_pairs.append((exp, False))
        else:
            token_pairs.append((lower_tok, is_acr))

    if filter_stopwords:
        filtered_pairs = [
            (tok, is_acr)
            for tok, is_acr in token_pairs
            if is_acr or tok not in COMMON_STOPWORDS
        ]
        active_pairs = filtered_pairs if filtered_pairs else token_pairs
    else:
        active_pairs = token_pairs

    active_tokens = [tok for tok, _is_acr in active_pairs]
    expanded_tokens: list[str] = list(active_tokens)
    for tok, is_acr in active_pairs:
        if any(ch.isdigit() for ch in tok) and any(ch.isalpha() for ch in tok):
            for sub in _GLUED_ALNUM_SPLIT_RE.findall(tok):
                if sub == tok:
                    continue
                if filter_stopwords and not is_acr and sub in COMMON_STOPWORDS:
                    continue
                expanded_tokens.append(sub)

    return BM25TokenResult(
        tokens=active_tokens,
        expanded_tokens=expanded_tokens,
        proper_tokens=proper_tokens,
    )
