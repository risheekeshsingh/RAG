from collections import Counter
import math
import re
import unicodedata

# Invisible formatting characters often introduced by PDF exports.
_INVISIBLE_CHARS_RE = re.compile(r"[\u200b\u200c\u200d\u2060\ufeff\u00ad]")
# Irregular Unicode space characters normalized to standard ASCII space.
_IRREGULAR_SPACE_RE = re.compile(r"[\u00a0\u1680\u2000-\u200a\u202f\u205f\u3000\t]+")
# Lowercase word broken with a hyphen across a line break (e.g. "medi-\ncal").
# Does NOT join uppercase/numeric codes ("MRN-\n4082") or capitalized names ("Jean-\nLuc").
_HYPHEN_BREAK_RE = re.compile(r"([A-Za-z]{2,})-\s*\r?\n\s*([a-z]{2,})")
_MULTI_SPACE_RE = re.compile(r" {2,}")
_MULTI_BLANK_LINE_RE = re.compile(r"\n{3,}")
# Common structured label lines that should remain on their own line.
_KEY_VALUE_LINE_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9 /&().,'-]{0,36}:\s*")
_LIST_OR_HEADING_RE = re.compile(r"^(?:[-*•#]|\d+[.)])\s+")
_SECTION_TITLE_LINE_RE = re.compile(
    r"^(?:part|section|chapter|appendix|step|phase)\s+\d+\b",
    re.IGNORECASE,
)
_PAGE_FOOTER_RE = re.compile(r"^(?:page\s+)?\d+\s*(?:/|of)\s*\d+$", re.IGNORECASE)
_TRAILING_CONTINUATION_RE = re.compile(
    r"(?:,|and|or|in|on|at|to|for|of|with|by|from|as|the|a|an|that|last|your|its)$",
    re.IGNORECASE,
)

_LIGATURES = {
    "\ufb00": "ff",
    "\ufb01": "fi",
    "\ufb02": "fl",
    "\ufb03": "ffi",
    "\ufb04": "ffl",
    "\ufb05": "ft",
    "\ufb06": "st",
    "\u2018": "'",
    "\u2019": "'",
    "\u201c": '"',
    "\u201d": '"',
    "\u2013": "-",
    "\u2014": "-",
    "\u2212": "-",
}

_STOPWORDS = {
    "a", "an", "the", "of", "in", "on", "at", "to", "for", "from", "by", "with",
    "is", "are", "was", "were", "be", "been", "being", "am", "do", "does", "did",
    "what", "which", "who", "whom", "whose", "where", "when", "why", "how",
    "tell", "me", "give", "show", "find", "list", "identify", "please", "can",
    "could", "would", "should", "this", "that", "these", "those", "it", "its",
    "as", "and", "or", "about", "there", "their", "have", "has", "had",
}

# Safe, domain-general synonym hints used strictly for BM25 query expansion.
_SYNONYMS: dict[str, tuple[str, ...]] = {
    "name": ("fullname", "named", "patient", "person"),
    "patient": ("name", "subject", "individual", "case"),
    "age": ("old", "years", "yrs"),
    "old": ("age", "years", "yrs"),
    "gender": ("sex", "male", "female"),
    "sex": ("gender", "male", "female"),
    "dob": ("birth", "born", "birthday"),
    "birth": ("dob", "born", "birthday", "date"),
    "born": ("dob", "birth", "date"),
    "address": ("residential", "residence", "street", "road", "city", "location", "live"),
    "live": ("address", "residential", "residence", "city", "location"),
    "doctor": ("physician", "attending", "clinician", "dr"),
    "physician": ("doctor", "attending", "clinician", "dr"),
    "dr": ("doctor", "physician", "attending"),
    "id": ("mrn", "uhid", "number", "identifier", "registration", "code"),
    "mrn": ("id", "identifier", "patient", "registration"),
    "phone": ("telephone", "tel", "mobile", "contact", "helpline", "call"),
    "contact": ("phone", "telephone", "mobile", "helpline", "email"),
    "mobile": ("phone", "telephone", "contact"),
    "diagnosis": ("diagnoses", "complaint", "condition", "impression", "assessment", "disease"),
    "complaint": ("diagnosis", "symptom", "primary"),
    "allergy": ("allergies", "allergic", "sensitivity"),
    "allergies": ("allergy", "allergic", "sensitivity"),
    "medication": ("medicine", "drug", "prescription", "dose", "dosage", "tablet"),
    "medicine": ("medication", "drug", "prescription", "dose"),
    "admission": ("admitted", "intake", "date"),
    "discharge": ("discharged", "release", "followup", "follow"),
    "follow": ("followup", "visit", "scheduled", "recheck"),
    "date": ("issued", "scheduled", "dob", "admission"),
    "amount": ("total", "billed", "cost", "fee", "price", "paid"),
    "price": ("amount", "total", "cost", "billed", "fee"),
    "blood": ("group", "type"),
    "limit": ("maximum", "max", "cap", "threshold"),
    "size": ("length", "bytes", "bits", "tokens", "mb", "limit"),
    "length": ("size", "bytes", "bits", "tokens", "duration"),
    "expiry": ("expire", "expires", "expiration", "timeout", "ttl"),
    "timeout": ("expiry", "expire", "expires", "ttl"),
}

# Preserve exact forms for short/irregular medical or common nouns.
_IRREGULAR_SINGULAR = {
    "diagnoses": "diagnosis",
    "analyses": "analysis",
    "allergies": "allergy",
    "summaries": "summary",
    "addresses": "address",
    "entries": "entry",
    "queries": "query",
    "policies": "policy",
    "cities": "city",
    "parties": "party",
    "copies": "copy",
    "categories": "category",
    "patients": "patient",
    "names": "name",
    "dates": "date",
    "numbers": "number",
    "pages": "page",
    "slides": "slide",
    "documents": "document",
    "files": "file",
    "chunks": "chunk",
    "medications": "medication",
    "medicines": "medicine",
    "symptoms": "symptom",
    "findings": "finding",
    "reports": "report",
    "results": "result",
    "records": "record",
    "levels": "level",
    "visits": "visit",
    "hours": "hour",
    "days": "day",
    "years": "year",
    "minutes": "minute",
}

_TOKEN_RE = re.compile(r"[a-z0-9]+(?:[-/+.][a-z0-9]+)*\+?", re.IGNORECASE)
_ALNUM_PART_RE = re.compile(r"[a-z0-9]+", re.IGNORECASE)


def _replace_ligatures(text: str) -> str:
    for src, dst in _LIGATURES.items():
        if src in text:
            text = text.replace(src, dst)
    return text


def clean_extracted_text(raw_text: str) -> str:
    """Clean PDF extraction artifacts while preserving original names, numbers, and meaning."""
    if not raw_text:
        return ""

    text = _replace_ligatures(raw_text)
    text = unicodedata.normalize("NFKC", text)
    text = _INVISIBLE_CHARS_RE.sub("", text)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = _IRREGULAR_SPACE_RE.sub(" ", text)
    text = _HYPHEN_BREAK_RE.sub(r"\1\2", text)

    cleaned_lines: list[str] = []
    for line in text.split("\n"):
        collapsed = _MULTI_SPACE_RE.sub(" ", line).strip()
        cleaned_lines.append(collapsed)

    # Gently join broken mid-sentence line wraps without flattening forms/tables/headings.
    merged: list[str] = []
    for line in cleaned_lines:
        if not line:
            merged.append("")
            continue

        prev = merged[-1] if merged else ""
        should_join = (
            bool(prev)
            and "|" not in prev
            and "|" not in line
            and not _KEY_VALUE_LINE_RE.match(line)
            and not _LIST_OR_HEADING_RE.match(line)
            and not _SECTION_TITLE_LINE_RE.match(line)
            and not _PAGE_FOOTER_RE.match(line)
            and not _PAGE_FOOTER_RE.match(prev)
            and not prev.endswith((".", "!", "?", ":", ";"))
            and (
                line[0].islower()
                or line[0] in ".(\"'"
                or (
                    _TRAILING_CONTINUATION_RE.search(prev) is not None
                    and len(prev) >= 24
                    and not prev.isupper()
                )
            )
        )
        if should_join:
            merged[-1] = f"{prev} {line}"
        else:
            merged.append(line)

    result = "\n".join(merged)
    result = _MULTI_BLANK_LINE_RE.sub("\n\n", result)
    return result.strip()


def normalize_for_search(text: str) -> str:
    """Normalize text for retrieval/comparison only (never modifies stored document text)."""
    if not text:
        return ""
    norm = _replace_ligatures(text)
    norm = unicodedata.normalize("NFKC", norm)
    norm = _INVISIBLE_CHARS_RE.sub("", norm)
    norm = norm.lower()
    norm = _IRREGULAR_SPACE_RE.sub(" ", norm)
    norm = _MULTI_SPACE_RE.sub(" ", norm)
    return norm.strip()


def _stem_token(token: str) -> str:
    """Apply conservative singular/plural normalization without corrupting names/IDs/numbers."""
    if not token or any(ch.isdigit() for ch in token):
        return token
    if token in _IRREGULAR_SINGULAR:
        return _IRREGULAR_SINGULAR[token]
    if len(token) > 5 and token.endswith("ies"):
        return f"{token[:-3]}y"
    if len(token) > 4 and token.endswith(("sses", "shes", "ches", "xes", "zes")):
        return token[:-2]
    if len(token) > 4 and token.endswith("s") and not token.endswith(("ss", "us", "is")):
        return token[:-1]
    return token


def tokenize_for_bm25(text: str, *, remove_stopwords: bool = False) -> list[str]:
    """Tokenize text into searchable tokens while keeping compound IDs, dates, and split parts."""
    normalized = normalize_for_search(text)
    tokens: list[str] = []

    for match in _TOKEN_RE.finditer(normalized):
        raw_tok = match.group(0)
        if not raw_tok:
            continue

        # Keep exact compound identifiers/dates/values (e.g. "mrn-4082", "14-03-1984", "o+").
        if any(sep in raw_tok for sep in ("-", "/", ".", "+")):
            tokens.append(raw_tok)
            for part in _ALNUM_PART_RE.findall(raw_tok):
                if part and (not remove_stopwords or part not in _STOPWORDS):
                    tokens.append(_stem_token(part))
            continue

        if remove_stopwords and raw_tok in _STOPWORDS:
            continue
        tokens.append(_stem_token(raw_tok))

    return tokens


def expand_query_tokens(query_tokens: list[str]) -> tuple[list[str], list[str]]:
    """Return (primary_tokens, synonym_tokens) for safe lexical query expansion."""
    primary = list(dict.fromkeys(query_tokens))
    primary_set = set(primary)
    synonyms: list[str] = []

    for tok in primary:
        if any(ch.isdigit() for ch in tok):
            continue
        for syn in _SYNONYMS.get(tok, ()):
            stemmed_syn = _stem_token(syn)
            if stemmed_syn not in primary_set and stemmed_syn not in synonyms:
                synonyms.append(stemmed_syn)

    # Multi-word natural-language clue: "follow up" <-> "followup"
    if "follow" in primary_set and "up" not in primary_set:
        if "followup" not in primary_set and "followup" not in synonyms:
            synonyms.append("followup")

    return primary, synonyms


def _damerau_levenshtein_bounded(a: str, b: str, max_dist: int) -> int:
    """Bounded Damerau-Levenshtein distance (catches transpositions like 'nmae' -> 'name')."""
    if a == b:
        return 0
    la, lb = len(a), len(b)
    if abs(la - lb) > max_dist:
        return max_dist + 1

    prev_prev: list[int] | None = None
    prev = list(range(lb + 1))

    for i in range(1, la + 1):
        curr = [i] + [0] * lb
        row_min = curr[0]
        ai = a[i - 1]
        for j in range(1, lb + 1):
            cost = 0 if ai == b[j - 1] else 1
            val = min(
                prev[j] + 1,          # deletion
                curr[j - 1] + 1,      # insertion
                prev[j - 1] + cost,   # substitution
            )
            if (
                prev_prev is not None
                and i > 1
                and j > 1
                and ai == b[j - 2]
                and a[i - 2] == b[j - 1]
            ):
                val = min(val, prev_prev[j - 2] + 1)  # adjacent transposition
            curr[j] = val
            if val < row_min:
                row_min = val
        if row_min > max_dist:
            return max_dist + 1
        prev_prev = prev
        prev = curr

    return prev[lb]


def _fuzzy_match_term(term: str, vocab: set[str]) -> str | None:
    """Find the closest vocabulary term for minor spelling mistakes (never alters numbers/IDs)."""
    if len(term) < 4 or any(ch.isdigit() for ch in term) or any(sep in term for sep in ("-", "/", ".", "+")):
        return None

    max_dist = 1 if len(term) <= 6 else 2
    best_match: str | None = None
    best_dist = max_dist + 1

    for candidate in vocab:
        if len(candidate) < 3 or any(ch.isdigit() for ch in candidate):
            continue
        if abs(len(candidate) - len(term)) > max_dist:
            continue
        dist = _damerau_levenshtein_bounded(term, candidate, max_dist)
        if dist < best_dist:
            best_dist = dist
            best_match = candidate
            if dist == 1:
                break

    return best_match


def score_bm25_hybrid(
    query_text: str,
    candidate_texts: list[str],
    *,
    k1: float = 1.5,
    b: float = 0.75,
) -> tuple[list[float], list[float], list[float]]:
    """Compute Okapi BM25 scores, term coverage [0..1], and exact-phrase/ID boosts.

    Runs strictly in RAM over the current session's eligible chunks only.
    """
    num_docs = len(candidate_texts)
    if num_docs == 0 or not query_text.strip():
        return [0.0] * num_docs, [0.0] * num_docs, [0.0] * num_docs

    doc_tokens_list = [tokenize_for_bm25(text, remove_stopwords=False) for text in candidate_texts]
    doc_counters = [Counter(tokens) for tokens in doc_tokens_list]
    doc_lengths = [len(tokens) for tokens in doc_tokens_list]
    avg_dl = sum(doc_lengths) / max(1, num_docs)
    session_vocab: set[str] = set()
    df: Counter[str] = Counter()

    for counter in doc_counters:
        for tok in counter:
            df[tok] += 1
            session_vocab.add(tok)

    raw_query_tokens = tokenize_for_bm25(query_text, remove_stopwords=True)
    if not raw_query_tokens:
        raw_query_tokens = tokenize_for_bm25(query_text, remove_stopwords=False)
    if not raw_query_tokens:
        return [0.0] * num_docs, [0.0] * num_docs, [0.0] * num_docs

    primary_tokens, synonym_tokens = expand_query_tokens(raw_query_tokens)

    # Resolve weighted query terms: exact (1.0), fuzzy typo (0.75), synonym (0.55).
    weighted_terms: list[tuple[str, float, bool]] = []
    seen_terms: set[str] = set()

    for tok in primary_tokens:
        if tok in df:
            if tok not in seen_terms:
                weighted_terms.append((tok, 1.0, True))
                seen_terms.add(tok)
        else:
            fuzzy = _fuzzy_match_term(tok, session_vocab)
            if fuzzy is not None and fuzzy not in seen_terms:
                weighted_terms.append((fuzzy, 0.75, True))
                seen_terms.add(fuzzy)

    for syn in synonym_tokens:
        if syn in df and syn not in seen_terms:
            weighted_terms.append((syn, 0.55, False))
            seen_terms.add(syn)

    # Also detect exact high-signal identifiers/numbers/dates and content bigrams in query.
    norm_query = normalize_for_search(query_text)
    all_query_tokens = tokenize_for_bm25(query_text, remove_stopwords=False)
    identifier_tokens = [
        tok
        for tok in all_query_tokens
        if any(ch.isdigit() for ch in tok) and len(tok) >= 2
    ]

    # Contiguous content bigrams & section markers (e.g. "part 3", "session store", "random token").
    query_bigrams: list[str] = []
    for idx_tok in range(len(primary_tokens) - 1):
        t1, t2 = primary_tokens[idx_tok], primary_tokens[idx_tok + 1]
        if t1 != t2:
            query_bigrams.append(f"{t1} {t2}")
    for idx_tok in range(len(all_query_tokens) - 1):
        t1, t2 = all_query_tokens[idx_tok], all_query_tokens[idx_tok + 1]
        if (any(ch.isdigit() for ch in t2) or t1 in {"part", "section", "page", "slide", "chapter"}) and t1 not in _STOPWORDS:
            bg = f"{t1} {t2}"
            if bg not in query_bigrams:
                query_bigrams.append(bg)

    norm_docs = [normalize_for_search(text) for text in candidate_texts]
    stemmed_docs = [" ".join(tokens) for tokens in doc_tokens_list]

    bm25_scores: list[float] = []
    coverages: list[float] = []
    phrase_boosts: list[float] = []
    primary_count = max(1, len(primary_tokens))

    for idx in range(num_docs):
        counter = doc_counters[idx]
        dl = doc_lengths[idx]
        score = 0.0
        primary_hits = 0

        for term, weight, is_primary in weighted_terms:
            tf = counter.get(term, 0)
            if tf == 0:
                continue
            if is_primary:
                primary_hits += 1
            doc_freq = df[term]
            # Standard Robertson-Spärck Jones IDF with +1 smoothing (never negative).
            idf = math.log(1.0 + (num_docs - doc_freq + 0.5) / (doc_freq + 0.5))
            denom = tf + k1 * (1.0 - b + b * (dl / max(1.0, avg_dl)))
            score += weight * idf * ((tf * (k1 + 1.0)) / denom)

        coverage = min(1.0, primary_hits / primary_count)
        boost = 0.0
        norm_doc = norm_docs[idx]
        stemmed_doc = stemmed_docs[idx]

        # Exact multi-word query phrase boost (e.g. "patient name", "blood group").
        if len(primary_tokens) >= 2 and norm_query in norm_doc:
            boost += 0.16

        # Bigram & section-anchor boost (e.g. "part 3", "session store", "random token").
        if query_bigrams:
            bigram_hits = sum(
                1 for bg in query_bigrams if (bg in stemmed_doc or bg in norm_doc)
            )
            if bigram_hits > 0:
                boost += min(0.18, 0.07 * bigram_hits)

        # Exact identifier/date/code match boost (e.g. "mrn-4082", "14-03-1984", "rx-99214").
        for id_tok in identifier_tokens:
            if id_tok in norm_doc:
                boost += 0.14
                break

        bm25_scores.append(score)
        coverages.append(coverage)
        phrase_boosts.append(boost)

    return bm25_scores, coverages, phrase_boosts
