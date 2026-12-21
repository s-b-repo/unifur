"""The five deterministic candidate-evidence alignment features, as compact prompt characters.

Recovered exactly from
``nina-reader-recovery-2026-11-27/research-2026-11-26/student-alignment/alignment.py``
(``observations``/``render``), with its dependencies read from the same research tree:
``words``/``STOP``/``SENTENCE`` from ``implementation/grounded_reader.py`` (re-exported by
``student-evidence/make_evidence.py``, which the folder's ``alignment.py`` imports),
``has_phrase`` from the same file, and ``STEMMER`` from
``reader-v3/sufficiency.py`` -- an NLTK Snowball ``EnglishStemmer``.

Per (question, option, evidence) the five feature characters (byte-budget frame width 128,
``+3`` reserved as in the original ``render``) are:

1. term overlap -- max, over evidence sentences, of stemmed question-anchor terms in the
   sentence, capped at 3.  Anchors are stemmed non-stop question terms minus the candidate's
   own stems, so question words the candidate itself supplies do not count.
2. candidate-near-term -- the same maximum restricted to sentences containing a literal
   mention of the candidate phrase, capped at 3 (0 when there is no literal mention).
3. coverage -- max, over sentences, of stemmed candidate terms present, capped at 7.
4. negation -- 1 if any literal candidate mention has a negation word (``no not never
   neither except without``) within the 3 tokens before it, else 0.
5. mention type -- ``L`` literal phrase mention in some sentence, ``S`` stemmed-phrase
   (inflected) mention only, ``T`` some candidate term covered (partial), else ``U`` absent.

The prompt frame is the original one (``Q:`` cropped to 25 bytes, ``E:`` preferred sentence
cropped to 49, ``A:`` option cropped to 24, ``F:`` + the five characters).  The masked
control is the original control arm: the same builder with ``mask=True`` replaces the five
characters with ``?????``; ``zero_features=True`` instead zeroes them to ``0000U`` (the
absent-mention code), for callers that want a literal zeroing.

Stemmer caveat (flagged deviation): the feature *logic* above is exact, but the stemmer is
NLTK Snowball only when ``nltk`` is importable in the running environment.  Without it a
small documented suffix-stripping fallback (``STEMMER_NAME == "fallback-suffix"``) is used,
which can differ from Snowball on irregular inflections.  ``STEMMER_NAME`` names whichever
is active so a pack never silently mixes the two.
"""

from functools import lru_cache
import re
import unicodedata

WIDTH = 128
NEGATION = frozenset(("no", "not", "never", "neither", "except", "without"))
MASKED_FEATURES = "?????"
ZEROED_FEATURES = "0000U"
MENTION_NAMES = {"L": "literal", "S": "inflected", "T": "partial", "U": "absent"}

TOKEN = re.compile(r"[^\W_]+")
SENTENCE = re.compile(r"(?<=[.!?;])\s+|\n+")
STOP = frozenset(
    "a an and are as at be been by can could did do does for from has have how if in is it "
    "may of on or that the their these they this those to was were what when where which who "
    "why will with would you your".split()
)

try:  # exact dependency of the original sufficiency.STEMMER (reader-v3/sufficiency.py)
    from nltk.stem.snowball import EnglishStemmer

    _SNOWBALL = EnglishStemmer()

    def _stem(token):
        return _SNOWBALL.stem(token)

    STEMMER_NAME = "nltk-snowball-english"

except Exception:  # pragma: no cover - exercised only where nltk is absent

    def _stem(token):
        # Documented fallback (NOT Snowball): strip common inflectional suffixes.
        word = token
        for suffix in ("ingly", "edly", "ing", "edly", "ed", "ies"):
            if word.endswith(suffix) and len(word) - len(suffix) >= 2:
                word = word[: -len(suffix)] + ("y" if suffix == "ies" else "")
                break
        else:
            if word.endswith("es") and len(word) > 3:
                word = word[:-2]
            elif word.endswith("s") and not word.endswith("ss") and len(word) > 2:
                word = word[:-1]
        if len(word) >= 4 and word[-1] == word[-2] and word[-1] not in "aeioulsz":
            word = word[:-1]
        return word

    STEMMER_NAME = "fallback-suffix"


@lru_cache(maxsize=32768)
def words(text):
    return tuple(TOKEN.findall(unicodedata.normalize("NFKC", text).casefold()))


@lru_cache(maxsize=32768)
def stems(tokens):
    return tuple(_stem(token) for token in tokens)


@lru_cache(maxsize=16384)
def _evidence_sentences(evidence):
    return tuple(
        (sentence.strip(), tokens, stems(tokens))
        for sentence in SENTENCE.split(evidence)
        if (tokens := words(sentence))
    )


def has_phrase(text_tokens, phrase):
    return bool(phrase) and any(
        text_tokens[i:i + len(phrase)] == phrase
        for i in range(len(text_tokens) - len(phrase) + 1)
    )


def crop(text, size):
    return " ".join(text.split()).encode("utf-8")[:size].decode("utf-8", errors="ignore")


def _analyze(question, option, evidence):
    """Raw (uncapped) aggregates behind the five characters, mirroring ``observations``."""
    key = words(option)
    canonical = stems(key)
    significant = frozenset(canonical)
    anchors = frozenset(stems(tuple(term for term in words(question) if term not in STOP))) - significant
    options, nearby = [], []
    for sentence, tokens, transformed in _evidence_sentences(evidence):
        terms = set(transformed)
        joint = len(anchors & terms)
        overlap = len(significant & terms)
        ends = [i for i in range(len(tokens) - len(key) + 1) if tokens[i:i + len(key)] == key]
        negated = any(NEGATION & set(tokens[max(0, i - 3):i]) for i in ends)
        literal = bool(ends)
        variant = has_phrase(transformed, canonical)
        options.append((literal, variant, joint, overlap, negated))
        nearby.append((joint, literal, overlap, -len(sentence), sentence))
    preferred = max(nearby)[-1] if nearby else ""
    return preferred, options, key


def observations(question, option, evidence):
    """``(preferred_sentence, five_feature_characters)`` -- exact port of ``alignment.observations``."""
    preferred, options, key = _analyze(question, option, evidence)
    if not options or not key:
        return preferred, ZEROED_FEATURES
    match = any(item[0] for item in options)
    inflected = any(item[1] for item in options)
    covered = max(item[3] for item in options)
    lit_anchors = max((item[2] for item in options if item[0]), default=0)
    closest = max(item[2] for item in options)
    negation = any(item[4] for item in options)
    tier = "L" if match else "S" if inflected else "T" if covered else "U"
    return preferred, f"{min(closest, 3)}{min(lit_anchors, 3)}{min(covered, 7)}{int(negation)}{tier}"


def compute_features(question, option, evidence):
    """Structured five features for one (question, option, passage) triple.

    Keys: ``term_overlap``/``candidate_near_term``/``coverage`` (raw counts),
    ``term_overlap_capped``/``candidate_near_term_capped``/``coverage_capped`` (the prompt
    digits), ``negation`` (0/1), ``mention_type`` (``L``/``S``/``T``/``U``), ``mention``
    (literal/inflected/partial/absent), ``features`` (the five characters), ``snippet``
    (the preferred evidence sentence).
    """
    preferred, options, key = _analyze(question, option, evidence)
    if not options or not key:
        return {
            "term_overlap": 0, "candidate_near_term": 0, "coverage": 0,
            "term_overlap_capped": 0, "candidate_near_term_capped": 0, "coverage_capped": 0,
            "negation": 0, "mention_type": "U", "mention": MENTION_NAMES["U"],
            "features": ZEROED_FEATURES, "snippet": preferred,
        }
    match = any(item[0] for item in options)
    inflected = any(item[1] for item in options)
    covered = max(item[3] for item in options)
    lit_anchors = max((item[2] for item in options if item[0]), default=0)
    closest = max(item[2] for item in options)
    negation = int(any(item[4] for item in options))
    tier = "L" if match else "S" if inflected else "T" if covered else "U"
    return {
        "term_overlap": closest,
        "candidate_near_term": lit_anchors,
        "coverage": covered,
        "term_overlap_capped": min(closest, 3),
        "candidate_near_term_capped": min(lit_anchors, 3),
        "coverage_capped": min(covered, 7),
        "negation": negation,
        "mention_type": tier,
        "mention": MENTION_NAMES[tier],
        "features": f"{min(closest, 3)}{min(lit_anchors, 3)}{min(covered, 7)}{negation}{tier}",
        "snippet": preferred,
    }


def render(question, option, evidence, *, mask=False, zero_features=False, width=WIDTH):
    """Compact prompt frame respecting the byte budget: ``Q:/E:/A:/F:`` + five feature chars.

    ``mask=True`` is the original masked control (features replaced by ``?????``);
    ``zero_features=True`` zeroes them to ``0000U`` instead.  Raises ``ValueError`` when
    the framed prompt plus three reserved bytes would exceed ``width`` (as the original).
    """
    if mask and zero_features:
        raise ValueError("mask and zero_features are alternative controls, not both")
    snippet, features = observations(question, option, evidence)
    fields = f"Q:{crop(question, 25)}\nE:{crop(snippet, 49)}\nA:{crop(option, 24)}\nF:"
    result = fields + (MASKED_FEATURES if mask else ZEROED_FEATURES if zero_features else features)
    if len(result.encode("utf-8")) + 3 > width:
        raise ValueError("evidence-feature prompt exceeds the byte budget")
    return result


def features_for_options(question, options, evidence, *, mask=False, zero_features=False, width=WIDTH):
    """One rendered prompt per option, in option order (same builder, optional control)."""
    return [render(question, option, evidence, mask=mask, zero_features=zero_features, width=width)
            for option in options]


def feature_dicts(question, options, evidence):
    """One ``compute_features`` dict per option, in option order."""
    return [compute_features(question, option, evidence) for option in options]
