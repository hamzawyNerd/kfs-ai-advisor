"""Arabic text handling for the Faculty of AI bylaw advisor.

The bylaw PDFs published on kfs.edu.eg were produced from Word files whose
lam-alef ligature (لا) is stored in the PDF as the two letters in reverse
order: خلال extracts as خالل and الاصطناعي extracts as االصطناعي. Both the
quoted passages and retrieval break on that, so this module

1. rejoins words the PDF split into single letters (مرحل ة -> مرحلة),
2. puts the reversed pair back in order, using an Arabic word list as evidence,
3. normalises text for indexing, and double-indexes the lam-alef pair so a
   reversed spelling in the source still matches a normally typed question.
"""
from __future__ import annotations

import gzip
import re
import unicodedata
from functools import lru_cache
from pathlib import Path

ALEF_FORMS = "اأإآٱ"
LAM = "ل"

_TASHKEEL = re.compile(r"[\u0610-\u061a\u064b-\u065f\u0670\u06d6-\u06ed]")
_BIDI = re.compile(r"[\u200b-\u200f\u202a-\u202e\u2066-\u2069]")
_BULLET = re.compile(r"[\uf0a7\uf0b7\uf0d8\u2022\u25cf\u25aa\u25a0]")
_ARABIC_WORD = re.compile(r"[\u0621-\u064a\u0670\u0640]+")
_DIGITS = str.maketrans("٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹", "01234567890123456789")
_KEEP = re.compile(r"[^0-9a-z\u0621-\u064a]+")

PREFIXES = ("وال", "بال", "كال", "فال", "ال", "و", "ف", "ب", "ك", "ل")
SUFFIXES = ("ات", "ون", "ين", "ان", "ها", "هم", "هن", "كم", "نا", "ه", "ة", "ي", "ا", "ت")
# Letters that can be a word on their own; every other lone letter is a PDF split.
STANDALONE = set("وفبلك")
ARABIC_LETTERS = "اأإآٱبتثجحخدذرزسشصضطظعغفقكلمنهويءئؤةى"

STOPWORDS = frozenset("""
في من على الى إلى عن ان أن إن ما لا لم لن هل هو هي هم هن كان كانت يكون تكون هذا هذه ذلك تلك
مع او أو ثم قد كل بعض بين عند بعد قبل حتى اذا إذا لكن كما اي أي ايه أيه يعني عايز عاوز ممكن ازاي إزاي
ليه ليش كام كم كيف ماذا لماذا وين فين برضه كمان دة ده دي دا انا أنا انت أنت احنا إحنا يا
the a an of to and or in on for is are was were be been what how many which who
""".split())

DEFAULT_LEXICON = Path(__file__).resolve().parent.parent / "data" / "lexicon" / "ar_words.txt.gz"


def clean_text(text: str) -> str:
    """Strip marks and bullets that carry no meaning for retrieval."""
    text = unicodedata.normalize("NFKC", text)
    text = _BIDI.sub("", text)
    text = _BULLET.sub(" ", text)
    text = text.replace("\u0640", "")
    text = _TASHKEEL.sub("", text)
    text = text.translate(_DIGITS)
    text = text.replace("\u00a0", " ")
    return re.sub(r"[ \t]+", " ", text)


def tidy(text: str) -> str:
    """Readable spacing for passages shown to a student."""
    text = re.sub(r"\s+", " ", text)
    text = re.sub(r"\s+([.،,؛:!?])", r"\1", text)
    text = re.sub(r"\.(?=[\u0621-\u064a])", ". ", text)
    return text.strip()


@lru_cache(maxsize=4)
def load_lexicon(path: str | None = None) -> frozenset[str]:
    """Arabic word list used as evidence when repairing a reversed lam-alef."""
    p = Path(path) if path else DEFAULT_LEXICON
    if not p.exists():
        return frozenset()
    opener = gzip.open if p.suffix == ".gz" else open
    with opener(p, "rt", encoding="utf-8", errors="ignore") as fh:
        return frozenset(w.strip() for w in fh if w.strip())


def merge_split_letters(text: str, lex: frozenset[str] = frozenset()) -> str:
    """Rejoin words the PDF broke apart: 'مرحل ة' -> 'مرحلة', 'ع ليها' -> 'عليها'.

    A lone letter between two words is attached to whichever side makes a word
    the lexicon recognises; if neither side does, it is left alone.
    """
    def fix(match: re.Match) -> str:
        left, letter, right = match.group(1), match.group(2), match.group(3)
        if letter in STANDALONE:
            return match.group(0)
        back = _known(left + letter, lex) if lex else False
        fwd = _known(letter + right, lex) if lex else False
        if back:
            return left + letter + " " + right
        if fwd:
            return left + " " + letter + right
        return match.group(0)

    text = re.sub(r"([\u0621-\u064a]{1,}) ([\u0621-\u064a]) ([\u0621-\u064a]{2,})", fix, text)

    def article_or_negation(match: re.Match) -> str:
        # "ال ساعات" is a split article; "ال يسمح" is a lam-alef ligature that
        # lost its alef, i.e. the negation لا.
        word = match.group(1)
        verb_like = word[0] in "يتنأ"
        if lex and verb_like and ("ال" + word) not in lex and _known(word, lex):
            return "لا " + word
        return "ال" + word

    text = re.sub(r"(?<![\u0621-\u064a])ال ([\u0621-\u064a]{2,})", article_or_negation, text)
    return text


def _known(word: str, lex: frozenset[str]) -> bool:
    if not lex:
        return False
    if word in lex:
        return True
    for pre in PREFIXES:
        if word.startswith(pre) and len(word) > len(pre) + 1:
            stem = word[len(pre):]
            if stem in lex:
                return True
            for suf in SUFFIXES:
                if stem.endswith(suf) and len(stem) > len(suf) + 1 and stem[: -len(suf)] in lex:
                    return True
    for suf in SUFFIXES:
        if word.endswith(suf) and len(word) > len(suf) + 1 and word[: -len(suf)] in lex:
            return True
    return False


def repair_word(word: str, lex: frozenset[str] = frozenset()) -> str:
    """Undo the reversed lam-alef pair in one word."""
    if not any(ch in ALEF_FORMS for ch in word) or LAM not in word:
        return word
    if lex and _known(word, lex):
        return word
    current = word
    for _ in range(4):
        if lex and _known(current, lex):
            break
        # No Arabic word starts with alef followed by another alef form: it is
        # the article ال glued to a ligature that came out backwards.
        if len(current) >= 3 and current[0] == "ا" and current[1] in ALEF_FORMS and current[2] == LAM:
            current = "ا" + LAM + current[1] + current[3:]
            continue
        swapped = False
        for i in range(1, len(current) - 1):
            if current[i] in ALEF_FORMS and current[i + 1] == LAM:
                cand = current[:i] + LAM + current[i] + current[i + 2:]
                if _known(cand, lex):
                    current = cand
                    swapped = True
                    break
        if not swapped:
            break
    return current


def repair_text(text: str, lex: frozenset[str] = frozenset()) -> str:
    """Apply repair_word to every Arabic word, leaving separators alone."""
    cache: dict[str, str] = {}

    def sub(match: re.Match) -> str:
        word = match.group(0)
        fixed = cache.get(word)
        if fixed is None:
            fixed = repair_word(word, lex)
            cache[word] = fixed
        return fixed

    return _ARABIC_WORD.sub(sub, text)


def arabic_ratio(text: str) -> float:
    """Share of letters in a passage that are Arabic."""
    letters = [ch for ch in text if ch.isalpha()]
    if not letters:
        return 0.0
    return sum(1 for ch in letters if "\u0621" <= ch <= "\u064a") / len(letters)


def normalize(text: str) -> str:
    """Lower-case, unify letter shapes, drop punctuation. Used on both sides."""
    text = clean_text(text).lower()
    text = re.sub(r"[أإآٱ]", "ا", text)
    text = text.replace("ى", "ي").replace("ة", "ه").replace("ؤ", "و").replace("ئ", "ي")
    text = _KEEP.sub(" ", text)
    return re.sub(r"\s+", " ", text).strip()


def lam_alef_variants(token: str) -> list[str]:
    """Both spellings of every alef+lam pair in a token.

    Source text that kept a reversed pair and a question typed normally then
    still share a term, so retrieval does not depend on the repair succeeding.
    """
    out = {token}
    for i in range(len(token) - 1):
        if token[i] in ALEF_FORMS and token[i + 1] == LAM:
            out.add(token[:i] + LAM + token[i] + token[i + 2:])
        elif token[i] == LAM and token[i + 1] in ALEF_FORMS:
            out.add(token[:i] + token[i + 1] + LAM + token[i + 2:])
    return sorted(out)


def tokenize(text: str, drop_stopwords: bool = True, variants: bool = False) -> list[str]:
    tokens = normalize(text).split()
    if drop_stopwords:
        tokens = [t for t in tokens if t not in STOPWORDS and (len(t) > 1 or t.isdigit())]
    if not variants:
        return tokens
    expanded: list[str] = []
    for tok in tokens:
        expanded.extend(lam_alef_variants(tok))
    return expanded
