"""Text cleaning shared by the notebooks and the web app (extracted from 01_text_preprocessing)."""
import re, html, unicodedata
from functools import lru_cache
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer



def _ensure(pkg, *paths):
    for p in paths:
        try:
            nltk.data.find(p)
            return
        except LookupError:
            pass
    nltk.download(pkg, quiet=True)


_ensure("stopwords", "corpora/stopwords", "corpora/stopwords.zip")
_ensure("wordnet", "corpora/wordnet", "corpora/wordnet.zip")
_ensure("omw-1.4", "corpora/omw-1.4", "corpora/omw-1.4.zip")

# --- regexes ---
URL_RE      = re.compile(r"(https?://\S+|www\.\S+|pic\.twitter\.com/\S+|bit\.ly/\S+)", re.I)
EMAIL_RE    = re.compile(r"\S+@\S+\.\S+")
HTML_RE     = re.compile(r"<[^>]+>")
HANDLE_RE   = re.compile(r"@\w+")
HASHTAG_RE  = re.compile(r"#(\w+)")
SPACE_RE    = re.compile(r"\s+")

# Reuters dateline at the very start, e.g. "WASHINGTON (Reuters) - " / "NEW YORK/LONDON (Reuters) - "
DATELINE_RE = re.compile(r"^\s*(?:[A-Za-z.,'\-/ ]{1,80})?\(Reuters\)\s*[-\u2013\u2014:]*\s*")

# Source boilerplate found in the audit (extend this list if your audit finds more)
BOILERPLATE = [
    re.compile(p, re.I) for p in [
        r"featured image(?: via)?[^\n]{0,100}",
        r"image via[^\n]{0,100}",
        r"photo by[^\n]{0,100}",
        r"getty images?",
        r"21st century wire says",
        r"read more:[^\n]{0,150}",
        r"our standards:? the thomson reuters trust principles\.?",
        r"(?:additional )?(?:reporting|writing|editing) by [^.\n]{0,150}\.?",
        r"\(?reuters\)?",
    ]
]

QUOTE_MAP = str.maketrans({
    "\u2018": "'", "\u2019": "'", "\u201c": '"', "\u201d": '"',
    "\u2013": "-", "\u2014": "-", "\u2026": "...", "\u00a0": " ",
})


def clean_light(s: str) -> str:
    """Remove noise + source leakage, keep case/punctuation (Transformer-friendly)."""
    if not isinstance(s, str):
        return ""
    s = html.unescape(s)
    s = unicodedata.normalize("NFKC", s).translate(QUOTE_MAP)
    s = HTML_RE.sub(" ", s)
    s = DATELINE_RE.sub("", s, count=1)
    s = URL_RE.sub(" ", s)
    s = EMAIL_RE.sub(" ", s)
    s = HANDLE_RE.sub(" ", s)
    s = HASHTAG_RE.sub(r"\1", s)
    for pat in BOILERPLATE:
        s = pat.sub(" ", s)
    return SPACE_RE.sub(" ", s).strip()


# quick unit tests
assert clean_light("WASHINGTON (Reuters) - The U.S. Senate voted.") == "The U.S. Senate voted."
assert clean_light("Hello https://t.co/abc world @user #news") == "Hello world news"
assert "Getty" not in clean_light("Text here. Featured image via Getty Images")

STOP = set(stopwords.words("english")) - {"no", "nor", "not"}
lemmatizer = WordNetLemmatizer()

ABBREVIATIONS = [
    (re.compile(r"\bU\.S\.A\.?|\bU\.S\.?", re.I), "usa"),
    (re.compile(r"\bU\.K\.?", re.I), "uk"),
    (re.compile(r"\bU\.N\.?", re.I), "un"),
]
CONTRACTIONS = [
    (re.compile(r"won't", re.I), "will not"),
    (re.compile(r"can't", re.I), "cannot"),
    (re.compile(r"n't", re.I), " not"),
    (re.compile(r"'re", re.I), " are"),
    (re.compile(r"'ve", re.I), " have"),
    (re.compile(r"'ll", re.I), " will"),
    (re.compile(r"'d", re.I), " would"),
    (re.compile(r"'m", re.I), " am"),
    (re.compile(r"'s\b", re.I), ""),
]
NON_ALPHA_RE = re.compile(r"[^a-z\s]")


@lru_cache(maxsize=None)
def lemma(word: str) -> str:
    return lemmatizer.lemmatize(lemmatizer.lemmatize(word, pos="n"), pos="v")


def preprocess_heavy(s: str) -> str:
    for pat, rep in ABBREVIATIONS:
        s = pat.sub(rep, s)
    s = s.lower()
    for pat, rep in CONTRACTIONS:
        s = pat.sub(rep, s)
    s = NON_ALPHA_RE.sub(" ", s)
    tokens = [lemma(t) for t in s.split() if len(t) > 1 and t not in STOP]
    return " ".join(tokens)


assert preprocess_heavy("The U.S. isn't ready; they're voting on 3 bills.") == "usa not ready vote bill"
