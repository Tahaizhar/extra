"""Text preprocessing: cleaning, stop-word removal, stemming / lemmatizing.

The output of TextPreprocessor is a list of whitespace-joined token strings,
which the TF-IDF encoder in the pipeline then turns into sparse vectors.

nltk is used when it is installed (PorterStemmer, WordNetLemmatizer). When it is
not, a small built-in light stemmer / heuristic lemmatizer is used so that the
project runs with scikit-learn alone.
"""
import re

from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

STOP_WORDS = frozenset(ENGLISH_STOP_WORDS)

_URL = re.compile(r"(https?://\S+|www\.\S+)")
_EMAIL = re.compile(r"\S+@\S+\.\S+")
_MENTION = re.compile(r"@\w+")
_NON_ALPHA = re.compile(r"[^a-z\s]")
_VOWELS = "aeiou"

try:  # optional, better quality when available
    from nltk.stem import PorterStemmer, WordNetLemmatizer

    _porter = PorterStemmer()
    _wnl = WordNetLemmatizer()
    try:
        _wnl.lemmatize("tests")  # needs the WordNet corpus
        HAVE_WORDNET = True
    except LookupError:
        HAVE_WORDNET = False
    HAVE_NLTK = True
except ImportError:
    HAVE_NLTK = False
    HAVE_WORDNET = False


def light_stem(w: str) -> str:
    """Tiny suffix-stripping stemmer (fallback when nltk is missing)."""
    if len(w) <= 3:
        return w
    for suf, rep in (("ied", "y"), ("ies", "y"), ("sses", "ss"), ("ness", ""),
                     ("ing", ""), ("ed", ""), ("es", ""), ("s", "")):
        if w.endswith(suf) and not w.endswith("ss") or suf == "sses" and w.endswith(suf):
            cand = w[: -len(suf)] + rep
            if len(cand) >= 3:
                w = cand
                break
    if len(w) > 4 and w.endswith("e"):
        w = w[:-1]
    return w


def light_lemma(w: str) -> str:
    """Heuristic rule-based lemmatizer (fallback when WordNet is missing).

    Handles plurals and -ing/-ed forms with a simple 'restore silent e' rule.
    It is far less accurate than WordNet; it only exists so the pipeline
    works without extra downloads.
    """
    if len(w) <= 3:
        return w
    if w.endswith("ies") and len(w) > 4:
        return w[:-3] + "y"
    if w.endswith("sses"):
        return w[:-2]
    for suf in ("ing", "ed"):
        if w.endswith(suf) and len(w) - len(suf) >= 3:
            base = w[: -len(suf)]
            if (len(base) >= 3 and base[-1] not in _VOWELS + "wxyh"
                    and base[-2] in _VOWELS and base[-3] not in _VOWELS
                    and not base.endswith(("er", "or", "en"))):
                base += "e"
            return base
    if w.endswith("es") and w[:-2].endswith(("s", "x", "z", "ch", "sh")):
        return w[:-2]
    if w.endswith("s") and not w.endswith("ss") and not w.endswith("us"):
        return w[:-1]
    return w


def normalize_token(w: str, mode: str) -> str:
    if mode == "stem":
        return _porter.stem(w) if HAVE_NLTK else light_stem(w)
    if mode == "lemma":
        return _wnl.lemmatize(w) if HAVE_WORDNET else light_lemma(w)
    return w


def clean_text(text: str) -> str:
    """Lower-case and strip URLs, e-mails, @mentions, digits and punctuation.

    Hashtags keep their word ('#goal' -> 'goal'), which matters for social media.
    """
    text = text.lower()
    text = _URL.sub(" ", text)
    text = _EMAIL.sub(" ", text)
    text = _MENTION.sub(" ", text)
    text = _NON_ALPHA.sub(" ", text)
    return text


class TextPreprocessor(BaseEstimator, TransformerMixin):
    """Clean -> tokenize -> (stop-word removal) -> (stem | lemmatize).

    normalize: 'none' | 'stem' | 'lemma'
    """

    def __init__(self, remove_stop=True, normalize="stem", min_token_len=2):
        self.remove_stop = remove_stop
        self.normalize = normalize
        self.min_token_len = min_token_len

    def fit(self, X, y=None):
        return self

    def _one(self, text):
        out = []
        for tok in clean_text(text).split():
            if len(tok) < self.min_token_len:
                continue
            if self.remove_stop and tok in STOP_WORDS:
                continue
            out.append(normalize_token(tok, self.normalize))
        return " ".join(out)

    def transform(self, X):
        return [self._one(t) for t in X]


PREP = {  # name -> TextPreprocessor kwargs (shared by the experiments and the system)
    "raw (lowercase+tokenize)": dict(remove_stop=False, normalize="none"),
    "stop-words removed": dict(remove_stop=True, normalize="none"),
    "stop + stemming": dict(remove_stop=True, normalize="stem"),
    "stop + lemmatizing": dict(remove_stop=True, normalize="lemma"),
}
