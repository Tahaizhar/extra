"""The 'unique' parts of the system.

TopicClassifier
  * calibrated probabilities (sigmoid-calibrated linear SVM)
  * abstention: answers "uncertain" instead of guessing when confidence is below a
    threshold. The threshold is chosen from OUT-OF-FOLD predictions on the training
    data so that the answered documents reach a target accuracy.
  * register-aware thresholds: a separate threshold for news / academic / social text,
    using the RegisterDetector to decide which one applies to a new document.
  * explanations: the words (mapped back from stems to the original surface form)
    that contributed most to the predicted topic.
  * optional character n-gram features (robustness to typos / noisy social text).

RegisterDetector
  * guesses the text type (e.g. news / academic / social) from character n-grams and
    a few style features (length, hashtags, URLs, @mentions, punctuation).
"""
import re

import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.preprocessing import FunctionTransformer, MaxAbsScaler
from sklearn.svm import LinearSVC

from preprocess import PREP, TextPreprocessor, clean_text, normalize_token

_URL = re.compile(r"https?://|www\.")


# ----------------------------------------------------------------------------
# helpers
# ----------------------------------------------------------------------------
def style_features(texts):
    rows = []
    for t in texts:
        words = t.split()
        nw = max(len(words), 1)
        letters = [c for c in t if c.isalpha()]
        rows.append([
            np.log1p(len(t)), np.log1p(nw), t.count("#"), t.count("@"),
            len(_URL.findall(t)), t.count("!") + t.count("?"),
            sum(c.isupper() for c in letters) / max(len(letters), 1),
            sum(len(w) for w in words) / nw,
            len(re.findall(r"[.!?]+", t)),
        ])
    return np.asarray(rows, dtype=float)


def pick_threshold(conf, correct, target, min_n=20):
    """Lowest confidence cut-off whose accepted set still reaches `target` accuracy.

    Chooses the largest accepted set (highest coverage) with accuracy >= target and at
    least `min_n` documents. If none qualifies, returns 1.01, i.e. always abstain.
    """
    order = np.argsort(-conf)
    c = conf[order]
    cum_acc = np.cumsum(correct[order]) / np.arange(1, len(c) + 1)
    ok = np.where((cum_acc >= target) & (np.arange(1, len(c) + 1) >= min_n))[0]
    if len(ok) == 0:
        return 1.01
    return float(c[ok[-1]])


def ece(conf, correct, bins=10):
    """Expected calibration error (lower = confidence matches accuracy)."""
    edges = np.linspace(0, 1, bins + 1)
    total = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            total += m.mean() * abs(correct[m].mean() - conf[m].mean())
    return float(total)


# ----------------------------------------------------------------------------
# register detector
# ----------------------------------------------------------------------------
class RegisterDetector:
    def __init__(self):
        self.pipe = Pipeline([
            ("f", FeatureUnion([
                ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), lowercase=False,
                                         sublinear_tf=True, min_df=2)),
                ("style", Pipeline([("fn", FunctionTransformer(style_features)),
                                    ("sc", MaxAbsScaler())])),
            ])),
            ("clf", LogisticRegression(C=10.0, max_iter=1000)),
        ])

    def fit(self, texts, registers):
        self.pipe.fit(list(texts), np.asarray(registers))
        return self

    def predict(self, texts):
        return self.pipe.predict(list(texts))


# ----------------------------------------------------------------------------
# topic classifier
# ----------------------------------------------------------------------------
class TopicClassifier:
    def __init__(self, prep="stop + stemming", char_ngrams=False, target_acc=0.97, seed=0):
        self.prep = prep
        self.char_ngrams = char_ngrams
        self.target_acc = target_acc
        self.seed = seed

    def _make(self):
        parts = [("word", TfidfVectorizer(token_pattern=r"\S+", lowercase=False,
                                          ngram_range=(1, 2), min_df=2, sublinear_tf=True))]
        if self.char_ngrams:
            parts.append(("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5),
                                                  lowercase=False, min_df=2, sublinear_tf=True)))
        return Pipeline([
            ("prep", TextPreprocessor(**PREP[self.prep])),
            ("feats", FeatureUnion(parts)),
            ("clf", CalibratedClassifierCV(LinearSVC(C=1.0), cv=5, method="sigmoid")),
        ])

    # -- training ---------------------------------------------------------------
    def fit(self, texts, labels, registers=None):
        texts, y = list(texts), np.asarray(labels)
        self.pipe_ = self._make().fit(texts, y)
        self.classes_ = self.pipe_.classes_
        # out-of-fold probabilities -> honest thresholds
        skf = StratifiedKFold(5, shuffle=True, random_state=self.seed)
        P = cross_val_predict(self._make(), texts, y, cv=skf, method="predict_proba", n_jobs=-1)
        conf, correct = P.max(1), self.classes_[P.argmax(1)] == y
        self.oof_accuracy_ = float(correct.mean())
        self.threshold_ = pick_threshold(conf, correct, self.target_acc)
        self.reg_thresholds_, self.register_ = {}, None
        if registers is not None and len(set(registers)) > 1:
            reg = np.asarray(registers)
            self.register_ = RegisterDetector().fit(texts, reg)
            for r in np.unique(reg):
                m = reg == r
                self.reg_thresholds_[str(r)] = pick_threshold(conf[m], correct[m], self.target_acc)
        self.feature_names_ = self.pipe_.named_steps["feats"].get_feature_names_out()
        self.coef_ = np.mean([c.estimator.coef_ for c in
                              self.pipe_.named_steps["clf"].calibrated_classifiers_], axis=0)
        return self

    # -- prediction ---------------------------------------------------------------
    def predict_proba(self, texts):
        return self.pipe_.predict_proba(list(texts))

    def decide(self, texts, per_register=True):
        """Returns pred, conf, registers, thresholds, abstain mask, probability matrix."""
        texts = list(texts)
        P = self.predict_proba(texts)
        conf, pred = P.max(1), self.classes_[P.argmax(1)]
        if self.register_ is not None:
            regs = self.register_.predict(texts)
        else:
            regs = np.array([None] * len(texts), dtype=object)
        thr = np.array([self.reg_thresholds_.get(str(r), self.threshold_) if per_register
                        else self.threshold_ for r in regs], dtype=float)
        return pred, conf, regs, thr, conf < thr, P

    # -- explanations -------------------------------------------------------------
    def _surface(self, term, text):
        mode = self.pipe_.named_steps["prep"].normalize
        m = {}
        for tok in clean_text(text).split():
            m.setdefault(normalize_token(tok, mode), tok)
        return " ".join(m.get(p, p) for p in term.split())

    def explain(self, text, cls=None, top_k=5):
        """Top word features pushing `text` toward class index `cls` (default: predicted)."""
        if cls is None:
            cls = int(self.predict_proba([text]).argmax())
        x = self.pipe_.named_steps["feats"].transform(
            self.pipe_.named_steps["prep"].transform([text])).toarray().ravel()
        contrib = x * self.coef_[cls]
        out = []
        for i in np.argsort(-contrib)[: top_k * 4]:
            if contrib[i] <= 0:
                break
            name = self.feature_names_[i]
            if name.startswith("word__"):
                out.append((self._surface(name[6:], text), float(contrib[i])))
            if len(out) == top_k:
                break
        return out

    def classify(self, text, top_k=3, n_evidence=5):
        pred, conf, regs, thr, ab, P = self.decide([text])
        order = np.argsort(-P[0])[:top_k]
        return dict(
            topic=None if ab[0] else str(pred[0]), best_guess=str(pred[0]),
            confidence=float(conf[0]), abstained=bool(ab[0]),
            register=None if regs[0] is None else str(regs[0]), threshold=float(thr[0]),
            alternatives=[(str(self.classes_[i]), float(P[0, i])) for i in order],
            evidence=self.explain(text, int(P[0].argmax()), n_evidence))
