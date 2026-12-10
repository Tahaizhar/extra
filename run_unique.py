"""Evaluate the unique features and save the deployable system.

  python run_unique.py --dataset demo
  python run_unique.py --dataset 20newsgroups --pool 3000 --out results_20ng_unique

Experiments (all scored on the untouched test split)
  A  abstention + calibration : accuracy vs coverage, ECE, global vs per-register thresholds
  B  explanation faithfulness  : delete the top-k evidence words vs k random words
  C  register detection        : accuracy of news / academic / social recognition
  D  active learning           : labels needed with uncertainty sampling vs random
  E  typo robustness           : word features vs word + character n-grams
"""
import argparse
import json
import os
import random
import re

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from data import load_dataset
from features import TopicClassifier, ece
from preprocess import PREP, STOP_WORDS, TextPreprocessor, clean_text

PALETTE = ["#2a6f97", "#c8553d", "#6a994e", "#7b6d8d"]


def style(ax, title, xl, yl):
    ax.set_title(title, fontsize=11, loc="left"), ax.set_xlabel(xl), ax.set_ylabel(yl)
    ax.grid(alpha=.25), ax.spines[["top", "right"]].set_visible(False)


# ---------------------------------------------------------------- A -----------
def exp_abstention(clf, te, out):
    pred, conf, regs, thr, ab_reg, P = clf.decide(te.text, per_register=True)
    ab_glob = conf < clf.threshold_
    y = te.label.values
    correct = pred == y
    res = {"target_accuracy": clf.target_acc, "baseline_accuracy": float(correct.mean()),
           "global_threshold": clf.threshold_, "register_thresholds": clf.reg_thresholds_}

    def summ(ab):
        acc = ~ab
        return {"coverage": float(acc.mean()),
                "selective_accuracy": float(correct[acc].mean()) if acc.any() else None}

    res["global"], res["per_register_thresholds"] = summ(ab_glob), summ(ab_reg)
    if clf.register_ is not None:
        res["by_register"] = {}
        for r in sorted(te.register.unique()):
            m = (te.register == r).values
            row = {"baseline_accuracy": float(correct[m].mean())}
            for name, ab in (("global", ab_glob), ("per_register", ab_reg)):
                a = m & ~ab
                row[name] = {"coverage": float(a.sum() / m.sum()),
                             "selective_accuracy": float(correct[a].mean()) if a.any() else None}
            res["by_register"][r] = row

    # calibration vs. raw SVM margins pushed through a softmax
    raw = Pipeline([("prep", TextPreprocessor(**PREP[clf.prep])),
                    ("tfidf", TfidfVectorizer(token_pattern=r"\S+", lowercase=False,
                                              ngram_range=(1, 2), min_df=2, sublinear_tf=True)),
                    ("svm", LinearSVC(C=1.0))])
    return res, (pred, conf, correct, raw, P)


def plot_abstention(te, conf, correct, out, regs=None):
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    order = np.argsort(-conf)
    cov = np.arange(1, len(conf) + 1) / len(conf)
    acc = np.cumsum(correct[order]) / np.arange(1, len(conf) + 1)
    ax[0].plot(cov, acc, color=PALETTE[0], lw=2, label="all")
    if regs is not None:
        for c, r in zip(PALETTE[1:], sorted(set(regs))):
            m = np.asarray(regs) == r
            o = np.argsort(-conf[m])
            ax[0].plot(np.arange(1, m.sum() + 1) / m.sum(),
                       np.cumsum(correct[m][o]) / np.arange(1, m.sum() + 1), color=c, lw=1.5, label=r)
    ax[0].legend(frameon=False)
    ax[0].set_ylim(.75, 1.01)
    style(ax[0], "Answer fewer documents, be more right", "coverage (share answered)", "accuracy of answered")
    edges = np.linspace(0, 1, 11)
    mids, accs = [], []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.sum() >= 10:
            mids.append(conf[m].mean()), accs.append(correct[m].mean())
    ax[1].plot([0, 1], [0, 1], color="#999", ls="--"), ax[1].plot(mids, accs, "o-", color=PALETTE[0])
    style(ax[1], "Reliability of the confidence score", "stated confidence", "observed accuracy")
    fig.tight_layout(), fig.savefig(f"{out}/abstention.png", dpi=150), plt.close(fig)


# ---------------------------------------------------------------- B -----------
def exp_explain(clf, te, n=300, k=3, seed=0):
    rng = random.Random(seed)
    sample = te.sample(min(n, len(te)), random_state=seed)
    P0 = clf.predict_proba(sample.text)
    p0 = P0.max(1)
    ev_txt, rnd_txt, nrem = [], [], []
    for text, c in zip(sample.text, P0.argmax(1)):
        ev_words = {w for term, _ in clf.explain(text, int(c), top_k=k) for w in term.split()}
        toks = text.split()
        keep = [t for t in toks if clean_text(t).strip() not in ev_words]
        removed = len(toks) - len(keep)
        cand = [i for i, t in enumerate(toks)
                if clean_text(t).strip() and clean_text(t).strip() not in STOP_WORDS]
        drop = set(rng.sample(cand, min(removed, len(cand))))
        ev_txt.append(" ".join(keep))
        rnd_txt.append(" ".join(t for i, t in enumerate(toks) if i not in drop))
        nrem.append(removed)
    out = {"n_docs": len(sample), "top_k": k, "mean_words_removed": float(np.mean(nrem))}
    for name, txt in (("evidence_removed", ev_txt), ("random_removed", rnd_txt)):
        P1 = clf.predict_proba(txt)
        idx = P0.argmax(1)
        out[name] = {"mean_confidence_drop": float(np.mean(p0 - P1[np.arange(len(idx)), idx])),
                     "prediction_flip_rate": float(np.mean(P1.argmax(1) != idx))}
    return out


# ---------------------------------------------------------------- C -----------
def exp_register(clf, te):
    if clf.register_ is None:
        return None
    pred = clf.register_.predict(te.text)
    return {"accuracy": float(np.mean(pred == te.register.values)),
            "confusion": pd.crosstab(te.register.values, pred).to_dict()}


# ---------------------------------------------------------------- D -----------
def exp_active(tr, te, seeds=5, start=20, step=20, max_labels=400, pool_cap=3000):
    prep = TextPreprocessor(**PREP["stop + stemming"])
    pool = tr if len(tr) <= pool_cap else tr.sample(pool_cap, random_state=0)
    ptxt, ttxt = prep.transform(pool.text), prep.transform(te.text)
    vec = TfidfVectorizer(token_pattern=r"\S+", lowercase=False, ngram_range=(1, 2),
                          min_df=2, sublinear_tf=True).fit(ptxt)  # unlabeled pool text only
    Xp, Xt, yp, yt = vec.transform(ptxt), vec.transform(ttxt), pool.label.values, te.label.values
    curves = {}
    for strat in ("random", "least_confidence", "margin"):
        runs = []
        for seed in range(seeds):
            rng = np.random.RandomState(seed)
            lab = list(rng.choice(len(yp), start, replace=False))
            curve = []
            while True:
                m = LogisticRegression(C=10, max_iter=500).fit(Xp[lab], yp[lab])
                curve.append((len(lab), accuracy_score(yt, m.predict(Xt))))
                if len(lab) >= max_labels:
                    break
                unl = np.setdiff1d(np.arange(len(yp)), lab)
                if strat == "random":
                    pick = rng.choice(unl, step, replace=False)
                else:
                    Pu = m.predict_proba(Xp[unl])
                    if strat == "least_confidence":
                        score = Pu.max(1)
                    else:
                        s = np.sort(Pu, axis=1)
                        score = s[:, -1] - s[:, -2]
                    pick = unl[np.argsort(score)[:step]]
                lab += list(pick)
            runs.append(curve)
        arr = np.array(runs)  # seeds x steps x 2
        curves[strat] = pd.DataFrame({"labels": arr[0, :, 0].astype(int),
                                      "accuracy": arr[:, :, 1].mean(0),
                                      "std": arr[:, :, 1].std(0)})
    return curves


# ---------------------------------------------------------------- E -----------
def add_typos(text, rate, rng):
    def f(mo):
        w = mo.group(0)
        if rng.random() >= rate:
            return w
        i = rng.randint(1, len(w) - 2)
        return w[:i] + w[i + 1] + w[i] + w[i + 2:] if rng.random() < .5 else w[:i] + w[i + 1:]
    return re.sub(r"[A-Za-z]{4,}", f, text)


def exp_typos(tr, te, rates=(0, .1, .2, .3, .4), seed=0):
    rows = []
    for char in (False, True):
        c = TopicClassifier(char_ngrams=char, seed=seed)
        # no OOF thresholds needed here: fit only the calibrated pipeline
        c.pipe_ = c._make().fit(tr.text.tolist(), tr.label.values)
        for r in rates:
            rng = random.Random(seed)
            noisy = [add_typos(t, r, rng) for t in te.text]
            rows.append({"features": "word + char n-grams" if char else "word only",
                         "typo_rate": r,
                         "accuracy": accuracy_score(te.label.values, c.pipe_.predict(noisy))})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- main --------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="demo", choices=["demo", "20newsgroups", "csv"])
    ap.add_argument("--csv"), ap.add_argument("--text-col", default="text")
    ap.add_argument("--label-col", default="label"), ap.add_argument("--register-col")
    ap.add_argument("--per-cell", type=int, default=400)
    ap.add_argument("--target-acc", type=float, default=0.97)
    ap.add_argument("--pool", type=int, default=3000, help="max docs in the active-learning pool")
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--out", default="results")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    df = load_dataset(a.dataset, a.csv, a.text_col, a.label_col, a.register_col, a.per_cell, seed=a.seed)
    tr, te = df[df.split == "train"].reset_index(drop=True), df[df.split == "test"].reset_index(drop=True)
    print(f"[data] {a.dataset}: train={len(tr)} test={len(te)}")
    summary = {"dataset": a.dataset, "n_train": len(tr), "n_test": len(te)}

    clf = TopicClassifier(target_acc=a.target_acc, seed=a.seed).fit(tr.text, tr.label, tr.register)
    summary["oof_accuracy_train"] = clf.oof_accuracy_

    # A
    res, (pred, conf, correct, raw, P) = exp_abstention(clf, te, a.out)
    raw.fit(tr.text.tolist(), tr.label.values)
    d = raw.decision_function(te.text)
    e = np.exp(d - d.max(1, keepdims=True))
    Ps = e / e.sum(1, keepdims=True)
    res["ece_calibrated"] = ece(conf, correct)
    res["ece_raw_svm_softmax"] = ece(Ps.max(1), raw.classes_[Ps.argmax(1)] == te.label.values)
    summary["A_abstention"] = res
    regs_true = te.register.values if te.register.nunique() > 1 else None
    plot_abstention(te, conf, correct, a.out, regs_true)
    print("[A]", json.dumps({k: v for k, v in res.items() if k != "by_register"}, default=float))
    for r, row in res.get("by_register", {}).items():
        print("   ", r, json.dumps(row, default=float))

    # B
    summary["B_explanations"] = exp_explain(clf, te)
    print("[B]", summary["B_explanations"])
    # C
    summary["C_register_detection"] = exp_register(clf, te)
    print("[C]", summary["C_register_detection"])
    # D
    curves = exp_active(tr, te, seeds=a.seeds, pool_cap=a.pool)
    fig, ax = plt.subplots(figsize=(6.5, 4))
    ad = {}
    for c, (name, g) in zip(PALETTE, curves.items()):
        ax.plot(g.labels, g.accuracy, color=c, lw=2, label=name.replace("_", " "))
        ax.fill_between(g.labels, g.accuracy - g["std"], g.accuracy + g["std"], color=c, alpha=.12)
        g.to_csv(f"{a.out}/active_{name}.csv", index=False)
        ad[name] = {int(n): float(v) for n, v in zip(g.labels, g.accuracy) if n in (20, 60, 100, 200, 400)}
    ax.legend(frameon=False)
    style(ax, "Active learning: accuracy vs labelled documents", "labelled documents", "test accuracy")
    fig.tight_layout(), fig.savefig(f"{a.out}/active_learning.png", dpi=150), plt.close(fig)
    summary["D_active_learning"] = ad
    print("[D]", ad)
    # E
    ty = exp_typos(tr, te)
    ty.to_csv(f"{a.out}/typo_robustness.csv", index=False)
    fig, ax = plt.subplots(figsize=(6.5, 4))
    for c, (name, g) in zip(PALETTE, ty.groupby("features", sort=False)):
        ax.plot(g.typo_rate * 100, g.accuracy, "o-", color=c, lw=2, label=name)
    ax.legend(frameon=False)
    style(ax, "Robustness to typos (train clean, test noisy)", "% of words with a typo", "test accuracy")
    fig.tight_layout(), fig.savefig(f"{a.out}/typo_robustness.png", dpi=150), plt.close(fig)
    summary["E_typos"] = ty.to_dict("records")
    print(ty.pivot(index="typo_rate", columns="features", values="accuracy").round(4))

    joblib.dump(clf, f"{a.out}/system.joblib")
    json.dump(summary, open(f"{a.out}/unique_summary.json", "w"), indent=2, default=float)
    print(f"[done] wrote {a.out}/")


if __name__ == "__main__":
    main()
