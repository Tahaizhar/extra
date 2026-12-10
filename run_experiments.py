"""Train, compare and evaluate topic classifiers; write metrics, tables and figures.

Examples
  python run_experiments.py --dataset demo
  python run_experiments.py --dataset 20newsgroups --sizes 100 500 2000 5000
  python run_experiments.py --dataset csv --csv docs.csv --text-col text --label-col topic --register-col genre

Protocol
  1. Preprocessing ablation and model comparison use stratified 5-fold CV on the
     TRAIN split only (the test set is never used to choose anything).
  2. Learning curve: train on progressively larger stratified subsets of the
     train split, always scoring on the same untouched test split.
  3. Cross-register generalisation (only if the data has several registers).
  4. The CV-best model is refit on the full train split and scored once on test.
"""
import argparse
import json
import os
import time

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score, classification_report,
                             confusion_matrix, f1_score)
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split
from sklearn.naive_bayes import ComplementNB, MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

import preprocess
from data import load_dataset
from preprocess import PREP, TextPreprocessor

MODELS = {
    "MultinomialNB": lambda: MultinomialNB(alpha=0.1),
    "ComplementNB": lambda: ComplementNB(alpha=0.3),
    "LinearSVC": lambda: LinearSVC(C=1.0),
    "LogisticRegression": lambda: LogisticRegression(C=10.0, max_iter=1000),
}


def build(model="LinearSVC", prep="stop + stemming", ngram=(1, 2), min_df=2):
    return Pipeline([
        ("prep", TextPreprocessor(**PREP[prep])),
        ("tfidf", TfidfVectorizer(token_pattern=r"\S+", lowercase=False, ngram_range=ngram,
                                  min_df=min_df, sublinear_tf=True)),
        ("clf", MODELS[model]()),
    ])


def scores(y, p):
    return dict(accuracy=accuracy_score(y, p), macro_f1=f1_score(y, p, average="macro"))


def cv_scores(model, prep, X, y, seed, folds=5):
    skf = StratifiedKFold(folds, shuffle=True, random_state=seed)
    t = time.time()
    p = cross_val_predict(build(model, prep), X, y, cv=skf, n_jobs=-1)
    return {**scores(y, p), "seconds": time.time() - t}


def md_table(df, floatfmt="{:.4f}"):
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for _, r in df.iterrows():
        cells = [floatfmt.format(v) if isinstance(v, (float, np.floating)) else str(v)
                 for v in r.values]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="demo", choices=["demo", "20newsgroups", "csv"])
    ap.add_argument("--csv"), ap.add_argument("--text-col", default="text")
    ap.add_argument("--label-col", default="label"), ap.add_argument("--register-col")
    ap.add_argument("--per-cell", type=int, default=400, help="demo: docs per topic x register")
    ap.add_argument("--sizes", type=int, nargs="+", default=[50, 150, 500, 1500, 4500])
    ap.add_argument("--repeats", type=int, default=3, help="random subsets per learning-curve size")
    ap.add_argument("--ablation-size", type=int, default=3000,
                    help="max train docs used for the CV experiments (keeps them fast)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="results")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    df = load_dataset(a.dataset, a.csv, a.text_col, a.label_col, a.register_col,
                      a.per_cell, seed=a.seed)
    tr, te = df[df.split == "train"].reset_index(drop=True), df[df.split == "test"].reset_index(drop=True)
    labels = sorted(df.label.unique())
    out = {"dataset": a.dataset, "n_train": len(tr), "n_test": len(te), "n_classes": len(labels),
           "stemmer": "nltk Porter" if preprocess.HAVE_NLTK else "built-in light stemmer",
           "lemmatizer": "nltk WordNet" if preprocess.HAVE_WORDNET else "built-in heuristic lemmatizer"}
    print(f"[data] {a.dataset}: train={len(tr)} test={len(te)} classes={len(labels)}")
    print("[data] train class counts:", tr.label.value_counts().to_dict())
    if a.dataset == "demo":
        print("[warn] demo = synthetic corpus; scores are pipeline checks, not benchmark results.")

    # sub-sample of train used for the (CV) selection experiments
    sel = tr if len(tr) <= a.ablation_size else tr.sample(a.ablation_size, random_state=a.seed)
    Xs, ys = sel.text.tolist(), sel.label.tolist()
    out["selection_n"] = len(sel)

    # 1. preprocessing ablation --------------------------------------------------
    rows = []
    for prep in PREP:
        r = cv_scores("LinearSVC", prep, Xs, ys, a.seed)
        rows.append({"preprocessing": prep, **r})
        print(f"[ablation] {prep:28s} acc={r['accuracy']:.4f} f1={r['macro_f1']:.4f}")
    abl = pd.DataFrame(rows)
    best_prep = abl.sort_values(["macro_f1", "accuracy"], ascending=False).iloc[0].preprocessing
    out["best_prep"] = best_prep

    # 2. model comparison ----------------------------------------------------------
    rows = []
    for m in MODELS:
        r = cv_scores(m, best_prep, Xs, ys, a.seed)
        rows.append({"model": m, **r})
        print(f"[models]   {m:28s} acc={r['accuracy']:.4f} f1={r['macro_f1']:.4f} {r['seconds']:.1f}s")
    mc = pd.DataFrame(rows)
    best_model = mc.sort_values(["macro_f1", "accuracy"], ascending=False).iloc[0].model
    out["best_model"] = best_model

    # 3. learning curve (test split fixed) -----------------------------------------
    sizes = sorted({min(s, len(tr)) for s in a.sizes} | ({len(tr)} if len(tr) > max(a.sizes) else set()))
    rows = []
    for m in MODELS:
        for n in sizes:
            accs, f1s, secs = [], [], []
            reps = 1 if n == len(tr) else a.repeats
            for k in range(reps):
                if n == len(tr):
                    sub = tr
                else:
                    sub, _ = train_test_split(tr, train_size=n, random_state=a.seed + k,
                                              stratify=tr.label)
                t = time.time()
                pipe = build(m, best_prep).fit(sub.text, sub.label)
                secs.append(time.time() - t)
                s = scores(te.label, pipe.predict(te.text))
                accs.append(s["accuracy"]), f1s.append(s["macro_f1"])
            rows.append({"model": m, "train_docs": n, "accuracy": np.mean(accs),
                         "acc_std": np.std(accs), "macro_f1": np.mean(f1s),
                         "fit_seconds": np.mean(secs)})
            print(f"[curve]    {m:20s} n={n:6d} acc={np.mean(accs):.4f} f1={np.mean(f1s):.4f}")
    lc = pd.DataFrame(rows)
    fig, ax = plt.subplots(figsize=(6.5, 4))
    for m, g in lc.groupby("model", sort=False):
        ax.errorbar(g.train_docs, g.accuracy, yerr=g.acc_std, marker="o", capsize=2, label=m)
    ax.set_xscale("log"), ax.set_xlabel("training documents"), ax.set_ylabel("test accuracy")
    ax.set_title(f"Learning curve ({a.dataset})"), ax.grid(alpha=.3), ax.legend()
    fig.tight_layout(), fig.savefig(f"{a.out}/learning_curve.png", dpi=150), plt.close(fig)

    # 4. cross-register generalisation ------------------------------------------------
    regs = sorted(df.register.unique())
    xr = None
    if len(regs) > 1:
        rows = []
        n_each = min((tr.register == r).sum() for r in regs)
        for train_reg in regs + ["all (mixed)"]:
            if train_reg == "all (mixed)":
                sub = tr.sample(n_each, random_state=a.seed)
            else:
                sub = tr[tr.register == train_reg].sample(n_each, random_state=a.seed)
            pipe = build(best_model, best_prep).fit(sub.text, sub.label)
            for test_reg in regs:
                t = te[te.register == test_reg]
                rows.append({"train_on": train_reg, "test_on": test_reg,
                             **scores(t.label, pipe.predict(t.text))})
        xr = pd.DataFrame(rows)
        print(xr.pivot(index="train_on", columns="test_on", values="accuracy").round(4))

    # 5. final model on the untouched test split ------------------------------------
    t = time.time()
    final = build(best_model, best_prep).fit(tr.text, tr.label)
    fit_s = time.time() - t
    pred = final.predict(te.text)
    final_scores = scores(te.label, pred)
    out["final"] = {"model": best_model, "preprocessing": best_prep, **final_scores,
                    "fit_seconds": fit_s}
    print(f"[test] {best_model} / {best_prep}: acc={final_scores['accuracy']:.4f} "
          f"macro-F1={final_scores['macro_f1']:.4f}")
    rep = classification_report(te.label, pred, digits=4)
    open(f"{a.out}/classification_report.txt", "w").write(rep)
    fig, ax = plt.subplots(figsize=(max(5, .5 * len(labels) + 3),) * 2)
    ConfusionMatrixDisplay(confusion_matrix(te.label, pred, labels=labels),
                           display_labels=labels).plot(ax=ax, xticks_rotation=75, colorbar=False)
    fig.tight_layout(), fig.savefig(f"{a.out}/confusion_matrix.png", dpi=150), plt.close(fig)
    if len(regs) > 1:
        out["final_by_register"] = {r: scores(te[te.register == r].label,
                                              pred[(te.register == r).values]) for r in regs}

    joblib.dump({"pipeline": final, "labels": labels, "meta": out}, f"{a.out}/model.joblib")

    # write everything ---------------------------------------------------------------
    for name, d in [("ablation", abl), ("model_comparison", mc), ("learning_curve", lc)]:
        d.to_csv(f"{a.out}/{name}.csv", index=False)
    if xr is not None:
        xr.to_csv(f"{a.out}/cross_register.csv", index=False)
    json.dump(out, open(f"{a.out}/summary.json", "w"), indent=2, default=float)
    with open(f"{a.out}/tables.md", "w") as f:
        f.write("### Preprocessing ablation (5-fold CV, LinearSVC)\n\n" + md_table(abl) + "\n\n")
        f.write("### Model comparison (5-fold CV, preprocessing = %s)\n\n" % best_prep + md_table(mc) + "\n\n")
        f.write("### Learning curve (fixed test split)\n\n" + md_table(lc) + "\n\n")
        if xr is not None:
            f.write("### Cross-register accuracy (rows = train register)\n\n"
                    + md_table(xr.pivot(index="train_on", columns="test_on",
                                        values="accuracy").reset_index()) + "\n\n")
        f.write("### Classification report (test)\n\n```\n" + rep + "```\n")
    print(f"[done] wrote {a.out}/")


if __name__ == "__main__":
    main()
