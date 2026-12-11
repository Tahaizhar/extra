# Topic classifier that knows when it is unsure

[![Open in GitHub Codespaces](https://github.com/codespaces/badge.svg)](https://codespaces.new/Tahaizhar/extra?quickstart=1)

A supervised multi-class text classifier for assigning a topic to news, academic and social-media
text. The baseline is a standard pipeline (stop words, stemming/lemmatizing, TF-IDF, Naive Bayes /
SVM / logistic regression). On top of it sit four features that a plain classifier does not have:

| Feature | What it does |
|---|---|
| **Abstention with calibrated confidence** | Says `UNCERTAIN` instead of guessing. Probabilities are calibrated, thresholds come from out-of-fold predictions on training data and target a chosen accuracy. |
| **Register-aware thresholds** | Detects the text type (news / academic / social) and applies a stricter or looser confidence cut-off to each. |
| **Explanations** | Lists the words that drove the predicted topic, mapped back from stems to the original words. Checked with a deletion test. |
| **Noise robustness** | Optional character n-gram features that hold up when text has typos. |

It also includes an active-learning experiment (how few labels are needed). On the demo data it
did **not** beat random sampling; see `REPORT.md`.

## Literature

Background: Jurafsky & Martin (2013) for the NLP pipeline and evaluation; Schröder et al. (2021)
(Small-Text) for active learning; Schulman & Barbosa (2018) for genre classification. See section 8 of
`REPORT.md` for how each connects to this code and what was not tested.

## Files

| File | Purpose |
|---|---|
| `preprocess.py` | cleaning, stop-word removal, stemming / lemmatizing |
| `data.py` | loaders: `20newsgroups`, your own `csv`, synthetic `demo` |
| `run_experiments.py` | baseline: ablation, model comparison, learning curve, cross-register, final test score |
| `features.py` | `TopicClassifier` (calibration, abstention, explanations) and `RegisterDetector` |
| `run_unique.py` | experiments for the unique features; saves the deployable `results/system.joblib` |
| `classify.py` | classify new text with topic, confidence, text type and evidence words |
| `REPORT.md` | method, all results, limitations |
| `results/` | metrics, figures and the trained models |

## Quick start

```bash
pip install -r requirements.txt

# 1. baseline experiments and unique-feature experiments on the offline demo corpus (~2 min)
python run_experiments.py --dataset demo
python run_unique.py --dataset demo

# 2. real benchmark (downloads 20 Newsgroups once; official train/test split)
python run_experiments.py --dataset 20newsgroups --sizes 100 500 2000 5000 --out results_20ng
python run_unique.py --dataset 20newsgroups --pool 3000 --out results_20ng

# 3. your own data: CSV with a text column, a label column and optionally a register column
python run_unique.py --dataset csv --csv docs.csv --text-col text --label-col topic --register-col genre

# classify
python classify.py "The striker scored twice in the playoff"
python classify.py --model results_20ng/system.joblib --file docs.txt
python classify.py --json --no-abstain "text ..."
```

Example output:

```
> the senator said the market will plunge if the vaccine trial fails
  topic: UNCERTAIN (best guess: health)   confidence 0.66 (needs >= 0.86 for this text type)
  text type: social
  alternatives: health 0.66, finance 0.25, politics 0.07
  because of: vaccine (0.49), trial (0.40)
```

## Protocol

1. Model and preprocessing choices use 5-fold CV on the **train** split only.
2. Abstention thresholds are chosen from out-of-fold predictions on the train split.
3. Everything is scored on the held-out test split, which is never used for any choice.
4. The 20 Newsgroups and CSV paths are written but were **not run** in the environment this was built
   in (no internet). All numbers in `REPORT.md` come from the synthetic demo corpus.

## Publishing to GitHub / GitLab

```bash
git init && git add . && git commit -m "Topic classifier with abstention, explanations and register awareness"
git branch -M main
git remote add origin <your-repo-url>
git push -u origin main
```


## Run it in the browser

Click **Open in GitHub Codespaces** at the top. When it has loaded, run in the terminal:

```bash
python run_experiments.py
```
