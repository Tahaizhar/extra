# Report: A Topic Classifier That Knows When It Is Unsure

Text classification for topic modeling, with abstention, register awareness, explanations and
noise robustness.

## 1. Summary

I built a supervised multi-class topic classifier covering the full pipeline: annotated data,
preprocessing (stop words, stemming/lemmatizing), TF-IDF encoding, Naive Bayes / SVM / logistic
regression, evaluation on a held-out test set, and a CLI for classifying new documents. Beyond that
baseline, the system has four features, each evaluated on its own:

1. **Abstention with calibrated confidence.** The system returns "uncertain" rather than a wrong
   topic. Its confidence score is far better calibrated than raw SVM scores (ECE 0.031 vs 0.269).
2. **Register-aware thresholds.** Social-media posts are harder than news or academic text, so they get
   a stricter cut-off. This raised accuracy on answered social posts from 88.7% to 96.8%, at the cost
   of answering about half of them.
3. **Explanations.** The system lists the words behind each prediction. Deleting those words lowers
   confidence about five times more than deleting the same number of random words.
4. **Noise robustness.** Adding character n-grams roughly halved the accuracy lost to typos
   (at a 40% typo rate, 4.5 points lost with word features only vs 2.1 with character n-grams).

An **active-learning** experiment was a negative result: uncertainty sampling did not reliably beat
random sampling.

**Read this first: all numbers come from a synthetic corpus**, not from 20 Newsgroups or Reuters
(see section 2). They show that the system works and how the parts behave. They are not benchmark
results, and the exact values will differ on real text.

## 2. Data

The environment this was built in had no internet access, so public datasets could not be
downloaded. To exercise every stage I generated a **synthetic corpus** (`data.py`):

- 5 topics: sports, politics, technology, health, finance.
- 3 registers: news, academic abstract, social post.
- 400 documents per topic/register pair, 6,000 in total; stratified 75/25 split (4,500 train, 1,500 test).
- Documents are built from templates. A share of words (15% news, 20% academic, 35% social) is
  drawn from a different topic, so classes overlap and social text is intentionally the hardest.

What this means for the results:

- The ~94% accuracy ceiling and the weak social score come from the noise I injected, not from real language.
- The register detector can lean on text length (social posts are short in the generator), see section 5.
- Loaders for 20 Newsgroups and for your own CSV are written (`--dataset 20newsgroups`, `--dataset csv`)
  but **were not run here**. They are the first thing to run on your machine.

## 3. System

| Stage | Implementation |
|---|---|
| Cleaning | lower-case; strip URLs, e-mails, @mentions, digits, punctuation; hashtags keep their word |
| Stop words / normalising | scikit-learn English stop-word list; Porter stemmer and WordNet lemmatizer if nltk is installed, otherwise built-in light versions (**this run used the built-ins**; the heuristic lemmatizer is much weaker than WordNet) |
| Encoding | TF-IDF, unigrams + bigrams, `min_df=2`, sublinear term frequency |
| Models compared | Multinomial NB, Complement NB, linear SVM, logistic regression |
| Final system | sigmoid-calibrated linear SVM (5-fold), abstention thresholds from out-of-fold predictions, register detector, explanation module |
| Evaluation | accuracy and macro-F1 on a test split that is never used for any choice |

## 4. Baseline results

### 4.1 Preprocessing ablation (5-fold CV, 3,000 train docs, linear SVM)

| Preprocessing | Accuracy | Macro-F1 |
|---|---|---|
| raw (lowercase + tokenize) | 0.9353 | 0.9354 |
| stop words removed | 0.9403 | 0.9403 |
| stop + stemming | 0.9420 | 0.9420 |
| stop + lemmatizing | 0.9417 | 0.9417 |

The spread is about half a point, within fold-to-fold noise, so I do not claim stemming helps.

### 4.2 Model comparison (same CV, stop + stemming)

| Model | Accuracy | Macro-F1 |
|---|---|---|
| Multinomial NB | 0.9280 | 0.9280 |
| Complement NB | 0.9337 | 0.9337 |
| Linear SVM | 0.9420 | 0.9420 |
| Logistic regression | 0.9427 | 0.9427 |

### 4.3 Learning curve (test accuracy; mean of 3 random subsets, 1 run at full size)

| Train docs | Multinomial NB | Complement NB | Linear SVM | Logistic regression |
|---|---|---|---|---|
| 50 | 0.7089 | 0.8178 | 0.8173 | 0.7889 |
| 150 | 0.9042 | 0.9280 | 0.9131 | 0.9071 |
| 500 | 0.9273 | 0.9313 | 0.9244 | 0.9267 |
| 1,500 | 0.9236 | 0.9309 | 0.9320 | 0.9353 |
| 4,500 | 0.9293 | 0.9380 | 0.9367 | 0.9373 |

All models are weak at 50 documents (Complement NB and the SVM cope best); gains flatten after
roughly 500. Plot: `results/learning_curve.png`.

### 4.4 Final baseline on the test split

Logistic regression + stop words + stemming, trained on all 4,500 train docs: **accuracy 0.9373,
macro-F1 0.9374** on 1,500 test docs. By register: academic 1.000, news 0.998, social 0.814.

## 5. Unique features

All numbers in this section are on the 1,500-document test split.

### 5.1 Abstention with calibrated confidence

**Idea.** A classifier that always answers is wrong silently. This one outputs `UNCERTAIN` when its
confidence is below a threshold. The threshold is chosen from out-of-fold probabilities on the
training data: the lowest cut-off at which the answered documents still reach a target accuracy
(97% here).

**Calibration.** Raw SVM scores pushed through a softmax are badly overconfident. Sigmoid
calibration fixes that:

| Confidence score | Expected calibration error (lower is better) |
|---|---|
| Softmax of raw SVM margins | 0.269 |
| Calibrated SVM (used) | 0.031 |

**Accuracy versus coverage.** Without abstention the calibrated SVM scores 0.9387.

| Threshold strategy | Coverage (share answered) | Accuracy on answered |
|---|---|---|
| none | 100% | 93.9% |
| one global threshold (0.60) | 94.9% | 96.6% |
| per-register thresholds | 83.2% | 99.4% |

The global threshold narrowly missed the 97% target on test (96.6%); thresholds estimated on
training data do not transfer perfectly. Per-register thresholds overshoot the target overall
because news and academic text are almost perfectly classified here, but see 5.2 for where they matter.

![Coverage vs accuracy and reliability](results/abstention.png)

*Left: accuracy of answered documents as more are answered. The academic line sits under the news
line at 100%. Right: stated confidence against observed accuracy; points near the diagonal mean
the score can be trusted.*

### 5.2 Register-aware thresholds

**Idea.** One cut-off treats all text alike, but a 0.7-confidence social post is less trustworthy than a
0.7-confidence news article. A `RegisterDetector` (character n-grams plus style features such as
length, hashtags, URLs, @mentions) guesses the text type, and each type gets its own threshold.

Learned thresholds: academic 0.43, news 0.70, social 0.86.

| Register | Baseline accuracy | Global threshold: coverage / accuracy | Per-register: coverage / accuracy |
|---|---|---|---|
| academic | 100.0% | 100.0% / 100.0% | 100.0% / 100.0% |
| news | 99.8% | 99.8% / 100.0% | 99.8% / 100.0% |
| social | 81.8% | 84.8% / 88.7% | 49.8% / 96.8% |

On social text the global threshold barely helps (81.8% to 88.7%). The per-register threshold reaches
96.8% but answers only half the posts. That is a trade, not a free gain: it suits cases where a wrong
label costs more than a skipped one.

**Detection accuracy: 100% on the test split.** This is an artifact of the synthetic data: the three
registers come from three distinct template families. It also learned a length shortcut. Short
one-sentence news and academic inputs I typed by hand were labelled "social" (and so got the strict
threshold), while multi-sentence news and academic inputs were recognised correctly. On real text
this detector needs real training data and will not be this accurate.

### 5.3 Explanations

For each prediction the system lists the words with the largest contribution to the predicted topic
(TF-IDF value times the class weight of the linear model), mapped back from stems to the original
words. Example (real output):

```
> the senator said the market will plunge if the vaccine trial fails
  topic: UNCERTAIN (best guess: health)   confidence 0.66
  because of: vaccine (0.49), trial (0.40)
```

**Faithfulness check (deletion test).** On 300 test documents, remove the top-3 evidence words, or the
same number of randomly chosen non-stop-words (about 3.8 words on average), and re-classify:

| Words removed | Mean drop in confidence | Predictions that flip |
|---|---|---|
| top evidence words | 0.212 | 24% |
| random words | 0.040 | 7% |

The evidence words matter about five times more than random ones, so the explanations point at what
the model really uses. This only shows the model relies on them, not that the explanations match
human judgement. The synthetic topics also have strong keywords, which makes this test easier than it
would be on real text.

### 5.4 Robustness to typos

Train on clean text, test on text where a share of words (4+ letters) has a swapped or deleted character.
Single run, one seed.

| Typo rate | Word features only | Word + character n-grams | Gain |
|---|---|---|---|
| 0% | 0.9387 | 0.9393 | +0.1 pts |
| 10% | 0.9300 | 0.9360 | +0.6 pts |
| 20% | 0.9240 | 0.9347 | +1.1 pts |
| 30% | 0.9080 | 0.9233 | +1.5 pts |
| 40% | 0.8933 | 0.9187 | +2.5 pts |

Character n-grams cost nothing on clean text and help more as noise grows, which is relevant for
social media. Plot: `results/typo_robustness.png`.

### 5.5 Active learning (negative result)

**Question.** Can the system reach good accuracy with fewer labelled documents if it picks which
documents to label? Starting from 20 random labels and adding 20 per round from a pool of 3,000
unlabelled training documents, I compared random sampling with least-confidence and margin sampling
(5 seeds, logistic regression).

| Labelled docs | Random | Least confidence | Margin |
|---|---|---|---|
| 20 | 0.444 | 0.444 | 0.444 |
| 60 | 0.736 | 0.566 | 0.753 |
| 100 | 0.834 | 0.751 | 0.848 |
| 200 | 0.902 | 0.881 | 0.892 |
| 400 | 0.925 | 0.912 | 0.911 |

Labels needed to first reach 90% accuracy: random 200, margin 240, least confidence 280.

**Conclusion:** uncertainty sampling gave no reliable benefit. Margin sampling is slightly ahead at 60
to 100 labels, but by about one standard deviation (std at 100 labels: 0.021 random, 0.015 margin);
random is ahead from 200 labels on. A plausible reason, which I did not test, is that this noisy
corpus contains many documents with words from mixed topics, and uncertainty sampling keeps selecting
those, which are the least informative to label. I therefore do not include active learning in the
deployed system. Plot: `results/active_learning.png`.

![Active learning](results/active_learning.png)

## 6. Limitations

- **Synthetic data only.** No result here comes from a real benchmark. Run the 20 Newsgroups and CSV
  paths before drawing conclusions about real-world performance.
- **Register detector** has only seen template-generated registers and uses a length shortcut (5.2).
- **Abstention target missed slightly** on test for the global threshold (96.6% vs 97%).
- **Single seed** for everything except the learning-curve and active-learning averages; no confidence
  intervals on the other tables.
- **Hyperparameters fixed**, not tuned (C, alpha, n-gram range).
- **Built-in stemmer and lemmatizer** were used because nltk was not installed; results with Porter and
  WordNet may differ.
- **Bag-of-words** ignores word order and meaning; fine-tuned transformers are the usual next step for
  short, noisy text.
- **No repository link:** I cannot create or push to GitHub or GitLab from here; the README has the commands.

## 7. Reproducing

```bash
pip install -r requirements.txt
python run_experiments.py --dataset demo    # sections 4.x -> results/tables.md
python run_unique.py --dataset demo         # sections 5.x -> results/unique_summary.json
python classify.py "text to classify"
```

Raw outputs: `results/summary.json`, `results/unique_summary.json`, `results/*.csv`, `results/*.png`.

## 8. Related literature and how it connects to this project

**Jurafsky & Martin (2013), *Speech and Language Processing*, 2nd ed.** This is the general
foundation for the baseline: tokenization, stop-word removal, stemming, a Naive Bayes classifier, and
evaluation with precision, recall and F-measure (macro-F1 in section 4). I used it as background and
cite the book as a whole rather than specific chapters.

**Schröder, Müller, Niekler & Potthast (2021), *Small-Text: Active Learning for Text Classification
in Python*.** Small-Text is a Python library for active learning in text classification. It provides
many ready-made query strategies, lets classifiers, strategies and stopping criteria be combined
freely, and integrates scikit-learn, PyTorch and Hugging Face transformers. Section 5.5 is my small
version of this idea: I wrote two classic uncertainty strategies (least confidence and margin) myself
and compared them with random sampling, using logistic regression on TF-IDF features. I did **not** use
the library (it is not installed here and there is no network access). My negative result therefore
covers one synthetic corpus, one classifier and 5 seeds, and says nothing about how Small-Text's
strategies would do. Next step: rerun the experiment with the library's strategies on real data,
adding more seeds and a stopping criterion.

**Schulman & Barbosa (2018), *Text Genre Classification Using only Parts of Speech*, CSCI 2018.**
From its title, this work classifies the type of a text (its genre) using only part-of-speech
information. I could not retrieve the paper, so I describe none of its methods or results. It relates
to my register detector (section 5.2), which uses character n-grams and style features and, as I found,
picks up a length shortcut on this corpus. My hypothesis, untested: features built from parts of speech
carry no topic words, so a detector built on them could be less tied to topic and length. Testing that
needs a POS tagger (nltk or spaCy, neither installed here) and real multi-genre data. Next step: add
POS n-gram features to `RegisterDetector` and compare it with the current detector on real text.

### References

- Jurafsky, D. & Martin, J. (2013). *Speech and language processing: an introduction to natural
  language processing, computational linguistics, and speech recognition* (2nd ed.). Pearson Prentice Hall.
- Schröder, C., Müller, L., Niekler, A., & Potthast, M. (2021). Small-Text: Active Learning for Text
  Classification in Python. arXiv:2107.10314. <https://arxiv.org/abs/2107.10314>
- Schulman, A. & Barbosa, S. (2018, December 12-14). *Text Genre Classification Using only Parts of
  Speech* [Conference presentation]. 2018 International Conference on Computational Science and
  Computational Intelligence (CSCI), Las Vegas, Nevada, USA.
