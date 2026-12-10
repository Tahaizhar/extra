### Preprocessing ablation (5-fold CV, LinearSVC)

| preprocessing | accuracy | macro_f1 | seconds |
|---|---|---|---|
| raw (lowercase+tokenize) | 0.9353 | 0.9354 | 1.9149 |
| stop-words removed | 0.9403 | 0.9403 | 0.4735 |
| stop + stemming | 0.9420 | 0.9420 | 0.5762 |
| stop + lemmatizing | 0.9417 | 0.9417 | 0.5343 |

### Model comparison (5-fold CV, preprocessing = stop + stemming)

| model | accuracy | macro_f1 | seconds |
|---|---|---|---|
| MultinomialNB | 0.9280 | 0.9280 | 0.5285 |
| ComplementNB | 0.9337 | 0.9337 | 0.5403 |
| LinearSVC | 0.9420 | 0.9420 | 0.5863 |
| LogisticRegression | 0.9427 | 0.9427 | 1.0364 |

### Learning curve (fixed test split)

| model | train_docs | accuracy | acc_std | macro_f1 | fit_seconds |
|---|---|---|---|---|---|
| MultinomialNB | 50 | 0.7089 | 0.0594 | 0.7100 | 0.0100 |
| MultinomialNB | 150 | 0.9042 | 0.0080 | 0.9042 | 0.0195 |
| MultinomialNB | 500 | 0.9273 | 0.0039 | 0.9273 | 0.0374 |
| MultinomialNB | 1500 | 0.9236 | 0.0042 | 0.9235 | 0.0978 |
| MultinomialNB | 4500 | 0.9293 | 0.0000 | 0.9293 | 0.3004 |
| ComplementNB | 50 | 0.8178 | 0.0468 | 0.8194 | 0.0069 |
| ComplementNB | 150 | 0.9280 | 0.0054 | 0.9280 | 0.0116 |
| ComplementNB | 500 | 0.9313 | 0.0022 | 0.9313 | 0.0395 |
| ComplementNB | 1500 | 0.9309 | 0.0021 | 0.9309 | 0.1000 |
| ComplementNB | 4500 | 0.9380 | 0.0000 | 0.9380 | 0.2608 |
| LinearSVC | 50 | 0.8173 | 0.0358 | 0.8185 | 0.0063 |
| LinearSVC | 150 | 0.9131 | 0.0066 | 0.9130 | 0.0125 |
| LinearSVC | 500 | 0.9244 | 0.0030 | 0.9243 | 0.0383 |
| LinearSVC | 1500 | 0.9320 | 0.0043 | 0.9319 | 0.1242 |
| LinearSVC | 4500 | 0.9367 | 0.0000 | 0.9367 | 0.3159 |
| LogisticRegression | 50 | 0.7889 | 0.0452 | 0.7896 | 0.0115 |
| LogisticRegression | 150 | 0.9071 | 0.0080 | 0.9070 | 0.0218 |
| LogisticRegression | 500 | 0.9267 | 0.0009 | 0.9265 | 0.0612 |
| LogisticRegression | 1500 | 0.9353 | 0.0038 | 0.9353 | 0.1857 |
| LogisticRegression | 4500 | 0.9373 | 0.0000 | 0.9374 | 0.4583 |

### Cross-register accuracy (rows = train register)

| train_on | academic | news | social |
|---|---|---|---|
| academic | 0.9980 | 1.0000 | 0.8080 |
| all (mixed) | 1.0000 | 0.9980 | 0.8040 |
| news | 1.0000 | 1.0000 | 0.8440 |
| social | 1.0000 | 0.9980 | 0.8140 |

### Classification report (test)

```
              precision    recall  f1-score   support

     finance     0.9485    0.9200    0.9340       300
      health     0.9097    0.9400    0.9246       300
    politics     0.9535    0.9567    0.9551       300
      sports     0.9362    0.9300    0.9331       300
  technology     0.9400    0.9400    0.9400       300

    accuracy                         0.9373      1500
   macro avg     0.9376    0.9373    0.9374      1500
weighted avg     0.9376    0.9373    0.9374      1500
```
