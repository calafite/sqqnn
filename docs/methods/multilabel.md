# Multilabel reductions

This document describes `sqqnn.multilabel`: three ways to solve a multilabel
problem with binary classifiers, and in particular with the closed form
`SqqnnClassifier`. It explains how each method works, what it costs, why it is
compatible with the single-qubit network of the paper, and what we measured.
The module docstrings in `src/sqqnn/multilabel/` hold the same information next
to the code.

## Problem and contract

In a multilabel problem every sample carries any number of labels from a fixed
set of `L` labels. The target is a binary indicator matrix `Y` of shape
`(n_samples, L)`, with `Y[i, j] = 1` when sample `i` has label `j`.

All three estimators follow one contract:

- `fit(X, Y)` needs a two dimensional matrix of zeros and ones. Booleans and
  floats with the values 0 and 1 are accepted, and sparse matrices are
  densified. A one dimensional target, an empty matrix, strings, or a value
  other than 0 and 1 (including NaN) raises `ValueError` with a message that
  says what is wrong.
- `predict(X)` returns an `int64` indicator matrix with the shape of `Y`.
- `estimator=None` means `SqqnnClassifier()`. Any scikit-learn binary
  classifier with `predict_proba` works, for example `LogisticRegression`. A
  learner without `predict_proba` raises `TypeError`, because thresholds and
  probability averaging need it.
- The learner is cloned for every sub-problem and is never fitted in place.
- Randomness only comes from `random_state`.
- Fitting changes the estimator, so do not fit one instance from several threads
  at once. Predicting changes nothing, so concurrent predictions on one fitted
  instance are safe. No module keeps global state.
- `BinaryRelevance` and `ClassifierChains` also have `predict_proba`, which
  returns the probability that each label is present, shape `(n_samples, L)`.
  This is not the usual one column per class layout, because every label is its
  own binary problem. For `SqqnnClassifier` the probability is the chance of
  measuring the first basis state, `(1 + tanh z) / 2`. `Homer` only predicts
  labels, because its threshold acts at every node of a tree and a single
  probability per label has no clean meaning.
- A label that is constant in the training data (all zeros or all ones) cannot
  be fitted by a binary learner. It gets a constant predictor, so fitting never
  crashes and that label is predicted as the constant it saw.

```python
from sqqnn.multilabel import BinaryRelevance, ClassifierChains, Homer

model = BinaryRelevance(threshold="tuned", random_state=0).fit(X_train, Y_train)
labels = model.predict(X_test)  # int64 array of shape (n_test, L)
```

## Compatibility with the closed form SQQNN

The paper classifier is a closed form least squares fit followed by a tanh. It
is a binary classifier, so every multilabel reduction here only changes which
binary problems it sees and how their outputs are combined classically:

- `BinaryRelevance`: each label is the paper classifier on that label column.
  Weights are the same least squares solution as in the binary case. Only the
  threshold on the probability changes.
- `ClassifierChains`: each link is the paper classifier on the features plus
  some extra input columns. The least squares fit treats them as ordinary
  features, and the classifier scales and expands them like any other feature.
- `Homer`: each node model is binary relevance of paper classifiers, trained on
  a subset of the samples with or-combined meta labels as targets.

The reductions combine probabilities, which lie between 0 and 1 for every
model, and never raw scores. A probability threshold `t` on
`sigmoid(2 z)` is the same as a threshold `log(t / (1 - t)) / 2` on the raw
score `z`, so tuning a threshold moves the decision boundary of the same
closed form model and does not retrain it.

## BinaryRelevance

Reference: Tsoumakas and Katakis, "Multi-label classification: an overview",
International Journal of Data Warehousing and Mining 3(3), 2007,
<https://doi.org/10.4018/jdwm.2007070101>. Threshold selection follows the idea
of Fan and Lin, "A study on threshold selection for multi-label classification",
2007, <https://www.csie.ntu.edu.tw/~cjlin/papers/threshold.pdf>.

**How it works.** One independent classifier per label, trained on all samples.
The models are built with scikit-learn `MultiOutputClassifier`. A label is
predicted present when its probability is strictly above its threshold.

**Thresholds.** `threshold=0.5` (default) or any number from 0 to 1 applies one
fixed value to every label. `threshold="tuned"` chooses one threshold per label:

1. Split the samples into a training part and a validation part with
   `validation_size` (default 0.25) and `random_state`.
2. Fit on the training part and score the validation part.
3. For each label, take the threshold with the best F1 score on the validation
   part. Candidates are the midpoints between neighbouring distinct scores,
   plus 0 (predict everything) and 1 (predict nothing). Among equally good
   candidates the one nearest 0.5 wins. The search sorts the scores once, so it
   costs `n log n` per label.
4. Refit all models on all samples and keep the tuned thresholds.

A label keeps the threshold 0.5 when the validation part holds fewer than
`MIN_VALIDATION_POSITIVES` positives (5), or when its training part holds a
single value. The first case avoids fitting a threshold to noise. The second
would score a constant predictor instead of the model that is finally used.

**Cost.** `L` models on all samples, and `L` more on the training part when
tuning. `L` model evaluations per prediction.

## ClassifierChains

Reference: Read, Pfahringer, Holmes and Frank, "Classifier chains for
multi-label classification", Machine Learning 85(3), 2011,
<https://doi.org/10.1007/s10994-011-5256-5>.

**How it works.** Put the labels in an order. The classifier for the label at
position `k` sees the features plus the `k` labels before it. In training those
are the true values. In prediction they are the earlier predictions. A label can
therefore depend on earlier labels, which binary relevance cannot express. The
chain is the scikit-learn `ClassifierChain`.

`n_chains=1` is one classifier chain. `n_chains > 1` is an ensemble of chains
(ECC): each chain gets its own random order, every chain predicts a probability
per label, the probabilities are averaged, and a label is present when the mean
is strictly above 0.5. With one chain this equals the prediction of the
scikit-learn chain with the same order, which is tested.

`order` is `"random"` (default), `"natural"`, or an explicit permutation of the
label indices. An ensemble needs `"random"`, because chains with one fixed order
are identical, so other values raise `ValueError`. Each chain draws its seed
from `random_state`.

**Cost.** `L` models per chain, so `n_chains * L` models on all samples. The
links of a chain depend on each other, so a chain is fitted sequentially.
`n_chains * L` model evaluations per prediction.

## Homer

Reference: Tsoumakas, Katakis and Vlahavas, "Effective and efficient multilabel
classification in domains with large number of labels", ECML PKDD workshop on
mining multidimensional data, 2008,
<http://lpis.csd.auth.gr/publications/tsoumakas-mmd08.pdf>.

**How it works.** HOMER (hierarchy of multilabel classifiers) arranges the
labels in a tree.

1. The root holds all labels. A node with more than `n_clusters` labels is split
   into `n_clusters` children by balanced k-means on the label vectors, the
   columns of `Y`. Labels that occur on the same samples end up together. A node
   with at most `n_clusters` labels is a leaf.
2. The meta label of a child is present on a sample when any label of the child
   is.
3. An inner node is a binary relevance model over the meta labels of its
   children. A leaf is a binary relevance model over its own labels.
4. Every node except the root is trained only on the samples that carry at least
   one of its labels. The root is trained on all samples, so it also learns when
   no label is present.
5. Prediction starts at the root and descends into every child whose meta label
   is predicted present. The labels of the leaves reached are the answer. Other
   labels are absent. A node that has no training sample predicts nothing.

The tree is built iteratively with an explicit stack, so no recursion is used.
Tree nodes are frozen dataclasses, and children refer to positions in a tuple.
With `n_clusters` at least `L` the tree is a single leaf and `Homer` equals
`BinaryRelevance`, which is tested. Values below 2 raise `ValueError`.

**Balanced k-means.** No maintained library implements balanced k-means for
HOMER. Scikit-learn offers plain k-means, whose clusters can differ a lot in
size, and no size constrained variant. `sqqnn.multilabel._balanced` therefore
implements it on top of two library parts, k-means++ seeding from scikit-learn
and the optimal assignment solver of scipy. Cluster sizes are fixed to floor or
ceiling of `L / n_clusters`, so they differ by at most one and never exceed the
capacity `ceil(L / n_clusters)`. Lloyd's algorithm then alternates an exact
assignment of points to cluster slots with a centre update until the assignment
repeats, or for at most 100 iterations. With sizes fixed neither step raises the
total squared distance. The assignment is cubic in the number of labels, paid
once per iteration.

**Cost.** The tree has fewer than `2L` nodes. An inner node trains one binary
model per child and a leaf one per label, so fewer than `3L` binary models are
trained in total, each on a subset of the samples. A prediction evaluates the
models of the visited nodes only, at most `n_clusters` per visited node.

**Compatibility note.** An or-combined meta label is usually harder to learn than
a single label, and a linear model has a hard time with it unless the labels in a
group are very similar. A mistake at an inner node cannot be corrected below it.
Expect HOMER to pay for its speed in accuracy when the base learner is linear.

## Measurements

All numbers come from `scripts/benchmark_multilabel.py`, which prints the tables
below. Settings: 75 percent of the samples to fit and 25 percent held out, mean
over 3 seeds (the seed changes the data, the split and every `random_state`), 10
chains for the ensemble, `n_clusters=3` for `Homer`, and the `SqqnnClassifier`
default (degree 1) or `LogisticRegression(max_iter=1000)` as base. "hamming loss"
is the share of wrong label cells, so lower is better. Times are wall clock
seconds for one fit and one predict on the held out part. They were taken on an
8 core machine that was shared with other jobs (load average between 2 and 6),
so treat them as orders of magnitude, not as exact values. Scores do not depend
on the machine.

### Synthetic data

`make_multilabel_classification(n_samples=2000, n_features=20, n_classes=17)`:

| reduction | base | fit s | predict s | exact match | hamming loss | micro F1 | macro F1 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| BinaryRelevance | sqqnn | 0.06 | 0.010 | 0.315 | 0.098 | 0.324 | 0.207 |
| BinaryRelevance tuned | sqqnn | 0.11 | 0.010 | 0.131 | 0.127 | 0.495 | 0.424 |
| ClassifierChains | sqqnn | 0.09 | 0.038 | 0.327 | 0.099 | 0.309 | 0.204 |
| ClassifierChains ensemble | sqqnn | 1.66 | 0.385 | 0.322 | 0.099 | 0.312 | 0.203 |
| Homer | sqqnn | 0.11 | 0.022 | 0.163 | 0.126 | 0.456 | 0.341 |
| BinaryRelevance | logreg | 0.61 | 0.007 | 0.319 | 0.092 | 0.468 | 0.375 |
| BinaryRelevance tuned | logreg | 0.44 | 0.005 | 0.131 | 0.126 | 0.498 | 0.422 |
| ClassifierChains | logreg | 0.39 | 0.023 | 0.333 | 0.094 | 0.439 | 0.355 |
| ClassifierChains ensemble | logreg | 4.04 | 0.178 | 0.341 | 0.093 | 0.442 | 0.353 |
| Homer | logreg | 0.29 | 0.009 | 0.167 | 0.128 | 0.456 | 0.352 |

### Real data: yeast

The yeast gene function data from OpenML (2417 samples, 103 features, 14 labels
that are correlated), with the same random split and seeds. It is loaded with
`--dataset yeast`:

| reduction | base | fit s | predict s | exact match | hamming loss | micro F1 | macro F1 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| BinaryRelevance | sqqnn | 0.45 | 0.021 | 0.140 | 0.205 | 0.629 | 0.355 |
| BinaryRelevance tuned | sqqnn | 0.77 | 0.022 | 0.030 | 0.324 | 0.597 | 0.468 |
| ClassifierChains | sqqnn | 0.58 | 0.055 | 0.188 | 0.218 | 0.626 | 0.357 |
| ClassifierChains ensemble | sqqnn | 10.63 | 0.395 | 0.183 | 0.209 | 0.632 | 0.355 |
| Homer | sqqnn | 0.50 | 0.035 | 0.141 | 0.233 | 0.642 | 0.423 |
| BinaryRelevance | logreg | 0.25 | 0.006 | 0.140 | 0.205 | 0.624 | 0.342 |
| BinaryRelevance tuned | logreg | 0.40 | 0.006 | 0.074 | 0.281 | 0.625 | 0.470 |
| ClassifierChains | logreg | 0.23 | 0.026 | 0.187 | 0.218 | 0.626 | 0.356 |
| ClassifierChains ensemble | logreg | 2.50 | 0.198 | 0.185 | 0.208 | 0.636 | 0.354 |
| Homer | logreg | 0.23 | 0.012 | 0.140 | 0.231 | 0.646 | 0.415 |

### What the numbers say

- **Tuned thresholds give the best macro F1 and the worst exact match.** On both
  datasets and both bases, `BinaryRelevance tuned` has the highest macro F1
  (synthetic 0.424 and 0.422, yeast 0.468 and 0.470) and the lowest exact match
  (synthetic 0.131, yeast 0.030 and 0.074). The F1 optimal threshold of a rare
  label is below 0.5, so the label is predicted more often, which finds more
  rare labels but gets more rows partly wrong. On yeast the micro F1 of the
  sqqnn base drops from 0.629 to 0.597, so tuning is not a free gain. Use it
  when every label matters equally, and keep 0.5 when a fully correct row
  matters.
- **The closed form classifier gains most from tuning on imbalanced labels.**
  With the threshold 0.5 on synthetic data it reaches micro F1 0.324 against
  0.468 for logistic regression. Least squares towards plus and minus one on a
  rare label predicts few positives. Tuning lifts it to 0.495, close to the
  0.498 of tuned logistic regression. On yeast the two bases are already close
  at 0.5.
- **Chains helped only on real correlated labels.** On yeast one chain raises the
  exact match from 0.140 to 0.188 (sqqnn) and 0.187 (logistic regression). On
  the synthetic labels the gain is about one point (0.315 to 0.327 and 0.319 to
  0.333) and micro and macro F1 do not improve. The ensemble did not beat a
  single chain in exact match on yeast (0.183 and 0.185), and it costs ten times
  as much to fit or more. This is one random split, so differences of a point or
  two are within noise.
- **`Homer` trades accuracy for a different cost profile.** On synthetic data
  its exact match is about half that of plain relevance (0.163 and 0.167
  against 0.315 and 0.319), and its macro F1 is below plain relevance for
  logistic regression (0.352 against 0.375). On yeast it matches plain
  relevance in exact match, has macro F1 between the two relevance variants
  (0.423 and 0.415) and the best micro F1 for both bases (0.642 and 0.646). With
  14 to 17 labels the tree trains more, smaller models than relevance (about 29
  models for 17 labels, against 17), and the fit times are similar. Its benefit
  is expected for large label sets, which these measurements do not cover.

To reproduce, run `uv run python scripts/benchmark_multilabel.py` for the
synthetic table and add `--dataset yeast` for the other. The options
`--samples`, `--labels`, `--seeds` and `--chains` change the problem size. The
yeast data is downloaded from OpenML once and cached by scikit-learn. Without a
cached copy and without a network connection the script prints the reason and
exits with status 1. The test suite runs the script only on a tiny synthetic
problem and replaces the download in its own test, so neither the suite nor CI
ever touches the network for it.

## Choosing a method

- Start with `BinaryRelevance`. It is the cheapest and the easiest to reason
  about.
- Use `threshold="tuned"` when macro F1 or rare labels matter more than whole
  rows being right.
- Use `ClassifierChains` when labels are correlated and exact match matters. One
  chain gives most of the gain here.
- Consider `Homer` for hundreds of labels, where one model per label is too
  expensive, and check its accuracy against relevance first.

## Known limitations

- `Homer` has no `predict_proba`, and the tuned thresholds apply to
  `BinaryRelevance` only.
- Classifier chains train on true earlier labels and predict from predicted
  ones. Errors early in a chain propagate.
- The scikit-learn generic estimator checks assume single output targets, so
  part of them are listed as expected failures with a written reason in
  `tests/multilabel/test_estimator_checks.py`. Targeted tests cover the same
  behaviour for indicator matrices.
- Balanced k-means starts from one seeding, so the tree depends on
  `random_state`. Different seeds can give different trees.
- Sparse feature matrices are rejected with a `TypeError`. Densify them first.
