# Pairwise reductions

This page explains the pairwise family of multiclass reductions in `sqqnn`:
`OneVsOne`, `PairwiseCoupling`, `DecisionDag` and `HybridOvaOvo`. It covers how
each method works, what it costs, why it fits the closed form single-qubit
network, how well it did in measurements, and where it falls short. The
exact parameters and failure modes are in the docstrings of the code, which are
the reference.

Import the classes from their modules:

```python
from sqqnn.multiclass.hybrid import HybridOvaOvo
from sqqnn.multiclass.pairwise import (
    Aggregation,
    DecisionDag,
    OneVsOne,
    PairwiseCoupling,
)
```

## Why pairwise

The paper classifier is binary: one qubit, one raw score `z`, and the readout
`<Z> = tanh(z)`. The usual way to get more than two classes is one versus rest
(`sqqnn.multiclass.one_vs_rest`), which gives each class a model against all
the others. That works when every class can be cut off from the rest by a
single hyperplane in the feature space. It fails by masking when a class sits
between others: no linear score is largest in the middle, so the middle class
is never predicted. A pair of classes does not have this problem, because two
classes in the middle of a line are still two classes that a hyperplane can
separate. So the pairwise family trains one model per pair of classes instead.

## The shared structure

All four estimators fit the same thing, once, in one private component
(`sqqnn/multiclass/_pairwise.py`). For K classes there are K(K-1)/2 binary
models, one for each pair of class indices `i < j`. The model of pair `(i, j)`
is trained only on the samples of classes `i` and `j`, with class `i` as the
positive class. Its probability of the positive class is the probability that a
sample belongs to class `i`, given that it belongs to `i` or `j`. For the
`SqqnnClassifier` this is `P(|0>) = (1 + tanh z) / 2`, and `2 p - 1` is the
expectation value `<Z>`, which lies in the interval minus one to one. The
estimators differ only in how these pair outputs are combined, and the
combination rules are pure functions in `sqqnn/multiclass/_decoding.py`.

Common behavior, which follows the reduction contract in
[architecture.md](../architecture.md):

- The learner is any scikit-learn binary classifier with `predict_proba`, or
  `None` for `SqqnnClassifier()`. It is cloned once per pair and never fitted
  itself. A learner without `predict_proba` raises `TypeError`, because every
  decoder here reads probabilities.
- `classes_` holds the original labels, of any sortable type, and `predict`
  returns them.
- Ties go to the lowest class index. A pair that is exactly undecided goes to
  its lower class. There is no randomness.
- One class in the labels raises `ValueError` before any fitting.
- Probabilities are clipped to `[1e-7, 1 - 1e-7]` before ratios.
- Raw scores of different models are never summed, because they are not on a
  common scale.

## One versus one

References: Hsu and Lin, "A comparison of methods for multiclass support vector
machines", IEEE Transactions on Neural Networks 13(2), 2002,
[pdf](https://www.csie.ntu.edu.tw/~cjlin/papers/multisvm.pdf). The vote rule
goes back to Friedman, "Another approach to polychotomous classification",
Stanford technical report, 1996,
[announcement](https://mailman.srv.cs.cmu.edu/pipermail/connectionists/1996-October/017387.html).

`OneVsOne(estimator=None, aggregation="expectation_sum")` evaluates every pair
model on a sample and combines the results. `Aggregation` is a string enum with
two members:

- `VOTES`: each pair gives one vote to the winner of its pair, the first class
  when the expectation is not negative. The class with most votes wins. A tie
  is broken by the larger expectation sum and then by the lowest class index.
  Every sample hands out exactly K(K-1)/2 votes, which `votes(X)` returns.
- `EXPECTATION_SUM` (the default): each pair adds its expectation to its first
  class and subtracts it from its second class, and the class with the largest
  sum wins. It keeps the confidence of each pair, which a vote throws away. In
  the measurements below it was never worse than votes.

`decision_function(X)` returns the class scores that `predict` takes the
arg max of. For votes it is the vote count plus a part below one third that
orders ties by the expectation sum. With two classes it follows the
scikit-learn convention: one dimension, positive for the second class.

## Pairwise coupling

References: Hastie and Tibshirani, "Classification by pairwise coupling",
Annals of Statistics 26(2), 1998,
[doi](https://doi.org/10.1214/aos/1028144844). Wu, Lin and Weng, "Probability
estimates for multi-class classification by pairwise coupling", Journal of
Machine Learning Research 5, 2004,
[page](https://www.jmlr.org/papers/v5/wu04a.html).

`PairwiseCoupling(estimator=None)` turns the K(K-1)/2 pair probabilities
`r_ij` into class probabilities `p`. It uses method two of Wu, Lin and Weng:
minimise the sum over ordered pairs of `(r_ji p_i - r_ij p_j)^2` subject to the
probabilities summing to one. Setting the gradient of the Lagrangian to zero
gives one linear system of K + 1 equations per sample, which is solved
directly. The solution is non negative in exact arithmetic, so the only
correction is a clip of rounding noise and a renormalisation. The estimator
adds `predict_proba` (rows sum to one, columns follow `classes_`), and
`predict` is the arg max.

If the pair probabilities are consistent, meaning `r_ij = p_i / (p_i + p_j)`
for some distribution `p`, coupling returns that `p`. This is checked as a
hypothesis property in the tests.

## Decision DAG

Reference: Platt, Cristianini and Shawe-Taylor, "Large margin DAGs for
multiclass classification", Advances in Neural Information Processing Systems
12, 2000,
[paper](https://papers.nips.cc/paper_files/paper/1999/hash/4abe17a1c80cbdd2aa241b70840879de-Abstract.html).

`DecisionDag(estimator=None)` keeps a list of candidate classes, which starts
as all of them. The first and the last candidate meet in their pair model, the
loser leaves the list, and after K - 1 steps one class is left. Because only
an end is ever removed, the candidates are always a contiguous interval of
class indices, so the state per sample is two integers. The implementation
runs all samples together: at each step it groups samples by the pair they
need and runs each pair model once on its group. There is no recursion.

The DAG gives the same answer as the vote when the pair outcomes are
transitive, that is, when they come from one ranking of the classes. The tests
check this on random rankings. When the outcomes contain cycles, which is the
case that makes pairwise methods differ, the DAG answer depends on the class
order, because that order decides which pairs get asked.

## Hybrid one versus rest and one versus one

Reference: Garcia-Pedrajas and Ortiz-Boyer, "Improving multiclass pattern
recognition by the combination of two strategies", IEEE Transactions on
Pattern Analysis and Machine Intelligence 28(6), 2006,
[doi](https://doi.org/10.1109/TPAMI.2006.123).

`HybridOvaOvo(estimator=None, top_k=2)` ranks the classes of a sample with a
one versus rest model per class, using the raw score `z`, which never
saturates. Only the best `top_k` classes stay in play, and the pair models of
those classes alone decide among them by the expectation sum. The class
outside the list can never be predicted, and the pair models outside the list
are never evaluated. `candidates(X)` returns the list as a boolean table.

With `top_k` equal to the number of classes or more, the ranking could not
change the answer, so the one versus rest models are not trained, and the
result is exactly `OneVsOne` with the expectation sum. A `top_k` below two is
refused with `ValueError`, because one candidate is plain one versus rest.

## Cost

K is the number of classes and n the number of training samples. With balanced
classes a pair model sees about 2n / K samples, so training all pairs costs
about (K - 1) n sample fits, which is K - 1 times one model on all data, but
each model is smaller. Digits has K = 10, so 45 pair models of about 360
samples each.

| estimator | models trained | model evaluations per prediction | extra work per sample |
| --- | --- | --- | --- |
| one versus rest (baseline) | K | K | none |
| `OneVsOne` | K(K-1)/2 | K(K-1)/2 | sums or votes |
| `PairwiseCoupling` | K(K-1)/2 | K(K-1)/2 | one system of K + 1 equations |
| `DecisionDag` | K(K-1)/2 | K - 1 | grouping of samples per step |
| `HybridOvaOvo`, `top_k` = k | K + K(K-1)/2 | K + k(k-1)/2 | ranking, sums over k classes |

## Why this fits the closed form SQQNN

Each pair model is the paper classifier on a plus and minus one target, with
two classes instead of the original binary data. Its weights are therefore
still the closed form least squares solution `w = pinv(Phi) arctanh(y)`, with
no gradient training and no new quantum circuit. The reductions only choose
which relabelled subset each model sees, and combine the model outputs
classically. The probability of the first basis state is the pair probability,
and two times it minus one is the qubit expectation value, so the expectation
sum adds measurable quantities. Because the learner is a parameter, the same
reductions work with classical learners such as logistic regression, which
makes a fair comparison possible.

## Measured results

Data: scikit-learn iris (150 samples, 3 classes) and digits (1797 samples, 10
classes, 64 features). The learner is `SqqnnClassifier()` at degree 1 with
default scaling. Accuracy is the mean of stratified 5-fold cross validation
(shuffled, `random_state=0`) in percent, and the in-sample column is the
accuracy of a fit on all the data.

| estimator | iris cv | iris in-sample | digits cv | digits in-sample |
| --- | --- | --- | --- | --- |
| one versus rest | 82.0 | 84.7 | 93.3 | 94.7 |
| `OneVsOne`, votes | 96.7 | 98.0 | 97.8 | 99.6 |
| `OneVsOne`, expectation sum | 96.7 | 98.0 | 97.8 | 99.6 |
| `PairwiseCoupling` | 96.7 | 98.0 | 97.7 | 99.5 |
| `DecisionDag` | 96.7 | 98.0 | 97.6 | 99.4 |
| `HybridOvaOvo`, `top_k` = 2 | 95.3 | 97.3 | 96.0 | 97.7 |
| `HybridOvaOvo`, `top_k` = 3 | 96.7 | 98.0 | 97.4 | 98.8 |

The iris gap of about 13 points in sample is the masking effect described
above, and a test asserts that every pairwise estimator beats one versus rest
by more than ten points there. Votes and expectation sums tie on these data
sets. The expectation sum is the default because it keeps the confidence
information, not because these two data sets separate it from votes.

Time on digits, fit and predict on all 1797 samples, best of five runs, in
seconds, with one numeric thread, on a shared machine whose load was not
controlled:

| estimator | fit | predict |
| --- | --- | --- |
| one versus rest | 0.081 | 0.011 |
| `OneVsOne`, votes | 0.136 | 0.052 |
| `OneVsOne`, expectation sum | 0.137 | 0.052 |
| `PairwiseCoupling` | 0.138 | 0.058 |
| `DecisionDag` | 0.143 | 0.033 |
| `HybridOvaOvo`, `top_k` = 2 | 0.284 | 0.044 |
| `HybridOvaOvo`, `top_k` = 3 | 0.237 | 0.040 |

The timings follow the cost table: the DAG predicts faster than the other
pairwise decoders because it evaluates 9 models per sample instead of 45, and
the hybrid pays for both families when it trains. Numbers will differ on other
hardware. With several numeric threads on a loaded machine the small linear
solves can be slower than with one.

## Limitations

- The hybrid inherits the masking of its ranking. If the true class is not
  among the `top_k` best ranked classes, no pair model can recover it. On six
  well separated blobs in a plane, `top_k` = 2 gave 96.7% in sample where
  the full one versus one gave 100%. Use a larger `top_k` for data where
  one versus rest is weak.
- The decision DAG result depends on the order of the classes when pair
  outcomes form cycles.
- A pair model has never seen the other classes, so on a sample of a third
  class it gives an arbitrary answer. Of the K(K-1)/2 pair outputs of a sample,
  K - 1 involve its true class and the rest are of this kind. This is the known
  weakness of pairwise methods. The expectation sum and the coupling soften it
  by weighting the outputs with their confidence.
- The number of models grows with the square of the number of classes. For
  hundreds of classes prefer the tree and code based reductions.
- Coupling needs one linear solve per sample, in blocks of 4096 samples to
  bound memory.

## Testing

The tests are in `tests/multiclass/`: `test_pairwise_core.py` (layout, pair
training sets, input checks), `test_pairwise_decoding.py` (the pure decoders
and the hypothesis properties: coupling recovers consistent probabilities, vote
totals, vote order, transitive agreement of DAG and vote),
`test_pairwise.py` and `test_hybrid.py` (behavior of the estimators, the logistic
regression run, the iris masking check, evaluation counts, and the scikit-learn
estimator checks for every estimator with no expected failures).

## Example

```python
from sklearn.datasets import load_iris

from sqqnn.multiclass.pairwise import OneVsOne

features, labels = load_iris(return_X_y=True)
model = OneVsOne().fit(features, labels)
print(model.score(features, labels))
```
