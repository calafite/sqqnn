# Nested dichotomies

`sqqnn.multiclass.dichotomies.NestedDichotomies` decomposes a multiclass problem
into a tree of binary problems and averages the class probabilities of several
random trees.

## References

- E. Frank and S. Kramer, "Ensembles of nested dichotomies for multi-class
  problems", International Conference on Machine Learning, 2004.
  [doi:10.1145/1015330.1015363](https://doi.org/10.1145/1015330.1015363).
- L. Dong, E. Frank and S. Kramer, "Ensembles of balanced nested dichotomies for
  multi-class problems", European Conference on Principles and Practice of
  Knowledge Discovery in Databases, 2005, pages 84 to 95. Class balanced trees
  and the caching of repeated models.
  [doi:10.1007/11564126_13](https://doi.org/10.1007/11564126_13).

## How it works

A nested dichotomy is a binary tree over the classes. The root holds all K
classes. Each internal node splits its classes into a left and a right group,
until every group is a single class. A tree over K classes has K - 1 internal
nodes. Each internal node has one binary classifier that tells the right group
from the left group, trained only on the samples of the classes of that node.

The probability of a class is the product of the branch probabilities on the
path from the root to its leaf. At every node the probabilities of the two
branches add up to the probability of reaching the node, so the class
probabilities of one tree sum to one by construction. The ensemble is the mean
over `n_estimators` trees, and the predicted class is the one with the largest
mean probability (lowest index on ties).

```python
from sqqnn.multiclass.dichotomies import NestedDichotomies

model = NestedDichotomies(n_estimators=10, balanced=False, random_state=0)
model.fit(X, y)
probabilities = model.predict_proba(X)
```

Implementation notes:

- A tree is a frozen dataclass `DichotomyTree` that holds flat tuples of `Split`
  objects (a left group and a right group of class indices) and the child index
  of each side. `random_tree` builds it with an explicit stack and
  `class_probabilities` descends it with an explicit stack, so there is no
  recursion and the depth is not limited by the call stack.
- A random split shuffles the classes of a node and cuts at a uniformly drawn
  size. With `balanced=True` the cut is in the middle, so the two groups differ
  by at most one class and the depth is at most the logarithm of K.
- The group that holds the smallest class index is always the left one. The
  same pair of groups therefore always gives the same `Split`, and equal splits
  share one fitted model.
- All randomness comes from `random_state`. Equal seeds give equal trees.
- The learner must have `predict_proba`, because the product along a path needs
  probabilities. The probability of the right group is
  `predict_proba(X)[:, 1]`.

## Cost

| | count |
| --- | --- |
| models trained | at most `n_estimators * (K - 1)`, fewer when trees share a split |
| training samples per model | only the samples of the classes of its node |
| model evaluations per prediction | one per distinct model, each on all samples |

A model for the same two groups of classes appears in several trees when K is
small, so it is fitted and evaluated once. On digits (K = 10, 10 trees) 76
distinct models were trained instead of 90. For three classes there are only
three possible trees, so the ensemble has at most three distinct members.

The implementation evaluates every node model on every sample, which keeps the
code vectorised. A lazy descent would evaluate only the nodes on the path of
each sample, which is at most about log2(K) per tree for balanced trees.

## Why it is compatible with the closed form SQQNN

Every node model is the paper classifier trained on a relabelled subset of the
samples, with the right group as the positive class (the second basis state,
whose probability is one half of one plus the expectation value). The closed
form least squares fit is untouched, and only the choice of subsets and the
classical product and average of probabilities are added.

## Measured results

Protocol: degree 1, stratified 5-fold cross validation with shuffling and seed
0, mean accuracy in percent, 10 trees with `random_state=0`. Digits timing is a
fit on 1400 samples and a prediction on 397, single BLAS thread, median of 5
runs.

| data | one-versus-rest | nested | nested, balanced |
| --- | --- | --- | --- |
| iris | 82.0 | 82.7 | 96.0 |
| digits | 93.3 | 96.6 | 96.4 |
| collinear blobs | 69.6 | 95.6 | 99.8 |
| collinear blobs, recall of the middle class | 8.7 | 86.7 | 99.3 |

With logistic regression as the binary learner:

| data | one-versus-rest | nested |
| --- | --- | --- |
| iris | 94.7 | 94.7 |
| digits | 95.9 | 96.7 |
| collinear blobs | 99.8 | 100.0 |

Ten seeds (0 to 9) of the same protocol show how much depends on the draw:

| data | nested mean (min, max) | nested balanced mean (min, max) |
| --- | --- | --- |
| iris | 89.3 (74.0, 95.3) | 91.1 (74.0, 96.7) |
| digits | 95.7 (95.0, 96.6) | 95.9 (95.1, 96.6) |

| digits timing | fit | predict 397 samples | models |
| --- | --- | --- | --- |
| one-versus-rest | 0.068 s | 0.0066 s | 10 |
| nested | 0.375 s | 0.0575 s | 76 |
| nested, balanced | 0.295 s | 0.0490 s | 77 |

## Limitations and decisions

- With few classes the ensemble is small and the result depends on the seed.
  Iris has three classes and so three possible trees. A tree that separates the
  middle class first has to cut it from the two outer classes with one linear
  model, which is the masking problem again. With seed 0, five of the ten trees
  isolate the middle class first (three would be the expectation), which gives
  82.7, and the mean over seeds is 89.3. Use the discriminant reduction
  ([discriminant.md](discriminant.md)) for very small K with weak learners.
- The sampler is simpler than the uniform sampling over all trees in the
  original paper. For three classes the two agree, for more classes the
  distribution of tree shapes differs.
- Balanced trees give no gain over unbalanced ones in accuracy here (digits 95.9
  against 95.7 over ten seeds). They are cheaper to train and, on many classes,
  shallower, which is what the original paper reports.
- Training cost grows with the number of trees. Sharing a model between trees
  assumes that the same data gives the same model. A stochastic learner gets one
  draw per distinct split, not one per tree.
- Rejected: summing raw scores along a path. Raw scores of different models are
  not on a common scale, so only probabilities are multiplied.
