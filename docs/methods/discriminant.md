# Flexible discriminant analysis

`sqqnn.multiclass.discriminant.FlexibleDiscriminant` fits one-versus-rest
indicator models and then a linear discriminant analysis on their scores. It is
the cheapest fix for the masking problem of one-versus-rest.

## Reference

T. Hastie, R. Tibshirani and A. Buja, "Flexible discriminant analysis by
optimal scoring", Journal of the American Statistical Association 89(428),
1994, pages 1255 to 1270.
[doi:10.1080/01621459.1994.10476866](https://doi.org/10.1080/01621459.1994.10476866).

## The problem it solves

One-versus-rest predicts the class whose model reports the highest score. When
classes lie on a line in feature space, the middle class never has the highest
score of a linear model: its indicator regression is a flat hill between two
steeper ones. The class is then almost never predicted, although a good
classifier could separate it. On three collinear blobs one-versus-rest finds
8.7 percent of the middle class.

## How it works

1. Fit one binary model per class on its indicator, exactly as
   [`one_vs_rest`](../architecture.md) does.
2. Take the raw scores of the K models on the training samples. For the SQQNN
   classifier these are the pre-activations z, which never saturate.
3. Treat the K scores of a sample as K new features and fit a scikit-learn
   `LinearDiscriminantAnalysis` on them.
4. Predict by scoring a sample with the K models and passing the scores through
   the discriminant. `predict_proba` and `decision_function` are those of the
   discriminant.

The discriminant sees where every class lies in score space. The middle class
forms its own cluster there, even though its score is never the largest, so a
linear boundary between clusters finds it. This is optimal scoring in the sense
of Hastie, Tibshirani and Buja: the indicator regressions are the scoring step
and the discriminant is the classification step. The paper allows any
regression method for the first step, and this package uses the binary learner
given by the user.

```python
from sqqnn.multiclass.discriminant import FlexibleDiscriminant

model = FlexibleDiscriminant().fit(X, y)
labels = model.predict(X)
probabilities = model.predict_proba(X)
```

Implementation notes:

- Scores are computed in sample, as in the original method.
- For two classes the one-versus-rest model is a single binary model, which
  gives one score column. `indicator_scores` reads the scores model by model,
  because the scikit-learn meta-estimator offers a decision function only when
  every learner has one.
- The scores of least squares fits sum to a constant over the classes, so their
  covariance matrix is singular. The singular value solver of the library
  discriminant keeps only the directions that vary, and it raises no warning in
  the pinned scikit-learn version (1.10). A test checks that no warning is
  emitted and that predictions equal those of the library discriminant on the
  full score matrix.
- No score column is dropped. Dropping one is exact for least squares scores
  but costs accuracy for learners with independent scores: with logistic
  regression the accuracy on the training samples fell from 98.0 to 95.3
  percent on iris and from 97.6 to 96.2 percent on digits.
- No sample weights, and no `transform` method (it would make scikit-learn treat
  the estimator as a transformer).

## Cost

| | count |
| --- | --- |
| models trained | K binary models on all samples, plus one discriminant with K inputs |
| model evaluations per prediction | K, then one small linear map |

## Why it is compatible with the closed form SQQNN

The first stage is one-versus-rest with the paper classifier, which is the
closed form least squares fit on indicator targets. The raw pre-activations are
used, so the saturation of tanh cannot hide differences between scores. The
discriminant is a classical post-processing step on K real numbers per sample.
No part of the quantum model changes.

## Measured results

Protocol: degree 1, stratified 5-fold cross validation with shuffling and seed
0, mean accuracy in percent. The collinear blobs are three Gaussian blobs on a
line (`collinear_blobs` in `tests/multiclass/blob_data.py`). Digits timing is a
fit on 1400 samples and a prediction on 397, single BLAS thread, median of 5
runs.

| data | one-versus-rest | flexible discriminant |
| --- | --- | --- |
| iris | 82.0 | 98.0 |
| digits | 93.3 | 95.1 |
| collinear blobs | 69.6 | 100.0 |
| collinear blobs, recall of the middle class | 8.7 | 100.0 |

With logistic regression as the binary learner:

| data | one-versus-rest | flexible discriminant |
| --- | --- | --- |
| iris | 94.7 | 98.0 |
| digits | 95.9 | 95.7 |
| collinear blobs | 99.8 | 100.0 |

| digits timing | fit | predict 397 samples |
| --- | --- | --- |
| one-versus-rest | 0.068 s | 0.0066 s |
| flexible discriminant | 0.100 s | 0.0083 s |

## Limitations and decisions

- The discriminant is linear in score space and assumes a shared covariance of
  the scores per class. It repairs masking, but it cannot add flexibility that
  the binary learners lack. On digits it gains 1.8 points over one-versus-rest
  and loses to the nested dichotomies (96.6).
- Scores come from the training samples, so a learner that overfits gives
  scores that look cleaner than they are on new data.
- The raw score is used when the learner has a decision function. Otherwise the
  log odds of the clipped probability of the second class are used (clip at
  1e-7), which are unbounded like a decision function. The plain probability
  was rejected: it saturates, and on iris with Gaussian naive Bayes the
  discriminant then reached 66.7 percent instead of 95.3 (training samples).
- Rejected: a regularised or quadratic discriminant. The method of the paper is
  the linear one, and the library solver already handles the singular
  covariance.
