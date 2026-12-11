# Simplex coding

`sqqnn.multiclass.simplex.SimplexCode` reduces a multiclass problem to one
regression with several outputs, instead of several binary classifiers.

## Reference

Y. Mroueh, T. Poggio, L. Rosasco and J.-J. Slotine, "Multiclass learning with
simplex coding", Advances in Neural Information Processing Systems 25, 2012.
[arXiv:1209.1360](https://arxiv.org/abs/1209.1360).

## How it works

Each of the K classes gets a vertex of a regular simplex in K - 1 dimensions.
The vertices have unit length, sum to zero, and every pair has the inner
product -1/(K - 1), so no class is closer to the others than any other class.
For two classes the vertices are -1 and +1, which is the binary label coding of
the paper classifier. `simplex_vertices(K)` computes them from the Helmert
contrast matrix of SciPy: the rows after its constant first row are an
orthonormal basis of the space orthogonal to the all ones vector, their columns
are centred simplex corners, and one scale factor brings them to unit length.

Fitting:

1. Replace each label by the vertex of its class, multiplied by the `margin`
   (default 0.5). The result is a target matrix with K - 1 columns.
2. Fit one regressor with K - 1 outputs on the target matrix.

Predicting: evaluate the regressor, take the inner product of its output with
every vertex, and return the class with the largest inner product. Ties go to
the lowest class index. `decision_function` returns these K inner products, or
for two classes one score that is positive when the second class wins.

The default regressor is `simplex_regressor(degree=1, basis="standard",
l2_penalty=0.0, scale=True)`: the same scaling and basis expansion as
`SqqnnClassifier` (through `design_pipeline`), followed by the closed form
`LlsNeuron` with one output per target column. Any scikit-learn regressor with
several outputs can be passed instead, for example `Ridge()` or
`KNeighborsRegressor()`.

```python
from sqqnn.multiclass.simplex import SimplexCode, simplex_regressor

model = SimplexCode(simplex_regressor(degree=2), margin=0.5).fit(X, y)
labels = model.predict(X)
```

## Cost

| | count |
| --- | --- |
| models trained | 1, with K - 1 outputs, on all samples |
| model evaluations per prediction | 1, then a product with a K by K - 1 matrix |

The closed form solves the K - 1 outputs together with one pseudo inverse of the
design matrix, so the cost is almost independent of K. It is the cheapest of the
reductions in this package.

## Why it is compatible with the closed form SQQNN

The paper neuron is a linear model followed by tanh, and the closed form fit is
a linear least squares problem on the inverse activation of the targets. Several
target columns are independent problems solved with the same pseudo inverse
(`LlsNeuron` accepts a target matrix). Simplex coding only changes which
targets are fitted, vertices in place of indicators, and combines the outputs
with a classical inner product. Nothing in the quantum circuit changes. The
targets must lie in [-1, 1] because the closed form inverts tanh. Unit vertices
have all coordinates in that range, and the code asserts it.

## Measured results

Protocol: degree 1, stratified 5-fold cross validation with shuffling and seed
0, mean accuracy in percent. The collinear blobs are three Gaussian blobs on a
line (`collinear_blobs` in `tests/multiclass/blob_data.py`). Digits timing is a
fit on 1400 samples and a prediction on 397, single BLAS thread, median of 5
runs.

| data | one-versus-rest | simplex coding |
| --- | --- | --- |
| iris | 82.0 | 82.7 |
| digits | 93.3 | 93.6 |
| collinear blobs | 69.6 | 67.3 |
| collinear blobs, recall of the middle class | 8.7 | 2.0 |
| iris, degree 2 | not measured | 95.3 |
| digits, degree 2 | not measured | 95.2 |

| digits timing | fit | predict 397 samples |
| --- | --- | --- |
| one-versus-rest | 0.068 s | 0.0066 s |
| simplex coding | 0.008 s | 0.0010 s |

The margin matters. On digits at degree 1 the accuracy is 93.6 at margin 0.5,
92.4 at 0.9, 87.5 at 0.99 and about 54 at 1.0. At the border of the range the
inverse tanh of the targets is huge, so the fit is dominated by a few
saturated values. The default is 0.5, and margins from 0.05 to 0.7 differ by
less than 1.5 points on iris and digits.

## Limitations and decisions

- Simplex coding does not remove masking. It fits one linear map per output,
  so a middle class on a line is still lost (2.0 percent recall on the collinear
  blobs). A richer basis helps (degree 2 solves the blobs) and so does the
  discriminant reduction, see [discriminant.md](discriminant.md).
- The tanh neuron acts on every output separately, so the result can depend on
  the order of the classes. A regular simplex is symmetric, so for a linear
  regressor a renaming of the classes only rotates the targets and the
  predictions are unchanged (this is a test). With the tanh neuron it is not
  guaranteed.
- No `predict_proba`. The inner products are not calibrated probabilities, and a
  softmax over them would invent a calibration. Use the nested dichotomies or
  the discriminant reduction when probabilities are needed.
- The outputs are decoded in the tanh space of the regressor, because a generic
  regressor has no pre-activation. Decoding the pre-activation of the neuron
  gives the same accuracy within 1 point on iris and digits.
- Rejected: a fixed margin of 1. It is the textbook coding, but it is the worst
  case for the closed form, see above.
