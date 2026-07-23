# ML From Scratch

ML From Scratch is a small machine-learning library built from first principles with Python and NumPy. The goal is to make the core algorithms readable, testable, and educational rather than to wrap an existing ML framework.

## Supervised Learning : Linear Regression

The first implemented model is `LinearRegression`, found in [ml/linear_regression.py](ml/linear_regression.py). It supports two training strategies:

- `normal_equation`: a closed-form ordinary least squares solution.
- `gradient_descent`: batch gradient descent with a configurable learning rate, iteration limit, tolerance, and L2 regularization.

### How It Works

The model learns a linear function of the form:

$$
\hat{y} = Xw + b
$$

where `w` is the coefficient vector and `b` is the intercept. When `fit_intercept=True`, the intercept is handled separately and is never regularized.

For the normal-equation path, the model solves the regularized least-squares system directly. For the gradient-descent path, it iteratively updates the parameters to minimize mean squared error and stores the objective value after each iteration in `loss_history_`.

### What the Class Exposes

The public API is intentionally small:

- `fit(X, y)`: train the model on a 2D feature matrix and 1D target vector.
- `predict(X)`: return predictions for new samples.
- `score(X, y)`: return $R^2$.

After fitting, the model also exposes:

- `coefficients_`: learned weights.
- `intercept_`: learned intercept term.
- `loss_history_`: gradient-descent objective values, or a single final objective value for the closed-form path.
- `n_iter_`: number of optimization iterations performed.

## Example Usage

```python
import numpy as np

from ml.linear_regression import LinearRegression

X = np.array(
    [
        [1.0, 2.0],
        [2.0, 0.0],
        [3.0, 1.0],
        [4.0, 3.0],
    ]
)
y = np.array([5.0, 5.0, 8.0, 11.0])

model = LinearRegression(method="gradient_descent", learning_rate=0.1, max_iter=1000)
model.fit(X, y)

predictions = model.predict(X)
r2 = model.score(X, y)

print("intercept:", model.intercept_)
print("coefficients:", model.coefficients_)
print("r2:", r2)
print("predictions:", predictions)
```

## Testing

Run the Phase 1 test suite with:

```bash
python -m pytest tests/test_linear_regression.py
```

If you want the performance metrics printed during the run, use:

```bash
python -m pytest tests/test_linear_regression.py -s
```

The tests verify:

- the normal-equation solution against an analytical least-squares solution,
- gradient-descent convergence toward the closed-form result,
- correct handling of L2 regularization without penalizing the intercept,
- and validation errors for invalid input shapes.

## Performance and Metrics

For linear regression, the project currently evaluates both correctness and runtime:

- `score(X, y)` reports $R^2$.
- `loss_history_` shows optimization progress and final objective value.
- the tests-only helper in [tests/metrics.py](tests/metrics.py) prints fit time, prediction time, $R^2$, MSE, final objective, and iteration count.

This keeps performance reporting in the test layer rather than inside the library itself.
