# ML From Scratch

ML From Scratch is a small machine-learning library built from first principles with Python and NumPy. The goal is to make the core algorithms readable, testable, and educational rather than to wrap an existing ML framework.

## Supervised Learning

### Linear Regression

The first implemented model is `LinearRegression`, found in [ml/linear_regression.py](ml/linear_regression.py). It supports two training strategies:

- `normal_equation`: a closed-form ordinary least squares solution.
- `gradient_descent`: batch gradient descent with a configurable learning rate, iteration limit, tolerance, and L2 regularization.

#### How It Works

The model learns a linear function of the form:

$$
\hat{y} = Xw + b
$$

where `w` is the coefficient vector and `b` is the intercept. When `fit_intercept=True`, the intercept is handled separately and is never regularized.

For the normal-equation path, the model solves the regularized least-squares system directly. For the gradient-descent path, it iteratively updates the parameters to minimize mean squared error and stores the objective value after each iteration in `loss_history_`.

#### What the Class Exposes

The public API is intentionally small:

- `fit(X, y)`: train the model on a 2D feature matrix and 1D target vector.
- `predict(X)`: return predictions for new samples.
- `score(X, y)`: return $R^2$.

After fitting, the model also exposes:

- `coefficients_`: learned weights.
- `intercept_`: learned intercept term.
- `loss_history_`: gradient-descent objective values, or a single final objective value for the closed-form path.
- `n_iter_`: number of optimization iterations performed.

#### Example Usage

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

### Logistic Regression

The second implemented model is `LogisticRegression`, found in [ml/logistic_regression.py](ml/logistic_regression.py). It is a binary classifier trained with batch gradient descent and optional L2 regularization.

#### How It Works

Logistic regression models the probability of class 1 with the sigmoid function:

$$
p(y=1 \mid x) = \sigma(Xw + b)
$$

where:

$$
\sigma(z) = \frac{1}{1 + e^{-z}}
$$

The implementation minimizes binary cross-entropy using gradient descent. To keep the optimization numerically stable, the sigmoid is evaluated in a branch-safe way and the loss computation clips predicted probabilities away from 0 and 1 before taking logarithms. As with linear regression, the intercept is excluded from L2 regularization.

#### What the Class Exposes

The public API mirrors the regression model but is classification-oriented:

- `fit(X, y)`: train the classifier on binary labels encoded as `0` and `1`.
- `predict_proba(X)`: return class probabilities with shape `(n_samples, 2)`.
- `predict(X)`: return hard class predictions.
- `score(X, y)`: return classification accuracy.

After fitting, the model also exposes:

- `coefficients_`: learned weights.
- `intercept_`: learned intercept term.
- `classes_`: the class labels seen during training.
- `loss_history_`: binary cross-entropy values from gradient descent.
- `n_iter_`: number of optimization iterations performed.

#### Example Usage

```python
import numpy as np

from ml.logistic_regression import LogisticRegression

X = np.array(
    [
        [-2.0, -1.0],
        [-1.5, -0.5],
        [-1.0, -1.5],
        [-0.5, -1.0],
        [1.0, 1.2],
        [1.5, 0.8],
        [2.0, 1.5],
        [2.5, 2.0],
    ]
)
y = np.array([0, 0, 0, 0, 1, 1, 1, 1])

model = LogisticRegression(learning_rate=0.2, max_iter=5000, tolerance=1e-10)
model.fit(X, y)

probabilities = model.predict_proba(X)
predictions = model.predict(X)
accuracy = model.score(X, y)

print("intercept:", model.intercept_)
print("coefficients:", model.coefficients_)
print("probabilities:", probabilities)
print("predictions:", predictions)
print("accuracy:", accuracy)
```

### K-Nearest Neighbors (KNN)

The third implemented model is `KNNClassifier`, found in [ml/knn.py](ml/knn.py). It is a non-parametric classifier that predicts labels based on nearby training examples in feature space.

#### How It Works

KNN does not learn model weights during training. Instead:

- `fit` stores the training features and labels.
- for each query point, Euclidean distance is computed to every training point,
- the `k` closest samples are selected,
- the predicted class is the majority label among those neighbors.

Tie handling is deterministic: when two or more labels are tied, the smallest label is selected.

#### What the Class Exposes

The public API is intentionally simple:

- `fit(X, y)`: store training data for nearest-neighbor lookup.
- `predict(X)`: return predicted class labels.
- `score(X, y)`: return classification accuracy.

After fitting, the model also exposes:

- `classes_`: sorted unique class labels seen during training.

#### Example Usage

```python
import numpy as np

from ml.knn import KNNClassifier

X_train = np.array(
    [
        [0.0, 0.0],
        [0.0, 1.0],
        [1.0, 0.0],
        [1.0, 1.0],
        [4.0, 4.0],
        [4.0, 5.0],
        [5.0, 4.0],
        [5.0, 5.0],
    ]
)
y_train = np.array([0, 0, 0, 0, 1, 1, 1, 1])

X_test = np.array([[0.2, 0.1], [4.7, 4.8], [0.9, 0.8]])

model = KNNClassifier(n_neighbors=3)
model.fit(X_train, y_train)

predictions = model.predict(X_test)
accuracy = model.score(X_test, np.array([0, 1, 0]))

print("predictions:", predictions)
print("accuracy:", accuracy)
```

### Decision Tree

The fourth implemented model is `DecisionTreeClassifier`, found in [ml/decision_tree.py](ml/decision_tree.py). It is a binary classification tree built from scratch using Gini impurity and recursive partitioning.

#### How It Works

The tree learns a sequence of threshold-based splits. At each node it:

- computes the Gini impurity of the current labels,
- evaluates candidate thresholds for every feature,
- measures impurity reduction for each split,
- chooses the best split,
- and recursively builds left and right children.

The implementation stops splitting when one of the stopping criteria is met:

- maximum depth reached,
- not enough samples to split,
- or the node is already pure.

Leaf nodes store the majority class. If multiple classes tie, the smallest label is chosen deterministically.

#### What the Class Exposes

The public API is intentionally small:

- `fit(X, y)`: build the tree from labeled training data.
- `predict(X)`: return class predictions by traversing the tree.
- `score(X, y)`: return classification accuracy.

After fitting, the model also exposes:

- `root_`: the root node of the tree,
- `classes_`: the sorted unique class labels seen during training,
- `n_features_in_`: the number of input features used during fitting.

#### Example Usage

```python
import numpy as np

from ml.decision_tree import DecisionTreeClassifier

X = np.array(
    [
        [1.0, 0.0],
        [2.0, 0.0],
        [3.0, 0.0],
        [4.0, 0.0],
        [5.0, 0.0],
        [6.0, 0.0],
    ]
)
y = np.array([0, 0, 0, 1, 1, 1])

model = DecisionTreeClassifier(max_depth=2, min_samples_split=2, min_samples_leaf=1)
model.fit(X, y)

predictions = model.predict(X)
accuracy = model.score(X, y)

print("predictions:", predictions)
print("accuracy:", accuracy)
print("root feature:", model.root_.feature_index)
print("root threshold:", model.root_.threshold)
```

### Random Forest

The fifth implemented model is `RandomForestClassifier`, found in [ml/random_forest.py](ml/random_forest.py). It is an ensemble classifier that combines multiple decision trees trained on bootstrap samples and random feature subsets.

#### How It Works

Each tree in the forest is trained on a bootstrapped version of the training set, which means samples are drawn with replacement. To reduce correlation between trees, each tree also sees only a random subset of the available features. At prediction time, the trees vote for the final class label and the majority label is returned. Ties are resolved deterministically by taking the smallest label among the tied winners.

This is the classic random-forest pattern:

1. bootstrap the data,
2. sample a random feature subspace,
3. train a decision tree,
4. repeat for many trees,
5. aggregate predictions by majority vote.

#### What the Class Exposes

The public API stays consistent with the other classifiers:

- `fit(X, y)`: train the forest on labeled data.
- `predict(X)`: return class predictions by majority vote.
- `score(X, y)`: return classification accuracy.

After fitting, the model also exposes:

- `estimators_`: the fitted decision trees,
- `feature_indices_`: the feature subset used by each tree,
- `classes_`: the sorted unique class labels seen during training,
- `n_features_in_`: the number of input features used during fitting.

#### Example Usage

```python
import numpy as np

from ml.random_forest import RandomForestClassifier

X = np.array(
    [
        [0.0, 0.1],
        [0.2, 0.3],
        [1.0, 0.9],
        [1.2, 1.1],
        [2.0, 2.1],
        [2.2, 2.0],
    ]
)
y = np.array([0, 0, 1, 1, 2, 2])

model = RandomForestClassifier(
    n_estimators=25,
    max_depth=4,
    max_features="sqrt",
    random_state=42,
)
model.fit(X, y)

predictions = model.predict(X)
accuracy = model.score(X, y)

print("predictions:", predictions)
print("accuracy:", accuracy)
print("number of trees:", len(model.estimators_))
```

## Unsupervised Learning

The first implemented unsupervised model is K-Means clustering, found in [ml/kmeans.py](ml/kmeans.py).

### K-Means Clustering

The sixth implemented model is `KMeans`, found in [ml/kmeans.py](ml/kmeans.py). It is an unsupervised clustering algorithm that partitions data into a fixed number of groups by minimizing within-cluster squared distances.

#### How It Works

The implementation follows Lloyd's algorithm with k-means++ initialization:

1. choose the first centroid at random,
2. choose the remaining centroids with probability proportional to squared distance from the nearest existing centroid,
3. assign each sample to its nearest centroid,
4. recompute each centroid as the mean of its assigned samples,
5. repeat until the centroids stop moving or `max_iter` is reached.

The model uses Euclidean distance throughout and stores the final cluster assignments together with the training inertia.

#### What the Class Exposes

The public API is small and predictable:

- `fit(X)`: learn cluster centers from unlabeled data.
- `predict(X)`: assign each sample to its nearest cluster.
- `transform(X)`: return distances from each sample to each cluster center.
- `fit_predict(X)`: fit the model and return the training assignments.

After fitting, the model also exposes:

- `cluster_centers_`: the learned centroid coordinates,
- `labels_`: the training cluster assignments,
- `inertia_`: the final within-cluster sum of squares,
- `n_iter_`: number of Lloyd iterations performed,
- `n_features_in_`: the number of input features used during fitting.

#### Example Usage

```python
import numpy as np

from ml.kmeans import KMeans

X = np.array(
    [
        [1.0, 1.0],
        [1.2, 0.8],
        [0.9, 1.1],
        [4.0, 4.2],
        [4.1, 3.9],
        [3.8, 4.1],
    ]
)

model = KMeans(n_clusters=2, max_iter=100, tol=1e-6, random_state=42)
model.fit(X)

clusters = model.predict(X)
distances = model.transform(X)

print("clusters:", clusters)
print("centers:", model.cluster_centers_)
print("inertia:", model.inertia_)
print("distances:", distances)
```

### Principal Component Analysis

The second implemented unsupervised model is `PCA`, found in [ml/pca.py](ml/pca.py). It reduces dimensionality by projecting data onto the directions of maximum variance.

#### How It Works

The implementation centers the data, computes its singular value decomposition, and keeps the leading principal directions. These directions are orthogonal, ordered by explained variance, and can be used to project data into a lower-dimensional space and reconstruct it back into the original feature space.

The model is fitted with the standard PCA workflow:

1. center the input features,
2. compute the singular vectors of the centered matrix,
3. keep the top `n_components` directions,
4. project data using those directions,
5. optionally reconstruct with `inverse_transform`.

#### What the Class Exposes

The public API is compact:

- `fit(X)`: learn principal components from unlabeled data.
- `transform(X)`: project data onto the learned components.
- `inverse_transform(X)`: reconstruct data from the component space.
- `fit_transform(X)`: fit the model and return the projected data.

After fitting, the model also exposes:

- `components_`: the learned principal directions,
- `mean_`: the feature-wise mean used for centering,
- `explained_variance_`: variance captured by each retained component,
- `explained_variance_ratio_`: fraction of total variance per component,
- `singular_values_`: singular values corresponding to the retained directions,
- `n_components_`: the number of retained components,
- `n_features_in_`: the number of input features used during fitting.

#### Example Usage

```python
import numpy as np

from ml.pca import PCA

X = np.array(
    [
        [2.5, 2.4, 0.5],
        [0.5, 0.7, 0.2],
        [2.2, 2.9, 0.4],
        [1.9, 2.2, 0.1],
        [3.1, 3.0, 0.8],
        [2.3, 2.7, 0.3],
    ]
)

model = PCA(n_components=2)
model.fit(X)

projected = model.transform(X)
reconstructed = model.inverse_transform(projected)

print("projected:", projected)
print("components:", model.components_)
print("explained variance ratio:", model.explained_variance_ratio_)
print("reconstructed:", reconstructed)
```

## Testing

Run the Phase 1 test suite with:

```bash
python -m pytest tests/test_linear_regression.py
```

Run the Phase 2 test suite with:

```bash
python -m pytest tests/test_logistic_regression.py
```

Run the Phase 3 test suite with:

```bash
python -m pytest tests/test_knn.py
```

Run the Phase 4 test suite with:

```bash
python -m pytest tests/test_decision_tree.py
```

Run the Phase 5 test suite with:

```bash
python -m pytest tests/test_random_forest.py
```

Run the Phase 6 test suite with:

```bash
python -m pytest tests/test_kmeans.py
```

Run the Phase 7 test suite with:

```bash
python -m pytest tests/test_pca.py
```

If you want the performance metrics printed during the run, use `-s`:

```bash
python -m pytest tests/test_linear_regression.py -s
python -m pytest tests/test_logistic_regression.py -s
python -m pytest tests/test_knn.py -s
python -m pytest tests/test_decision_tree.py -s
python -m pytest tests/test_random_forest.py -s
python -m pytest tests/test_kmeans.py -s
python -m pytest tests/test_pca.py -s
```

The tests verify:

- the normal-equation solution against an analytical least-squares solution,
- gradient-descent convergence toward the closed-form result,
- correct handling of L2 regularization without penalizing the intercept,
- validation errors for invalid input shapes,
- logistic-regression convergence on a small binary classification dataset,
- correct probability output shapes and label predictions,
- validation errors for invalid binary-label inputs,
- KNN predictions on a structured synthetic dataset,
- deterministic tie-breaking behavior,
- validation errors for invalid shapes and invalid k values,
- Decision tree predictions on a hand-checkable threshold dataset,
- max-depth stopping behavior,
- and validation errors for invalid inputs and invalid depth values.
- Random forest predictions on a noisy non-linear dataset,
- bootstrap and feature-subspace ensemble behavior,
- deterministic seeding and validation errors for invalid parameters,
- and held-out accuracy on a realistic synthetic benchmark.
- K-means clustering on a multi-cluster synthetic dataset,
- centroid initialization and Lloyd-iteration behavior,
- deterministic seeding and validation errors for invalid clustering parameters,
- and adjusted Rand score plus inertia on a held-out split.
- PCA dimensionality reduction on a correlated synthetic dataset,
- orthogonal principal components and inverse reconstruction behavior,
- deterministic validation errors for invalid component counts and shapes,
- and reconstruction error plus explained variance on a held-out split.

## Performance and Metrics

For the current implementation, the project evaluates both correctness and runtime through the tests layer instead of the library layer. Each model test uses a deterministic train/test split so the printed metrics reflect held-out performance rather than training-set memorization. The test datasets are generated in the test layer, and scikit-learn is used there only for dataset generation and light preprocessing where appropriate.

The reusable helper in [tests/metrics.py](tests/metrics.py) prints the following during `pytest -s` runs:

- `fit_time_sec`
- `predict_time_sec`
- `train_r2` and `test_r2` for linear regression
- `train_mse` and `test_mse` for linear regression
- `train_accuracy` and `test_accuracy` for classification models
- `final_objective` or `final_loss`
- `iterations`

These are the measured values from the current synthetic test runs:

| Model               |   Fit time | Predict time |                  Train metric |                   Test metric | Final loss/objective | Iterations |
| ------------------- | ---------: | -----------: | ----------------------------: | ----------------------------: | -------------------: | ---------: |
| Linear regression   | 0.001509 s |   0.000007 s |              $R^2 = 0.909546$ |              $R^2 = 0.876207$ |             0.734535 |        151 |
| Logistic regression | 0.207385 s |   0.000050 s |           Accuracy = 0.969643 |           Accuracy = 0.979167 |             0.130357 |       5000 |
| KNN classifier      | 0.000013 s |   0.001099 s |           Accuracy = 0.921429 |           Accuracy = 0.850000 |                  n/a |       None |
| Decision tree       | 0.040213 s |   0.000096 s |           Accuracy = 0.892857 |           Accuracy = 0.833333 |                  n/a |       None |
| Random forest       | 0.570637 s |   0.004592 s |           Accuracy = 0.945238 |           Accuracy = 0.922222 |                  n/a |       None |
| K-means clustering  | 0.001237 s |   0.000046 s |                ARI = 1.000000 |                ARI = 1.000000 |            11.831401 |          2 |
| PCA                 | 0.001457 s |   0.000011 s | Reconstruction MSE = 0.229751 | Reconstruction MSE = 0.221599 |             0.770249 |       None |

The linear-regression metrics come from the gradient-descent test in [tests/test_linear_regression.py](tests/test_linear_regression.py), the logistic-regression metrics come from [tests/test_logistic_regression.py](tests/test_logistic_regression.py), the KNN metrics come from [tests/test_knn.py](tests/test_knn.py), and the decision-tree metrics come from [tests/test_decision_tree.py](tests/test_decision_tree.py). This keeps performance reporting transparent and grounded in the actual implementation.

The random-forest metrics come from [tests/test_random_forest.py](tests/test_random_forest.py), using the same deterministic held-out evaluation workflow.

The k-means metrics come from [tests/test_kmeans.py](tests/test_kmeans.py), and the test prints adjusted Rand scores together with inertia instead of a supervised accuracy metric.

The PCA metrics come from [tests/test_pca.py](tests/test_pca.py), and the test prints reconstruction error together with cumulative explained variance.

The evaluation workflow is:

1. Generate or load a synthetic dataset in the test layer.
2. Split the data deterministically into training and held-out test sets.
3. Fit the model only on the training portion.
4. Print training and test metrics with the shared helper in [tests/metrics.py](tests/metrics.py).
5. Assert the model meets a realistic performance threshold on the held-out split.

This gives a clearer picture of how each implementation behaves on unseen data, while still keeping the benchmarks small, reproducible, and easy to run locally.
