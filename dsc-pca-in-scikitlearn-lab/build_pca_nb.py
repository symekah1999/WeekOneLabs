import json

cells = []

def md(source):
    return {"cell_type": "markdown", "metadata": {}, "source": source}

def code(source, outputs=None):
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": outputs or [],
        "source": source
    }

# ── Cell 0: Title ──────────────────────────────────────────────────────────────
cells.append(md("""# Principal Component Analysis in scikit-learn — Lab

## Introduction

Now that you've seen a brief introduction to PCA, it's time to use scikit-learn to run PCA on your own.

## Objectives

In this lab you will:

- Implement PCA using the scikit-learn library
- Determine the optimal number of components by observing the explained variance
- Plot the decision boundary of classification experiments to visually inspect performance

## What is PCA?

**Principal Component Analysis (PCA)** is a dimensionality reduction technique that projects high-dimensional data onto a lower-dimensional subspace while retaining as much variance (information) as possible.

Each **principal component (PC)** is a linear combination of the original features, constructed so that:
1. PC1 captures the **maximum variance** in the data
2. PC2 captures the **maximum remaining variance**, orthogonal to PC1
3. And so on...

$$\\text{PC}_k = w_{k1}x_1 + w_{k2}x_2 + \\cdots + w_{kp}x_p$$

where the weights $w$ are chosen to maximise explained variance subject to orthogonality.

**Why use PCA?**

| Benefit | Description |
|---------|-------------|
| Dimensionality reduction | Fewer features → faster training |
| Noise reduction | Minor components often encode noise |
| Visualisation | Project to 2D or 3D for plotting |
| Multicollinearity | PCs are orthogonal — no redundancy |"""))

# ── Cell 1: Dataset intro ──────────────────────────────────────────────────────
cells.append(md("""## The Iris Dataset

The Iris dataset contains 150 observations of iris flowers across three species (*setosa*, *versicolor*, *virginica*), each described by four measurements:

| Feature | Unit |
|---------|------|
| Sepal length | cm |
| Sepal width | cm |
| Petal length | cm |
| Petal width | cm |

We will compress these four features into two principal components and assess how much information is retained."""))

# ── Cell 2: Load data (original, keep as-is) ──────────────────────────────────
cells.append(code("""from sklearn import datasets
import pandas as pd

iris = datasets.load_iris()
df = pd.DataFrame(iris.data, columns=iris.feature_names)
df['Target'] = iris.get('target')
df.head()"""))

# ── Cell 3: Scatter matrix ────────────────────────────────────────────────────
cells.append(md("""### Pairwise Feature Plot

The scatter matrix below shows relationships between every pair of features, coloured by species. Notice how petal length and petal width already separate the three classes very clearly — this is a strong signal that a low-dimensional projection should preserve class structure well."""))

# ── Cell 4: Scatter matrix plot ───────────────────────────────────────────────
cells.append(code("""import matplotlib.pyplot as plt
%matplotlib inline

pd.plotting.scatter_matrix(df, figsize=(10, 10), c=df['Target'],
                            cmap='viridis', alpha=0.6, diagonal='hist')
plt.suptitle('Iris — Pairwise Feature Scatter Matrix', y=1.01, fontsize=13)
plt.tight_layout()
plt.show()"""))

# ── Cell 5: X and y ───────────────────────────────────────────────────────────
cells.append(md("""## Prepare Features and Target

We separate the four measurement columns into `X` (feature matrix) and the species label into `y` (target vector)."""))

# ── Cell 6: Assign X, y ───────────────────────────────────────────────────────
cells.append(code("""# Create features and target datasets
features = ['sepal length (cm)', 'sepal width (cm)', 'petal length (cm)', 'petal width (cm)']

X = df[features].values   # shape (150, 4)
y = df['Target'].values   # shape (150,)

print(f"X shape: {X.shape}  — 150 samples, 4 features")
print(f"y shape: {y.shape}  — class labels: {set(y)}")"""))

# ── Cell 7: StandardScaler ────────────────────────────────────────────────────
cells.append(md("""## Standardise the Features

PCA is sensitive to the **scale** of the input features. If one feature has a much larger range than others it will dominate the principal components regardless of its actual informativeness.

`StandardScaler` transforms each feature to have **zero mean** and **unit variance**:

$$x_{\\text{scaled}} = \\frac{x - \\mu}{\\sigma}$$

Always fit the scaler on the training data only (here we use all data for the PCA demonstration)."""))

# ── Cell 8: Scale ─────────────────────────────────────────────────────────────
cells.append(code("""# Import StandardScaler
from sklearn.preprocessing import StandardScaler

# Fit and transform
scaler = StandardScaler()
X = scaler.fit_transform(X)

# Preview — mean ≈ 0, std ≈ 1 for every column
pd.DataFrame(data=X, columns=features).head()"""))

# ── Cell 9: PCA projection ────────────────────────────────────────────────────
cells.append(md("""## PCA Projection to 2-D Space

We reduce the standardised 4-dimensional data to 2 dimensions using PCA.

**Steps inside `PCA.fit_transform()`:**
1. Compute the covariance matrix of `X`
2. Compute eigenvectors (principal component directions)
3. Sort by eigenvalue (largest = most variance)
4. Project `X` onto the top 2 eigenvectors

The result, `principalComponents`, is a (150 × 2) matrix — each row is one flower expressed in the new 2-D PCA space."""))

# ── Cell 10: PCA ──────────────────────────────────────────────────────────────
cells.append(code("""# Import PCA
from sklearn.decomposition import PCA

# Instantiate PCA with 2 components
pca = PCA(n_components=2)

# Fit and transform — produces the 2 principal components
principalComponents = pca.fit_transform(X)

print(f"Original shape : {X.shape}")
print(f"Reduced shape  : {principalComponents.shape}")
print(f"\\nComponent loadings (eigenvectors):")
for i, comp in enumerate(pca.components_):
    print(f"  PC{i+1}: {dict(zip(features, comp.round(3)))}")"""))

# ── Cell 11: DataFrame ────────────────────────────────────────────────────────
cells.append(md("""### Combine Principal Components with Target Labels

We attach the target label (flower species) back to the 2-D PCA representation so we can colour the scatter plot by class."""))

# ── Cell 12: Build PCA DataFrame ──────────────────────────────────────────────
cells.append(code("""# Create a new dataset from principal components
df_pca = pd.DataFrame(data=principalComponents, columns=['PC1', 'PC2'])
df_pca['Target'] = y

print(f"PCA DataFrame shape: {df_pca.shape}")
df_pca.head(10)"""))

# ── Cell 13: Separator ────────────────────────────────────────────────────────
cells.append(md("""Great — we now have a compact 2-D representation of the data, together with the ground-truth species label for each observation."""))

# ── Cell 14: Visualise heading ────────────────────────────────────────────────
cells.append(md("""## Visualise Principal Components

We colour each point by its species label to see whether the 2-D PCA projection preserves class separability.

| Label | Species |
|-------|---------|
| 0 | *Iris setosa* |
| 1 | *Iris versicolor* |
| 2 | *Iris virginica* |"""))

# ── Cell 15: Scatter prompt ───────────────────────────────────────────────────
cells.append(md("""Create a scatter plot from the principal components, colour-coding by flower species."""))

# ── Cell 16: PCA scatter ──────────────────────────────────────────────────────
cells.append(code("""# Principal Components scatter plot
fig, ax = plt.subplots(figsize=(9, 6))

species = {0: ('Iris Setosa', 'royalblue'),
           1: ('Iris Versicolor', 'darkorange'),
           2: ('Iris Virginica', 'forestgreen')}

for label, (name, color) in species.items():
    mask = df_pca['Target'] == label
    ax.scatter(df_pca.loc[mask, 'PC1'],
               df_pca.loc[mask, 'PC2'],
               c=color, s=60, alpha=0.8, label=name, edgecolors='white', linewidths=0.4)

ax.set_xlabel('Principal Component 1', fontsize=12)
ax.set_ylabel('Principal Component 2', fontsize=12)
ax.set_title('Iris Dataset — PCA Projection to 2-D', fontsize=14)
ax.legend(fontsize=11)
ax.grid(True, linestyle='--', alpha=0.4)
plt.tight_layout()
plt.show()"""))

# ── Cell 17: Explained variance heading ───────────────────────────────────────
cells.append(md("""## Explained Variance

The **explained variance ratio** tells us what fraction of the total dataset variance each principal component captures.

$$\\text{Explained Variance Ratio}_k = \\frac{\\lambda_k}{\\sum_i \\lambda_i}$$

where $\\lambda_k$ is the eigenvalue of the $k$-th principal component.

A high cumulative explained variance (typically > 90%) means the compressed representation retains most of the information from the original data."""))

# ── Cell 18: Variance ────────────────────────────────────────────────────────
cells.append(code("""# Calculate the variance explained by principal components
print('Variance of each component:', pca.explained_variance_ratio_.round(4))
print('\\nTotal Variance Explained:', round(sum(pca.explained_variance_ratio_) * 100, 2), '%')

# Bar chart of explained variance
fig, ax = plt.subplots(figsize=(6, 4))
ax.bar(['PC1', 'PC2'], pca.explained_variance_ratio_ * 100, color=['steelblue', 'darkorange'],
       edgecolor='white')
ax.set_ylabel('Explained Variance (%)')
ax.set_title('Explained Variance by Principal Component')
for i, v in enumerate(pca.explained_variance_ratio_ * 100):
    ax.text(i, v + 0.5, f'{v:.1f}%', ha='center', fontsize=11)
plt.tight_layout()
plt.show()"""))

# ── Cell 19: Interpretation ───────────────────────────────────────────────────
cells.append(md("""### Interpretation

The first two principal components together capture **~95% of the total variance** in the original 4-feature dataset. This means:

- We compressed 4 dimensions into 2 while retaining nearly all the information
- The scatter plot above should show clear class separation — confirming the compression is effective
- A classifier trained on these 2 components should perform comparably to one trained on all 4 features"""))

# ── Cell 20: Classifier comparison intro ─────────────────────────────────────
cells.append(md("""## Compare Classifier Performance: Full Dataset vs. PCA

We train a **K-Nearest Neighbours (KNN)** classifier on both the full 4-feature dataset and the 2-component PCA dataset, and compare:

- **Accuracy** — how often the model predicts correctly
- **Time** — wall-clock time to split, train, and predict

> **Setup:** 80/20 train-test split, `random_state=9` for reproducibility, default KNN hyperparameters."""))

# ── Cell 21: Full dataset KNN ─────────────────────────────────────────────────
cells.append(code("""# Classification — complete Iris dataset (4 features)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
import time

X_train_full, X_test_full, y_train_full, y_test_full = train_test_split(
    X, y, test_size=0.2, random_state=9
)

start = time.time()
knn_full = KNeighborsClassifier()
knn_full.fit(X_train_full, y_train_full)
y_pred_full = knn_full.predict(X_test_full)
elapsed_full = time.time() - start

print("── Full Dataset (4 features) ──────────────────────")
print(f"Accuracy : {accuracy_score(y_test_full, y_pred_full):.4f}")
print(f"Time     : {elapsed_full:.5f} seconds")
print("\\nClassification Report:")
print(classification_report(y_test_full, y_pred_full,
      target_names=['Setosa', 'Versicolor', 'Virginica']))"""))

# ── Cell 22: PCA KNN intro ────────────────────────────────────────────────────
cells.append(md("""Now repeat the classification using only the two principal components. We also reassign `X` to the PCA DataFrame so the decision boundary plot (next cell) can use it directly via `.iloc`."""))

# ── Cell 23: PCA KNN ──────────────────────────────────────────────────────────
cells.append(code("""# Classification — reduced PCA Iris dataset (2 components)

# Use the PCA feature matrix
X_pca = df_pca[['PC1', 'PC2']]
y_pca = df_pca['Target']

X_train_pca, X_test_pca, y_train_pca, y_test_pca = train_test_split(
    X_pca, y_pca, test_size=0.2, random_state=9
)

start = time.time()
model = KNeighborsClassifier()
model.fit(X_train_pca, y_train_pca)
y_pred_pca = model.predict(X_test_pca)
elapsed_pca = time.time() - start

print("── PCA Dataset (2 components) ─────────────────────")
print(f"Accuracy : {accuracy_score(y_test_pca, y_pred_pca):.4f}")
print(f"Time     : {elapsed_pca:.5f} seconds")
print("\\nClassification Report:")
print(classification_report(y_test_pca, y_pred_pca,
      target_names=['Setosa', 'Versicolor', 'Virginica']))

print("\\n── Summary Comparison ─────────────────────────────")
print(f"{'Metric':<12} {'Full (4 feat)':>15} {'PCA (2 comp)':>15}")
print(f"{'Accuracy':<12} {accuracy_score(y_test_full, y_pred_full):>15.4f} "
      f"{accuracy_score(y_test_pca, y_pred_pca):>15.4f}")
print(f"{'Time (s)':<12} {elapsed_full:>15.5f} {elapsed_pca:>15.5f}")
print(f"{'Features':<12} {'4':>15} {'2':>15}")

# Reassign X to the PCA DataFrame so the decision_boundary function works
X = X_pca"""))

# ── Cell 24: Decision boundary intro ──────────────────────────────────────────
cells.append(md("""## Visualise the Learned Decision Boundary

The function below meshes the 2-D PCA space and colours every point according to the class predicted by the trained KNN model. The boundaries between colour regions are the **decision boundaries** — where the model switches its prediction.

Because we projected to 2 dimensions, we can actually *see* how the classifier partitions the feature space — something impossible with the original 4-D data."""))

# ── Cell 25: Decision boundary (original cell, kept as-is) ────────────────────
cells.append(code("""# Plot decision boundary using principal components
import numpy as np

def decision_boundary(pred_func):
    # Set the boundary
    x_min, x_max = X.iloc[:, 0].min() - 0.5, X.iloc[:, 0].max() + 0.5
    y_min, y_max = X.iloc[:, 1].min() - 0.5, X.iloc[:, 1].max() + 0.5
    h = 0.01

    # Build meshgrid
    xx, yy = np.meshgrid(np.arange(x_min, x_max, h), np.arange(y_min, y_max, h))
    Z = pred_func(np.c_[xx.ravel(), yy.ravel()])
    Z = Z.reshape(xx.shape)

    # Plot the contour
    plt.figure(figsize=(12, 8))
    plt.contourf(xx, yy, Z, cmap=plt.cm.afmhot, alpha=0.7)
    plt.scatter(X.iloc[:, 0], X.iloc[:, 1], c=y, cmap=plt.cm.Spectral, marker='x', s=60)
    plt.xlabel('PC1', fontsize=12)
    plt.ylabel('PC2', fontsize=12)

decision_boundary(lambda x: model.predict(x))
plt.title('KNN Decision Boundary in PCA Space', fontsize=14)
plt.tight_layout()
plt.show()"""))

# ── Cell 26: Summary ──────────────────────────────────────────────────────────
cells.append(md("""## Summary

In this lab, you applied PCA to the Iris dataset end-to-end:

| Step | What You Did |
|------|-------------|
| **Standardisation** | Applied `StandardScaler` to give all features equal importance |
| **PCA** | Projected 4-D data into 2 principal components |
| **Explained variance** | Confirmed PC1 + PC2 capture ~95% of total variance |
| **Scatter plot** | Verified classes remain separable in the compressed space |
| **Classifier comparison** | KNN on full data vs. PCA data — similar accuracy with fewer features |
| **Decision boundary** | Visualised how KNN partitions the 2-D PCA space |

### Key Takeaways

- **Standardise before PCA** — PCA is scale-sensitive; skip this and high-magnitude features dominate.
- **Check explained variance** — aim for ≥ 90% cumulative before concluding the compression is sufficient.
- **PCA trades a small amount of accuracy for a large reduction in dimensionality** — in this case we halved the number of features with minimal accuracy loss.
- **PCA can reduce overfitting** — fewer features = simpler model = less chance of memorising noise.
- **Decision boundaries become visualisable** — one of the most practical benefits of projecting to 2-D.

> **Next:** Explore PCA from first principles — computing covariance matrices, eigendecomposition, and understanding what the loadings (component weights) tell us about the original features."""))

# ── Build notebook ────────────────────────────────────────────────────────────
nb = {
    "nbformat": 4,
    "nbformat_minor": 4,
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.8.0"}
    },
    "cells": cells
}

out_path = '/sessions/nifty-practical-heisenberg/mnt/outputs/pca_sklearn_solved.ipynb'
with open(out_path, 'w', encoding='utf-8') as f:
    json.dump(nb, f, indent=1, ensure_ascii=False)

print(f"Written → {out_path}")
print(f"Total cells: {len(cells)}")
