 #Support Vector Machines (SVM)
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from sklearn import datasets
from sklearn.model_selection import train_test_split, GridSearchCV, cross_val_score
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score


# 1. Load Dataset

# Option 1: Load sklearn's Breast Cancer dataset
data = datasets.load_breast_cancer()
X = data.data
y = data.target

# Option 2: If you have a CSV file
# df = pd.read_csv("breast_cancer.csv")
# X = df.drop("target", axis=1).values
# y = df["target"].values

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Standardize features
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)


# 2. Train SVM (Linear Kernel)

svm_linear = SVC(kernel="linear", C=1.0)
svm_linear.fit(X_train, y_train)

y_pred_linear = svm_linear.predict(X_test)
print("Linear Kernel Accuracy:", accuracy_score(y_test, y_pred_linear))


# 3. Train SVM (RBF Kernel)

svm_rbf = SVC(kernel="rbf", C=1.0, gamma="scale")
svm_rbf.fit(X_train, y_train)

y_pred_rbf = svm_rbf.predict(X_test)
print("RBF Kernel Accuracy:", accuracy_score(y_test, y_pred_rbf))


# 4. Hyperparameter Tuning (GridSearchCV)

param_grid = {
    "C": [0.1, 1, 10, 100],
    "gamma": [1, 0.1, 0.01, 0.001],
    "kernel": ["rbf"]
}

grid = GridSearchCV(SVC(), param_grid, refit=True, cv=5, verbose=0)
grid.fit(X_train, y_train)

print("Best Parameters:", grid.best_params_)
print("Best CV Score:", grid.best_score_)

# Evaluate with best model
best_svm = grid.best_estimator_
y_pred_best = best_svm.predict(X_test)
print("Tuned Model Accuracy:", accuracy_score(y_test, y_pred_best))


# 5. Visualization (2D example with only 2 features)

# For visualization we use only first 2 features
X_vis = X_train[:, :2]
X_test_vis = X_test[:, :2]

svm_vis = SVC(kernel="rbf", C=1.0, gamma=0.5)
svm_vis.fit(X_vis, y_train)

# Create grid
x_min, x_max = X_vis[:, 0].min() - 1, X_vis[:, 0].max() + 1
y_min, y_max = X_vis[:, 1].min() - 1, X_vis[:, 1].max() + 1
xx, yy = np.meshgrid(np.linspace(x_min, x_max, 200),
                     np.linspace(y_min, y_max, 200))

Z = svm_vis.predict(np.c_[xx.ravel(), yy.ravel()])
Z = Z.reshape(xx.shape)

# Plot decision boundary
plt.contourf(xx, yy, Z, alpha=0.3)
plt.scatter(X_vis[:, 0], X_vis[:, 1], c=y_train, edgecolors='k')
plt.title("SVM with RBF Kernel (2D Visualization)")
plt.xlabel("Feature 1")
plt.ylabel("Feature 2")
plt.show()

