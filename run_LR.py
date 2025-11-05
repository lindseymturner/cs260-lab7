"""
Top level comment: be sure to include the purpose/contents of this file
as well as the author(s)

Purpose:
  - Train a custom logistic regression model (SGD) on a CSV training set.
  - Evaluate on a CSV test set: print confusion matrix and accuracy.
  - Train a scikit-learn baseline model for comparison.
  - For the Challenger dataset (1-D temperature), produce challenger.pdf
    showing training points, the fitted sigmoid over the *training* range,
    and the single test point.
Author: Lindsey Turner
Date: November 5 2025

"""

import argparse
import numpy as np
from LogisticRegression import LogisticRegression as LR
from sklearn.linear_model import LogisticRegression as SkLR
import matplotlib.pyplot as plt

def parse_args():
    """Parse command line arguments (train and test csv files)."""
    parser = argparse.ArgumentParser(prog="run ROC",
        description='run ROC curve evaluation on test dataset')

    parser.add_argument('-r', '--train_filename', type=str, required=True,
        help='path to train csv file')
    parser.add_argument('-e', '--test_filename',  type=str, required=True,
        help='path to test csv file')
    parser.add_argument('-a', '--alpha', type=float, required=True, help='learning rate for LR model')

    return parser.parse_args()

def read_csv(file_path):
    """
    Read a CSV with numeric features and a binary label in the last column.

    Args:      file_path: str path to CSV file
    
    Returns:
      X: np.ndarray shape (n_samples, n_features)
      y: np.ndarray shape (n_samples,)
    
    """
    
    read_data = open(file_path, 'r')
    X = []
    y = []
    line = read_data.readline()  # skip header
    while line:
        row = line.split(',')
        X.append([float(val) for val in row[:-1]])
        y.append(int(row[-1]))
        line = read_data.readline()
    return np.array(X), np.array(y)

def confusion_and_accuracy(y_true, y_pred, K):
    """Return (confusion_matrix, accuracy, correct_count) for K classes."""
    M = [[0]*K for _ in range(K)]
    correct = 0
    for t,p in zip(y_true, y_pred):
        M[t][p] += 1
        correct += int(t == p)
    acc = correct / len(y_true)
    return M, acc, correct

def print_confusion(M, title="Confusion matrix"):
    """print a confusion matrix with class indices as headers."""
    K = len(M)
    print(f"\n{title}\n      prediction")
    print("    " + " ".join(f"{j:>3}" for j in range(K)))
    print("   " + "-"*(4*K-1))
    for i in range(K):
        row = " ".join(f"{M[i][j]:>3}" for j in range(K))
        print(f"{i:>2}| {row}")

def run_sklearn_baseline(X_train, y_train, X_test, y_test):
    """Train and evaluate scikit-learn's LogisticRegression on raw features."""
    sk_model = SkLR(solver='liblinear', max_iter=1000, random_state=0)
    sk_model.fit(X_train, y_train)
    y_pred = sk_model.predict(X_test)

    M, acc, correct = confusion_and_accuracy(y_test, y_pred, K=2)
    print(f"\n[sklearn] Accuracy: {acc:.4f} ({correct}/{len(y_test)})")
    print_confusion(M, title="[sklearn] Confusion matrix")

    y_prob = sk_model.predict_proba(X_test)[:, 1]
    return sk_model, y_pred, y_prob

def sigmoid(z):
    return 1 / (1 + np.exp(-z))


def main():
    inputs = parse_args()
    if inputs.alpha <= 0:
        raise ValueError("Learning rate must be positive.")
    print(inputs.train_filename)
    print(inputs.test_filename)
    print(inputs.alpha)
    X_train, y_train = read_csv(inputs.train_filename)
    X_test, y_test = read_csv(inputs.test_filename)
    print(X_test, y_test)

    fake_ones = np.ones((X_train.shape[0], 1))
    new_X_train = np.concatenate((fake_ones, X_train), axis=1)
    model = LR(new_X_train, y_train, inputs.alpha)
    print(model.weights)
    fake_ones_test = np.ones((X_test.shape[0], 1))
    new_X_test = np.concatenate((fake_ones_test, X_test), axis=1)
    predictions_prob = model.logistic_function(new_X_test)
    predictions = [1 if prob >= 0.5 else 0 for prob in predictions_prob]
    M, acc, correct = confusion_and_accuracy(y_test, predictions, 2)
    print(f"\nAccuracy: {acc:.4f} ({correct}/{len(y_test)})")
    print_confusion(M)

    run_sklearn_baseline(X_train, y_train, X_test, y_test)

    # --- Simple Challenger visualization  ---
    # Only run this if the dataset is 1-D (Challenger)
    if X_train.shape[1] == 1:
        # 1) Scatter the actual training labels as dots at y=0/1
        plt.figure(figsize=(7, 4))
        plt.scatter(X_train[:, 0], y_train, s=20)

        # 2) Build a temperature grid over the *training* range
        t_min = float(X_train.min())
        t_max = float(X_train.max())
        grid = np.linspace(t_min, t_max, 400)

        # 3) Concatenate fake ones to use learned weights, then predict
        Xg = np.column_stack([np.ones_like(grid), grid])  # [1, T]
        p_grid = model.logistic_function(Xg)

        # 4) Plot the sigmoid (predicted probabilities)
        plt.plot(grid, p_grid)

        # 5) Plot the single test point
        plt.scatter(X_test[:, 0], y_test, s=60, marker='x')

        # 6) Basic labels
        plt.xlabel("Ambient temperature (°F)")
        plt.ylabel("Failure label / probability")
        plt.title("Challenger logistic regression")

        # 7) Save PDF
        plt.tight_layout()
        plt.savefig("challenger.pdf", format="pdf")
        print("Saved figure to challenger.pdf")


if __name__ == "__main__":
    main()



