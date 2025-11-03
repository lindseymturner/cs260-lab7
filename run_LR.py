"""
Top level comment: be sure to include the purpose/contents of this file
as well as the author(s)
"""

import argparse
import numpy as np
from LogisticRegression import LogisticRegression as LR

def parse_args():
    """Parse command line arguments (train and test arff files)."""
    parser = argparse.ArgumentParser(prog="run ROC",
        description='run ROC curve evaluation on test dataset')

    parser.add_argument('-r', '--train_filename', type=str, required=True,
        help='path to train arff file')
    parser.add_argument('-e', '--test_filename',  type=str, required=True,
        help='path to test arff file')
    parser.add_argument('-a', '--alpha', type=float, required=True, help='learning rate for LR model')

    return parser.parse_args()

def read_csv(file_path):
    """Read CSV file and return data."""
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
    new_X = np.concatenate((fake_ones, X_train), axis=1)
    model = LR(new_X, y_train, inputs.alpha)
    print(model.weights)
    fake_ones_test = np.ones((X_test.shape[0], 1))
    new_X_test = np.concatenate((fake_ones_test, X_test), axis=1)
    predictions_prob = model.logistic_function(new_X_test)
    predictions = [1 if prob >= 0.5 else 0 for prob in predictions_prob]
    M, acc, correct = confusion_and_accuracy(y_test, predictions, 2)
    print(f"\nAccuracy: {acc:.4f} ({correct}/{len(y_test)})")
    print_confusion(M)






if __name__ == "__main__":
    main()

