"""
Top level comment: be sure to include the purpose/contents of this file
as well as the author(s)
"""

import numpy as np

class LogisticRegression:
    def __init__(self, X:np.array, y:np.array, alpha:float):
        self.X = X
        self.y = y
        self.alpha = alpha
        self.weights = np.zeros(X.shape[1])
        self.SGD()

    def logistic_function(self, X):
        exponent = np.matmul(X, self.weights)
        e_term = np.exp(-exponent)
        denominator = np.add(1, e_term)
        result = 1 / denominator
        return result

    def cost(self):
        predictions = self.logistic_function(self.X)
        cost = 0
        for i in range(len(self.y)):
            if predictions[i] == 0 or predictions[i] == 1:
                continue
            cost += self.y[i] * np.log(predictions[i]) + (1 - self.y[i]) * np.log(1 - predictions[i])
        return -cost

    def SGD(self):
        index = [i for i in range(len(self.y))]
        converged = False
        prev_cost = self.cost()
        while not converged:
            np.random.shuffle(index)
            for i in index:
                derivative_1 = self.logistic_function(self.X[i]) - self.y[i]
                derivative_2 = derivative_1 * self.X[i]
                self.weights -= self.alpha * derivative_2
            curr_cost = self.cost()
            if abs(prev_cost - curr_cost) < 1e-4:
                converged = True
            prev_cost = curr_cost