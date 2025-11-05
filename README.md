[![Open in Visual Studio Code](https://classroom.github.com/assets/open-in-vscode-2e0aaae1b6195c2367325f4f02e2d04e9abb55f0b24a779b69b11b9e10269abc.svg)](https://classroom.github.com/online_ide?assignment_repo_id=21426531&assignment_repo_type=AssignmentRepo)
## CS 260 Lab 7 - Logistic Regression and Visualization

Name 1: Lindsey Turner

Name 2 (optional):

Number of Late Days Using for this lab:

---

### Analysis Questions

1. Are there any differences between your implementation of logistic regression and the `sklearn` model? How did the `sklearn` logistic regression model perform on the datasets?

    Implementation differences:
    - Regularization: Mine is unregularized SGD; sklearn defaults to L2 regularization. When I set penalty="none" (or very large C) in sklearn, the results align closely.

    - Optimization: Mine uses stochastic gradient descent with a simple stopping rule on cost change; sklearn uses second-order/variance-reduced solvers (e.g., lbfgs) with line search and stricter convergence checks.

    - Shuffling/epochs: I explicitly shuffle each epoch; sklearn handles batching internally.

    - Intercept handling: I add a bias feature of 1’s; sklearn fits an intercept parameter separately but is equivalent.

    Performance Summary: 

    - Challenger dataset: The test set contains only one point (31°F). My model predicts failure (label 1), giving accuracy 1/1. When sklearn is run with no regularization, it predicts the same. With default regularization, sklearn may predict 0 instead because the decision boundary shifts.

    - Phoneme dataset: Both models achieved high accuracy (above 90%). sklearn was more stable across runs due to its solver and regularization. With a reasonable learning rate and enough iterations, my model performed competitively.



2. So far, we have run logistic regression and Naive Bayes on different types of datasets. Why is that? Discuss the types of features and labels that we worked with in each case.

    - Logistic regression is well-suited for continuous features because it directly models the probability of a binary outcome given numeric inputs. It produces a discriminative decision boundary that adapts well to continuous data (e.g., phoneme acoustic features).

    - Naive Bayes works well when features are categorical or indicator-based, or when a simple generative model is sufficient. It assumes feature independence given the class label and can perform very well on discrete/tabular datasets like the mushrooms and Adult Census data used in earlier labs.

3. Regarding the Challenger data specifically, what was your final probability of an accident after fitting the model? Is this what you expected? Based on this value, would you have recommended the Challenger be launched on 1/28/86? What data and/or modeling might have helped increase the confidence of our prediction?

    - Predicted probability of O-ring failure at 31°F: approximately 0.999 (very close to 1).

    - Is this expected? Yes. The training data indicate a strong relationship between cold temperatures and O-ring failure, so the model assigns extremely high failure probability at 31°F.

    - Launch recommendation: The shuttle should not be launched at 31°F. The model suggests a very high failure risk at this temperature.

    - What would increase confidence in the prediction:

        - More observations at low temperatures (the dataset has limited cold-range data).

        - Uncertainty estimation (e.g., confidence intervals or Bayesian logistic regression).
        
        - More advanced models or non-linear terms to capture complex relationships.

---

### Lab Questionnaire

(None of your answers below will affect your grade; this is to help refine lab assignments in the future)

1. Approximately, how many hours did you take to complete this lab? (provide your answer as a single integer on the line below)
8

2. How difficult did you find this lab? (1-5, with 5 being very difficult and 1 being very easy)
4

3. Describe the biggest challenge you faced on this lab:
Getting my graph to look the way I wanted it to.
