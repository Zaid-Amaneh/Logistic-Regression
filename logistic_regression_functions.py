import numpy as np
import copy
import math




# -----------------------------------------------
# Sigmoid Function
# -----------------------------------------------
def sigmoid(z):
    """
    Compute the sigmoid of z.

    Args:
        z (ndarray): A scalar or numpy array of any size.

    Returns:
        ndarray: Sigmoid of z.
    """
    # The sigmoid function maps any real value to the range (0, 1)
    return 1 / (1 + np.exp(-z))
# -----------------------------------------------


# -----------------------------------------------
# Compute Cost Function (Logistic Regression)
# -----------------------------------------------
def compute_cost(X, y, w, b, lambda_=0):
    """
    Compute the cost function for logistic regression.

    Args:
        X (ndarray): Shape (m, n) - Training data.
        y (ndarray): Shape (m,)   - True labels.
        w (ndarray): Shape (n,)   - Model weights.
        b (float):                - Bias term.
        lambda_ (float):          - Regularization parameter.

    Returns:
        float: The total cost (scalar value).
    """
    m = X.shape[0]                     # Number of training examples

    # Compute the model's predictions
    z = X.dot(w) + b                   # Linear combination
    f_wb = sigmoid(z)                  # Apply sigmoid to get probabilities

    # Add a small value (1e-15) to prevent log(0)
    epsilon = 1e-15
    loss = -y * np.log(f_wb + epsilon) - (1 - y) * np.log(1 - f_wb + epsilon)

    # Compute the unregularized cost
    cost = np.sum(loss) / m

    # Add regularization term (excluding bias)
    reg_cost = (lambda_ / (2 * m)) * np.sum(np.square(w))

    # Total cost
    total_cost = cost + reg_cost
    return total_cost

# -----------------------------------------------


# -----------------------------------------------
# Compute Gradient Function (Vectorized)
# -----------------------------------------------
def compute_gradient(X, y, w, b, lambda_=0):
    """
    Compute the gradient for logistic regression.

    Args:
        X (ndarray): Shape (m, n) - Training data.
        y (ndarray): Shape (m,)   - True labels.
        w (ndarray): Shape (n,)   - Model weights.
        b (float):                - Bias term.
        lambda_ (float):          - Regularization parameter.

    Returns:
        tuple: (dj_db, dj_dw)
            dj_db: derivative of cost w.r.t. bias
            dj_dw: derivative of cost w.r.t. weights
    """
    m = X.shape[0]                     # Number of training examples

    # Compute predictions
    z = X.dot(w) + b
    f_wb = sigmoid(z)

    # Compute vectorized gradients
    error = f_wb - y
    dj_db = np.sum(error) / m
    dj_dw = (X.T.dot(error) / m) + (lambda_ / m) * w  # Add regularization

    return dj_db, dj_dw
# -----------------------------------------------


# -----------------------------------------------
# Gradient Descent Function
# -----------------------------------------------
def gradient_descent(X, y, w_in, b_in, cost_function, gradient_function,
                     alpha, num_iters, lambda_=0):
    """
    Perform gradient descent to learn w and b.

    Args:
        X (ndarray): Shape (m, n) - Input features.
        y (ndarray): Shape (m,)   - Target labels.
        w_in (ndarray): Shape (n,) - Initial weights.
        b_in (float):               - Initial bias.
        cost_function (function):   - Function to compute cost.
        gradient_function (function): - Function to compute gradients.
        alpha (float):              - Learning rate.
        num_iters (int):            - Number of iterations.
        lambda_ (float):            - Regularization parameter.

    Returns:
        tuple: (w, b, J_history, w_history)
    """
    # Copy the initial weights to avoid modifying them directly
    w = w_in.copy()
    b = b_in

    # Initialize history containers
    J_history = np.zeros(num_iters)
    w_history = []

    for i in range(num_iters):
        # Compute gradient
        dj_db, dj_dw = gradient_function(X, y, w, b, lambda_)

        # Update parameters
        w -= alpha * dj_dw
        b -= alpha * dj_db

        # Save the cost for analysis
        J_history[i] = cost_function(X, y, w, b, lambda_)

        # Save w history and print progress occasionally
        if i % max(1, num_iters // 10) == 0 or i == num_iters - 1:
            w_history.append(w.copy())
            print(f"Iteration {i:4d}: Cost {J_history[i]:.6f}")

    return w, b, J_history, w_history
# -----------------------------------------------



# -----------------------------------------------
# Predict Function
# -----------------------------------------------
def predict(X, w, b):
    """
    Predict binary labels (0 or 1) for input data using logistic regression.

    Args:
        X (ndarray): Shape (m, n) - Input data, m examples with n features.
        w (ndarray): Shape (n,)   - Learned weights of the model.
        b (float):                - Learned bias term.

    Returns:
        p (ndarray): Shape (m,)   - Predictions for X, values are 0 or 1.
    """
    # Compute linear combination of inputs and parameters
    z = np.dot(X, w) + b

    # Apply sigmoid function to get probabilities
    f_wb = sigmoid(z)

    # Convert probabilities to binary predictions (1 if >= 0.5 else 0)
    p = (f_wb >= 0.5).astype(int)

    return p
# -----------------------------------------------