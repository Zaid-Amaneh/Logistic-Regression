# 🧠 Logistic Regression from Scratch (NumPy Implementation)

This project implements Logistic Regression completely from scratch using NumPy, without relying on high-level machine learning libraries.
It's a simple and educational implementation that demonstrates how logistic regression works internally — including gradient descent, cost computation, and prediction.

## 📘 Features

- Implemented using only NumPy (no sklearn or TensorFlow)
- Vectorized for efficiency (no slow Python loops)
- Includes:
  - Sigmoid activation function
  - Cost function with L2 regularization
  - Gradient computation (vectorized)
  - Gradient Descent optimizer
  - Prediction function
- Fully documented with clear comments for learning and review

## 📂 Project Structure

```
logistic_regression.py     # Main file containing all functions
```

## ⚙️ Functions Overview

| Function | Description |
|----------|-------------|
| `sigmoid(z)` | Computes the sigmoid activation function. |
| `compute_cost(X, y, w, b, lambda_=0)` | Calculates the logistic regression cost (with optional L2 regularization). |
| `compute_gradient(X, y, w, b, lambda_=0)` | Computes gradients for weights and bias using vectorized operations. |
| `gradient_descent(X, y, w_in, b_in, cost_function, gradient_function, alpha, num_iters, lambda_=0)` | Performs gradient descent optimization to minimize cost. |
| `predict(X, w, b)` | Predicts labels (0 or 1) based on learned parameters. |

## 🚀 How to Run

1. **Clone the repository**
```bash
git clone https://github.com/your-username/logistic-regression-from-scratch.git
cd logistic-regression-from-scratch
```

2. **Run the script**
```bash
python logistic_regression.py
```

3. **(Optional) Import the functions into your notebook:**
```python
from logistic_regression import *
```

## 🧪 Example Usage

```python
import numpy as np
from logistic_regression import *

# Example dataset
X = np.array([[1, 2], [2, 3], [3, 4], [4, 5]])
y = np.array([0, 0, 1, 1])

# Initialize parameters
w = np.zeros(X.shape[1])
b = 0
alpha = 0.1
num_iters = 1000

# Train the model
w, b, J_history, _ = gradient_descent(X, y, w, b, compute_cost, compute_gradient, alpha, num_iters)

# Make predictions
predictions = predict(X, w, b)
print("Predictions:", predictions)
```

## 📊 Mathematical Background

Logistic Regression predicts probabilities using the sigmoid function:

$$
\sigma(z) = \frac{1}{1 + e^{-z}}
$$

The decision boundary uses a threshold (commonly 0.5):

$$
\hat{y} = 
\begin{cases} 
1 & \text{if } \sigma(z) \geq 0.5 \\
0 & \text{otherwise}
\end{cases}
$$

Model parameters are optimized using Gradient Descent, updating:

$$
w := w - \alpha \frac{\partial J}{\partial w}, \quad b := b - \alpha \frac{\partial J}{\partial b}
$$

## 🧰 Requirements

- Python ≥ 3.8
- NumPy

Install dependencies if needed:

```bash
pip install numpy
```

## 🧑‍💻 Author

**Zaid Amaneh**  
Fourth-year IT Engineering Student | AI Specialist | Junior Flutter Developer | Passionate about Algorithms & Machine Learning

## 🌟 Contributing

Feel free to fork this repository, open issues, or submit pull requests to improve the code or documentation!

## 📜 License

This project is licensed under the MIT License — you are free to use and modify it.

---

⭐ If you find this project helpful, give it a star on GitHub!
