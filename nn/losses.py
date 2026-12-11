"""Loss (one example) and cost (mean over the dataset)."""
import numpy as np

EPS = 1e-12


def loss_per_example(A, Y, loss, output_activation):
    """A, Y have shape (m, n_out). Returns a vector of m losses.

    mse           : L = 1/2 * sum_k (a_k - y_k)^2
    cross_entropy : softmax output -> L = -sum_k y_k * ln(a_k)
                    sigmoid output -> binary cross-entropy
    """
    if loss == "mse":
        return 0.5 * np.sum((A - Y) ** 2, axis=1)
    if loss == "cross_entropy":
        A = np.clip(A, EPS, 1 - EPS)
        if output_activation == "softmax":
            return -np.sum(Y * np.log(A), axis=1)
        return -np.sum(Y * np.log(A) + (1 - Y) * np.log(1 - A), axis=1)
    raise ValueError(f"unknown loss: {loss}")


def cost(A, Y, loss, output_activation):
    """J = (1/m) * sum of the per-example losses."""
    return float(np.mean(loss_per_example(A, Y, loss, output_activation)))


def accuracy(A, Y):
    if Y.shape[1] > 1:
        return float(np.mean(np.argmax(A, axis=1) == np.argmax(Y, axis=1)))
    return float(np.mean((A > 0.5) == (Y > 0.5)))