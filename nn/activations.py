"""Activation functions and their derivatives (NumPy only).

get_activation(name) returns (f, df) where df is the derivative with
respect to z, evaluated at z.
"""
import numpy as np

HIDDEN_ACTIVATIONS = ["sigmoid", "tanh", "leaky_relu", "relu", "elu"]
OUTPUT_ACTIVATIONS = ["linear", "softmax", "sigmoid"]


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -500, 500)))


def d_sigmoid(z):
    s = sigmoid(z)
    return s * (1 - s)


def tanh(z):
    return np.tanh(z)


def d_tanh(z):
    return 1 - np.tanh(z) ** 2


def relu(z):
    return np.maximum(0.0, z)


def d_relu(z):
    return (z > 0).astype(float)


def leaky_relu(z, alpha=0.01):
    return np.where(z > 0, z, alpha * z)


def d_leaky_relu(z, alpha=0.01):
    return np.where(z > 0, 1.0, alpha)


def elu(z, alpha=1.0):
    return np.where(z > 0, z, alpha * (np.exp(np.minimum(z, 0)) - 1))


def d_elu(z, alpha=1.0):
    return np.where(z > 0, 1.0, alpha * np.exp(np.minimum(z, 0)))


def linear(z):
    return z


def d_linear(z):
    return np.ones_like(z)


def softmax(z):
    z = z - z.max(axis=-1, keepdims=True)        # numerical stability
    e = np.exp(z)
    return e / e.sum(axis=-1, keepdims=True)


def d_softmax(z):
    raise ValueError("softmax is only used with cross-entropy "
                     "(then dZ = A - Y directly)")


_ACTS = {
    "sigmoid": (sigmoid, d_sigmoid),
    "tanh": (tanh, d_tanh),
    "relu": (relu, d_relu),
    "leaky_relu": (leaky_relu, d_leaky_relu),
    "elu": (elu, d_elu),
    "linear": (linear, d_linear),
    "softmax": (softmax, d_softmax),
}


def get_activation(name):
    if name not in _ACTS:
        raise ValueError(f"unknown activation: {name}")
    return _ACTS[name]