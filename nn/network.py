"""A fully-connected neural network built from scratch with NumPy.

Convention: examples are ROWS.  X has shape (m, n_in) and
    Z_l = A_(l-1) @ W_l + b_l ,   A_l = f(Z_l)
W_l has shape (n_in_of_layer, n_out_of_layer).

Regularization (section 3):
    L2 penalty      : J += l2 / (2m) * sum(W^2)    ->  dW += l2/m * W
    L1 penalty      : J += l1 / m    * sum(|W|)    ->  dW += l1/m * sign(W)
    weight decay    : after each step  W <- W - lr * wd * W   (decoupled)
    dropout         : during training each hidden neuron is switched off
                      with probability p; the kept ones are scaled by
                      1/(1-p) ("inverted dropout") so nothing changes at
                      test time.
Biases are never penalized.
"""
import copy
import numpy as np
from .activations import get_activation
from . import losses


def relative_difference(a, b):
    """||a - b|| / (||a|| + ||b||)  -  used by the gradient check."""
    denom = np.linalg.norm(a) + np.linalg.norm(b)
    return 0.0 if denom == 0 else float(np.linalg.norm(a - b) / denom)


class NeuralNetwork:
    def __init__(self, layer_sizes, hidden_activation="relu",
                 output_activation="linear", seed=0):
        """layer_sizes = [n_inputs, h1, h2, ..., n_outputs]"""
        if len(layer_sizes) < 4:
            raise ValueError("Need at least 2 hidden layers: "
                             "[inputs, h1, h2, ..., outputs]")
        self.layer_sizes = list(layer_sizes)
        self.hidden_activation = hidden_activation
        self.output_activation = output_activation
        self.seed = seed
        self.init_weights(seed)

    # ------------------------------------------------------------------
    def init_weights(self, seed=0):
        rng = np.random.default_rng(seed)
        self.W, self.b = [], []
        for n_in, n_out in zip(self.layer_sizes[:-1], self.layer_sizes[1:]):
            # He init for ReLU-like, Xavier for the others
            if self.hidden_activation in ("relu", "leaky_relu", "elu"):
                scale = np.sqrt(2.0 / n_in)
            else:
                scale = np.sqrt(1.0 / n_in)
            self.W.append(rng.normal(0.0, scale, size=(n_in, n_out)))
            self.b.append(np.zeros(n_out))

    def copy(self):
        return copy.deepcopy(self)

    @property
    def n_layers(self):
        return len(self.W)

    def activation_name(self, layer_idx):
        """layer_idx: 0-based index into W (last one is the output layer)."""
        return (self.output_activation if layer_idx == self.n_layers - 1
                else self.hidden_activation)

    # ------------------------------------------------------------------
    # Section 1: forward propagation
    # ------------------------------------------------------------------
    def forward(self, X, dropout=0.0, rng=None):
        """Returns (output, cache).

        cache["A"] = [A0 (=X), A1, ..., AL]
        cache["Z"] = [Z1, ..., ZL]
        cache["D"] = dropout masks of the hidden layers (None = no dropout)

        Dropout is applied only when dropout > 0 AND an rng is given
        (= training).  Prediction never uses dropout.
        """
        A = np.atleast_2d(np.asarray(X, dtype=float))
        cache = {"A": [A], "Z": [], "D": [None] * self.n_layers}
        keep = 1.0 - dropout
        for l in range(self.n_layers):
            Z = A @ self.W[l] + self.b[l]          # multiply-add
            f, _ = get_activation(self.activation_name(l))
            A = f(Z)
            if dropout > 0 and rng is not None and l < self.n_layers - 1:
                mask = (rng.random(A.shape) < keep) / keep
                A = A * mask
                cache["D"][l] = mask
            cache["Z"].append(Z)
            cache["A"].append(A)
        return A, cache

    def predict(self, X):
        return self.forward(X)[0]

    # ------------------------------------------------------------------
    # Section 2: cost, backpropagation, update rule
    # ------------------------------------------------------------------
    def penalty(self, m, l1=0.0, l2=0.0):
        """Regularization part of the cost."""
        p = 0.0
        if l2:
            p += l2 / (2 * m) * sum(np.sum(W ** 2) for W in self.W)
        if l1:
            p += l1 / m * sum(np.sum(np.abs(W)) for W in self.W)
        return float(p)

    def cost(self, X, Y, loss, l1=0.0, l2=0.0):
        A = self.forward(X)[0]
        return (losses.cost(A, Y, loss, self.output_activation)
                + self.penalty(len(Y), l1, l2))

    def backward(self, cache, Y, loss, l1=0.0, l2=0.0):
        """Backpropagation.  Returns (dW list, db list, dZ list).

        Output layer:
          cross-entropy (softmax or sigmoid):  dZ = A_L - Y
          mse:                                 dZ = (A_L - Y) * f'(Z_L)
        Every other layer (going backwards):
          dA_(l-1) = dZ_l @ W_l.T        (times the dropout mask, if any)
          dZ_(l-1) = dA_(l-1) * f'(Z_(l-1))
        Gradients:
          dW_l = A_(l-1).T @ dZ_l / m  (+ l2/m * W_l + l1/m * sign(W_l))
          db_l = mean of dZ_l over examples
        """
        A, Z = cache["A"], cache["Z"]
        D = cache.get("D", [None] * self.n_layers)
        L = self.n_layers
        m = Y.shape[0]
        out = self.output_activation

        if loss == "cross_entropy":
            if out not in ("softmax", "sigmoid"):
                raise ValueError("cross-entropy needs a softmax or sigmoid output")
            dZ = A[L] - Y
        elif loss == "mse":
            if out == "softmax":
                raise ValueError("use cross-entropy with a softmax output")
            _, df_out = get_activation(out)
            dZ = (A[L] - Y) * df_out(Z[L - 1])
        else:
            raise ValueError(f"unknown loss: {loss}")

        _, df_hidden = get_activation(self.hidden_activation)
        dW, db, dZs = [None] * L, [None] * L, [None] * L
        for l in range(L - 1, -1, -1):
            dZs[l] = dZ
            dW[l] = A[l].T @ dZ / m
            if l2:
                dW[l] = dW[l] + l2 / m * self.W[l]
            if l1:
                dW[l] = dW[l] + l1 / m * np.sign(self.W[l])
            db[l] = dZ.sum(axis=0) / m
            if l > 0:
                dA = dZ @ self.W[l].T
                if D[l - 1] is not None:
                    dA = dA * D[l - 1]
                dZ = dA * df_hidden(Z[l - 1])
        return dW, db, dZs

    def update(self, dW, db, lr, weight_decay=0.0):
        """Gradient descent step:  W <- W - lr * dW  (- lr * wd * W)."""
        for l in range(self.n_layers):
            if weight_decay:
                self.W[l] -= lr * weight_decay * self.W[l]
            self.W[l] -= lr * dW[l]
            self.b[l] -= lr * db[l]

    def train(self, X, Y, loss, lr, iterations):
        """Full-batch gradient descent. Returns the cost history
        (iterations + 1 values).  If training blows up, the rest of the
        history is filled with NaN."""
        history = []
        with np.errstate(all="ignore"):
            for _ in range(iterations):
                A, cache = self.forward(X)
                c = losses.cost(A, Y, loss, self.output_activation)
                if not np.isfinite(c) or c > 1e8:
                    history += [np.nan] * (iterations + 1 - len(history))
                    return history
                history.append(c)
                dW, db, _ = self.backward(cache, Y, loss)
                self.update(dW, db, lr)
            history.append(self.cost(X, Y, loss))
        return history

    # ------------------------------------------------------------------
    # Sections 3 & 4: training with regularization, validation and
    # early stopping
    # ------------------------------------------------------------------
    def fit(self, X, Y, loss, lr=0.01, epochs=500, batch_size=None,
            optimizer="adam", l1=0.0, l2=0.0, weight_decay=0.0, dropout=0.0,
            X_val=None, Y_val=None, early_stopping=False, patience=30,
            seed=0):
        """Train and record the training / validation curves.

        batch_size=None  -> full batch (one update per epoch)
        optimizer        -> "gd" (plain gradient descent) or "adam"
        early_stopping   -> stop when the validation loss has not improved
                            for `patience` epochs and restore the best weights

        The curves contain the DATA loss only (no penalty), measured with
        dropout switched off, so train and validation are comparable.
        """
        rng = np.random.default_rng(seed)
        m = len(X)
        bs = m if not batch_size else min(batch_size, m)
        has_val = X_val is not None
        classify = loss == "cross_entropy"
        hist = {"train_loss": [], "val_loss": [], "train_acc": [],
                "val_acc": [], "best_epoch": None, "stopped_epoch": None,
                "diverged": False}

        if optimizer == "adam":
            b1, b2, e = 0.9, 0.999, 1e-8
            mW = [np.zeros_like(W) for W in self.W]
            vW = [np.zeros_like(W) for W in self.W]
            mb = [np.zeros_like(b) for b in self.b]
            vb = [np.zeros_like(b) for b in self.b]
            t = 0

        best_val, best_params, wait = np.inf, None, 0

        def record():
            A = self.predict(X)
            hist["train_loss"].append(losses.cost(A, Y, loss, self.output_activation))
            if classify:
                hist["train_acc"].append(losses.accuracy(A, Y))
            if has_val:
                Av = self.predict(X_val)
                hist["val_loss"].append(losses.cost(Av, Y_val, loss, self.output_activation))
                if classify:
                    hist["val_acc"].append(losses.accuracy(Av, Y_val))

        with np.errstate(all="ignore"):
            record()                                    # epoch 0 = before training
            for epoch in range(1, epochs + 1):
                idx = rng.permutation(m) if bs < m else np.arange(m)
                for start in range(0, m, bs):
                    bi = idx[start:start + bs]
                    _, cache = self.forward(X[bi], dropout, rng)
                    dW, db, _ = self.backward(cache, Y[bi], loss, l1 * len(bi) / m,
                                              l2 * len(bi) / m)
                    if optimizer == "adam":
                        t += 1
                        for l in range(self.n_layers):
                            for P, G, M, V in ((self.W, dW, mW, vW), (self.b, db, mb, vb)):
                                M[l] = b1 * M[l] + (1 - b1) * G[l]
                                V[l] = b2 * V[l] + (1 - b2) * G[l] ** 2
                                mh = M[l] / (1 - b1 ** t)
                                vh = V[l] / (1 - b2 ** t)
                                P[l] -= lr * mh / (np.sqrt(vh) + e)
                            if weight_decay:            # AdamW-style decay
                                self.W[l] -= lr * weight_decay * self.W[l]
                    else:
                        self.update(dW, db, lr, weight_decay)
                record()
                cur = hist["train_loss"][-1]
                if not np.isfinite(cur) or cur > 1e8:
                    hist["diverged"] = True
                    hist["stopped_epoch"] = epoch
                    break
                if has_val:
                    v = hist["val_loss"][-1]
                    if v < best_val - 1e-7:
                        best_val, wait = v, 0
                        hist["best_epoch"] = epoch
                        best_params = ([W.copy() for W in self.W],
                                       [b.copy() for b in self.b])
                    else:
                        wait += 1
                        if early_stopping and wait >= patience:
                            hist["stopped_epoch"] = epoch
                            break
            if early_stopping and best_params is not None:
                self.W, self.b = best_params            # restore best weights
        return hist

    # ------------------------------------------------------------------
    def numerical_gradients(self, X, Y, loss, eps=1e-5, l1=0.0, l2=0.0):
        """Central differences: (J(w+eps) - J(w-eps)) / (2 eps) for every
        weight and bias.  Slow, but it needs no backprop - a perfect check."""
        num_W = [np.zeros_like(W) for W in self.W]
        num_b = [np.zeros_like(b) for b in self.b]
        for params, grads in ((self.W, num_W), (self.b, num_b)):
            for l, P in enumerate(params):
                for idx in np.ndindex(P.shape):
                    old = P[idx]
                    P[idx] = old + eps
                    j_plus = self.cost(X, Y, loss, l1, l2)
                    P[idx] = old - eps
                    j_minus = self.cost(X, Y, loss, l1, l2)
                    P[idx] = old
                    grads[l][idx] = (j_plus - j_minus) / (2 * eps)
        return num_W, num_b