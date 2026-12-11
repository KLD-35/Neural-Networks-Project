"""Small datasets (NumPy only; the digits dataset uses scikit-learn if it
is installed)."""
import numpy as np


def make_sine(n=100, noise=0.1, seed=0):
    """1 input, 1 output:  y = sin(x) + noise."""
    rng = np.random.default_rng(seed)
    x = rng.uniform(-3, 3, size=(n, 1))
    y = np.sin(x) + noise * rng.normal(size=(n, 1))
    return x, y


def make_moons(n=100, noise=0.15, seed=0):
    """2 inputs, 2 classes (one-hot labels)."""
    rng = np.random.default_rng(seed)
    n1 = n // 2
    n2 = n - n1
    t1 = rng.uniform(0, np.pi, n1)
    t2 = rng.uniform(0, np.pi, n2)
    upper = np.c_[np.cos(t1), np.sin(t1)]
    lower = np.c_[1 - np.cos(t2), 0.5 - np.sin(t2)]
    X = np.vstack([upper, lower]) + noise * rng.normal(size=(n, 2))
    labels = np.r_[np.zeros(n1, int), np.ones(n2, int)]
    Y = np.eye(2)[labels]
    idx = rng.permutation(n)
    return X[idx], Y[idx]


def make_circles(n=200, noise=0.1, seed=0):
    """2 inputs, 2 classes: an inner circle and an outer ring."""
    rng = np.random.default_rng(seed)
    n1 = n // 2
    n2 = n - n1
    t = rng.uniform(0, 2 * np.pi, n)
    r = np.r_[np.full(n1, 0.5), np.full(n2, 1.0)]
    X = np.c_[r * np.cos(t), r * np.sin(t)] + noise * rng.normal(size=(n, 2))
    labels = np.r_[np.zeros(n1, int), np.ones(n2, int)]
    idx = rng.permutation(n)
    return X[idx], np.eye(2)[labels][idx]


def make_spirals(n=300, noise=0.2, n_classes=3, seed=0):
    """2 inputs, n_classes interleaved spirals."""
    rng = np.random.default_rng(seed)
    per = n // n_classes
    X, labels = [], []
    for c in range(n_classes):
        r = np.linspace(0.05, 1.0, per)
        t = np.linspace(c * 2 * np.pi / n_classes,
                        c * 2 * np.pi / n_classes + 4.0, per)
        t = t + noise * rng.normal(size=per)
        X.append(np.c_[r * np.sin(t), r * np.cos(t)])
        labels += [c] * per
    X = np.vstack(X)
    labels = np.array(labels)
    idx = rng.permutation(len(labels))
    return X[idx], np.eye(n_classes)[labels][idx]


def make_blobs(n=300, noise=0.6, n_classes=4, seed=0):
    """2 inputs, n_classes Gaussian clusters."""
    rng = np.random.default_rng(seed)
    angles = np.linspace(0, 2 * np.pi, n_classes, endpoint=False)
    centers = 2.0 * np.c_[np.cos(angles), np.sin(angles)]
    labels = rng.integers(0, n_classes, n)
    X = centers[labels] + noise * rng.normal(size=(n, 2))
    return X, np.eye(n_classes)[labels]


def digits_available():
    try:
        import sklearn  # noqa: F401
        return True
    except ImportError:
        return False


def load_digits():
    """8x8 images of hand-written digits 0-9 (1797 images, 64 inputs).
    Pixel values are scaled to [0, 1]."""
    from sklearn.datasets import load_digits as _ld
    d = _ld()
    X = d.data / 16.0
    return X, np.eye(10)[d.target]


def train_val_test_split(X, Y, val_frac=0.15, test_frac=0.15, seed=0):
    """Shuffle, then split into train / validation / test."""
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(X))
    n_test = int(round(test_frac * len(X)))
    n_val = int(round(val_frac * len(X)))
    te, va, tr = idx[:n_test], idx[n_test:n_test + n_val], idx[n_test + n_val:]
    return (X[tr], Y[tr]), (X[va], Y[va]), (X[te], Y[te])


def standardize(X_train, *others):
    """Scale with the mean / std of the TRAINING set only."""
    mu = X_train.mean(axis=0)
    sd = X_train.std(axis=0)
    sd[sd == 0] = 1.0
    out = [(X_train - mu) / sd] + [(X - mu) / sd for X in others]
    return out, mu, sd