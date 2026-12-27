"""The choice of delta and theta for FIBiG on ten development problems, which are not used in the paper.

python code/development.py                       all problems
python code/development.py example_a wine_0

Printed are the evaluations after which the relative error stays below 1e-1, 1e-2 and 1e-3.  The stored numbers are in results/development.json.
"""
import sys

import numpy as np

import problems
from methods import METHODS, fibig
from run import record

PAIRS = ((0.1, 0.85), (0.2, 0.75), (0.3, 0.65))


def example(slope, frequency, N=400):
    """Example 3.1 with 400 cells, with the weight 1 + slope*s and another starting point."""
    P = problems.example(N)
    s = (np.arange(N) + 0.5) / N
    r, w = np.sqrt(1.0 / N), 1 + slope * s
    sigma = float(w.min())
    P.__dict__.update(phi=lambda x: 0.5 * float(x @ (w * x)), grad_phi=lambda x: w * x, prox=lambda v, t: np.maximum(v / (1 + t * w), 0),
                      prox_G=lambda v, t: np.maximum(v / (1 + t * w / sigma), 0), mu2=sigma, sigma=sigma, L_phi=float(w.max()), xs=r / w / np.mean(1 / w),
                      x1=r * 5 * np.abs(np.sin(frequency * np.pi * s)) * np.exp(s))
    return P


def classification(name, seed):
    """Breast cancer data and wine data (class 1 against the others) of scikit-learn with 1000 random features."""
    from sklearn.datasets import load_breast_cancer, load_wine
    from sklearn.preprocessing import StandardScaler
    X, y = (load_breast_cancer if name == "cancer" else load_wine)(return_X_y=True)
    labels = 2.0 * y - 1 if name == "cancer" else np.where(y == 1, 1.0, -1.0)
    rng = np.random.default_rng(seed)
    train = rng.permutation(len(y))[:int(0.7 * len(y))]
    Z = StandardScaler().fit_transform(X[train])
    W = rng.uniform(-1, 1, (X.shape[1], 1000))
    return problems.classification(np.tanh(Z @ W + rng.uniform(-1, 1, 1000)) / np.sqrt(1000), labels[train])


def image(name, n, seed):
    return problems.image_restoration(problems.load_image(name, n), seed=seed)


PROBLEMS = {
    "example_a": lambda: example(1.0, 7), "example_b": lambda: example(4.0, 3),
    "camera_40_0": lambda: image("camera", 40, 0), "camera_40_1": lambda: image("camera", 40, 1), "camera_128": lambda: image("camera", 128, 2), "moon_48": lambda: image("moon", 48, 0),
    "cancer_0": lambda: classification("cancer", 0), "cancer_1": lambda: classification("cancer", 1), "wine_0": lambda: classification("wine", 0), "wine_1": lambda: classification("wine", 1),
}


def candidates():
    C = {"FIBiG, delta = %g, theta = %g" % p: (lambda P, K, callback, p=p: fibig(P, K, callback, delta=p[0], theta=p[1])) for p in PAIRS}
    C.update({m: METHODS[m] for m in ("IR-VFISTA", "Malitsky", "Bi-FPG", "BiG-SAM")})
    return C


def main(names, budget=10000):
    for name in names:
        P = PROBLEMS[name]()
        print(name)
        for label, method in candidates().items():
            print("  %-32s %s" % (label, record(P, method, budget, [1])[0]["stay"][:3]), flush=True)


if __name__ == "__main__":
    main(sys.argv[1:] or PROBLEMS)
