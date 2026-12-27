"""Tests of the methods, of the test problems and of the stored results.   python -m pytest code/tests"""
import json
from pathlib import Path

import numpy as np
import pytest

import make_outputs
import problems
from methods import METHODS, fibig
from run import INSTANCES, record

ROOT = Path(__file__).resolve().parents[2]
RUNS = ROOT / "results" / "runs"


def small_classification():
    rng = np.random.default_rng(1)
    W = rng.normal(size=(20, 60)) / np.sqrt(60)
    return problems.classification(W, np.where(rng.uniform(size=20) < 0.5, 1.0, -1.0))


def small_image():
    x = np.linspace(0, 1, 16)
    return problems.image_restoration(0.5 + 0.4 * np.sin(4 * x)[:, None] * np.cos(3 * x)[None, :], seed=3)


BUILDERS = {"example": lambda: problems.example(200), "image": small_image, "classification": small_classification}


@pytest.fixture(scope="module", params=BUILDERS)
def problem(request):
    return BUILDERS[request.param]()


def test_solution_and_assumption(problem):
    assert problem.info["error_bound"] < 1e-5
    assert problem.info["a4"] < 1e-8


def test_adjoint(problem):
    rng = np.random.default_rng(0)
    x = rng.normal(size=problem.x1.size)
    u = rng.normal(size=np.atleast_1d(problem.A(x)).size)
    assert np.dot(problem.A(x), u) == pytest.approx(np.dot(x, problem.At(u)), rel=1e-10)


def test_bregman_distance(problem):
    """D_psi agrees with the definition for psi = dist(., K)^2/2."""
    rng = np.random.default_rng(2)
    n = np.atleast_1d(problem.A(problem.x1)).size
    for _ in range(20):
        u, v = rng.normal(size=n), rng.normal(size=n)
        psi = lambda z: 0.5 * np.sum(problem.res(z) ** 2)
        assert problem.D_psi(u, v) == pytest.approx(psi(u) - psi(v) - np.dot(problem.res(v), u - v), abs=1e-10)


@pytest.mark.parametrize("name", METHODS)
def test_methods_reduce_the_error(problem, name):
    result, _ = record(problem, METHODS[name], 2000, [2000])
    start = np.linalg.norm(problem.x1 - problem.xs) / np.linalg.norm(problem.xs)
    assert result["trace"][0][0] < 0.5 * start


def test_fibig_reaches_high_accuracy(problem):
    result, _ = record(problem, fibig, 3000, [3000])
    assert result["stay"][3] is not None                                  # relative error below 1e-4


def test_number_of_products(problem):
    """The evaluation number of FIBiG is (products with A + products with its adjoint)/2, rounded up."""
    count = [0]
    A, At = problem.A, problem.At

    def counted(f):
        def g(x):
            count[0] += 1
            return f(x)
        return g

    seen = []
    problem.A, problem.At = counted(A), counted(At)
    try:
        fibig(problem, 60, lambda k, x: seen.append((k, count[0])))
    finally:
        problem.A, problem.At = A, At
    assert seen and all(k == (products + 1) // 2 for k, products in seen)


@pytest.mark.parametrize("build", [small_image, small_classification])
def test_key_inequality(build):
    """Inequality (4.4) of the paper along a run, for K = {v} and for an orthant."""
    delta, theta, P = 0.3, 0.65, build()
    X, log = [P.x1, P.x1], []
    fibig(P, 120, lambda k, x: X.append(x), log=log)
    t = [None, 1.0] + [r[3] for r in log]
    c, a = [None] + [r[2] for r in log], [None] + [r[4] for r in log]
    mu, xi, previous = P.mu1 + P.mu2, np.zeros_like(P.A(P.x1)), None
    for n in range(1, len(log)):
        hat = c[n] / (1 + P.mu2 * c[n] * a[n])
        q = mu * hat * a[n]
        y = X[n] + (t[n] - 1) / t[n + 1] * (1 - q * t[n + 1]) / (1 - q) * (X[n] - X[n - 1])
        v = P.A(y) + a[n] * xi
        xi = xi + theta / (t[n + 1] * a[n]) * (P.res(v) - a[n] * xi)
        b = a[n] / (1 - theta / t[n + 1])
        r = P.res(P.A(X[n + 1]) + b * xi) - b * xi
        z = X[n] + t[n + 1] * (X[n + 1] - X[n])
        V = np.sum((z - P.xs) ** 2) / (2 * hat * t[n + 1] ** 2 * b)
        H = 0.5 * np.dot(r, r) / b + V
        E = P.phi(X[n + 1]) - P.phi(P.xs) + 0.5 * np.dot(r, r) / b + np.dot(xi, r) + V
        if previous is not None:
            E0, H0, b0 = previous
            bound = (1 - 1 / t[n + 1]) * (E0 + (b0 / a[n] - 1) * H0)
            assert E <= bound + 1e-9 * (abs(E) + abs(E0) + H0) + 1e-13 * abs(P.phi(P.xs))
        previous = (E, H, b)


def test_stored_results():
    files = sorted(RUNS.glob("*_*_*.json"))
    assert len(files) == len(INSTANCES) == 62
    for f in files:
        r = json.loads(f.read_text(encoding="utf-8"))
        assert all(r["checks"].values()) and r["budget"] == 10000 and set(r["results"]) == set(METHODS)


def test_tables():
    runs = make_outputs.load(RUNS)
    methods = make_outputs.COMPARED + [make_outputs.OURS]
    assert make_outputs.table(runs, methods, methods) == (ROOT / "results" / "paper" / "tab_main.tex").read_text(encoding="utf-8")
