"""Test problems.  Each builder returns a Problem with the starting point x1, the solution xs and the results of two checks in `info`:

error_bound    upper bound of |xs - x*|/|x*|, where x* is the exact solution
a4             distance of A xs to K, divided by the norm of the data, after xs has been moved into the domain of g (assumption (A4))
"""
from pathlib import Path

import clarabel
import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import lsqr, svds

DATA = Path(__file__).resolve().parent / "data"
if not DATA.exists():
    DATA = Path(__file__).resolve().parents[1] / "data"


class Problem:
    """min phi over the minimizers x of g with Ax in K,  f(x) = dist(Ax, K)^2/2,  g the indicator function of a convex set.

    A, At            product with A and with its adjoint
    res              res(v) = v - P_K(v)
    D_psi            D(u, v) = psi(u) - psi(v) - <res(v), u - v> for psi = dist(., K)^2/2, computed without cancellation
    phi, grad_phi    upper level objective and its gradient (compared methods)
    grad_phi1        gradient of phi_1, a linear map, or None if phi_1 = 0
    prox             prox(v, s) = proximal operator of s*phi_2 + g
    prox_g           proximal operator of g (a projection)
    prox_G           prox_G(v, tau) = proximal operator of tau*(phi + g)/sigma, or None if it has no closed form; then L_h is the
                     Lipschitz constant of the gradient of phi_1/sigma
    mu1, mu2         constants of strong convexity of phi_1 and phi_2;  sigma, L_phi constants of phi;  L_f = |A|^2
    quality          name and function of a further measure (images: PSNR, classification: test accuracy)
    """

    def __init__(self, **fields):
        self.quality = None
        self.L_h = None
        self.__dict__.update(fields)

    def grad_f(self, x):
        return self.At(self.res(self.A(x)))

    def gap(self, x):
        """Lower level gap f(x) + g(x) - min(f + g) for x in the domain of g."""
        r = self.res(self.A(x))
        return 0.5 * float(np.vdot(r, r))


def point(v):
    """K = {v}: res and D_psi."""
    return dict(res=lambda u: u - v, D_psi=lambda a, b: 0.5 * float(np.vdot(a - b, a - b)))


def orthant(b):
    """K = {u : u_i >= b for all i}: res and D_psi, the latter case by case."""
    def D_psi(u, v):
        r, e = v - b, u - v
        return float(np.sum(np.where(r > 0, 0.5 * np.minimum(r + e, 0) ** 2, np.where(r + e <= 0, 0.5 * e * e, -r * (e + 0.5 * r)))))
    return dict(res=lambda u: np.minimum(u - b, 0), D_psi=D_psi)


# ------------------------------------------------------------------------------------------------------------------------- example
def example(N=1000):
    """Example 3.1 in L^2(0,1), midpoint rule with N cells.  The factor 1/N of the integral is absorbed by the scaling u_i = x(s_i)/sqrt(N)."""
    s = (np.arange(N) + 0.5) / N
    r = np.sqrt(1.0 / N)
    w, one = 1 + s, np.ones(N)
    sigma = float(w.min())
    xs = r / w / np.mean(1 / w)
    multiplier = -float(np.mean(w * xs / r))                             # grad phi(x*) + A^T multiplier = 0
    residual = np.linalg.norm(w * xs + multiplier * r)
    return Problem(
        A=lambda x: np.array([r * x.sum()]), At=lambda u: (r * u[0]) * one, **point(1.0),
        phi=lambda x: 0.5 * float(x @ (w * x)), grad_phi=lambda x: w * x, grad_phi1=None, prox=lambda v, t: np.maximum(v / (1 + t * w), 0),
        prox_g=lambda v: np.maximum(v, 0), prox_G=lambda v, t: np.maximum(v / (1 + t * w / sigma), 0), mu1=0.0, mu2=sigma, sigma=sigma, L_phi=float(w.max()), L_f=1.0,
        x1=r * 5 * np.abs(np.sin(7 * np.pi * s)) * np.exp(s), xs=xs,
        info=dict(error_bound=float(residual / sigma / np.linalg.norm(xs)), a4=abs(float(r * xs.sum()) - 1)))


# --------------------------------------------------------------------------------------------------------------- image restoration
def difference_matrix(n):
    return sp.diags([-np.ones(n - 1), np.ones(n - 1)], [0, 1], shape=(n - 1, n))


def blur_and_mask(image, missing, width, noise, seed):
    """Gaussian blur (7x7, normalized at the boundary) followed by a random mask.  Returns the matrix, the data and the kept pixels."""
    rng = np.random.default_rng(seed)
    n = image.shape[0]
    k = np.arange(-3, 4)
    w = np.exp(-k ** 2 / (2 * width ** 2))
    B = sp.diags([np.full(n - abs(i), v) for i, v in zip(k, w)], k, shape=(n, n)).tocsr()
    B = sp.diags(1 / np.asarray(B.sum(1)).ravel()) @ B
    keep = np.sort(rng.permutation(n * n)[:int(round((1 - missing) * n * n))])
    A = sp.kron(B, B, format="csr")[keep]
    return A, A @ image.ravel() + noise * rng.normal(size=len(keep)), keep


def _solve(P, q, G, h, cones, tol=1e-12, iterations=200):
    s = clarabel.DefaultSettings()
    s.verbose = False
    s.tol_gap_abs = s.tol_gap_rel = s.tol_feas = tol
    s.max_iter = iterations
    r = clarabel.DefaultSolver(sp.triu(P).tocsc(), q, G.tocsc(), h, cones, s).solve()
    return np.array(r.x), str(r.status)


def _box_qp(H, q, A=None, r=None):
    """min x'Hx/2 + q'x subject to Ax = r (if given) and 0 <= x <= 1."""
    n = H.shape[0]
    I = sp.identity(n, format="csc")
    m = 0 if A is None else A.shape[0]
    G = sp.vstack([I, -I]) if A is None else sp.vstack([A, I, -I])
    h = np.concatenate([np.zeros(0) if A is None else r, np.ones(n), np.zeros(n)])
    return _solve(H, q, G, h, ([clarabel.ZeroConeT(m)] if m else []) + [clarabel.NonnegativeConeT(2 * n)])


def image_restoration(image, missing=0.5, width=0.5, noise=0.002, mu=0.1, seed=0):
    """f(x) = |Ax - v|^2/2, g = indicator function of [0,1]^N, phi(x) = |grad_h x|^2/2 + mu/2 |x|^2, phi_2 = the last term.
    The solution is computed with the interior point solver Clarabel, not with one of the compared methods."""
    n = image.shape[0]
    N = n * n
    A, v, keep = blur_and_mask(image, missing, width, noise, seed)
    At = A.T.tocsr()
    I = sp.identity(n)
    D = sp.vstack([sp.kron(I, difference_matrix(n)), sp.kron(difference_matrix(n), I)]).tocsr()
    G1 = (D.T.tocsr() @ D).tocsr()
    Q = (G1 + mu * sp.identity(N)).tocsr()
    L_f = float(svds(A, k=1, return_singular_vectors=False, v0=np.ones(A.shape[0]))[0] ** 2)

    lower, status1 = _box_qp((At @ A).tocsc(), -(At @ v))
    xs, status2 = _box_qp(Q.tocsc(), np.zeros(N), A.tocsc(), A @ lower)
    xs = np.clip(xs, 0, 1)
    # Optimality condition of min phi subject to Ax = v and 0 <= x <= 1.  If the residual is d, then |xs - x*| <= |d|/mu for a feasible xs.
    inside = (xs > 1e-7) & (xs < 1 - 1e-7)
    multiplier = lsqr(At[inside], -(Q @ xs)[inside], atol=1e-15, btol=1e-15, iter_lim=20000)[0]
    d = Q @ xs + At @ multiplier
    d = np.where(inside, d, np.where(xs <= 1e-7, np.minimum(d, 0), np.maximum(d, 0)))
    x1 = np.zeros(N)
    x1[keep] = np.clip(v, 0, 1)

    def psnr(x):
        return float(-10 * np.log10(np.mean((x - image.ravel()) ** 2)))

    return Problem(
        A=lambda x: A @ x, At=lambda u: At @ u, **point(v), phi=lambda x: 0.5 * float(x @ (Q @ x)), grad_phi=lambda x: Q @ x, grad_phi1=lambda x: G1 @ x,
        prox=lambda u, t: np.clip(u / (1 + t * mu), 0, 1), prox_g=lambda u: np.clip(u, 0, 1), prox_G=None, L_h=8 / mu, mu1=0.0, mu2=mu, sigma=mu, L_phi=8 + mu, L_f=L_f,
        x1=x1, xs=xs, quality=("PSNR", psnr), image=image,
        info=dict(error_bound=float(np.linalg.norm(d) / mu / np.linalg.norm(xs)), a4=float(np.linalg.norm(A @ xs - v) / np.linalg.norm(v)), solver=[status1, status2],
                  inside=int(inside.sum()), rows=len(v), pixels=N, L_f=L_f, psnr_solution=psnr(xs), psnr_start=psnr(x1)))


def load_image(name, n=128):
    """Central square of a scikit-image picture in gray values, scaled to n x n pixels."""
    from skimage import data, transform
    im = np.asarray(getattr(data, name)(), float)
    im = (im.mean(2) if im.ndim == 3 else im) / 255.0
    s = min(im.shape)
    a, b = (im.shape[0] - s) // 2, (im.shape[1] - s) // 2
    return np.clip(transform.resize(im[a:a + s, b:b + s], (n, n), anti_aliasing=True), 0, 1)


# ------------------------------------------------------------------------------------------------------------------ classification
def classification(W, labels, W_test=None, labels_test=None):
    """Maximum margin classification: phi(x) = |x|^2/2, g = 0, f(x) = 1/(2J) sum_i max(0, 1 - l_i <w_i, x>)^2.
    With A = (l_i w_i)/sqrt(J) this is dist(Ax, K)^2/2 for K = {u : u_i >= 1/sqrt(J)}.  The solution comes from the dual quadratic program."""
    J, n = W.shape
    Z = W * labels[:, None]
    A = Z / np.sqrt(J)
    At = A.T
    z, status = _solve(sp.csc_matrix(np.triu(Z @ Z.T)), -np.ones(J), sp.csc_matrix(-np.eye(J)), np.zeros(J), [clarabel.NonnegativeConeT(J)])
    z = np.maximum(z, 0)
    xs = Z.T @ z
    margin = float((Z @ xs).min())
    feasible = xs / margin                                                # primal point with all margins >= 1
    gap = 0.5 * float(feasible @ feasible) - (float(z.sum()) - 0.5 * float(xs @ xs))
    bound = (np.sqrt(2 * max(gap, 0.0)) + np.linalg.norm(feasible - xs)) / np.linalg.norm(xs)

    def accuracy(x):
        return float(100 * np.mean(np.where(W_test @ x >= 0, 1, -1) == labels_test))

    b = 1 / np.sqrt(J)
    violation = np.minimum(A @ xs - b, 0)
    return Problem(
        A=lambda x: A @ x, At=lambda u: At @ u, **orthant(b), phi=lambda x: 0.5 * float(x @ x), grad_phi=lambda x: x, grad_phi1=None, prox=lambda v, t: v / (1 + t),
        prox_g=lambda v: v, prox_G=lambda v, t: v / (1 + t), mu1=0.0, mu2=1.0, sigma=1.0, L_phi=1.0, L_f=float(np.linalg.norm(A, 2) ** 2), x1=np.zeros(n), xs=xs,
        quality=None if W_test is None else ("accuracy", accuracy),
        info=dict(error_bound=float(bound), a4=float(np.linalg.norm(violation)), solver=[status], samples=J, features=n, min_margin=margin, support=int((z > 1e-8 * z.max()).sum()),
                  accuracy_solution=None if W_test is None else accuracy(xs)))


def load_table(name):
    """Feature matrix and labels in {-1, 1}: heart (disease or not), ionosphere (good or bad), digits (even or odd)."""
    if name == "digits":
        from sklearn.datasets import load_digits
        X, y = load_digits(return_X_y=True)
        return X, np.where(y % 2 == 0, 1.0, -1.0)
    lines = [s for s in (DATA / {"ionosphere": "ionosphere.data", "heart": "processed.cleveland.data"}[name]).read_text().splitlines() if s.strip()]
    if name == "heart":
        lines = [s for s in lines if "?" not in s]                        # complete records only
    rows = [s.strip().split(",") for s in lines]
    X = np.array([[float(v) for v in r[:-1]] for r in rows])
    return X, np.array([1.0 if (r[-1] == "g" if name == "ionosphere" else float(r[-1]) > 0) else -1.0 for r in rows])


def random_features(X, y, seed):
    """Random split into 70% training and 30% test data, and the outputs of a random hidden layer with tanh (1000 units, 2000 for more than 1000 samples).
    The generator is default_rng(100 + seed)."""
    from sklearn.preprocessing import StandardScaler
    rng = np.random.default_rng(100 + seed)
    order = rng.permutation(len(y))
    m = int(0.7 * len(y))
    train, test = order[:m], order[m:]
    h = 1000 if len(y) < 1000 else 2000
    scaler = StandardScaler().fit(X[train])
    W, b = rng.uniform(-1, 1, (X.shape[1], h)), rng.uniform(-1, 1, h)

    def layer(Z):
        return np.tanh(scaler.transform(Z) @ W + b) / np.sqrt(h)

    return layer(X[train]), y[train], layer(X[test]), y[test]


# --------------------------------------------------------------------------------------------------------------- instances of the paper
def build(kind, name, seed):
    """kind: example (name = number of cells), images (coins, coffee, chelsea), classification (heart, ionosphere, digits)."""
    if kind == "example":
        return example(int(name))
    if kind == "images":
        return image_restoration(load_image(name), seed=seed)
    return classification(*random_features(*load_table(name), seed))
