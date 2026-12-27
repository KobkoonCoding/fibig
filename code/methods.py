"""Methods for the bilevel problem  min phi(x)  over the minimizers x of f + g,  f(x) = dist(Ax, K)^2 / 2.

One evaluation is one product with A and one with its adjoint.  Every method calls callback(k, x), where k is the number of evaluations
used so far (rounded up) and x is the iterate.  The values of the compared methods are those of the cited papers, as far as they are printed there.
"""
import numpy as np


def norm(x):
    return float(np.sqrt(np.vdot(x, x)))


def first_step(P, x, Ax, gradient):
    """Step size c_0: try c = 1, 1/2, 1/4, ... until D_f(x+, x) <= |x+ - x|^2/(2c) for x+ = prox_{cg}(x - c grad f(x)).
    Returns |x+ - x|^2/(2 D_f(x+, x)), the inverse of the curvature of f that this step has measured, and the number of trials."""
    c, trials = 1.0, 0
    while True:
        d = P.prox_g(x - c * gradient) - x
        trials += 1
        D, dd = P.D_psi(P.A(x + d), Ax), float(np.vdot(d, d))
        if D <= dd / (2 * c):
            return (dd / (2 * D) if D > 0 else c), trials
        c /= 2


def first_weight(P, x, c0):
    """alpha_1 = 1/(mu c_0).  If phi_1 is not zero, at most s/c_0, where s is the first of 1, 1/2, 1/4, ... that is accepted for a
    gradient step for phi_1 at x."""
    alpha = 1.0 / ((P.mu1 + P.mu2) * c0)
    if P.grad_phi1 is None:
        return alpha
    d = P.grad_phi1(x)
    dd, s = float(np.vdot(d, d)), 1.0
    if dd > 0:
        curvature = float(np.vdot(d, P.grad_phi1(d))) / dd              # phi_1 is quadratic
        while s * curvature > 1:
            s /= 2
    return min(alpha, s / c0)


def fibig(P, K, callback, delta=0.3, theta=0.65, nu=0.5, bound=1e8, log=None):
    """FIBiG, Algorithm 1 of the paper, with beta_n = n^(-1.1).  theta = 0 gives the method without multiplier step.
    A x_n and grad phi_1(x_n) are stored, so that a trial step needs one product with A and one with its adjoint."""
    mu1, mu2 = P.mu1, P.mu2
    mu = mu1 + mu2
    smooth = P.grad_phi1 is not None
    x = x_old = P.x1
    Ax = Ax_old = P.A(x)
    Gx = Gx_old = P.grad_phi1(x) if smooth else None                    # grad phi_1 is linear
    g1 = P.At(P.res(Ax))
    c, trials = first_step(P, x, Ax, g1)
    products = 2 + trials
    alpha = first_weight(P, x, c)
    c_hat = c / (1 + mu2 * c * alpha)
    t, xi, n = 1.0, np.zeros_like(Ax), 0
    while products < 2 * K:
        n += 1
        if n > 1:
            alpha = alpha / (1 + delta / t)
        trial = (1 + n ** -1.1) * c
        dx, dAx, shift = x - x_old, Ax - Ax_old, alpha * xi
        dGx = Gx - Gx_old if smooth else None
        while True:
            if mu1 * trial * alpha >= 1:                                # this is q >= 1
                trial *= nu
                continue
            hat = trial / (1 + mu2 * trial * alpha)
            q = mu * hat * alpha
            T = c_hat / hat * t * t
            b = 1 - q * T
            t_new = 0.5 * (b + np.sqrt(b * b + 4 * T))
            eta = (t - 1) / t_new * (1 - q * t_new) / (1 - q)
            y, v = x + eta * dx, Ax + eta * dAx + shift
            residual = P.res(v)                                         # v - P_K(v)
            if n == 1:                                                  # y_1 = x_1, the gradient of f is known
                gradient = g1
                products += 1
            else:
                gradient = P.At(residual)
                products += 2
            if smooth:
                Gy = Gx + eta * dGx
                gradient = gradient + alpha * Gy
            x_new = P.prox(y - trial * gradient, trial * alpha)
            Ax_new = P.A(x_new)
            d = x_new - y
            D = P.D_psi(Ax_new + shift, v)
            if smooth:
                Gx_new = P.grad_phi1(x_new)
                D += 0.5 * alpha * float(np.vdot(d, Gx_new - Gy))
            if D <= float(np.vdot(d, d)) / (2 * trial):                 # test (3.5) of the paper
                break
            trial *= nu
        if products > 2 * K:
            break
        if theta:
            xi_new = xi + (theta / (t_new * alpha)) * (residual - shift)
            if norm(xi_new) <= bound:
                xi = xi_new
        x_old, x, Ax_old, Ax, t, c, c_hat = x, x_new, Ax, Ax_new, t_new, trial, hat
        if smooth:
            Gx_old, Gx = Gx, Gx_new
        if log is not None:
            log.append((products / 2, n, c, t, alpha, norm(xi)))
        callback((products + 1) // 2, x)
    return x


def malitsky(P, K, callback, q=1.0):
    """Accelerated primal-dual method of Chambolle and Pock (J. Math. Imaging Vision 40 (2011), Algorithm 2) for min G over Ax in K, G = (phi + g)/sigma.
    For K = {v} it is the method of Malitsky, arXiv:1706.02602v4, (45) and (46), p. 13, there written without dual variable; tau_0 = 1 on p. 14.
    If the proximal operator of phi + g has no closed form, the smooth part H of G enters with a gradient step as in (40), p. 12.  Then 1/tau_0 has to be
    larger than the Lipschitz constant L_h of grad H, and we take tau_0 = q/((1+q) L_h), q = 1."""
    x = x_old = P.x1
    explicit = P.prox_G is None
    tau = q / (1 + q) / P.L_h if explicit else q
    s = (1 / tau - (P.L_h if explicit else 0.0)) / P.L_f
    y = np.zeros_like(P.A(x))
    coefficient = 0.0
    for k in range(1, K + 1):
        u = y + s * P.A(x + coefficient * (x - x_old))
        y = s * P.res(u / s)                                            # for K = {v}: u - s v; for an orthant: projection onto the polar cone
        gradient = P.At(y)
        if explicit:
            x_new = P.prox_g((x - tau * (gradient + P.grad_phi1(x) / P.sigma)) / (1 + tau))
        else:
            x_new = P.prox_G(x - tau * gradient, tau)
        x_old, x = x, x_new
        coefficient = 1 / np.sqrt(1 + tau)
        tau, s = coefficient * tau, s / coefficient
        callback(k, x)
    return x


def ir_vfista(P, K, callback, factor=3.0, a=1.9):
    """IR-VFISTA.  Samadi, Burbano, Yousefian, arXiv:2504.08079v3, Algorithm 2: weights eta_k = eta_0 (k+1)^(-a).  The weights of the experiments are not
    printed there.  The best rates in Remark 4 are obtained for a close to 2.  eta_0 = 3 L_f/sigma was chosen on separate problems."""
    eta0 = factor * P.L_f / P.sigma

    def eta(k):
        return eta0 * (k + 1.0) ** (-a)

    def root(k):
        return np.sqrt((P.L_f + eta(k) * P.L_phi) / (eta(k) * P.sigma))

    x = y = P.x1
    for k in range(K):
        s = 1.0 / (P.L_f + eta(k) * P.L_phi)
        x_new = P.prox_g(y - s * (P.grad_f(y) + eta(k) * P.grad_phi(y)))
        y = x_new + (root(k) - 1) / (root(k + 1) + 1) * (x_new - x)
        x = x_new
        callback(k + 1, x)
    return x


def bi_fpg(P, K, callback, beta=10.0, gamma=20.0, c=10.0, alpha=4.0, delta=1.9):
    """Bi-FPG.  Bot, Chenchene, Csetnek, Hulett, Math. Program. (2026), doi:10.1007/s10107-026-02376-8, Algorithm 2: weights c/(k+beta)^delta, step
    0.95/L_f.  The values are those of Section 5.2 with delta = 1.9 from the interval (1,2) used there."""
    s = 0.95 / P.L_f
    x = x_old = P.x1
    for k in range(1, K + 1):
        y = x + (1 - alpha / (k + gamma + 1)) * (x - x_old)
        x_old, x = x, P.prox_g(y - s * (P.grad_f(y) + c / (k + beta) ** delta * P.grad_phi(y)))
        callback(k, x)
    return x


def big_sam(P, K, callback):
    """BiG-SAM.  Sabach, Shtern, SIAM J. Optim. 27 (2017), doi:10.1137/16M105592X.  Weights min(0.2/(k(1-beta)), 1) and steps 1/L_f and 2/(L_phi+sigma) as in
    Shehu, Vuong, Zemkoho, Optim. Methods Softw. 36 (2021), pp. 14-15; beta is the contraction constant of x -> x - s grad phi(x)."""
    s = 2.0 / (P.L_phi + P.sigma)
    beta = np.sqrt(max(0.0, 1 - 2 * s * P.sigma * P.L_phi / (P.sigma + P.L_phi)))
    x = P.x1
    for k in range(1, K + 1):
        a = min(0.2 / (k * (1 - beta)), 1.0)
        x = a * (x - s * P.grad_phi(x)) + (1 - a) * P.prox_g(x - P.grad_f(x) / P.L_f)
        callback(k, x)
    return x


METHODS = {
    "FIBiG": fibig,
    "FIBiG, theta = 0": lambda P, K, callback, **kw: fibig(P, K, callback, theta=0.0, **kw),
    "IR-VFISTA": ir_vfista,
    "Malitsky": malitsky,
    "Bi-FPG": bi_fpg,
    "BiG-SAM": big_sam,
}
