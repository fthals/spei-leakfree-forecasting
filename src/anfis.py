"""First-order Sugeno ANFIS (FCM-initialised, as genfis3) and its training algorithms.

Python translation of the MATLAB codes (CreateInitialFIS_fcm, Get/SetFISParams, TrainFISCost,
TrainAnfisUsingSA/GA/PSO). Parameter vector layout follows GetFISParams:
  for each input i, for each MF j: [sigma, centre]   (gaussmf params order in MATLAB)
  then for each output MF (= rule) j: [a_1 .. a_d, b]
Rule j uses MF j of every input (genfis3 structure, rules = clusters).

Changes w.r.t. the MATLAB defaults (documented for the paper):
  * search bounds are variable-wise and data-adaptive instead of the global [-1, 100]
    (SPEI is standardised and negative half of the time, so [-1, 100] excludes the
    relevant region for centres and negative consequent coefficients);
  * every algorithm gets the same budget of cost-function evaluations (NFE);
  * SA step-length cap: MATLAB line `v=d` (resets the whole vector) is applied element-wise.
"""
import numpy as np
import torch

EPS = 1e-12


# ----------------------------------------------------------------------------- FIS core
class FIS:
    def __init__(self, d, c):
        self.d, self.c = d, c
        self.n_prem = 2 * d * c
        self.n_par = self.n_prem + c * (d + 1)

    def unpack(self, P):
        """P: (B, n_par) -> sigma (B,d,c), centre (B,d,c), cons (B,c,d+1)."""
        B = P.shape[0]
        prem = P[:, : self.n_prem].reshape(B, self.d, self.c, 2)
        cons = P[:, self.n_prem:].reshape(B, self.c, self.d + 1)
        return prem[..., 0], prem[..., 1], cons

    def firing(self, X, sig, cen):
        # X (n,d) -> normalised firing strengths (B,n,c); loop over the few inputs (fast)
        inv = 1.0 / (np.abs(sig) + EPS)                     # (B,d,c)
        acc = np.zeros((sig.shape[0], X.shape[0], self.c))
        for i in range(self.d):
            z = (X[None, :, i, None] - cen[:, None, i, :]) * inv[:, None, i, :]
            acc += z * z
        w = np.exp(-0.5 * acc)
        return w / (w.sum(-1, keepdims=True) + EPS)

    def predict(self, P, X):
        P = np.atleast_2d(P)
        sig, cen, cons = self.unpack(P)
        wn = self.firing(X, sig, cen)
        f = np.matmul(X[None], cons[:, :, :-1].transpose(0, 2, 1)) + cons[:, None, :, -1]
        return np.sum(wn * f, -1)  # (B,n)

    def rmse(self, P, X, y):
        e = self.predict(P, X) - y[None]
        return np.sqrt(np.mean(e**2, axis=1))

    def lse_consequents(self, sig, cen, X, y, ridge=1e-8):
        wn = self.firing(X, sig[None], cen[None])[0]
        X1 = np.hstack([X, np.ones((len(X), 1))])
        A = (wn[:, :, None] * X1[:, None, :]).reshape(len(X), -1)
        th = np.linalg.solve(A.T @ A + ridge * np.eye(A.shape[1]), A.T @ y)
        return th.reshape(self.c, self.d + 1)

    def pack(self, sig, cen, cons):
        prem = np.stack([sig, cen], -1).reshape(-1)
        return np.concatenate([prem, cons.reshape(-1)])


def fcm(data, c, rng, m=2.0, max_iter=100, min_imp=1e-5):
    n = len(data)
    U = rng.random((c, n))
    U /= U.sum(0)
    obj_old = np.inf
    for _ in range(max_iter):
        Um = U**m
        cen = Um @ data / Um.sum(1, keepdims=True)
        dist = np.linalg.norm(data[None] - cen[:, None], axis=2) + EPS
        obj = np.sum(Um * dist**2)
        U = dist ** (-2 / (m - 1))
        U /= U.sum(0)
        if abs(obj_old - obj) < min_imp:
            break
        obj_old = obj
    return cen, U


def initial_fis(X, y, c, seed, m=2.0):
    """genfis3-like: FCM on [X y], Gaussian MFs from cluster centres/spreads, LSE consequents."""
    rng = np.random.default_rng(seed)
    cen, U = fcm(np.hstack([X, y[:, None]]), c, rng, m)
    Um = U**m
    d = X.shape[1]
    centre = cen[:, :d].T  # (d,c)
    sig = np.sqrt((Um[:, :, None] * (X[None] - cen[None, :, :d].transpose(1, 0, 2)) ** 2).sum(1)
                  / Um.sum(1, keepdims=True)).T
    sig = np.maximum(sig, 0.05)
    fis = FIS(d, c)
    cons = fis.lse_consequents(sig, centre, X, y)
    return fis, fis.pack(sig, centre, cons)


def bounds(fis, X, p0):
    lo, hi = np.empty(fis.n_par), np.empty(fis.n_par)
    xmin, xmax = X.min(0), X.max(0)
    rngx = xmax - xmin
    for i in range(fis.d):
        for j in range(fis.c):
            b = 2 * (i * fis.c + j)
            lo[b], hi[b] = 0.05, rngx[i]                       # sigma
            lo[b + 1], hi[b + 1] = xmin[i] - 0.25 * rngx[i], xmax[i] + 0.25 * rngx[i]  # centre
    B = max(3.0, 2 * np.abs(p0[fis.n_prem:]).max())
    lo[fis.n_prem:], hi[fis.n_prem:] = -B, B
    return lo, np.maximum(hi, lo + 1e-6)


# ----------------------------------------------------------------------------- SA
def train_sa(fis, X, y, p0, lo, hi, nfe, seed, NS=4, NT=2, FACT=0.9, NINI=10, CK=1.0):
    rng = np.random.default_rng(seed)
    nvar = fis.n_par
    cost = lambda p: float(fis.rmse(p[None], X, y)[0])
    ncht = max(1, (nfe - NINI - 1) // (NT * NS * nvar))
    v = (hi - lo) / 10.0
    XOP = p0.copy(); FOP = cost(XOP); FMAX = FOP
    for _ in range(NINI):
        XT = lo + (hi - lo) * rng.random(nvar)
        f = cost(XT)
        if f <= FOP:
            XOP, FOP = XT, f
        FMAX = max(FMAX, f)
    T = (FMAX - FOP) ** 2 / (CK * FMAX**2) + 1e-12
    XT, XI, FI = XOP.copy(), XOP.copy(), FOP
    curve = []
    for K in range(ncht):
        for L in range(NT):
            nsucc = np.zeros(nvar)
            for M in range(NS):
                for J in range(nvar):
                    XT[J] = XT[J] + (rng.random() * 2 - 1) * v[J]
                    if XT[J] < lo[J]:                         # cut.m
                        XT[J] = lo[J] + rng.random() * 0.1 * (hi[J] - lo[J])
                    if XT[J] > hi[J]:
                        XT[J] = lo[J] + (rng.random() + 9.0) * 0.1 * (hi[J] - lo[J])
                    f = cost(XT)
                    if FI > f:
                        FI, XI = f, XT.copy(); nsucc[J] += 1
                        if FOP > f:
                            FOP, XOP = f, XT.copy()
                    elif rng.random() <= np.exp((FI - f) / T):
                        FI, XI = f, XT.copy(); nsucc[J] += 1
                    else:
                        XT = XI.copy()
            chi = nsucc / NS
            v = np.where(chi < 0.4, v / (1 + 2 * (0.4 - chi) / 0.4),
                         np.where(chi > 0.6, v * (1 + 2 * (chi - 0.6) / 0.4), v))
            v = np.minimum(v, (hi - lo) / 5.0)
            if np.all(v < 1e-12):
                return XOP, curve
        XT, XI, FI = XOP.copy(), XOP.copy(), FOP
        T *= FACT
        curve.append(FOP)
    return XOP, curve


# ----------------------------------------------------------------------------- GA
def train_ga(fis, X, y, p0, lo, hi, nfe, seed, nPop=50, pc=0.9, pm=0.7, gamma=0.7, mu=0.35, beta=8):
    rng = np.random.default_rng(seed)
    nvar = fis.n_par
    nc = 2 * round(pc * nPop / 2); nm = round(pm * nPop)
    max_it = max(1, (nfe - nPop) // (nc + nm))
    pop = lo + (hi - lo) * rng.random((nPop, nvar)); pop[0] = p0
    cost = fis.rmse(pop, X, y)
    o = np.argsort(cost); pop, cost = pop[o], cost[o]
    worst = cost[-1]; curve = []
    nmu = int(np.ceil(mu * nvar)); sigma = 0.1 * (hi - lo)
    for _ in range(max_it):
        P = np.exp(-beta * cost / worst); P /= P.sum()
        cP = np.cumsum(P)
        i1 = np.minimum(np.searchsorted(cP, rng.random(nc // 2)), nPop - 1)
        i2 = np.minimum(np.searchsorted(cP, rng.random(nc // 2)), nPop - 1)
        a = rng.uniform(-gamma, 1 + gamma, (nc // 2, nvar))
        x1, x2 = pop[i1], pop[i2]
        kids = np.vstack([a * x1 + (1 - a) * x2, a * x2 + (1 - a) * x1])
        kids = np.clip(kids, lo, hi)
        mut = pop[rng.integers(0, nPop, nm)].copy()
        for r in range(nm):
            j = rng.choice(nvar, nmu, replace=False)
            mut[r, j] += sigma[j] * rng.standard_normal(nmu)
        mut = np.clip(mut, lo, hi)
        new = np.vstack([kids, mut])
        allp = np.vstack([pop, new]); allc = np.concatenate([cost, fis.rmse(new, X, y)])
        o = np.argsort(allc); allp, allc = allp[o], allc[o]
        worst = max(worst, allc[-1])
        pop, cost = allp[:nPop], allc[:nPop]
        curve.append(cost[0])
    return pop[0], curve


# ----------------------------------------------------------------------------- PSO
def train_pso(fis, X, y, p0, lo, hi, nfe, seed, nPop=50, w=1.0, wdamp=0.99, c1=1.0, c2=2.0):
    rng = np.random.default_rng(seed)
    nvar = fis.n_par
    max_it = max(1, (nfe - nPop) // nPop)
    pos = lo + (hi - lo) * rng.random((nPop, nvar)); pos[0] = p0
    vel = np.zeros_like(pos); vmax = 0.1 * (hi - lo)
    cost = fis.rmse(pos, X, y)
    pb, pbc = pos.copy(), cost.copy()
    g = pb[pbc.argmin()].copy(); gc = pbc.min(); curve = []
    for _ in range(max_it):
        # MATLAB updates particles sequentially (global best can change inside the sweep);
        # here the sweep is vectorised with the global best of the previous iteration.
        vel = w * vel + c1 * rng.random((nPop, nvar)) * (pb - pos) + c2 * rng.random((nPop, nvar)) * (g - pos)
        vel = np.clip(vel, -vmax, vmax)
        pos = pos + vel
        out = (pos < lo) | (pos > hi)
        vel[out] = -vel[out]
        pos = np.clip(pos, lo, hi)
        cost = fis.rmse(pos, X, y)
        imp = cost < pbc
        pb[imp], pbc[imp] = pos[imp], cost[imp]
        if pbc.min() < gc:
            gc = pbc.min(); g = pb[pbc.argmin()].copy()
        curve.append(gc)
        w *= wdamp
    return g, curve


# ----------------------------------------------------------------------------- BP / HB (torch)
def _torch_forward(sig, cen, cons, X):
    z = (X[:, :, None] - cen[None]) / (sig.abs()[None] + EPS)
    w = torch.exp(-0.5 * (z**2).sum(1))
    wn = w / (w.sum(1, keepdim=True) + EPS)
    X1 = torch.cat([X, torch.ones(len(X), 1, dtype=X.dtype)], 1)
    f = X1 @ cons.T
    return (wn * f).sum(1)


def train_gradient(fis, X, y, p0, epochs, hybrid, step0=0.01, inc=1.1, dec=0.9):
    """MATLAB anfis-style training. hybrid=True: premise by gradient descent, consequents by LSE
    each epoch (Jang 1993). hybrid=False: all parameters by back-propagation (steepest descent).
    Step size follows anfis' heuristic: x1.1 after 4 consecutive error decreases, x0.9 after two
    up-down oscillations; updates are step * grad / ||grad||."""
    sig0, cen0, cons0 = fis.unpack(p0[None])
    sig = torch.tensor(sig0[0], dtype=torch.float64, requires_grad=True)
    cen = torch.tensor(cen0[0], dtype=torch.float64, requires_grad=True)
    cons = torch.tensor(cons0[0], dtype=torch.float64, requires_grad=not hybrid)
    Xt, yt = torch.tensor(X), torch.tensor(y)
    step, hist, curve = step0, [], []
    best, best_p = np.inf, p0.copy()
    for ep in range(epochs):
        if hybrid:
            with torch.no_grad():
                c = fis.lse_consequents(sig.detach().numpy(), cen.detach().numpy(), X, y)
                cons.copy_(torch.tensor(c))
        loss = torch.sqrt(torch.mean((_torch_forward(sig, cen, cons, Xt) - yt) ** 2))
        params = [sig, cen] + ([] if hybrid else [cons])
        grads = torch.autograd.grad(loss, params)
        gnorm = torch.sqrt(sum((g**2).sum() for g in grads)) + EPS
        e = loss.item()
        if e < best:
            best = e
            best_p = fis.pack(np.abs(sig.detach().numpy()), cen.detach().numpy(), cons.detach().numpy())
        curve.append(e); hist.append(e)
        if len(hist) >= 5 and all(hist[-i] < hist[-i - 1] for i in range(1, 5)):
            step *= inc; hist = hist[-1:]
        elif len(hist) >= 5 and (hist[-1] > hist[-2] < hist[-3] > hist[-4] < hist[-5] or
                                 hist[-1] < hist[-2] > hist[-3] < hist[-4] > hist[-5]):
            step *= dec; hist = hist[-1:]
        with torch.no_grad():
            for p_, g_ in zip(params, grads):
                p_ -= step * g_ / gnorm
    return best_p, curve
