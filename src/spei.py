"""SPI / SPEI computation mirroring the R `SPEI` package (Beguería & Vicente-Serrano).

- PET: Thornthwaite (1948), as in SPEI::thornthwaite
- SPEI: rectangular kernel accumulation of D = P - PET, generalized logistic (log-logistic)
  fitted per calendar month with unbiased PWM / L-moments (fit = 'ub-pwm')
- SPI: gamma fitted per calendar month with unbiased PWM, mixed distribution for zeros
- ref_mask lets the distributions (and the Thornthwaite heat index) be calibrated on a
  reference period only (equivalent to ref.start / ref.end in R) -> leakage-free indices.
"""
import numpy as np
from scipy import stats
from scipy.special import gammainc

DELTA = np.array([-20.7, -12.8, -1.8, 9.8, 18.9, 23.1, 21.2, 13.7, 3.0, -8.5, -18.1, -22.8])
NDM = np.array([31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31])


def thornthwaite(T, month, lat, ref_mask=None, hot_formula=True):
    T = np.asarray(T, float)
    month = np.asarray(month, int)
    if ref_mask is None:
        ref_mask = np.ones_like(T, bool)
    tld = np.clip(np.tan(np.radians(lat)) * np.tan(np.radians(DELTA)), -1, 1)
    N = 24 * np.arccos(-tld) / np.pi
    K = N / 12 * NDM / 30
    Tavg = np.array([T[ref_mask & (month == m)].mean() for m in range(1, 13)])
    Tavg[Tavg < 0] = 0
    J = np.sum((Tavg / 5) ** 1.514)
    q = 6.75e-7 * J**3 - 7.71e-5 * J**2 + 1.792e-2 * J + 0.49239
    Tp = np.where(T < 0, 0, T)
    Km = K[month - 1]
    pet = Km * 16 * (10 * Tp / J) ** q
    if hot_formula:
        hot = Tp >= 26.5
        pet[hot] = Km[hot] * (-415.85 + 32.24 * Tp[hot] - 0.43 * Tp[hot] ** 2)
    return pet


def accumulate(x, k):
    x = np.asarray(x, float)
    out = np.full_like(x, np.nan)
    c = np.convolve(x, np.ones(k), mode="valid")
    out[k - 1:] = c
    return out


def _lmom3(x):
    """Unbiased sample L-moments l1, l2, t3 (Hosking 1990)."""
    x = np.sort(x)
    n = len(x)
    i = np.arange(1, n + 1)
    b0 = x.mean()
    b1 = np.sum((i - 1) / (n - 1) * x) / n
    b2 = np.sum((i - 1) * (i - 2) / ((n - 1) * (n - 2)) * x) / n
    l1, l2, l3 = b0, 2 * b1 - b0, 6 * b2 - 6 * b1 + b0
    return l1, l2, l3 / l2, (b0, b1, b2)


def glo_fit(x):
    l1, l2, t3, _ = _lmom3(x)
    k = -t3
    if abs(k) < 1e-6:
        return l1, l2, 0.0
    a = l2 * np.sin(k * np.pi) / (k * np.pi)
    xi = l1 - a * (1 / k - np.pi / np.sin(k * np.pi))
    return xi, a, k


def glo_cdf(x, xi, a, k):
    y = (x - xi) / a
    if k != 0:
        arg = 1 - k * y
        with np.errstate(invalid="ignore", divide="ignore"):
            y = np.where(arg > 0, -np.log(arg) / k, np.where(k > 0, np.inf, -np.inf))
    return 1 / (1 + np.exp(-y))


def gamma_pwm_fit(x):
    """Gamma via L-moments (Hosking), as lmomco::pargam."""
    l1, l2, _, _ = _lmom3(x)
    cv = l2 / l1
    if cv >= 0.5:
        t = 1 - cv
        alpha = t * (0.7213 - 0.5947 * t) / (1 - 2.1817 * t + 1.2113 * t**2)
    else:
        t = np.pi * cv**2
        alpha = (1 - 0.3080 * t) / (t - 0.05812 * t**2 + 0.01765 * t**3)
    return alpha, l1 / alpha




def _dist_cdf(fitv, v):
    """Alternative distributions for the sensitivity analysis (L-moment fits, Hosking 1990)."""
    import os
    from scipy.special import gamma as G
    d = os.environ.get("SPEI_DIST", "glo")
    l1, l2, t3, _ = _lmom3(fitv)
    if d == "glo":
        return glo_cdf(v, *glo_fit(fitv))
    if d == "pe3":
        if abs(t3) < 1 / 3:
            z = 3 * np.pi * t3 ** 2; al = (1 + 0.2906 * z) / (z + 0.1882 * z ** 2 + 0.0442 * z ** 3)
        else:
            z = 1 - abs(t3); al = (0.36067 * z - 0.59567 * z ** 2 + 0.25361 * z ** 3) / (1 - 2.78861 * z + 2.56096 * z ** 2 - 0.77045 * z ** 3)
        g = 2 / np.sqrt(al) * np.sign(t3)
        sig = l2 * np.sqrt(np.pi) * np.sqrt(al) * np.exp(np.log(G(al)) - np.log(G(al + 0.5))) if al < 150 else l2 * np.sqrt(np.pi)
        return stats.pearson3.cdf(v, g, loc=l1, scale=sig)
    if d == "gev":
        c = 2 / (3 + t3) - np.log(2) / np.log(3); k = 7.8590 * c + 2.9554 * c ** 2
        a = l2 * k / ((1 - 2 ** -k) * G(1 + k)); xi = l1 - a * (1 - G(1 + k)) / k
        return stats.genextreme.cdf(v, k, loc=xi, scale=a)
    raise ValueError(d)


def _standardize(acc, month, ref_mask, kind):
    z = np.full_like(acc, np.nan)
    for m in range(1, 13):
        sel = month == m
        fitv = acc[sel & ref_mask & ~np.isnan(acc)]
        v = acc[sel]
        ok = ~np.isnan(v)
        if kind == "spei":
            p = _dist_cdf(fitv, v[ok])
        else:
            pos = fitv[fitv > 0]
            q0 = 1 - len(pos) / len(fitv)
            al, sc = gamma_pwm_fit(pos)
            # as in R SPEI: cdf = pze + (1 - pze) * pgam(x)
            p = q0 + (1 - q0) * gammainc(al, np.maximum(v[ok], 0) / sc)
        zz = np.full(v.shape, np.nan)
        zz[ok] = stats.norm.ppf(np.clip(p, 1e-10, 1 - 1e-10))
        z[np.where(sel)[0]] = zz
    return z


# Values beyond +-SPEI_CLIP are truncated. Months outside the support of the fitted log-logistic
# distribution would otherwise get -inf (here: the 1e-10 probability floor, about -6.4).
import os as _os
SPEI_CLIP = float(_os.environ.get("SPEI_CLIP", "3"))


def spei(P, T, month, lat, k, ref_mask=None, hot_formula=True, clip=None):
    P = np.asarray(P, float)
    if ref_mask is None:
        ref_mask = np.ones_like(P, bool)
    D = P - thornthwaite(T, month, lat, ref_mask, hot_formula)
    z = _standardize(accumulate(D, k), np.asarray(month), ref_mask, "spei")
    c = SPEI_CLIP if clip is None else clip
    return np.clip(z, -c, c) if c > 0 else z


def spi(P, month, k, ref_mask=None):
    P = np.asarray(P, float)
    if ref_mask is None:
        ref_mask = np.ones_like(P, bool)
    return _standardize(accumulate(P, k), np.asarray(month), ref_mask, "spi")
