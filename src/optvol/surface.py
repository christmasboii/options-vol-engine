"""Implied forwards, implied-vol smiles, SVI / SSVI fits, and out-of-sample tests of them.

Notation: k = ln(K / F) is log-moneyness and w = iv^2 * tau is total variance.

N_PAIRS and WEIGHT_FLOOR were checked on data before 2023-07-01 only, and the quote filters were set in
advance from the 5 USDT tick. FIT_GRID and PENALTIES were picked on the same early data, to make every repair
converge quickly. MAX_PAIR_SPREAD is the exception: it was set by comparing parity forwards
with spot over the whole sample (never by looking at smile errors).
"""

from __future__ import annotations

import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.interpolate import CubicSpline
from scipy.optimize import least_squares

from optvol import black
from optvol.data import load_options

KEYS = ["ts", "expiry"]
N_PAIRS = 3  # call/put pairs per forward; 3 gave the steadiest basis on data before 2023-07-01
MAX_PAIR_SPREAD = 0.05  # call spread + put spread, as a fraction of strike, above which parity says nothing
MIN_TAU = 1 / 365.25  # one day; closer to expiry, vol is mostly rounding and timing noise
MAX_REL_SPREAD = 0.5  # (ask - bid) / mid
MIN_VEGA = 100.0  # USDT per 1.00 of vol; below it one 5 USDT price tick is worth more than 5 vol points
WEIGHT_FLOOR = 0.01  # quotes tighter than one vol point all get the same weight
MIN_QUOTES = 7  # usable OTM strikes per expiry, so that at least 5 (the SVI parameters) are left to fit
HOLDOUT = 0.3
SEED = 7
CUTOFF = pd.Timestamp("2023-07-01")


def implied_forwards(quotes: pd.DataFrame, n_pairs: int = N_PAIRS) -> pd.DataFrame:
    """Forward per (ts, expiry) from put-call parity, F = K + C - P (undiscounted USDT prices).

    Takes the median over the ``n_pairs`` strikes with the smallest call spread + put spread. In-the-money
    quotes are very wide, so these are the strikes near the money, found without knowing the forward.
    A (ts, expiry) with no pair tighter than MAX_PAIR_SPREAD is left out.
    Returns ts, expiry, tau, forward, n_pairs.
    """
    q = quotes.loc[quotes["mid"].notna(), [*KEYS, "tau", "strike", "is_call", "mid", "bid", "ask"]]
    q = q.assign(spread=q["ask"] - q["bid"])
    calls, puts = q[q["is_call"]], q[~q["is_call"]]
    p = calls.merge(puts, on=[*KEYS, "strike"], suffixes=("", "_put"))
    p["forward"] = p["strike"] + p["mid"] - p["mid_put"]
    p["spread"] += p["spread_put"]
    p = p[p["spread"] <= MAX_PAIR_SPREAD * p["strike"]].copy()
    p["moneyness"] = (p["mid"] - p["mid_put"]).abs()  # breaks ties in favour of the strike nearest the money
    best = p.sort_values([*KEYS, "spread", "moneyness"]).groupby(KEYS).head(n_pairs)
    return best.groupby(KEYS, as_index=False).agg(
        tau=("tau", "first"), forward=("forward", "median"), n_pairs=("forward", "size"))


def otm_vols(quotes: pd.DataFrame, forwards: pd.DataFrame) -> pd.DataFrame:
    """Implied vols of the usable out-of-the-money quotes (calls at K >= F, puts below).

    Only OTM quotes are used because in-the-money ones have the same vol by parity but far wider spreads.
    A quote is kept if it is two-sided, its relative spread is at most MAX_REL_SPREAD, it has MIN_TAU left,
    its vega is at least MIN_VEGA, and its forward comes from two or more parity pairs.
    """
    f = forwards.loc[forwards["n_pairs"] >= 2, [*KEYS, "forward"]]
    q = quotes.merge(f, on=KEYS)
    tight = (q["ask"] - q["bid"]) <= MAX_REL_SPREAD * q["mid"]  # False when one side is missing
    q = q[(q["is_call"] == (q["strike"] >= q["forward"])) & tight & (q["tau"] >= MIN_TAU)].copy()
    contract = [q[c].to_numpy() for c in ("forward", "strike", "tau", "is_call")]
    for side, name in (("mid", "iv"), ("bid", "iv_bid"), ("ask", "iv_ask")):
        q[name] = black.implied_vol(q[side].to_numpy(), *contract)
    F, K, tau, is_call = contract
    q["vega"] = black.greeks(F, K, tau, q["iv"].to_numpy(), is_call)["vega"]
    q["k"] = np.log(q["strike"] / q["forward"])
    q["w"] = q["iv"] ** 2 * q["tau"]
    q["iv_spread"] = q["iv_ask"] - q["iv_bid"]
    q["weight"] = 1 / q["iv_spread"].clip(lower=WEIGHT_FLOOR)
    q = q[(q["vega"] >= MIN_VEGA) & q["iv_spread"].notna()]
    return q.sort_values([*KEYS, "strike"], ignore_index=True)


@dataclass(frozen=True)
class SVISlice:
    """Raw SVI smile for one expiry: w(k) = a + b (rho (k - m) + sqrt((k - m)^2 + sigma^2))."""

    a: float
    b: float
    rho: float
    m: float
    sigma: float
    tau: float = 1.0

    def total_variance(self, k):
        x = np.asarray(k, dtype=float) - self.m
        return self.a + self.b * (self.rho * x + np.sqrt(x**2 + self.sigma**2))

    def vol(self, k):
        return np.sqrt(self.total_variance(k) / self.tau)

    def butterfly_g(self, k):
        """Gatheral's g(k). The implied probability density has the sign of g, so g < 0 is an arbitrage."""
        k = np.asarray(k, dtype=float)
        x = k - self.m
        root = np.sqrt(x**2 + self.sigma**2)
        w = self.total_variance(k)
        w1 = self.b * (self.rho + x / root)
        w2 = self.b * self.sigma**2 / root**3
        return (1 - k * w1 / (2 * w)) ** 2 - w1**2 / 4 * (1 / w + 1 / 4) + w2 / 2

    @classmethod
    def _from_box(cls, p, tau) -> SVISlice:
        """Parameters in which every constraint is a plain bound: left and right wing slopes
        b(1 - rho), b(1 + rho) in [0, 2] (Lee), and minimum total variance above 0."""
        return cls(*(float(x) for x in _raw(p)), tau)

    def box(self) -> np.ndarray:
        """Inverse of _from_box: (w_min, left slope, right slope, m, sigma)."""
        left, right = self.b * (1 - self.rho), self.b * (1 + self.rho)
        return np.array([self.a + self.sigma * np.sqrt(left * right), left, right, self.m, self.sigma])

    @classmethod
    def fit(cls, k, iv, tau, weight=None, no_butterfly: bool = True) -> SVISlice:
        """Weighted least squares on vols. If the free fit has g < 0 somewhere, refit with a penalty on
        negative g, raising the penalty until the check on a fine grid passes."""
        k, iv = np.asarray(k, dtype=float), np.asarray(iv, dtype=float)
        weight = np.ones_like(k) if weight is None else np.asarray(weight, dtype=float)
        weight = weight / np.sqrt(np.sum(weight**2))  # the objective is then a weighted mean square error
        lower, upper = _svi_bounds(k, iv, tau)
        grid = g_grid(k, 60)

        def residuals(p, penalty):
            s = cls._from_box(p, tau)
            error = weight * (s.vol(k) - iv)
            if penalty == 0:
                return error
            return np.r_[error, penalty * np.minimum(s.butterfly_g(grid) - 1e-3, 0)]

        def solve(start, penalty):
            start = np.clip(start, lower + 1e-9 * (upper - lower), upper - 1e-9 * (upper - lower))
            return least_squares(residuals, start, bounds=(lower, upper), x_scale="jac",
                                 args=(penalty,), max_nfev=200)

        starts = _svi_starts(k, iv**2 * tau, weight / (2 * iv * tau), lower, upper)
        best = min((solve(p, 0) for p in starts), key=lambda r: r.cost).x
        for penalty in (0.01, 0.1, 1.0, 10.0, 100.0):
            if not no_butterfly or cls._from_box(best, tau).min_g(k) >= 0:
                break
            best = solve(best, penalty).x
        return cls._from_box(best, tau)

    def min_g(self, k_quoted) -> float:
        return float(self.butterfly_g(g_grid(k_quoted, 1000)).min())


def _raw(p):
    """Box parameters (w_min, left slope, right slope, m, sigma) to raw SVI (a, b, rho, m, sigma)."""
    w_min, left, right, m, sigma = p
    a = w_min - sigma * np.sqrt(left * right)
    return a, (left + right) / 2, (right - left) / (left + right), m, sigma


def _svi_bounds(k, iv, tau) -> tuple[np.ndarray, np.ndarray]:
    """Lower and upper bounds of the box parameters for one expiry's quotes."""
    width = np.ptp(k)
    return (np.array([1e-7, 1e-6, 1e-6, k.min() - width / 2, 0.05 * width]),
            np.array([2 * np.max(iv**2 * tau), 2.0, 2.0, k.max() + width / 2, 3 * width]))


def g_grid(k, n: int) -> np.ndarray:
    """2n points out to 3 either side of the quoted strikes' centre, geometrically spaced: dense near the
    quotes, which may span only a few percent, and still covering the far wings."""
    offsets = np.geomspace(0.02 * np.ptp(k), 3.0, n)
    return (np.min(k) + np.max(k)) / 2 + np.r_[-offsets[::-1], offsets]


def _svi_starts(k, w, weight, lower, upper, n_best: int = 2) -> list[np.ndarray]:
    """Starting points for the SVI fit. For fixed (m, sigma), w is linear in (a, b rho, b), so each point of
    a small (m, sigma) grid needs only a linear regression (Zeliade's quasi-explicit idea)."""
    found = []
    for m in np.linspace(k.min(), k.max(), 6):
        for sigma in np.ptp(k) * np.array([0.08, 0.25, 0.8]):
            x = k - m
            root = np.sqrt(x**2 + sigma**2)
            X = np.column_stack([np.ones_like(k), x, root])
            a, d, b = np.linalg.lstsq(X * weight[:, None], w * weight, rcond=None)[0]
            left, right = np.clip([b - d, b + d], 1e-4, 2.0)
            a = np.average(w - (right - left) / 2 * x - (right + left) / 2 * root, weights=weight**2)
            p = np.clip([a + sigma * np.sqrt(left * right), left, right, m, sigma], lower, upper)
            error = weight * (SVISlice._from_box(p, 1.0).total_variance(k) - w)
            found.append((error @ error, p))
    return [p for _, p in sorted(found, key=lambda t: t[0])[:n_best]]


@dataclass(frozen=True)
class SSVISurface:
    """Gatheral-Jacquier surface: w(k, theta) = theta/2 (1 + rho phi k + sqrt((phi k + rho)^2 + 1 - rho^2)),
    with phi(theta) = eta / (theta^gamma (1 + theta)^(1 - gamma)) and theta the at-the-money total variance.

    No butterfly arbitrage if eta (1 + |rho|) <= 2 and 0 < gamma <= 1/2; no calendar arbitrage if in
    addition theta never decreases with expiry. The fit imposes all three.
    """

    taus: np.ndarray
    thetas: np.ndarray
    rho: float
    eta: float
    gamma: float

    def total_variance(self, k, tau):
        """theta is linear in tau between fitted expiries, and through the origin before the first."""
        return _ssvi_w(np.asarray(k, dtype=float), self.theta(tau), self.rho, self.eta, self.gamma)

    def theta(self, tau):
        x, y = np.r_[0.0, self.taus], np.r_[0.0, self.thetas]
        slope = y[-1] / x[-1]  # beyond the last expiry: constant at-the-money vol
        return np.interp(tau, x, y) + slope * np.maximum(np.asarray(tau) - x[-1], 0)

    def vol(self, k, tau):
        return np.sqrt(self.total_variance(k, tau) / tau)

    @classmethod
    def fit(cls, k, iv, tau, weight=None) -> SSVISurface:
        """All expiries at once. Parameters: increments of theta, rho, eta as a share of its limit, gamma."""
        k, iv, tau = (np.asarray(x, dtype=float) for x in (k, iv, tau))
        weight = np.ones_like(k) if weight is None else np.asarray(weight, dtype=float)
        weight = weight / np.sqrt(np.sum(weight**2))
        taus, which = np.unique(tau, return_inverse=True)
        n = len(taus)
        nearest = [np.flatnonzero(which == i)[np.argmin(np.abs(k[which == i]))] for i in range(n)]
        theta0 = np.maximum.accumulate(iv[nearest] ** 2 * taus)

        def unpack(p):
            rho, share, gamma = p[n:]
            return np.cumsum(p[:n]), rho, share * 2 / (1 + abs(rho)), gamma

        def residuals(p):
            theta, rho, eta, gamma = unpack(p)
            return weight * (np.sqrt(_ssvi_w(k, theta[which], rho, eta, gamma) / tau) - iv)

        start = np.r_[np.maximum(np.diff(theta0, prepend=0), 1e-6), -0.05, 0.5, 0.4]
        lower, upper = np.r_[np.full(n, 1e-8), -0.95, 0.01, 0.01], np.r_[np.full(n, 10.0), 0.95, 1.0, 0.5]
        r = least_squares(residuals, start, bounds=(lower, upper), x_scale="jac", max_nfev=200)
        theta, rho, eta, gamma = unpack(r.x)
        return cls(taus, theta, float(rho), float(eta), float(gamma))


    def svi_slice(self, tau) -> SVISlice:
        """Every SSVI smile is also an SVI smile; this is the one at expiry tau."""
        theta, rho = float(self.theta(tau)), self.rho
        phi = self.eta / (theta**self.gamma * (1 + theta) ** (1 - self.gamma))
        return SVISlice(theta / 2 * (1 - rho**2), theta * phi / 2, rho, -rho / phi,
                        float(np.sqrt(1 - rho**2) / phi), tau)


def _ssvi_w(k, theta, rho, eta, gamma):
    x = eta / (theta**gamma * (1 + theta) ** (1 - gamma)) * k
    return theta / 2 * (1 + rho * x + np.sqrt((x + rho) ** 2 + 1 - rho**2))


# ---------------------------------------------------------------------------------------------------------
# SVI slices repaired together, so that neighbouring expiries do not cross

FIT_GRID = np.r_[-np.geomspace(20, 3e-3, 130), 0, np.geomspace(3e-3, 20, 130)]  # where crossing is penalised
CHECK_GRID = np.r_[-np.geomspace(100, 1e-4, 1000), 0, np.geomspace(1e-4, 100, 1000)]  # where it is ruled out
AUDIT_GRID = np.r_[-np.geomspace(1000, 2, 1000), np.linspace(-2, 2, 20001), np.geomspace(2, 1000, 1000)]
TOLERANCE = 1e-9  # on g and on log(w_far / w_near)
MARGIN = 1e-3  # the penalty aims this far inside the arbitrage-free region
PENALTIES = (0.01, 0.1, 1.0, 10.0, 100.0)


def _g_and_log_w(box: np.ndarray, k: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """g(k) and log w(k) with one row per expiry. Two columns are added to log w: the log wing slopes, whose
    differences are the limits of log(w_far / w_near) as k goes to minus and plus infinity."""
    s = SVISlice(*_raw(box.T[:, :, None]))
    return s.butterfly_g(k), np.c_[np.log(s.total_variance(k)), np.log(box[:, 1:3])]


def violations(slices: list[SVISlice], k: np.ndarray = CHECK_GRID) -> tuple[np.ndarray, np.ndarray]:
    """Which slices have g < 0, and which neighbouring pairs (in order of expiry) have the later total
    variance below the earlier one, at any point of k or in the limit of either wing."""
    g, log_w = _g_and_log_w(np.array([s.box() for s in slices]), k)
    return ~(g.min(axis=1) >= -TOLERANCE), ~(np.diff(log_w, axis=0).min(axis=1) >= -TOLERANCE)


def repair(slices: list[SVISlice], quotes: list[tuple], ssvi: SSVISurface) -> tuple[list[SVISlice], bool]:
    """Remove butterfly and calendar arbitrage from one snapshot's slices, ordered by expiry.

    Only slices in a violation are refitted, together, to their own quotes (k, iv, tau, weight per expiry)
    plus a penalty on g < 0 and on w_far < w_near. The penalty rises until ``violations`` finds nothing;
    slices that a refit starts to cross join in. If it never passes, every slice comes from SSVI, which is
    arbitrage-free by construction. Returns (slices, whether it fell back).
    """
    box, taus = np.array([s.box() for s in slices]), [s.tau for s in slices]
    n, each = len(slices), np.arange(len(slices))
    which = np.repeat(each, [len(q[0]) for q in quotes])
    k, iv = (np.concatenate([q[i] for q in quotes]) for i in (0, 1))
    weight = np.concatenate([q[3] / np.sqrt(np.sum(q[3] ** 2)) for q in quotes])
    tau = np.array(taus)[which]
    bounds = np.array([_svi_bounds(*q[:3]) for q in quotes])
    refit = np.zeros(n, dtype=bool)

    def parts(box):
        fitted = SVISlice(*_raw(box[which].T), tau).vol(k)
        g, log_w = _g_and_log_w(box, FIT_GRID)
        return weight * (fitted - iv), g, log_w

    def residuals(x, penalty):
        full = box.copy()
        full[refit] = x.reshape(-1, 5)
        error, g, log_w = parts(full)
        return np.r_[error, penalty * np.minimum(g - MARGIN, 0).ravel(),
                     penalty * np.minimum(np.diff(log_w, axis=0) - MARGIN, 0).ravel()]

    def jacobian(x, penalty):
        """Finite differences. Nudging one parameter of every slice at once gives five evaluations in all,
        because an expiry's quotes, g and log w depend on its own parameters only."""
        full = box.copy()
        full[refit] = x.reshape(-1, 5)
        error, g, log_w = parts(full)
        in_g, in_gap = penalty * (g < MARGIN), penalty * (np.diff(log_w, axis=0) < MARGIN)
        d_error, d_g, d_gap = (np.zeros((*x.shape, n, 5)) for x in (error, in_g, in_gap))
        for j in range(5):
            h = 1e-7 * np.maximum(np.abs(full[:, j]), 1e-3)
            moved = full.copy()
            moved[:, j] += h
            new_error, new_g, new_log_w = parts(moved)
            slope = (new_log_w - log_w) / h[:, None]
            d_error[np.arange(len(error)), which, j] = (new_error - error) / h[which]
            d_g[each, :, each, j] = in_g * (new_g - g) / h[:, None]
            d_gap[each[:-1], :, each[1:], j] = in_gap * slope[1:]  # the later expiry of each pair
            d_gap[each[:-1], :, each[:-1], j] = -in_gap * slope[:-1]  # the earlier one
        return np.concatenate([d[..., refit, :].reshape(-1, 5 * refit.sum()) for d in (d_error, d_g, d_gap)])

    for penalty in (0, *PENALTIES):
        if penalty:
            lower, upper = bounds[refit, 0].ravel(), bounds[refit, 1].ravel()
            inside = 1e-9 * (upper - lower)
            start = np.clip(box[refit].ravel(), lower + inside, upper - inside)
            r = least_squares(residuals, start, jacobian, bounds=(lower, upper), x_scale="jac",
                              args=(penalty,), max_nfev=100)
            box[refit] = r.x.reshape(-1, 5)
        fitted = [SVISlice._from_box(box[i], taus[i]) if refit[i] else s for i, s in enumerate(slices)]
        butterfly, calendar = violations(fitted)
        if not (butterfly.any() or calendar.any()):
            return fitted, False
        refit |= butterfly | np.r_[calendar, False] | np.r_[False, calendar]
    return [ssvi.svi_slice(t) for t in taus], True


# ---------------------------------------------------------------------------------------------------------
# Held-out strikes

METHODS = ["flat_snapshot", "flat_expiry", "linear", "spline", "quadratic", "svi", "ssvi", "svi_joint"]


def _fit_args(s: pd.DataFrame) -> tuple:
    """k, iv, tau, weight of one expiry's quotes."""
    return s["k"].to_numpy(), s["iv"].to_numpy(), s["tau"].iloc[0], s["weight"].to_numpy()


def flat_vol(iv, weight) -> float:
    """The constant that minimises the same weighted squared error as the SVI fit."""
    return float(np.average(iv, weights=np.asarray(weight) ** 2))


def choose_heldout(vols: pd.DataFrame, mode: str, seed: int = SEED) -> pd.DataFrame:
    """(ts, expiry, strike) to hide, for every expiry with at least MIN_QUOTES usable strikes.

    mode "interpolation": HOLDOUT of the strikes at random, never the two outermost.
    mode "extrapolation": the lowest and the highest strike.
    """
    picks = []
    for (ts, expiry), s in vols.groupby(KEYS):
        if len(s) < MIN_QUOTES:
            continue
        strikes = np.sort(s["strike"].to_numpy())
        if mode == "interpolation":
            rng = np.random.default_rng([seed, int(ts.timestamp()), int(expiry.timestamp())])
            held = rng.choice(strikes[1:-1], size=round(HOLDOUT * len(strikes)), replace=False)
        else:
            held = strikes[[0, -1]]
        picks.append(pd.DataFrame({"ts": ts, "expiry": expiry, "strike": held}))
    return pd.concat(picks, ignore_index=True) if picks else pd.DataFrame(columns=[*KEYS, "strike"])


def predict_heldout(quotes: pd.DataFrame, held: pd.DataFrame) -> pd.DataFrame:
    """One snapshot: fit every method without the held-out strikes, then predict the vols there.

    The call AND the put of a held-out strike are removed before anything is computed, so that they do
    not reach the fit through the parity forward either.
    """
    hidden = pd.MultiIndex.from_frame(quotes[["expiry", "strike"]]).isin(
        pd.MultiIndex.from_frame(held[["expiry", "strike"]]))
    forwards = implied_forwards(quotes[~hidden])
    train, test = otm_vols(quotes[~hidden], forwards), otm_vols(quotes[hidden], forwards)
    train = train[train.groupby("expiry")["k"].transform("size") >= 5]
    test = test[test["expiry"].isin(train["expiry"])].copy()
    if test.empty:
        return test
    surface = SSVISurface.fit(train["k"], train["iv"], train["tau"], train["weight"])
    args = {expiry: _fit_args(s) for expiry, s in train.groupby("expiry")}
    svi = {expiry: SVISlice.fit(*a) for expiry, a in args.items()}
    repaired, fell_back = repair(list(svi.values()), list(args.values()), surface)
    joint = dict(zip(svi, repaired))
    out = []
    for expiry, t in test.groupby("expiry"):
        x, iv, tau, weight = args[expiry]
        w = iv**2 * tau
        k = t["k"].to_numpy()
        out.append(t.assign(
            flat_snapshot=flat_vol(train["iv"], train["weight"]),
            flat_expiry=flat_vol(iv, weight),
            linear=np.sqrt(np.interp(k, x, w) / tau),  # flat beyond the last strike
            spline=np.sqrt(np.maximum(CubicSpline(x, w, bc_type="natural")(k), 1e-8) / tau),
            quadratic=np.maximum(np.polyval(np.polyfit(x, iv, 2, w=weight), k), 1e-3),
            svi=svi[expiry].vol(k),
            ssvi=surface.vol(k, tau),
            svi_joint=joint[expiry].vol(k),
            joint_fell_back=fell_back,
        ))
    return pd.concat(out, ignore_index=True)


def _errors(pred: pd.DataFrame) -> pd.DataFrame:
    """Per held-out quote and method: vol error, price error in USDT and in % of forward, inside bid-ask."""
    rows = []
    for name in METHODS:
        p = black.price(pred["forward"], pred["strike"], pred["tau"], pred[name], pred["is_call"])
        rows.append(pd.DataFrame({
            "day": pred["ts"].dt.normalize(), "method": name,
            "vol": 100 * (pred[name] - pred["iv"]), "usdt": p - pred["mid"],
            "pct_forward": 100 * (p - pred["mid"]) / pred["forward"],
            "inside": (p >= pred["bid"]) & (p <= pred["ask"])}))
    return pd.concat(rows, ignore_index=True)


def _bootstrap_days(errors: pd.DataFrame, column: str, methods: list[str], n_boot: int = 2000) -> np.ndarray:
    """RMSE per method in resamples of whole DAYS (quotes on one day share their errors). (n_boot, methods)"""
    g = errors.assign(sq=errors[column] ** 2).groupby(["day", "method"])["sq"].agg(["sum", "size"]).unstack()
    sums, counts = g["sum"][methods].to_numpy(), g["size"][methods].to_numpy()
    draws = np.random.default_rng(SEED).integers(0, len(g), (n_boot, len(g)))
    return np.sqrt(sums[draws].sum(axis=1) / counts[draws].sum(axis=1))


def _ci(x) -> list[float]:
    return [float(v) for v in np.percentile(x, [2.5, 97.5])]


def _rmse(errors: pd.DataFrame) -> dict[str, float]:
    return {name: float(np.sqrt(np.mean(e**2))) for name, e in errors.groupby("method")["vol"]}


def _summarise(errors: pd.DataFrame, methods: list[str], versus: str) -> dict:
    """Error metrics per method, and the RMSE difference of ``versus`` against each other method."""
    boot = _bootstrap_days(errors, "vol", methods)
    rmse = _rmse(errors)
    out = {}
    for i, name in enumerate(methods):
        e = errors[errors["method"] == name]
        out[name] = {"iv_rmse": rmse[name], "iv_rmse_ci95": _ci(boot[:, i]),
                     "iv_mae": float(e["vol"].abs().mean())}
        if "usdt" in e:
            out[name] |= {
                "price_rmse_usdt": float(np.sqrt(np.mean(e["usdt"] ** 2))),
                "price_mae_usdt": float(e["usdt"].abs().mean()),
                "price_mae_pct_forward": float(e["pct_forward"].abs().mean()),
                "inside_bid_ask": float(e["inside"].mean())}
        if name != versus:
            diff = boot[:, methods.index(versus)] - boot[:, i]
            out[name][f"{versus}_rmse_minus_this"] = rmse[versus] - rmse[name]
            out[name][f"{versus}_rmse_minus_this_ci95"] = _ci(diff)
    return out


def _heldout_snapshot(args) -> pd.DataFrame:
    quotes, vols, mode = args
    held = choose_heldout(vols, mode)
    return predict_heldout(quotes, held) if len(held) else pd.DataFrame()


def heldout_test(quotes: pd.DataFrame, mode: str = "interpolation", mapper=map) -> tuple[dict, pd.DataFrame]:
    """Hide strikes in every snapshot, predict them, compare the methods. Returns (summary, predictions)."""
    full = implied_forwards(quotes)
    vols = dict(list(otm_vols(quotes, full).groupby("ts")))
    jobs = [(q, vols[ts], mode) for ts, q in quotes.groupby("ts") if ts in vols]
    pred = pd.concat(list(mapper(_heldout_snapshot, jobs)), ignore_index=True)
    errors = _errors(pred)
    moved = pred.merge(full, on=KEYS, suffixes=("", "_full"))
    shift = 1e4 * (moved["forward"] / moved["forward_full"] - 1).abs()
    before = errors["day"] < CUTOFF
    methods = _summarise(errors, METHODS, "svi")
    joint = methods["svi_joint"]
    joint["rmse_minus_svi"] = -joint["svi_rmse_minus_this"]
    joint["rmse_minus_svi_ci95"] = [-v for v in reversed(joint["svi_rmse_minus_this_ci95"])]
    return {
        "days": int(pred["ts"].dt.normalize().nunique()), "snapshots": int(pred["ts"].nunique()),
        "slices": int(pred.groupby(KEYS).ngroups), "heldout_quotes": len(pred),
        "median_iv_spread_points": float(100 * pred["iv_spread"].median()),
        "forward_shift_bps_median_p95": [float(v) for v in shift.quantile([0.5, 0.95])],
        "svi_joint_fallback_snapshots": int(pred.groupby("ts")["joint_fell_back"].first().sum()),
        "methods": methods,
        "iv_rmse_before_cutoff": _rmse(errors[before]), "iv_rmse_after_cutoff": _rmse(errors[~before]),
    }, pred


# ---------------------------------------------------------------------------------------------------------
# Arbitrage diagnostics and day-to-day stability


def _fit_snapshot(vols: pd.DataFrame) -> dict:
    """SVI per expiry with and without the butterfly penalty, one SSVI, and the repaired SVI slices, for one
    snapshot."""
    vols = vols[vols.groupby("expiry")["k"].transform("size") >= MIN_QUOTES]
    if vols.empty:
        return {}
    slices = {}
    for expiry, s in vols.groupby("expiry"):
        args = _fit_args(s)
        k, iv, _, weight = args
        slices[expiry] = {"free": SVISlice.fit(*args, no_butterfly=False), "clean": SVISlice.fit(*args),
                          "k": k, "atm": float(np.interp(0, k, iv)), "flat": flat_vol(iv, weight)}
    ssvi = SSVISurface.fit(vols["k"], vols["iv"], vols["tau"], vols["weight"])
    joint, fell_back = repair([s["clean"] for s in slices.values()],
                              [_fit_args(s) for _, s in vols.groupby("expiry")], ssvi)
    for s, repaired in zip(slices.values(), joint):
        s["joint"] = repaired
    return {"ts": vols["ts"].iloc[0], "slices": slices, "ssvi": ssvi, "joint_fell_back": fell_back}


def joint_diagnostics(fits: list[dict]) -> dict:
    """Arbitrage left in SVI, SSVI and the repaired SVI on AUDIT_GRID, and what the repair changed."""
    found = {name: ([], []) for name in ("svi", "ssvi", "svi_joint")}
    change = []
    for f in fits:
        items = list(f["slices"].values())
        plain, joint = [s["clean"] for s in items], [s["joint"] for s in items]
        for name, slices in (("svi", plain), ("ssvi", [f["ssvi"].svi_slice(s.tau) for s in plain]),
                             ("svi_joint", joint)):
            for total, new in zip(found[name], violations(slices, AUDIT_GRID)):
                total.extend(new)
        change += [np.sqrt(np.mean((s["joint"].vol(s["k"]) - s["clean"].vol(s["k"])) ** 2)) for s in items]
    return {
        "checked_at": "|k| <= 2 in steps of 0.0002, then geometrically to 1000, and the limit of both wings",
        "tolerance_on_g_and_log_ratio": TOLERANCE,
        **{f"butterfly_share_{name}": float(np.mean(b)) for name, (b, _) in found.items()},
        **{f"calendar_share_{name}": float(np.mean(c)) for name, (_, c) in found.items()},
        "snapshots": len(fits), "fallback_snapshots": sum(f["joint_fell_back"] for f in fits),
        "share_of_slices_changed": float(np.mean(np.array(change) > 0)),
        "mean_vol_change_points": float(100 * np.mean(change)),
    }


def arbitrage_diagnostics(fits: list[dict]) -> dict:
    """How often fitted slices admit a butterfly, and neighbouring expiries a calendar, arbitrage."""
    g = {"free": [], "clean": []}
    crossing = {"svi_quoted_strikes": [], "svi_wide": [], "ssvi_wide": []}
    cost = []
    for f in fits:
        items = list(f["slices"].values())
        for s in items:
            for name in g:
                g[name].append(s[name].min_g(s["k"]))
            cost.append(np.sqrt(np.mean((s["free"].vol(s["k"]) - s["clean"].vol(s["k"])) ** 2)))
        for near, far in zip(items, items[1:]):
            quoted = np.linspace(max(near["k"].min(), far["k"].min()),
                                 min(near["k"].max(), far["k"].max()), 200)
            wide = np.linspace(-1.5, 1.5, 601)
            t0, t1 = near["clean"].tau, far["clean"].tau
            gap = lambda k: far["clean"].total_variance(k) - near["clean"].total_variance(k)  # noqa: E731
            crossing["svi_quoted_strikes"].append(gap(quoted).min() < 0)
            crossing["svi_wide"].append(gap(wide).min() < 0)
            ssvi_gap = f["ssvi"].total_variance(wide, t1) - f["ssvi"].total_variance(wide, t0)
            crossing["ssvi_wide"].append(ssvi_gap.min() < -1e-12)
    limit = [f["ssvi"].eta * (1 + abs(f["ssvi"].rho)) > 1.99 for f in fits]
    return {
        "slices": len(cost), "expiry_pairs": len(crossing["svi_wide"]),
        "butterfly_share_free_fit": float(np.mean(np.array(g["free"]) < 0)),
        "butterfly_share_penalised_fit": float(np.mean(np.array(g["clean"]) < 0)),
        "worst_g_penalised_fit": float(np.min(g["clean"])),
        "mean_vol_change_from_penalty_points": float(100 * np.mean(cost)),
        **{f"calendar_share_{name}": float(np.mean(v)) for name, v in crossing.items()},
        "ssvi_share_at_butterfly_limit": float(np.mean(limit)),
    }


STABILITY = ["svi_same_moneyness", "svi_same_strike", "flat_expiry", "atm", "svi_shape_todays_atm",
             "todays_atm"]


def stability_test(vols: pd.DataFrame, fits: list[dict]) -> dict:
    """Price today's quotes with yesterday's smile (same expiry, same time of day).

    The last two methods are told today's at-the-money vol, which isolates the SHAPE of the smile.
    """
    fitted = {(f["ts"], e): s for f in fits for e, s in f["slices"].items()}
    rows = []
    for (ts, expiry), today in vols.groupby(KEYS):
        old = fitted.get((ts - pd.Timedelta(days=1), expiry))
        now = fitted.get((ts, expiry))
        if old is None or now is None:
            continue
        k, strikes = today["k"].to_numpy(), today["strike"].to_numpy()
        same_moneyness = old["clean"].vol(k)
        pred = {
            "svi_same_moneyness": same_moneyness,
            "svi_same_strike": old["clean"].vol(np.log(strikes / old["forward"])),
            "flat_expiry": old["flat"], "atm": old["atm"],
            "svi_shape_todays_atm": same_moneyness + now["atm"] - old["clean"].vol(0.0),
            "todays_atm": now["atm"]}
        rows += [pd.DataFrame({"day": ts.normalize(), "method": name, "vol": 100 * (p - today["iv"])})
                 for name, p in pred.items()]
    errors = pd.concat(rows, ignore_index=True)
    return {"day_pairs": int(errors["day"].nunique()), "quotes": len(errors) // len(STABILITY),
            "methods": _summarise(errors, STABILITY, "svi_same_moneyness")}


def _example(fit: dict) -> dict:
    """Fitted parameters of one snapshot, for plotting. No quotes."""
    s = fit["ssvi"]
    return {
        "ts": str(fit["ts"]),
        "svi": [{"expiry": str(e), **asdict(x["clean"]),
                 "k_min": float(x["k"].min()), "k_max": float(x["k"].max())}
                for e, x in fit["slices"].items()],
        "ssvi": {**asdict(s), "taus": s.taus.tolist(), "thetas": s.thetas.tolist()},
    }


def run(out_dir, hours=(4, 12, 20), daily_hour: int = 12, workers: int = 4) -> dict:
    """Every surface result, from fixed snapshot hours (UTC) on every day of the sample."""
    quotes = load_options()
    quotes = quotes[quotes["ts"].dt.hour.isin(hours)]
    daily = quotes[quotes["ts"].dt.hour == daily_hour]
    forwards = implied_forwards(daily)
    vols = otm_vols(daily, forwards)
    with ProcessPoolExecutor(workers) as pool:
        def mapper(f, jobs):
            return pool.map(f, jobs, chunksize=8)

        interpolation, _ = heldout_test(quotes, "interpolation", mapper)
        extrapolation, _ = heldout_test(quotes, "extrapolation", mapper)
        fits = [f for f in mapper(_fit_snapshot, [v for _, v in vols.groupby("ts")]) if f]
    forward = forwards.set_index(KEYS)["forward"]
    for f in fits:
        for expiry, s in f["slices"].items():
            s["forward"] = forward[f["ts"], expiry]
    result = {
        "settings": {
            "snapshot_hours_utc": list(hours), "daily_hour_utc": daily_hour, "forward_pairs": N_PAIRS,
            "max_pair_spread_of_strike": MAX_PAIR_SPREAD, "min_tau_days": MIN_TAU * 365.25,
            "max_relative_spread": MAX_REL_SPREAD, "min_vega_usdt": MIN_VEGA,
            "min_quotes_per_expiry": MIN_QUOTES, "weight": f"1 / max(bid-ask spread in vol, {WEIGHT_FLOOR})",
            "holdout_share": HOLDOUT, "seed": SEED,
            "settings_checked_before": str(CUTOFF.date()),
            "exception": "max_pair_spread_of_strike was set on forwards from the whole sample"},
        "heldout_interpolation": interpolation,
        "heldout_extrapolation": extrapolation,
        "arbitrage": {**arbitrage_diagnostics(fits), "joint_repair": joint_diagnostics(fits)},
        "stability": stability_test(vols, fits),
        "example": _example(max(fits, key=lambda f: len(f["slices"]))),
    }
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "surface.json").write_text(json.dumps(result, indent=2))
    return result
