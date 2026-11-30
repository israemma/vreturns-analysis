"""
Separate fits of the body and the tail of the VReturns.

VReturns: inside each trend of duration k starting at index m,
VR_i = (log p[m+i] - log p[m]) / i, i = 1, ..., k. The positive and the absolute
negative VReturns of each index are fitted separately (eight series).

Tail: Pareto above a cutoff gamma, P(X > x | X > gamma) = (gamma / x)^alpha.
  Candidates: midpoints between consecutive order statistics, with at least 40
  and fewer than 25% of the observations above. alpha is the maximum-likelihood
  estimate, and gamma is the candidate with the smallest Anderson-Darling A^2.

Body: Generalised Gamma, Gamma or Log-Normal below an upper limit x_b, fitted by
  maximum likelihood of the density truncated at x_b. Candidates: the empirical
  quantiles 0.75, 0.76, ..., 0.95. x_b is the candidate with the smallest A^2.

The region between x_b and gamma is not modelled.

Goodness of fit: Cramer-von Mises W^2 and A^2 within the fitted region.
p-values and standard errors: semiparametric bootstrap. Each replica draws the
number of points in the fitted region from a binomial, simulates them from the
fitted model, resamples the rest from the data, and repeats the whole fit,
cutoff included. p = (1 + m) / (B + 1), m = replicas with A^2 >= observed.
Seeds are fixed.

Outputs (vreturns_fits_results/):
  tail_fits_B{B}.csv, body_fits_B{B}.csv   estimates, standard errors, W^2, A^2, p
  table_goodness_of_fit.tex                LaTeX rows: W^2 and p of body and tail
  table_parameters.tex                     LaTeX rows: GG and Pareto parameters
  ccdf_body_gg.png                         CCDF below x_b with the GG body
  ccdf_tail_pareto_cutoff.png              CCDF above gamma with the Pareto tail

Usage:
    python vreturns_fits.py                # B = 1000 (body), 5000 (tail)
    python vreturns_fits.py 1000 5000 8    # B_body, B_tail, worker processes
"""

import os, sys, time, pickle
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy import stats, optimize, special
from concurrent.futures import ProcessPoolExecutor

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(SCRIPT_DIR, 'financial_data')
OUT_DIR = os.path.join(SCRIPT_DIR, 'vreturns_fits_results')

INDICES = ['DJIA', 'DAX', 'IPC', 'Nikkei']
SIDES = ['positive', 'negative']
MODELS = ['GG', 'Gamma', 'LN']
NAMES = {'GG': 'Generalised Gamma', 'Gamma': 'Gamma', 'LN': 'Log-Normal'}

QB = np.round(np.arange(0.75, 0.9501, 0.01), 2)   # candidate upper limits of the body (quantiles)
TAIL_MIN_N = 40                                    # at least 40 observations above gamma
TAIL_MAX_FRAC = 0.25                               # gamma inside the upper quarter
SEED_BODY = 20261116
SEED_TAIL = 20261102

DATE_RANGES = {
    'DJIA':   ('1992-01-02', '2023-12-29'),
    'DAX':    ('1992-01-02', '2023-12-29'),
    'IPC':    ('1992-01-02', '2023-12-29'),
    'Nikkei': ('1992-01-06', '2023-12-29'),
}


# ---------------------------------------------------------------
# Data loading and VReturns extraction
# ---------------------------------------------------------------
def load_close_prices(name, data_dir=DATA_DIR):
    """Load `{name}_close.pkl` and keep the dates in DATE_RANGES."""
    with open(os.path.join(data_dir, f'{name}_close.pkl'), 'rb') as f:
        ts = pickle.load(f)
    ts = ts.dropna()
    s, e = DATE_RANGES[name]
    return ts.loc[s:e]


def extract_abs_vr(prices_array):
    """Positive and absolute negative VReturns. A trend is a run of prices that
    never go down (or never go up); VR_i = (log p[s+i] - log p[s]) / i."""
    pv = np.asarray(prices_array, dtype=float).ravel()
    lp = np.log(pv)
    trends = []
    idx = 0
    while idx < len(pv) - 1:
        j = idx + 1
        while j < len(pv) and pv[j] >= pv[j-1]:
            j += 1
        if j - 1 > idx:
            trends.append((idx, j-1)); idx = j-1; continue
        k = idx + 1
        while k < len(pv) and pv[k] <= pv[k-1]:
            k += 1
        if k - 1 > idx:
            trends.append((idx, k-1)); idx = k-1; continue
        idx += 1
    pos, neg = [], []
    for s, e in trends:
        for ii in range(1, e - s + 1):
            vr = (lp[s + ii] - lp[s]) / ii
            if vr > 0:
                pos.append(vr)
            elif vr < 0:
                neg.append(abs(vr))
    return np.array(pos), np.array(neg)


def load_series():
    """The eight sorted series, keyed 'DJIA_pos', 'DJIA_neg', ..."""
    data = {}
    for name in INDICES:
        pos, neg = extract_abs_vr(load_close_prices(name).values)
        data[name + '_pos'], data[name + '_neg'] = np.sort(pos), np.sort(neg)
    return data


# ---------------------------------------------------------------
# Body distributions truncated at x_b (parameters on log scale, except mu)
#   GG:    th = log(a, c, s),  f = c/(s Gamma(a)) (x/s)^(ac-1) exp(-(x/s)^c)
#   Gamma: th = log(a, s)      (GG with c = 1)
#   LN:    th = (mu, log sigma)
# ---------------------------------------------------------------
def _unpack_gg(body_name, th):
    """GG shape and scale parameters (a, c, s) from the log-scale vector; c = 1 for the Gamma."""
    if body_name == 'GG':
        a, c, s = np.exp(th)
    else:
        (a, s), c = np.exp(th), 1.0
    return a, c, s


def body_nll(th, lx, slx, lu, body_name):
    """Negative log-likelihood of the body density truncated at u = x_b."""
    m = lx.shape[0]
    if body_name == 'LN':
        mu, sig = th[0], np.exp(th[1])
        if not (0 < sig < 1e3):
            return 1e300
        lFu = special.log_ndtr((lu - mu) / sig)
        ll = (-slx - m * np.log(sig) - 0.5 * m * np.log(2 * np.pi)
              - 0.5 * np.sum(((lx - mu) / sig) ** 2) - m * lFu)
        return -ll if np.isfinite(ll) else 1e300
    a, c, s = _unpack_gg(body_name, th)
    if not (0 < a < 1e4 and 0 < c < 1e2 and s > 0):
        return 1e300
    ls = np.log(s)
    Gu = special.gammainc(a, np.exp(c * (lu - ls)))
    if not Gu > 0:
        return 1e300
    ll = (m * np.log(c) + (a * c - 1) * slx - np.exp(c * (lx - ls)).sum()
          - m * a * c * ls - m * special.gammaln(a) - m * np.log(Gu))
    return -ll if np.isfinite(ll) else 1e300


def fit_body(x, u, body_name, starts):
    """MLE of the body truncated at u from a list of starting points."""
    lx, lu = np.log(x), np.log(u)
    slx = lx.sum()
    best = None
    for th in starts:
        for method in ('L-BFGS-B', 'Nelder-Mead'):
            r = optimize.minimize(body_nll, th, args=(lx, slx, lu, body_name),
                                  method=method, options={'maxiter': 4000})
            if np.isfinite(r.fun) and (best is None or r.fun < best.fun):
                best = r
            if r.success:
                break
    return best.x, -best.fun


def default_starts(x, body_name):
    """Starting points from the untruncated Gamma / Log-Normal fit."""
    if body_name == 'LN':
        lx = np.log(x)
        base = np.array([lx.mean(), np.log(lx.std())])
        return [base, base + 0.3, base - 0.3]
    a, _, s = stats.gamma.fit(x, floc=0)
    base = np.log([a, 1.0, s]) if body_name == 'GG' else np.log([a, s])
    return [base, base + 0.3, base - 0.3]


def body_cdf(x, u, body_name, th):
    """CDF of the body truncated at u."""
    if body_name == 'LN':
        mu, sig = th[0], np.exp(th[1])
        return special.ndtr((np.log(x) - mu) / sig) / special.ndtr((np.log(u) - mu) / sig)
    a, c, s = _unpack_gg(body_name, th)
    return special.gammainc(a, (x / s) ** c) / special.gammainc(a, (u / s) ** c)


def body_ppf(P, u, body_name, th):
    """Quantile of the body truncated at u: x with F_B(x) = P F_B(u)."""
    if body_name == 'LN':
        mu, sig = th[0], np.exp(th[1])
        return np.exp(mu + sig * special.ndtri(P * special.ndtr((np.log(u) - mu) / sig)))
    a, c, s = _unpack_gg(body_name, th)
    return s * special.gammaincinv(a, P * special.gammainc(a, (u / s) ** c)) ** (1 / c)


def body_params(body_name, th):
    """Named parameters of a body model."""
    if body_name == 'LN':
        return {'mu': float(th[0]), 'sigma': float(np.exp(th[1]))}
    a, c, s = _unpack_gg(body_name, th)
    return {'a': float(a), 'c': float(c), 's': float(s)} if body_name == 'GG' \
        else {'a': float(a), 's': float(s)}


# ---------------------------------------------------------------
# Goodness-of-fit statistics on the model CDF rescaled to [0, 1]
# ---------------------------------------------------------------
def ks_w2_a2(F):
    """Kolmogorov-Smirnov, Cramer-von Mises W^2 and Anderson-Darling A^2."""
    F = np.clip(np.sort(F), 1e-15, 1 - 1e-15)
    m = len(F)
    i = np.arange(1, m + 1)
    ks = max(np.max(i / m - F), np.max(F - (i - 1) / m))
    w2 = 1 / (12 * m) + np.sum((F - (2 * i - 1) / (2 * m)) ** 2)
    a2 = -m - np.sum((2 * i - 1) / m * (np.log(F) + np.log1p(-F[::-1])))
    return ks, w2, a2


# ---------------------------------------------------------------
# Body: search over x_b and bootstrap
# ---------------------------------------------------------------
def body_search(x, m, starts):
    """x sorted. Returns (A2, x_b, q, theta, n_b, theta at every candidate)."""
    best, ths, prev = None, [], None
    for j, q in enumerate(QB):
        xb_ = np.quantile(x, q); xb = x[x <= xb_]
        st = [starts[j]] if isinstance(starts, list) and len(starts) == len(QB) else ([prev] if prev is not None else starts)
        th, _ = fit_body(xb, xb_, m, st)
        prev = th; ths.append(th)
        A = ks_w2_a2(body_cdf(xb, xb_, m, th))[2]
        if best is None or A < best[0]:
            best = (A, xb_, q, th, len(xb))
    return (*best, ths)


def body_fit(x, m):
    """Body fit with the default starting points."""
    return body_search(x, m, default_starts(x[x <= np.quantile(x, QB[0])], m))


def body_replica(args):
    """One semiparametric bootstrap replica of a body fit: (A2, x_b, parameters...)."""
    key, m, b, x, f = args
    A, xb_, q, th, nb, ths = f
    rng = np.random.default_rng(SEED_BODY + 7919 * b + sum(map(ord, key + m)))
    try:
        N = len(x); above = x[x > xb_]
        n_in = rng.binomial(N, nb / N)
        sim = body_ppf(rng.uniform(size=n_in), xb_, m, th)
        y = np.sort(np.concatenate([sim, rng.choice(above, N - n_in)]))
        r = body_search(y, m, ths)
        return key, m, (r[0], r[1], *body_params(m, r[3]).values())
    except Exception:
        return key, m, None


# ---------------------------------------------------------------
# Tail: search over gamma and bootstrap
# ---------------------------------------------------------------
def tail_fit(x):
    """x sorted. (A2, gamma, alpha, n_gamma) with the smallest A2."""
    N = len(x); lx = np.log(x); cs = np.cumsum(lx[::-1]); best = None
    for n in range(TAIL_MIN_N, int(TAIL_MAX_FRAC * N)):
        g = 0.5 * (x[N - n - 1] + x[N - n])
        al = n / (cs[n - 1] - n * np.log(g))
        A = ks_w2_a2(1 - (g / x[N - n:]) ** al)[2]
        if best is None or A < best[0]:
            best = (A, g, al, n)
    return best


def tail_replica(args):
    """One semiparametric bootstrap replica of a tail fit: (A2, gamma, alpha)."""
    key, b, x, f = args
    A, g, al, nt = f
    rng = np.random.default_rng(SEED_TAIL + 7919 * b + sum(map(ord, key)))
    N = len(x); n_up = rng.binomial(N, nt / N)
    y = np.sort(np.concatenate([g * rng.uniform(size=n_up) ** (-1 / al), rng.choice(x[x <= g], N - n_up)]))
    r = tail_fit(y)
    return key, (r[0], r[1], r[2])


# ---------------------------------------------------------------
# Plots
# ---------------------------------------------------------------
C_BODY, C_TAIL, C_EMPIRICAL = '#1f77b4', '#d62728', '#000000'


def set_plot_style():
    """Matplotlib style of the figures."""
    try:
        plt.style.use('seaborn-v0_8-whitegrid')
    except Exception:
        plt.style.use('seaborn-whitegrid')
    plt.rcParams.update({
        'font.family': 'serif',
        'font.size': 14, 'axes.labelsize': 16, 'axes.titlesize': 18,
        'xtick.labelsize': 14, 'ytick.labelsize': 14,
        'legend.fontsize': 13, 'figure.titlesize': 20,
        'lines.linewidth': 1.5, 'lines.markersize': 5,
    })


def add_legend(ax, loc='best'):
    """Legend with the common style of the figures."""
    ax.legend(loc=loc, fontsize=11.5, frameon=True, framealpha=0.85,
              edgecolor='0.6', labelspacing=0.4, handlelength=1.5,
              borderpad=0.5, handletextpad=0.5)


def xlabel(side):
    """x-axis label of a side."""
    return 'VReturns (log)' if side == 'positive' else r'$|$VReturns$^{-}|$ (log)'


def plot_body(data, bfits, path):
    """CCDF of the data below x_b and the fitted GG body."""
    fig, axes = plt.subplots(4, 2, figsize=(14, 16))
    for i, n in enumerate(INDICES):
        for j, s in enumerate(SIDES):
            ax = axes[i, j]; key = f'{n}_{s[:3]}'; x = data[key]
            A, xb, q, par, nb, _ = bfits[key, 'GG']
            b = x[x <= xb]; k = len(b)
            ax.plot(b, (k - np.arange(1, k + 1) + 0.5) / k, '.', color=C_EMPIRICAL, ms=2.2, alpha=0.9,
                    zorder=2, label=f'Empirical body (n={k})')
            xf = np.geomspace(b[0], xb, 500)
            ax.plot(xf, 1 - body_cdf(xf, xb, 'GG', par), '-', color=C_BODY, lw=2.0, zorder=3,
                    label=f'Generalised Gamma ($x_b$ = {xb:.4f})')
            ax.set_xscale('log'); ax.set_ylim(-0.02, 1.02)
            ax.set_title(f'{n} {s.capitalize()} VReturns (CCDF)')
            ax.set_xlabel(xlabel(s)); ax.set_ylabel(r'CCDF, $X \leq x_b$')
            ax.grid(True, which='both', ls=':', alpha=0.3); add_legend(ax, loc='lower left')
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def plot_tail(data, tfits, se_alpha, path):
    """CCDF of the data above gamma and the fitted Pareto tail."""
    fig, axes = plt.subplots(4, 2, figsize=(14, 16))
    for i, n in enumerate(INDICES):
        for j, s in enumerate(SIDES):
            ax = axes[i, j]; key = f'{n}_{s[:3]}'; x = data[key]
            A, g, al, nt = tfits[key]
            t = x[x > g]
            ax.plot(t, (nt - np.arange(1, nt + 1) + 0.5) / nt, 'o', color=C_EMPIRICAL, ms=3.0, alpha=0.9,
                    zorder=2, label=f'Empirical tail (n={nt})')
            xf = np.geomspace(g, t[-1] * 1.02, 300)
            ax.plot(xf, (g / xf) ** al, '-', color=C_TAIL, lw=2.0, zorder=3,
                    label=rf'Pareto ($\alpha$ = {al:.2f} $\pm$ {se_alpha[key]:.2f}, $\gamma$ = {g:.4f}, $n_\gamma$ = {nt})')
            ax.set_xscale('log'); ax.set_yscale('log')
            ax.set_title(f'{n} {s.capitalize()} VReturns (CCDF)')
            ax.set_xlabel(xlabel(s)); ax.set_ylabel(r'CCDF, $X > \gamma$ (log)')
            ax.grid(True, which='both', ls=':', alpha=0.3); add_legend(ax, loc='lower left')
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


# ---------------------------------------------------------------
# LaTeX tables
# ---------------------------------------------------------------
def pf(p):
    """p-value for the LaTeX tables."""
    return r'$\le 0.001$' if p <= 0.0011 else f'${p:.3f}$'


def write_tables(data, bfits, body_res, tfits, tail_res):
    """LaTeX rows of the goodness-of-fit and parameter tables."""
    rows5 = []
    for n in INDICES:
        for js, s in enumerate(SIDES):
            key = f'{n}_{s[:3]}'; x = data[key]
            A, g, al, nt = tfits[key]
            w2t = ks_w2_a2(1 - (g / x[x > g]) ** al)[1]
            for jm, m in enumerate(MODELS):
                A_b, xb, q, par, nb, _ = bfits[key, m]
                w2b = ks_w2_a2(body_cdf(x[x <= xb], xb, m, par))[1]
                c1 = f'\\multirow{{6}}{{*}}{{{n}}}' if js == 0 and jm == 0 else ''
                c2 = f'\\multirow{{3}}{{*}}{{{s}}}' if jm == 0 else ''
                tl = (f'\\multirow{{3}}{{*}}{{${100*g:.2f}$}} & \\multirow{{3}}{{*}}{{${nt}$}} & '
                      f'\\multirow{{3}}{{*}}{{${w2t:.2f}$}} & \\multirow{{3}}{{*}}{{{pf(tail_res[key]["p"])}}}') \
                    if jm == 0 else ' & & & '
                rows5.append(f'  {c1} & {c2} & {NAMES[m]} & ${100*xb:.2f}$ & ${nb}$ & ${w2b:.2f}$ & '
                             f'{pf(body_res[key, m]["p"])} & {tl} \\\\')
            rows5.append('\\cmidrule(lr){2-11}' if js == 0 else '\\midrule')
    rows5[-1] = '\\bottomrule'
    head5 = ['% Goodness of fit: body (x_b, n_b, W2, p) and Pareto tail (gamma, n_gamma, W2, p)',
             'Index & Side & Body model & $x_b$ ($\\times10^{-2}$) & $n_b$ & $W^{2}$ & $p$ & '
             '$\\gamma$ ($\\times10^{-2}$) & $n_\\gamma$ & $W^{2}$ & $p$ \\\\', '\\midrule']
    open(os.path.join(OUT_DIR, 'table_goodness_of_fit.tex'), 'w').write('\n'.join(head5 + rows5) + '\n')

    pm = lambda v, e, sc=1: f'${v*sc:.2f} \\!\\pm\\! {e*sc:.2f}$'
    rows6 = ['% Parameters with bootstrap standard errors: GG body and Pareto tail',
             'Index & Side & $x_b$ ($\\times10^{-2}$) & $n_b$ & $a$ & $c$ & $s$ ($\\times10^{-3}$) & '
             '$\\gamma$ ($\\times10^{-2}$) & $n_\\gamma$ & $\\alpha$ \\\\', '\\midrule']
    for n in INDICES:
        for s in SIDES:
            key = f'{n}_{s[:3]}'; b = body_res[key, 'GG']; t = tail_res[key]; P = b['par']
            rows6.append(f'{n} & {s} & {pm(b["xb"], b["se_xb"], 100)} & ${b["nb"]}$ & {pm(*P["a"])} & '
                         f'{pm(*P["c"])} & {pm(*P["s"], 1000)} & {pm(t["gamma"], t["se_gamma"], 100)} & '
                         f'${t["n"]}$ & {pm(t["alpha"], t["se_alpha"])} \\\\')
    rows6.append('\\bottomrule')
    open(os.path.join(OUT_DIR, 'table_parameters.tex'), 'w').write('\n'.join(rows6) + '\n')


# ---------------------------------------------------------------
# Main
# ---------------------------------------------------------------
def main():
    """Point fits, bootstrap, tables and figures."""
    B_body = int(sys.argv[1]) if len(sys.argv) > 1 else 1000
    B_tail = int(sys.argv[2]) if len(sys.argv) > 2 else 5000
    workers = int(sys.argv[3]) if len(sys.argv) > 3 else max(1, (os.cpu_count() or 2) - 1)
    os.makedirs(OUT_DIR, exist_ok=True)
    data = load_series()

    # Point estimates
    tfits = {k: tail_fit(x) for k, x in data.items()}
    bfits = {}
    for k, x in data.items():
        for m in MODELS:
            bfits[k, m] = body_fit(x, m)
            A, xb, q, th, nb, _ = bfits[k, m]
            print(f'{k:11s} {m:6s} q={q:.2f} x_b={xb:.5f} n_b={nb} A2={A:.3f}', flush=True)
        A, g, al, nt = tfits[k]
        print(f'{k:11s} Pareto gamma={g:.5f} n_gamma={nt} alpha={al:.3f} A2={A:.3f}', flush=True)

    # Bootstrap
    t0 = time.time()
    tail_reps = {k: [] for k in data}
    body_reps = {km: [] for km in bfits}
    with ProcessPoolExecutor(workers) as ex:
        jobs = [(k, b, data[k], tfits[k]) for k in data for b in range(B_tail)]
        for k, r in ex.map(tail_replica, jobs, chunksize=50):
            tail_reps[k].append(r)
        print(f'tail bootstrap done ({time.time()-t0:.0f}s)', flush=True)
        jobs = [(k, m, b, data[k], bfits[k, m]) for (k, m) in bfits for b in range(B_body)]
        for i, (k, m, r) in enumerate(ex.map(body_replica, jobs, chunksize=4)):
            if r is not None:
                body_reps[k, m].append(r)
            if (i + 1) % 1000 == 0:
                print(f'body bootstrap {i+1}/{len(jobs)} ({time.time()-t0:.0f}s)', flush=True)

    # Tail results
    tail_res = {}
    rows = ['series,N,gamma,se_gamma,n_gamma,alpha,se_alpha,alpha_lo95,alpha_hi95,W2_tail,A2_tail,p_AD_tail,B']
    for k, (A, g, al, nt) in tfits.items():
        R = np.array(tail_reps[k]); n = len(R); x = data[k]
        p = (1 + np.sum(R[:, 0] >= A)) / (n + 1)
        lo, hi = np.percentile(R[:, 2], [2.5, 97.5])
        w2 = ks_w2_a2(1 - (g / x[x > g]) ** al)[1]
        tail_res[k] = dict(gamma=g, se_gamma=R[:, 1].std(ddof=1), n=nt, alpha=al,
                           se_alpha=R[:, 2].std(ddof=1), p=p)
        rows.append(f'{k},{len(x)},{g:.6f},{R[:,1].std(ddof=1):.6f},{nt},{al:.4f},{R[:,2].std(ddof=1):.4f},'
                    f'{lo:.4f},{hi:.4f},{w2:.4f},{A:.4f},{p:.4f},{n}')
    open(os.path.join(OUT_DIR, f'tail_fits_B{B_tail}.csv'), 'w').write('\n'.join(rows) + '\n')

    # Body results
    body_res = {}
    rows = ['series,model,N,q_b,x_b,se_x_b,n_b,params,W2_body,A2_body,p_AD_body,B']
    for (k, m), f in bfits.items():
        A, xb, q, th, nb, _ = f
        R = np.array(body_reps[k, m]); n = len(R); x = data[k]
        p = (1 + np.sum(R[:, 0] >= A)) / (n + 1)
        par = {a: (v, R[:, 2 + j].std(ddof=1)) for j, (a, v) in enumerate(body_params(m, th).items())}
        w2 = ks_w2_a2(body_cdf(x[x <= xb], xb, m, th))[1]
        body_res[k, m] = dict(xb=xb, se_xb=R[:, 1].std(ddof=1), nb=nb, par=par, p=p)
        ptxt = ' '.join(f'{a}={v:.4g}+-{e:.2g}' for a, (v, e) in par.items())
        rows.append(f'{k},{m},{len(x)},{q:.2f},{xb:.6f},{R[:,1].std(ddof=1):.6f},{nb},{ptxt},'
                    f'{w2:.4f},{A:.4f},{p:.4f},{n}')
    open(os.path.join(OUT_DIR, f'body_fits_B{B_body}.csv'), 'w').write('\n'.join(rows) + '\n')

    write_tables(data, bfits, body_res, tfits, tail_res)
    set_plot_style()
    plot_body(data, bfits, os.path.join(OUT_DIR, 'ccdf_body_gg.png'))
    plot_tail(data, tfits, {k: v['se_alpha'] for k, v in tail_res.items()},
              os.path.join(OUT_DIR, 'ccdf_tail_pareto_cutoff.png'))
    print(f'Results in {OUT_DIR} ({time.time()-t0:.0f}s)')


if __name__ == '__main__':
    main()
