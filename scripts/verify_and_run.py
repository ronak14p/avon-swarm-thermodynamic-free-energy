"""Enumerate finite swarms, check identities and regenerate the paper's exhibits."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.chdir(ROOT)
os.environ.update(MPLCONFIGDIR=str(ROOT / ".cache/mpl"), OPENBLAS_NUM_THREADS="1",
                  SOURCE_DATE_EPOCH="1797724800")
import hashlib
import json
import numpy as np
import sympy as sp
from scipy.special import softmax, expit, logsumexp, xlogy
from scipy.integrate import quad
from scipy.optimize import brentq
import matplotlib
matplotlib.use("pdf")
import matplotlib.pyplot as plt

K = 0.7
SIZES = (2, 4, 8)
TEMPS = (0.35, 0.7, 1.4)
STEPS = 24
METHODS = ("joint mirror", "joint PG", "scaled joint PG", "product mirror", "product PG")
AUTHOR = "Ronak Patel (Avon Labs)"


def close(a, b, tol=2e-10):
    np.testing.assert_allclose(a, b, atol=tol, rtol=tol)


def kl(q, p):
    # f(x) = x log x - x + 1. Avoid subtracting two nearly equal first orders.
    r = (q - p) / p
    f = xlogy(q/p, q/p) - r
    small = abs(r) < 1e-4
    s = r[small]
    f[small] = s*s*(0.5+s*(-1/6+s*(1/12-s/20)))
    return float(p @ f)


def tilt(p, v):
    return softmax(np.log(p) + v)


def bound(p, r, d):
    """Optimal unconstrained return increment for the measured KL d."""
    if d == 0:
        return 0.
    if d >= -np.log(p[r == r.max()].sum()):
        return float(r.max()-p@r)
    def residual(x):
        return kl(tilt(p, x*r), p)-d
    hi = 1.
    while residual(hi) < 0:
        hi *= 2
    x = brentq(residual, 0, hi, xtol=1e-15)
    q = tilt(p, x*r)
    close(kl(q, p), d)
    return float((q-p) @ r)


def problem(n):
    a = 2*((np.arange(2**n)[:, None] >> np.arange(n)) & 1)-1
    h = np.repeat(np.linspace(.04, .28, n//2), 2)
    r = K*(a[:, ::2]*a[:, 1::2]).sum(axis=1) + a@h
    u = np.full(len(a), 1/len(a))
    close(u@r, 0.)
    close(u@(r*r), n/2*K*K+h@h)
    close((a.T@(u*r)), h)
    return a, h, r, u


def product(a, m):
    return np.prod((1+a*m)/2, axis=1)


def baseline(n, tau):
    a, h, r, u = problem(n)
    g = softmax(r/tau)
    m = np.array([brentq(lambda x: np.tanh((K*x+b)/tau)-x, 0., 1.) for b in h])
    q = product(a, m)
    f = lambda p: tau*kl(p, u)-p@r
    gap = f(q)-f(g)
    tc = kl(g, product(a, g@a))
    close(gap, tau*kl(q, g))
    close(f(g), tau*(np.log(len(a))-logsumexp(r/tau)))
    close(g@r-(product(a, g@a)@r), tau*(tc+kl(product(a, g@a), g)))
    assert gap > 0 and gap/tau <= n/2*np.log(2)+1e-10
    # Exact one-message simulation with the vector of first spins as seed.
    split = np.lexsort(a[:, 1::2].T.tolist()+a[:, ::2].T.tolist())
    mat = g[split].reshape(2**(n//2), -1)
    rank = np.linalg.matrix_rank(mat)
    assert rank == 2**(n//2)
    px = np.array([(g[a[:, i] == 1]).sum() for i in range(0, n, 2)])
    seed = mat.sum(axis=1)
    entropy = -seed@np.log(seed)
    assert max(tc/(n-1), gap/tau) <= entropy+1e-10
    assert entropy <= (n//2)*np.log(2)+1e-10
    cond = expit(2*a[:, 1::2]*(K*a[:, ::2]+h[1::2])/tau)
    close(g, np.prod(np.where(a[:, ::2] == 1, px, 1-px)*cond, axis=1))
    return dict(n=n, tau=tau, gibbs_J=float(g@r), product_J=float(q@r),
                gibbs_F=f(g), product_F=f(q), gap=gap, total_correlation=tc,
                seed_entropy_nats=entropy, flattening_rank=int(rank), exact_bits=n//2)


def run(n, schedule, method):
    a, h, r, u = problem(n)
    prod = method.startswith("product")
    z = np.zeros(n if prod else len(a))
    law = (lambda w: product(a, np.tanh(w/2))) if prod else softmax
    p = u.copy()
    trace = []
    for t in range(STEPS):
        tau = (1.4 * 4**(-t/(STEPS-1))) if schedule == "cool" else schedule
        s = r-tau*np.log(p/u)
        if prod:
            m = np.tanh(z/2)
            direction = 2*(h+K*m[np.arange(n)^1])-tau*z
            if method == "product PG":
                direction *= 1-m*m  # four times the Bernoulli logit gradient
        else:
            direction = s-p@s
            if method.endswith("PG"):
                direction *= p*(len(p) if method.startswith("scaled") else 1)
        rate = .35
        for _ in range(60):
            w = z+rate*direction
            q = law(w)
            if q.min() > 0:
                d = kl(q, p)
                drop = (q-p)@s-tau*d
                if d <= .015*n and drop >= -1e-13:
                    break
            rate /= 2
        else:
            raise AssertionError("backtracking failed")
        b = bound(p, r, d)
        gain = (q-p)@r
        assert gain <= b+1e-11
        close(drop, gain-tau*(kl(q, u)-kl(p, u)))
        if method == "joint mirror":
            close(drop, (1/rate-tau)*d+kl(p, q)/rate)
            close(gain, b)
        if prod:
            if method == "product mirror":
                local_drops = 0.
                for x, y in zip(expit(w), expit(z)):
                    new, old = np.array([x, 1-x]), np.array([y, 1-y])
                    local_drops += (1/rate-tau)*kl(new, old)+kl(old, new)/rate
                dm = np.tanh(w/2)-m
                close(drop, local_drops+K*(dm[::2]@dm[1::2]))
            close(d, sum(kl(np.array([x, 1-x]), np.array([y, 1-y]))
                         for x, y in zip(expit(w), expit(z))))
        trace.append(dict(t=t+1, tau=tau, J=q@r, F=tau*kl(q, u)-q@r,
                          frozen_drop=drop, KL=d, bound=b, step=rate))
        z, p = w, q
    budget = sum(row["bound"] for row in trace)
    return dict(n=n, schedule=schedule, method=method, J=p@r, eta=(p@r)/budget,
                sum_KL=sum(row["KL"] for row in trace), sum_bound=budget, trace=trace)


def checks():
    # Exact symbolic checks for a binary tilt and the Bernoulli logit metric.
    x, y = sp.symbols("x y", real=True)
    p = 1/(1+sp.exp(-x))
    v = p*(1-p)
    assert sp.simplify(sp.diff(p, x)-v) == 0
    assert sp.simplify(sp.diff(p, x)**2/v-v) == 0
    psi = sp.log(1-p+p*sp.exp(y))
    q = 1/(1+sp.exp(-x-y))
    assert sp.simplify(sp.diff(psi, y, 2)-q*(1-q)) == 0
    assert sp.simplify(sp.diff(psi, y, 3)-q*(1-q)*(1-2*q)) == 0
    # Tilt entropy derivative and exact symbolic free-energy decomposition.
    assert sp.simplify(sp.diff(y*q-psi, y)-y*q*(1-q)) == 0
    lq, lu, Z, reward, temp = sp.symbols("lq lu Z reward temp", positive=True)
    lg = lu+reward/temp-Z
    assert sp.simplify(-reward+temp*(lq-lu) - temp*(lq-lg)+temp*Z) == 0
    # A skewed Gibbs law invalidates the unit-coefficient TC bound.
    g = np.array([.895, .0025, .0025, .1])
    marg = np.array([.8975, .1025])
    tc = kl(g, np.kron(marg, marg))
    upper = -np.log(g[0])
    assert upper < tc
    a, h, r, u = problem(8)
    var = lambda p, s: p@((s-p@s)**2)
    V = lambda t: var(tilt(u, t*r), r)
    action = quad(V, 0., 1.2, epsabs=1e-13)[0]
    gain = tilt(u, 1.2*r)@r-u@r
    close(action, gain)
    distance = 2*np.arccos(np.sqrt(u)@np.sqrt(tilt(u, 1.2*r)))
    assert distance**2 < 1.2*action
    # Non-saturating path with a nuisance score, and a product path.
    w = r+.8*a[:, 0]
    integ = lambda s: quad(lambda t: var(tilt(u, t*w), s), 0, 1.2)[0]
    eta = (tilt(u, 1.2*w)@r-u@r)/np.sqrt(integ(r)*integ(w))
    assert 0 < eta < 1
    def projected(t):
        m = np.tanh(t*h)
        return np.sum((1-m*m)*(h+K*m[np.arange(8)^1])**2)
    # Straight logit path: evaluate projected Cauchy separately.
    iv = quad(projected, 0, 1)[0]
    ia = quad(lambda t: np.sum((1-np.tanh(t*h)**2)*h*h), 0, 1)[0]
    assert (product(a, np.tanh(h))@r)**2 <= iv*ia+1e-12
    p = tilt(u, .2*r+.1*a[:, 2])
    tau, alpha = .7, .23
    s = r-tau*np.log(p/u)
    q = tilt(p, alpha*s)
    d = kl(q, p)
    close(d, quad(lambda t: t*var(tilt(p, t*s), s), 0, alpha)[0])
    close((q-p)@s-tau*d, quad(lambda t: (1-tau*t)*var(tilt(p, t*s), s), 0, alpha)[0])
    close((q-p)@s-tau*d, (1/alpha-tau)*d+kl(p, q)/alpha)
    drop = (q-p)@s-tau*d
    second = alpha*var(p, s)+alpha**2/2*(p@((s-p@s)**3)-tau*var(p, s))
    width = np.ptp(s)
    assert abs(drop-second) <= alpha**3/6*(4*width**4+2*tau*width**3)
    alternate = tilt(p, .04*a[:, 0])
    assert kl(alternate, p) < d
    close(drop-((alternate-p)@s-tau*kl(alternate, p)),
          kl(alternate, q)/alpha+(1/alpha-tau)*(d-kl(alternate, p)))
    close(tilt(p, s/tau), softmax(r/tau))
    # Reversible reset process and finite-budget variational slack.
    g = softmax(r/tau)
    close(-(g-p)@s, -tau*(kl(p, g)+kl(g, p)))
    activity = np.sum(np.outer(p, g)*(r[:, None]-r[None, :])**2)
    assert ((g-p)@r)**2 <= activity*(kl(p, g)+kl(g, p))/2
    # Fisher conditioning in the joint softmax chart.
    fisher = np.diag(p)-np.outer(p, p)
    eig = np.linalg.eigvalsh(fisher)
    ell, top = eig[1], eig[-1]
    direction = fisher@s
    rho = (direction@direction)/np.sqrt((s@direction)*(direction@fisher@direction))
    assert 2*np.sqrt(ell*top)/(ell+top) <= rho <= 1+1e-12
    close(u*(r-u@r), (r-u@r)/len(u))
    lam = .6
    close(kl(q, p)-lam*((q-p)@r)+logsumexp(np.log(p)+lam*(r-p@r)),
          kl(q, tilt(p, lam*r)))
    # Projected stationarity under pure parity, despite positive full variance.
    parity = a.prod(axis=1)
    close(a.T@(u*parity), np.zeros(8))
    close(var(u, parity), 1.)
    return dict(counterexample_TC=tc, delta_upper_over_tau=upper,
                tilt_action=action, tilt_gain=gain, fisher_distance=distance,
                nuisance_eta=eta, initial_visible_fraction=h@h/(u@(r*r)),
                mirror_drop=drop, mirror_second_order=second, logit_efficiency=rho)


def save(fig, name, title):
    fig.savefig("figures/"+name+".pdf", metadata={"Author": AUTHOR, "Title": title,
                "CreationDate": None, "ModDate": None})
    plt.close(fig)


def figures(rows, base):
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": "#86969e", "axes.titleweight": "bold",
                         "pdf.fonttype": 42, "text.color": "#192f45", "axes.labelcolor": "#192f45"})
    colors = ["#006b70", "#9a4465", "#d76c24", "#315db3", "#75479d"]
    fig, axes = plt.subplots(1, 2, figsize=(7, 3.55))
    for ax, temp, title in zip(axes, [.35, "cool"], ["A   Fixed temperature 0.35", "B   Geometric cooling"]):
        for i, method in enumerate(METHODS):
            row = next(x for x in rows if (x["n"], x["schedule"], x["method"]) == (8, temp, method))
            ax.plot(range(STEPS+1), [0]+[x["J"]/8 for x in row["trace"]], color=colors[i],
                    marker="os^Dv"[i], markevery=(i+1, 5), ms=3.6, label=method, lw=1.6)
        target = next(b for b in base if b["n"] == 8 and b["tau"] == .35)
        ax.axhline(target["gibbs_J"]/8, color="#243342", ls=":", label="target Gibbs")
        ax.set(xlabel="Update", xticks=range(0, 25, 6), ylim=(-.02, .55))
        ax.set_title(title, loc="left", fontsize=10)
        ax.grid(axis="y", alpha=.2)
    axes[0].set_ylabel("Expected return per agent")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=3, frameon=False)
    fig.subplots_adjust(left=.1, right=.98, top=.87, bottom=.32, wspace=.24)
    save(fig, "learning", "Uniform-start policy learning on four interacting pairs")
    fig, axes = plt.subplots(1, 2, figsize=(7, 3.15))
    for i, method in enumerate(METHODS):
        ys = [x["eta"] for x in rows if x["schedule"] == .35 and x["method"] == method]
        axes[0].plot(SIZES, ys, marker="os^Dv"[i], ms=4, label=method, color=colors[i])
    axes[0].set(xlabel="Agents", ylabel="Return / KL envelope", xticks=SIZES, ylim=(0, 1.06))
    axes[0].set_title("A   Efficiency at 0.35", loc="left", fontsize=10)
    temps = np.geomspace(.22, 3, 90)
    vals = [baseline(8, t) for t in temps]
    axes[1].plot(temps, [x["gap"]/x["tau"] for x in vals], color=colors[0], lw=2, label="Gap / temperature")
    axes[1].plot(temps, [x["total_correlation"] for x in vals], color=colors[1], ls="--", lw=2, label="Total correlation")
    axes[1].set(xlabel="Temperature", ylabel="Nats", xscale="log", xticks=[.25, .5, 1, 2], xticklabels=["0.25", "0.5", "1", "2"])
    axes[1].set_title("B   Four pairs", loc="left", fontsize=10)
    axes[1].minorticks_off()
    axes[1].legend(frameon=False, fontsize=8)
    for ax in axes:
        ax.grid(axis="y", alpha=.2)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=3, frameon=False)
    fig.subplots_adjust(left=.09, right=.98, top=.88, bottom=.35, wspace=.35)
    save(fig, "budgets", "KL efficiency and information costs")


def manifest():
    paths = [Path(x) for x in (".gitignore", "README.md", "scripts/verify_and_run.py",
             "paper/main.tex", "paper/main.pdf", "data/results.json", "figures/learning.pdf",
             "figures/budgets.pdf")]
    Path("SHA256SUMS.txt").write_text("".join(
        f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p}\n" for p in sorted(paths) if p.is_file()))


if __name__ == "__main__":
    for name in ("figures", "data"):
        Path(name).mkdir(exist_ok=True)
    diagnostics = checks()
    base = [baseline(n, t) for n in SIZES for t in TEMPS]
    rows = [run(n, t, method) for n in SIZES for t in (*TEMPS, "cool") for method in METHODS]
    figures(rows, base)
    results = dict(checks=diagnostics, baselines=base, runs=rows, coupling=K, steps=STEPS)
    Path("data/results.json").write_text(json.dumps(results, sort_keys=True, indent=2, allow_nan=False)+"\n")
    manifest()
    print(len(rows), "trajectories verified.", diagnostics)
