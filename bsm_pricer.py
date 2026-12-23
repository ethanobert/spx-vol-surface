"""Pricer Black-Scholes-Merton (options européennes) avec dividende continu q, Grecs et vol implicite."""
from math import log, sqrt, exp
from statistics import NormalDist

N = NormalDist().cdf
n = NormalDist().pdf

def _check(S, K, T, sigma, kind):
    if kind not in ("call", "put"):
        raise ValueError(f"kind doit être 'call' ou 'put', reçu {kind!r}")
    if not (S > 0 and K > 0):
        raise ValueError("S et K doivent être > 0")
    if not (T >= 0 and sigma >= 0):
        raise ValueError("T et sigma doivent être >= 0")

def d1_d2(S, K, T, r, sigma, q=0.0):
    d1 = (log(S / K) + (r - q + 0.5 * sigma**2) * T) / (sigma * sqrt(T))
    return d1, d1 - sigma * sqrt(T)

def price(S, K, T, r, sigma, kind="call", q=0.0):
    _check(S, K, T, sigma, kind)
    if T == 0 or sigma == 0:                   # limite sans aléa (payoff si T=0)
        forward_value = S * exp(-q * T) - K * exp(-r * T)
        return max(forward_value if kind == "call" else -forward_value, 0.0)
    d1, d2 = d1_d2(S, K, T, r, sigma, q)
    if kind == "call":
        return S * exp(-q * T) * N(d1) - K * exp(-r * T) * N(d2)
    return K * exp(-r * T) * N(-d2) - S * exp(-q * T) * N(-d1)

def greeks(S, K, T, r, sigma, kind="call", q=0.0):
    """Unités : vega et rho pour une variation de 1.00 (x0.01 pour 1 point), theta par jour calendaire."""
    _check(S, K, T, sigma, kind)
    if T == 0 or sigma == 0:
        raise ValueError("Grecs calculables seulement si T > 0 et sigma > 0")
    d1, d2 = d1_d2(S, K, T, r, sigma, q)
    eq, er = exp(-q * T), exp(-r * T)
    gamma = eq * n(d1) / (S * sigma * sqrt(T))
    vega = S * eq * n(d1) * sqrt(T)
    if kind == "call":
        delta = eq * N(d1)
        theta = (-S * eq * n(d1) * sigma / (2 * sqrt(T))
                 - r * K * er * N(d2) + q * S * eq * N(d1))
        rho = K * T * er * N(d2)
    else:
        delta = eq * (N(d1) - 1)
        theta = (-S * eq * n(d1) * sigma / (2 * sqrt(T))
                 + r * K * er * N(-d2) - q * S * eq * N(-d1))
        rho = -K * T * er * N(-d2)
    return dict(delta=delta, gamma=gamma, vega=vega, theta=theta / 365, rho=rho)

def implied_vol(market_price, S, K, T, r, kind="call", q=0.0, tol=1e-10, max_iter=200):
    """Vol implicite : Newton (via vega), avec repli sur la dichotomie s'il sort de l'encadrement.

    ValueError si le prix viole les bornes d'arbitrage ou n'a pas de valeur temps exploitable.
    """
    _check(S, K, T, 0.0, kind)
    if T == 0:
        raise ValueError("vol implicite non définie à T = 0")
    Sd, Kd = S * exp(-q * T), K * exp(-r * T)
    lower = max(Sd - Kd if kind == "call" else Kd - Sd, 0.0)
    upper = Sd if kind == "call" else Kd
    if not lower <= market_price < upper:
        raise ValueError(f"prix {market_price} hors bornes d'arbitrage [{lower:.6g}, {upper:.6g}[")

    # Par parité, la valeur temps est le prix de l'option OTM de même K et T,
    # numériquement plus précis que celui d'une option très ITM.
    target = market_price - lower
    if target <= 1e-10 * min(S, K):
        raise ValueError("valeur temps quasi nulle : vol implicite non identifiable")
    otm = "put" if Sd >= Kd else "call"

    lo, hi = 0.0, 1.0
    while price(S, K, T, r, hi, otm, q) < target:
        lo, hi = hi, 2 * hi
        if hi > 1000:
            raise ValueError("prix trop proche de la borne haute : vol implicite non identifiable")

    sigma = 0.5 * (lo + hi)
    for _ in range(max_iter):
        diff = price(S, K, T, r, sigma, otm, q) - target
        if diff == 0:
            return sigma
        if diff > 0:
            hi = sigma
        else:
            lo = sigma
        vega = greeks(S, K, T, r, sigma, otm, q)["vega"]
        new = sigma - diff / vega if vega > 0 else lo
        if not lo < new < hi:
            new = 0.5 * (lo + hi)
        if abs(new - sigma) < tol:
            return new
        sigma = new
    raise RuntimeError("vol implicite : pas de convergence")

def parity_gap(S, K, T, r, sigma, q=0.0):
    """C - P - (S e^{-qT} - K e^{-rT}) : doit valoir 0 (parité call-put)."""
    c = price(S, K, T, r, sigma, "call", q)
    p = price(S, K, T, r, sigma, "put", q)
    return c - p - (S * exp(-q * T) - K * exp(-r * T))

def smile(quotes, S, T, r, q=0.0):
    """quotes : liste de (strike, prix, "call"/"put"). Renvoie [(K, vol implicite, kind)] trié par strike.

    Les cotations inexploitables (arbitrage, valeur temps nulle) sont signalées puis ignorées.
    """
    points = []
    for K, p, kind in quotes:
        try:
            points.append((K, implied_vol(p, S, K, T, r, kind, q), kind))
        except ValueError as e:
            print(f"Cotation ignorée ({kind} K={K}) : {e}")
    return sorted(points)

def plot_smile(quotes, S, T, r, q=0.0, title="Smile de volatilité implicite", path=None):
    """Trace vol implicite vs strike. Enregistre un PNG si path est donné, sinon ouvre une fenêtre."""
    import matplotlib.pyplot as plt            # importé ici : le pricer marche sans matplotlib
    from matplotlib.ticker import PercentFormatter

    points = smile(quotes, S, T, r, q)
    if not points:
        raise ValueError("aucune cotation exploitable")
    F = S * exp((r - q) * T)
    ink, muted = "#191919", "#666666"
    fig, ax = plt.subplots(figsize=(9, 5.2), layout="constrained")
    ax.plot([p[0] for p in points], [p[1] for p in points], color="#c2c2c2", lw=2, zorder=2)
    for kind, color, marker in (("put", "#257de0", "o"), ("call", "#f47230", "s")):
        pts = [p for p in points if p[2] == kind]
        if pts:
            ax.scatter([p[0] for p in pts], [p[1] for p in pts], s=75, color=color, marker=marker,
                       edgecolor="white", linewidth=1.5, zorder=3, label=kind.capitalize() + "s")
    ax.axvline(F, color=muted, lw=1.5, ls=(0, (4, 2.7)), zorder=1)
    ax.annotate(f"Forward {F:.2f}", (F, 1), xycoords=("data", "axes fraction"), xytext=(6, -4),
                textcoords="offset points", va="top", color=muted)
    ax.set_title(f"{title}\n", loc="left", color=ink, fontsize=14, fontweight="bold")
    ax.text(0, 1.025, f"S = {S:g}, T = {T:.3g} an, r = {r:.1%}, q = {q:.1%}",
            transform=ax.transAxes, color=muted)
    ax.set_xlabel("Strike K", color=muted)
    ax.set_ylabel("Vol implicite (annualisée)", color=muted)
    ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=None))
    ax.margins(y=0.12)
    ax.grid(axis="y", color="#e7e7e7", lw=0.8)
    ax.set_axisbelow(True)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color("#c2c2c2")
    ax.tick_params(colors=muted, length=0)
    ax.legend(frameon=False, labelcolor=ink, loc="upper right")
    if path:
        fig.savefig(path, dpi=160)
        plt.close(fig)
    else:
        plt.show()
    return points

def demo_quotes(S=100, T=0.5, r=0.03, q=0.01):
    """Cotations SIMULÉES (OTM, arrondies au centime, prix >= 0.05) à partir d'un smile choisi à la main.

    Le smile s'aplatit en 1/sqrt(T), comme souvent observé sur le marché.
    """
    F, quotes = S * exp((r - q) * T), []
    for K in range(70, 135, 5):
        x = log(K / F)
        kind = "put" if K < F else "call"
        sigma = 0.20 + (-0.10 * x + 0.90 * x**2) * sqrt(0.5 / T)
        p = round(price(S, K, T, r, sigma, kind, q), 2)
        if p >= 0.05:                          # en dessous, l'arrondi fausse trop la vol
            quotes.append((K, p, kind))
    return quotes

def plot_surface(quotes_by_T, S, r, q=0.0, title="Surface de volatilité implicite", path=None):
    """Surface de vol (strike x maturité) et smiles par maturité.

    quotes_by_T : {T en années: [(strike, prix, "call"/"put"), ...]}, au moins 2 maturités.
    q : un seul taux, ou {T: q} pour un dividende par maturité.
    Interpolation linéaire entre les points cotés, sans extrapolation. Renvoie {T: points de smile()}.
    """
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap
    from matplotlib.ticker import PercentFormatter
    from matplotlib.tri import Triangulation

    smiles = {T: smile(quotes_by_T[T], S, T, r, q[T] if isinstance(q, dict) else q)
              for T in sorted(quotes_by_T)}
    smiles = {T: pts for T, pts in smiles.items() if pts}
    data = [(p[0], T, p[1]) for T, pts in smiles.items() for p in pts]
    if len(smiles) < 2 or len({d[0] for d in data}) < 2:
        raise ValueError("il faut au moins 2 maturités et 2 strikes exploitables")
    Ks, Ts, vols = zip(*data)
    # Axes ramenés à [0, 1] pour la triangulation : strikes et années n'ont pas la même échelle
    unit = lambda v: [(x - min(v)) / (max(v) - min(v)) for x in v]
    triangles = Triangulation(unit(Ks), unit(Ts)).triangles

    ink, muted = "#191919", "#666666"
    ramp = LinearSegmentedColormap.from_list("vol", ["#84b9f3", "#338ced", "#1b64be", "#0e3d7e"])
    pct = PercentFormatter(1, decimals=0)
    fig = plt.figure(figsize=(13, 6), layout="constrained")
    fig.suptitle(f"{title}\n", x=0.01, ha="left", color=ink, fontsize=14, fontweight="bold")
    q_text = "q par maturité" if isinstance(q, dict) else f"q = {q:.1%}"
    fig.text(0.01, 0.925, f"S = {S:g}, r = {r:.1%}, {q_text}", color=muted)

    ax = fig.add_subplot(1, 2, 1, projection="3d")
    ax.plot_trisurf(Ks, Ts, vols, triangles=triangles, cmap=ramp, edgecolor="white", linewidth=0.4)
    ax.set_xlabel("Strike K", color=muted, labelpad=8)
    ax.set_ylabel("Maturité (années)", color=muted, labelpad=8)
    ax.locator_params(axis="y", nbins=5)
    ax.set_zlabel("Vol implicite", color=muted)
    ax.zaxis.set_major_formatter(pct)
    ax.view_init(elev=25, azim=50)                # pic court terme / strikes bas visible au fond
    ax.set_box_aspect(None, zoom=0.88)
    ax.tick_params(colors=muted)

    ax2 = fig.add_subplot(1, 2, 2)
    for i, (T, pts) in enumerate(smiles.items()):
        label = f"{round(T * 12, 1):g} mois"
        ax2.plot([p[0] for p in pts], [p[1] for p in pts], color=ramp(i / (len(smiles) - 1)), lw=2,
                 marker="o", ms=7, mec="white", mew=1.2, label=label)
    ax2.set_xlabel("Strike K", color=muted)
    ax2.set_ylabel("Vol implicite (annualisée)", color=muted)
    ax2.yaxis.set_major_formatter(pct)
    ax2.grid(axis="y", color="#e7e7e7", lw=0.8)
    ax2.set_axisbelow(True)
    ax2.spines[["top", "right", "left"]].set_visible(False)
    ax2.spines["bottom"].set_color("#c2c2c2")
    ax2.tick_params(colors=muted, length=0)
    ax2.legend(title="Maturité", frameon=False, labelcolor=ink, loc="upper right")
    if path:
        fig.savefig(path, dpi=140)
        plt.close(fig)
    else:
        plt.show()
    return smiles

if __name__ == "__main__":
    # Cas test de nos révisions : S=K=100, sigma=20 %, T=1, r=0
    print("Call ATM :", round(price(100, 100, 1, 0, 0.20), 4))          # ~7.97
    print("Delta call :", round(greeks(100, 100, 1, 0, 0.20)["delta"], 3))  # ~0.540
    print("N(d2) :", round(N(d1_d2(100, 100, 1, 0, 0.20)[1]), 3))      # ~0.460
    print("Ecart parité (r=5 %, q=2 %) :", parity_gap(100, 95, 0.75, 0.05, 0.25, 0.02))
    print("C-P fair r=5% :", round(100 - 100*exp(-0.05), 2))            # 4.88
    print("Vol implicite (call à 7.9656) :", round(implied_vol(7.9656, 100, 100, 1, 0), 4))  # ~0.20
    try:
        from pathlib import Path
        png = Path(__file__).with_name("smile_vol.png")
        plot_smile(demo_quotes(), 100, 0.5, 0.03, 0.01,
                   title="Smile de volatilité implicite (données simulées)", path=png)
        print("Smile enregistré :", png)
        png = png.with_name("surface_vol.png")
        plot_surface({T: demo_quotes(T=T) for T in (1/12, 0.25, 0.5, 1, 2)}, 100, 0.03, 0.01,
                     title="Surface de volatilité implicite (données simulées)", path=png)
        print("Surface enregistrée :", png)
    except ImportError:
        print("Graphique ignoré : matplotlib n'est pas installé dans ce Python")
