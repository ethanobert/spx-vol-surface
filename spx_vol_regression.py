"""Smile et surface du S&P 500 avec r, q et forward déduits des options, maturité par maturité.

Parité : C - P = S e^{-qT} - K e^{-rT}. On régresse C - P sur K :
    pente = -e^{-rT}  ->  r ;   ordonnée = S e^{-qT}  ->  q ;   F = ordonnée / e^{-rT}
F ne dépend pas de S : les vols non plus. Seul q dépend de l'indice affiché par Yahoo.

Variante de spx_vol.py (inchangé), dont elle reprend les filtres. Sorties horodatées.
"""
import csv
from collections import Counter
from datetime import datetime, timedelta, timezone
from math import exp, log, sqrt
from pathlib import Path
from zoneinfo import ZoneInfo

import matplotlib.pyplot as plt
import numpy as np
import yfinance as yf
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import PercentFormatter
from matplotlib.tri import Triangulation

from bsm_pricer import implied_vol, smile
from spx_vol import MAX_SPREAD, REASONS, SMILE_MONTHS, SURFACE_MONTHS, TICKER, in_view, main_root
from yahoo_options import YEAR, _mids, _thin, implied_dividend, risk_free_rate

FIT_RANGE = (0.80, 1.20)       # strikes de la régression, en K/S
Q_RANGE = (0.0, 0.03)          # hors de cet intervalle, q est signalé
INK, MUTED = "#191919", "#666666"

def fit_parity(K, y, spread, S, T):
    """Régression pondérée de y = C - P sur K, sans les points aberrants.

    Départ par Theil-Sen (médiane des pentes, insensible aux aberrations), rejet au-delà de
    5 écarts-types robustes, puis moindres carrés pondérés par 1/fourchette. Les erreurs-types
    supposent des résidus indépendants : elles sont plutôt optimistes.
    """
    K, y, spread = (np.asarray(v, float) for v in (K, y, spread))
    if len(K) < 10:
        raise ValueError("moins de 10 paires call/put pour la régression")
    i, j = np.triu_indices(len(K), 1)
    slope = np.median((y[j] - y[i]) / (K[j] - K[i]))
    res = y - slope * K
    res -= np.median(res)
    keep = np.abs(res) <= max(5 * 1.4826 * np.median(np.abs(res)), 0.05)

    k, w, center = K[keep], 1 / np.maximum(spread[keep], 0.05), K[keep].mean()
    X = np.column_stack([np.ones(len(k)), k - center])     # centré : calcul mieux conditionné
    A = (X * w[:, None]**2).T @ X
    a, b = np.linalg.solve(A, (X * w[:, None]**2).T @ y[keep])
    fit_res = y[keep] - a - b * (k - center)
    cov = np.linalg.inv(A) * np.sum((w * fit_res)**2) / (len(k) - 2)
    intercept = a - b * center
    if b >= 0 or intercept <= 0:
        raise ValueError("régression incohérente avec la parité")
    se_intercept = sqrt(cov[0, 0] - 2 * center * cov[0, 1] + center**2 * cov[1, 1])
    return dict(r=-log(-b) / T, se_r=sqrt(cov[1, 1]) / -b / T, q=-log(intercept / S) / T,
                se_q=se_intercept / intercept / T, F=intercept / -b, n=int(keep.sum()),
                rejected=int((~keep).sum()), rmse=float(np.sqrt(np.mean(fit_res**2))))

def load(tk, expiry, r_tbill):
    chain = tk.option_chain(expiry)
    info = chain.underlying
    S, tz = float(info["regularMarketPrice"]), ZoneInfo(info["exchangeTimezoneName"])
    asof = datetime.fromtimestamp(info["regularMarketTime"], tz)
    root = main_root(chain)
    settle = timedelta(hours=16) if root == "SPXW" else timedelta(hours=9, minutes=30)
    T = ((datetime.fromisoformat(expiry).replace(tzinfo=tz) + settle).timestamp() - asof.timestamp()) / YEAR
    tables = {"call": chain.calls, "put": chain.puts}
    same = {k: t[t["contractSymbol"].str[:-15] == root] for k, t in tables.items()}

    mids = {k: _mids(t, MAX_SPREAD) for k, t in same.items()}
    width = {k: dict(zip(t["strike"], t["ask"] - t["bid"])) for k, t in same.items()}
    Ks = [K for K in sorted(set(mids["call"]) & set(mids["put"])) if FIT_RANGE[0] * S <= K <= FIT_RANGE[1] * S]
    fit = fit_parity(Ks, [mids["call"][K] - mids["put"][K] for K in Ks],
                     [width["call"][K] + width["put"][K] for K in Ks], S, T)
    r, q, F = fit["r"], fit["q"], fit["F"]     # S e^{(r-q)T} = F : smile() utilise bien ce forward

    why, quotes = Counter(), []
    why["autre racine (SPX/SPXW)"] = sum(len(tables[k]) - len(same[k]) for k in tables)
    for kind, table in same.items():
        for K, bid, ask in zip(table["strike"], table["bid"], table["ask"]):
            mid = (bid + ask) / 2
            if (K >= F) if kind == "put" else (K < F):
                why["ITM"] += 1
            elif not bid > 0:
                why["bid nul ou absent"] += 1
            elif not ask >= bid:
                why["ask < bid"] += 1
            elif (ask - bid) / mid > MAX_SPREAD:
                why["écart bid-ask > 25 %"] += 1
            else:
                quotes.append((float(K), float(mid), kind))
    points = smile(quotes, S, T, r, q)
    why["vol non calculable"] = len(quotes) - len(points)
    total = sum(len(t) for t in tables.values())
    assert total == sum(why.values()) + len(points)

    # Comparaison avec l'ancienne méthode (r = T-bill, q ATM) sur les mêmes cotations
    old_q, new = implied_dividend(mids["call"], mids["put"], S, T, r_tbill), {(p[0], p[2]): p[1] for p in points}
    gaps = []
    for K, p, kind in in_view(quotes, F):
        try:
            gaps.append(new[K, kind] - implied_vol(p, S, K, T, r_tbill, kind, old_q))
        except (ValueError, KeyError):
            pass
    return dict(fit, expiry=expiry, root=root, S=S, asof=asof, T=T, points=points, why=why, total=total,
                atm=min(points, key=lambda p: abs(p[0] - F))[1], gap=max(map(abs, gaps)),
                alert="q négatif" if q < Q_RANGE[0] else "q > 3 %" if q > Q_RANGE[1] else "")

def style(ax):
    ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.grid(axis="y", color="#e7e7e7", lw=0.8)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color("#c2c2c2")
    ax.tick_params(colors=MUTED, length=0)
    ax.set_xlabel("Strike / forward (K/F)", color=MUTED)
    ax.set_ylabel("Vol implicite (annualisée)", color=MUTED)

def source_text(data, fetched):
    """Date de l'indice et, si elle est connue, heure de téléchargement des cotations."""
    return (f"Yahoo, indice S = {data[0]['S']:.2f} au {data[0]['asof']:%d/%m/%Y %H:%M %Z}"
            + (f", cotations téléchargées le {fetched}" if fetched else ""))

def plot_smiles(data, path, fetched=""):
    fig, ax = plt.subplots(figsize=(10, 5.8), layout="constrained")
    for d, color in zip(data, ("#84b9f3", "#257de0", "#0e3d7e")):
        pts = in_view(d["points"], d["F"])
        ax.plot([p[0] / d["F"] for p in pts], [p[1] for p in pts], color=color, lw=2,
                label=f"{d['expiry']} : r = {d['r']:.2%}, q = {d['q']:.2%}"
                      + (" (!)" if d["alert"] else ""))
    ax.axvline(1, color=MUTED, lw=1.5, ls=(0, (4, 2.7)), zorder=1)
    ax.annotate("Forward", (1, 0), xycoords=("data", "axes fraction"), xytext=(6, 6),
                textcoords="offset points", color=MUTED)
    ax.set_title("S&P 500 : smile, forward déduit des options\n", loc="left", color=INK, fontsize=14, fontweight="bold")
    note = "\n(!) q hors de 0 % à 3 %" if any(d["alert"] for d in data) else ""
    ax.text(0, 1.025, source_text(data, fetched), transform=ax.transAxes, color=MUTED)
    style(ax)
    ax.legend(title="Échéance, taux et dividende implicites" + note, frameon=False, labelcolor=INK, loc="upper right")
    fig.savefig(path, dpi=150)
    plt.close(fig)

def plot_vol_surface(data, path, fetched=""):
    ramp = LinearSegmentedColormap.from_list("vol", ["#84b9f3", "#338ced", "#1b64be", "#0e3d7e"])
    rows = [(p[0] / d["F"], d["T"], p[1]) for d in data for p in _thin(in_view(d["points"], d["F"]), 25)]
    x, t, v = (np.array(c) for c in zip(*rows))
    unit = lambda a: (a - a.min()) / (a.max() - a.min())
    fig = plt.figure(figsize=(13, 6), layout="constrained")
    fig.suptitle("S&P 500 : surface de vol, forward déduit des options\n", x=0.01, ha="left", color=INK,
                 fontsize=14, fontweight="bold")
    fig.text(0.01, 0.925, source_text(data, fetched), color=MUTED)
    ax = fig.add_subplot(1, 2, 1, projection="3d")
    ax.plot_trisurf(x, t, v, triangles=Triangulation(unit(x), unit(t)).triangles, cmap=ramp,
                    edgecolor="white", linewidth=0.4)
    ax.set_xlabel("K/F", color=MUTED, labelpad=8)
    ax.set_ylabel("Maturité (années)", color=MUTED, labelpad=8)
    ax.set_zlabel("Vol implicite", color=MUTED)
    ax.locator_params(axis="x", nbins=6)
    ax.locator_params(axis="y", nbins=5)
    ax.zaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.view_init(elev=25, azim=50)
    ax.set_box_aspect(None, zoom=0.88)
    ax.tick_params(colors=MUTED)
    ax2 = fig.add_subplot(1, 2, 2)
    for i, d in enumerate(data):
        pts = in_view(d["points"], d["F"])
        ax2.plot([p[0] / d["F"] for p in pts], [p[1] for p in pts], color=ramp(i / max(len(data) - 1, 1)), lw=2,
                 label=f"{d['T'] * 12:.1f} mois : r = {d['r']:.2%}, q = {d['q']:.2%}")
    style(ax2)
    ax2.legend(title="Maturité, taux et dividende implicites", frameon=False, labelcolor=INK, loc="upper right")
    fig.savefig(path, dpi=140)
    plt.close(fig)

if __name__ == "__main__":
    tk, r_tbill = yf.Ticker(TICKER), risk_free_rate()
    today = datetime.now(timezone.utc).date()
    days = {e: (datetime.fromisoformat(e).date() - today).days for e in tk.options}
    nearest = {m: min((e for e in days if days[e] >= 7), key=lambda e: abs(days[e] - m * 365 / 12))
               for m in SURFACE_MONTHS}
    data = [load(tk, e, r_tbill) for e in sorted(set(nearest.values()))]

    print(f"{TICKER} : S = {data[0]['S']:.2f}, données du {data[0]['asof']:%d/%m/%Y %H:%M %Z}, "
          f"T-bill pour comparaison = {r_tbill:.2%}\n")
    print("échéance    racine      T   r (± err.)       q (± err.)        forward  paires rejets  RMSE  "
          "vol ATM  écart vol max  1 pt de S = q")
    for d in data:
        print(f"{d['expiry']}  {d['root']:<5} {d['T']:.4f}  {d['r']:6.2%} ±{d['se_r']:.2%}  {d['q']:7.2%} ±{d['se_q']:.2%}"
              f"  {d['F']:9.2f}  {d['n']:5} {d['rejected']:6}  {d['rmse']:4.2f}  {d['atm']:7.2%}  {d['gap']:12.2%}"
              f"  {1 / d['S'] / d['T']:12.3%}" + (f"  <-- {d['alert']}" if d["alert"] else ""))
    flagged = [d["expiry"] for d in data if d["alert"]]
    print("\nMaturités signalées (q hors de 0 % à 3 %) :", ", ".join(flagged) or "aucune")
    why = sum((d["why"] for d in data), Counter())
    kept, received = sum(len(d["points"]) for d in data), sum(d["total"] for d in data)
    print(f"Cotations reçues {received}, filtrées {received - kept}, gardées {kept} : "
          + ", ".join(f"{k} {why[k]}" for k in REASONS))

    base = Path(__file__).with_name(f"SPX_regression_{datetime.now():%Y%m%d_%H%M%S}")
    path = Path(f"{base}.csv")
    cols = ("expiry", "root", "T", "S", "r", "se_r", "q", "se_q", "F", "n", "rejected", "rmse", "atm", "alert")
    with open(path, "x", newline="", encoding="utf-8-sig") as f:
        out = csv.writer(f, delimiter=";")
        out.writerow(cols)
        out.writerows([d[c] for c in cols] for d in data)
    print("Tableau :", path)
    path = Path(f"{base}_smile.png")
    plot_smiles([d for d in data if d["expiry"] in {nearest[m] for m in SMILE_MONTHS}], path)
    print("Smile :", path)
    path = Path(f"{base}_surface.png")
    plot_vol_surface(data, path)
    print("Surface :", path)
