"""Smile (3 maturités) et surface de vol implicite du S&P 500 (^SPX, options européennes) via Yahoo Finance.

Options OTM, prix = milieu bid-ask, avec un décompte des cotations filtrées par motif.
Les fichiers produits sont horodatés : rien n'est écrasé.
"""
from collections import Counter
from datetime import datetime, timedelta, timezone
from math import exp
from pathlib import Path
from zoneinfo import ZoneInfo

import matplotlib.pyplot as plt
import yfinance as yf
from matplotlib.ticker import PercentFormatter

from bsm_pricer import plot_surface, smile
from yahoo_options import YEAR, _mids, _thin, implied_dividend, risk_free_rate

TICKER = "^SPX"
SMILE_MONTHS = (1, 3, 12)
SURFACE_MONTHS = (1, 2, 3, 6, 9, 12)      # contient les 3 maturités du smile
MAX_SPREAD = 0.25                         # (ask - bid) / milieu
VIEW = (0.70, 1.20)                       # fenêtre K/F des graphiques (affichage seulement)
REASONS = ("autre racine (SPX/SPXW)", "ITM", "bid nul ou absent", "ask < bid",
           "écart bid-ask > 25 %", "vol non calculable")

def main_root(chain):
    """Racine (SPX ou SPXW) ayant le plus de bids : ne pas mélanger deux heures de règlement."""
    bids = Counter()
    for table in (chain.calls, chain.puts):
        for symbol, bid in zip(table["contractSymbol"], table["bid"]):
            bids[symbol[:-15]] += bid > 0
    return bids.most_common(1)[0][0]

def load(tk, expiry, r):
    chain = tk.option_chain(expiry)
    info = chain.underlying
    S, tz = float(info["regularMarketPrice"]), ZoneInfo(info["exchangeTimezoneName"])
    asof = datetime.fromtimestamp(info["regularMarketTime"], tz)
    root = main_root(chain)
    settle = timedelta(hours=16) if root == "SPXW" else timedelta(hours=9, minutes=30)
    T = ((datetime.fromisoformat(expiry).replace(tzinfo=tz) + settle).timestamp() - asof.timestamp()) / YEAR

    tables = {"call": chain.calls, "put": chain.puts}
    same = {k: t[t["contractSymbol"].str[:-15] == root] for k, t in tables.items()}
    q = implied_dividend(_mids(same["call"], MAX_SPREAD), _mids(same["put"], MAX_SPREAD), S, T, r)
    if q is None:
        raise ValueError(f"{expiry} : pas de cotations exploitables à la monnaie pour estimer q")
    F = S * exp((r - q) * T)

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
    return dict(expiry=expiry, root=root, S=S, asof=asof, state=info.get("marketState"), T=T, q=q, F=F,
                quotes=sorted(quotes), points=points, why=why, total=total)

def in_view(rows, F):
    return [x for x in rows if VIEW[0] * F <= x[0] <= VIEW[1] * F]

def plot_smiles(data, r, path):
    ink, muted = "#191919", "#666666"
    fig, ax = plt.subplots(figsize=(10, 5.8), layout="constrained")
    for d, color in zip(data, ("#84b9f3", "#257de0", "#0e3d7e")):
        pts = in_view(d["points"], d["F"])
        ax.plot([p[0] / d["F"] for p in pts], [p[1] for p in pts], color=color, lw=2,
                label=f"{d['expiry']} ({d['T'] * 12:.1f} mois), q = {d['q']:.2%}")
    ax.axvline(1, color=muted, lw=1.5, ls=(0, (4, 2.7)), zorder=1)
    ax.annotate("Forward", (1, 0), xycoords=("data", "axes fraction"), xytext=(6, 6),
                textcoords="offset points", color=muted)
    ax.set_title("S&P 500 : smile de volatilité implicite\n", loc="left", color=ink, fontsize=14, fontweight="bold")
    ax.text(0, 1.025, f"Yahoo, {data[0]['asof']:%d/%m/%Y %H:%M %Z}, S = {data[0]['S']:.2f}, r = {r:.2%}. "
            "Puts OTM à gauche du forward, calls OTM à droite", transform=ax.transAxes, color=muted)
    ax.set_xlabel("Strike / forward (K/F)", color=muted)
    ax.set_ylabel("Vol implicite (annualisée)", color=muted)
    ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.grid(axis="y", color="#e7e7e7", lw=0.8)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color("#c2c2c2")
    ax.tick_params(colors=muted, length=0)
    ax.legend(frameon=False, labelcolor=ink, loc="upper right")
    fig.savefig(path, dpi=150)
    plt.close(fig)

if __name__ == "__main__":
    tk, r = yf.Ticker(TICKER), risk_free_rate()
    today = datetime.now(timezone.utc).date()
    days = {e: (datetime.fromisoformat(e).date() - today).days for e in tk.options}
    nearest = {m: min((e for e in days if days[e] >= 7), key=lambda e: abs(days[e] - m * 365 / 12))
               for m in SURFACE_MONTHS}
    data = {e: load(tk, e, r) for e in sorted(set(nearest.values()))}
    first = next(iter(data.values()))

    print(f"\n{TICKER} : S = {first['S']:.2f}, données du {first['asof']:%d/%m/%Y %H:%M %Z} "
          f"(marché : {first['state']})\nr = {r:.3%} (T-bill 13 semaines ^IRX, continu, même taux pour toutes les échéances)\n")
    for d in data.values():
        shown = "smile + surface" if d["expiry"] in {nearest[m] for m in SMILE_MONTHS} else "surface"
        print(f"{d['expiry']} [{d['root']}] T = {d['T']:.4f}  q = {d['q']:.3%}  F = {d['F']:.2f}  "
              f"reçues {d['total']}, gardées {len(d['points'])}  ({shown})")
        print("    " + ", ".join(f"{k} : {d['why'][k]}" for k in REASONS))
    total = sum((d["why"] for d in data.values()), Counter())
    kept, received = sum(len(d["points"]) for d in data.values()), sum(d["total"] for d in data.values())
    print(f"\nTOTAL reçues {received}, filtrées {received - kept}, gardées {kept}")
    for k in REASONS:
        print(f"    {k} : {total[k]}")
    print("Gardées et visibles sur le smile (K/F de 0.70 à 1.20) :",
          sum(len(in_view(d["points"], d["F"])) for d in data.values()))

    base = Path(__file__).with_name(f"SPX_{datetime.now():%Y%m%d_%H%M%S}")
    path = Path(f"{base}_smile.png")
    plot_smiles([data[e] for e in sorted({nearest[m] for m in SMILE_MONTHS})], r, path)
    print("Smile :", path)
    path = Path(f"{base}_surface.png")
    qs = [d["q"] for d in data.values()]
    # au plus 25 strikes par maturité, sinon les marqueurs de plot_surface se recouvrent
    plot_surface({d["T"]: _thin(in_view(d["quotes"], d["F"]), 25) for d in data.values()}, first["S"], r,
                 {d["T"]: d["q"] for d in data.values()}, path=path,
                 title=f"S&P 500 : surface de vol implicite (Yahoo, {first['asof']:%d/%m/%Y}, "
                       f"q de {min(qs):.2%} à {max(qs):.2%})")
    print("Surface :", path)
