"""Analyse complète : cotations brutes -> r, q, forward -> vols implicites -> contrôle d'arbitrage -> graphiques.

python run.py                          télécharge, sauvegarde dans data/, puis analyse
python run.py data/SPX_<date>          rejoue une sauvegarde, sans internet
"""
import csv
import sys
from collections import Counter
from datetime import date, datetime, timezone
from pathlib import Path
from statistics import median

import matplotlib.pyplot as plt

import arbitrage
from snapshot import Snapshot, save
from spx_vol import REASONS, SMILE_MONTHS, SURFACE_MONTHS, TICKER, main_root
from spx_vol_regression import INK, MUTED, load, plot_smiles, plot_vol_surface

ROOT = Path(__file__).parent

def nearest_expiries(options, months, today):
    days = {e: (date.fromisoformat(e) - today).days for e in options}
    days = {e: n for e, n in days.items() if n >= 7}
    return sorted({min(days, key=lambda e: abs(days[e] - m * 365 / 12)) for m in months})

def kept_rows(snap, d):
    """Bid et ask des cotations gardées par load() : [(K, bid, ask, kind)]."""
    chain = snap.option_chain(d["expiry"])
    root, book = main_root(chain), {}
    for kind, t in (("call", chain.calls), ("put", chain.puts)):
        t = t[t["contractSymbol"].str[:-15] == root]
        book.update({(float(K), kind): (b, a) for K, b, a in zip(t["strike"], t["bid"], t["ask"])})
    return [(K, *book[K, kind], kind) for K, _, kind in d["points"]]

def check_all(snap, data):
    """Renvoie (violations, nombre de points testés, courbes de variance totale)."""
    found, tested, curves = [], Counter(), []
    for d in data:
        rows = kept_rows(snap, d)
        found += [(d["expiry"], *v) for v in arbitrage.check_strikes(rows, d["F"], d["r"], d["T"])]
        tested["vertical"] += 2 * (len(rows) - 1)
        tested["butterfly"] += len(rows) - 2
        curves.append(arbitrage.total_variance(rows, d["S"], d["F"], d["r"], d["q"], d["T"]))
    for a, b, near, far in zip(data, data[1:], curves, curves[1:]):
        violations, n = arbitrage.check_calendar(near, far)
        found += [(f"{a['expiry']} / {b['expiry']}", *v) for v in violations]
        tested["calendaire"] += n
    return found, tested, curves

def plot_total_variance(data, curves, path):
    ramp = ("#84b9f3", "#519ced", "#257de0", "#1b64be", "#0f4a96", "#0e3d7e")
    fig, ax = plt.subplots(figsize=(10, 5.8), layout="constrained")
    for i, (d, c) in enumerate(zip(data, curves)):
        x, w = c["mid"]
        view = (x >= 0.7) & (x <= 1.2)
        ax.plot(x[view], w[view], color=ramp[min(i, 5)], lw=2, label=f"{d['T'] * 12:.1f} mois")
    ax.set_title("S&P 500 : variance totale par maturité\n", loc="left", color=INK, fontsize=14, fontweight="bold")
    ax.text(0, 1.025, f"Yahoo, {data[0]['asof']:%d/%m/%Y %H:%M %Z}. Des courbes qui se croisent signalent un "
            "arbitrage calendaire", transform=ax.transAxes, color=MUTED)
    ax.set_xlabel("Strike / forward (K/F)", color=MUTED)
    ax.set_ylabel("Variance totale σ²T", color=MUTED)
    ax.grid(axis="y", color="#e7e7e7", lw=0.8)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color("#c2c2c2")
    ax.tick_params(colors=MUTED, length=0)
    ax.legend(title="Maturité", frameon=False, labelcolor=INK, loc="upper right")
    fig.savefig(path, dpi=150)
    plt.close(fig)

def write_csv(path, header, rows):
    with open(path, "x", newline="", encoding="utf-8-sig") as f:
        out = csv.writer(f, delimiter=";")
        out.writerow(header)
        out.writerows(rows)

def main(source=None):
    if source is None:
        import yfinance as yf
        from yahoo_options import risk_free_rate
        tk = yf.Ticker(TICKER)
        expiries = nearest_expiries(tk.options, SURFACE_MONTHS, datetime.now(timezone.utc).date())
        source = save(tk, TICKER, expiries, risk_free_rate(), ROOT / "data")
        print("Cotations brutes sauvegardées :", source)
    source = Path(source)
    snap = Snapshot(source)
    data = [load(snap, e, snap.meta["r_tbill"]) for e in snap.options]
    first = data[0]
    print(f"{snap.meta['ticker']} : S = {first['S']:.2f} au {first['asof']:%d/%m/%Y %H:%M %Z}, "
          f"cotations téléchargées à {snap.meta['fetched_at']}\n")
    for d in data:
        print(f"{d['expiry']}  T = {d['T']:.4f}  r = {d['r']:.2%} ±{d['se_r']:.2%}  q = {d['q']:.2%} ±{d['se_q']:.2%}"
              f"  F = {d['F']:.2f}  vol ATM = {d['atm']:.2%}" + (f"  <-- {d['alert']}" if d["alert"] else ""))
    why = sum((d["why"] for d in data), Counter())
    print(f"\nCotations reçues {sum(d['total'] for d in data)}, gardées {sum(len(d['points']) for d in data)} ; filtrées : "
          + ", ".join(f"{k} {why[k]}" for k in REASONS))

    found, tested, curves = check_all(snap, data)
    print("\nContrôle d'arbitrage (violations / tests)")
    for test in ("vertical", "butterfly", "calendaire"):
        n = Counter(v[2] for v in found if v[1] == test)
        print(f"  {test:<11} milieu {n['milieu']} / {tested[test]}   exécutable {n['exécutable']} / {tested[test]}")
    sizes = [v[4] for v in found if v[1] == "butterfly" and v[2] == "milieu"]
    if sizes:
        half = median((a - b) / 2 for d in data for _, b, a, _ in kept_rows(snap, d))
        print(f"  butterfly au milieu : médiane {median(sizes):.3f} pt, max {max(sizes):.3f} pt "
              f"(demi-fourchette médiane {half:.3f} pt)")

    out = ROOT / "outputs" / f"{source.name}_{datetime.now():%Y%m%d_%H%M%S}"
    out.mkdir(parents=True)
    cols = ("expiry", "root", "T", "S", "r", "se_r", "q", "se_q", "F", "n", "rejected", "rmse", "atm", "alert")
    write_csv(out / "parametres.csv", cols, [[d[c] for c in cols] for d in data])
    write_csv(out / "vols.csv", ("expiry", "K", "type", "K/F", "vol"),
              [(d["expiry"], K, kind, K / d["F"], iv) for d in data for K, iv, kind in d["points"]])
    write_csv(out / "arbitrage.csv", ("maturité", "test", "niveau", "K (ou K/F si calendaire)",
                                      "montant (points, ou variance si calendaire)"), found)
    wanted = nearest_expiries(snap.options, SMILE_MONTHS, datetime.fromisoformat(snap.meta["fetched_at"]).date())
    plot_smiles([d for d in data if d["expiry"] in wanted], out / "smile.png")
    plot_vol_surface(data, out / "surface.png")
    plot_total_variance(data, curves, out / "variance_totale.png")
    print("\nRésultats :", out)
    return data, found

if __name__ == "__main__":
    main(*sys.argv[1:2])
