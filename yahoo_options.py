"""Smile et surface de vol à partir des chaînes d'options Yahoo Finance (via yfinance).

Usage : python yahoo_options.py SPY
"""
import sys
from datetime import datetime, timedelta, timezone
from math import exp, log
from pathlib import Path
from statistics import median
from zoneinfo import ZoneInfo

import yfinance as yf

from bsm_pricer import plot_smile, plot_surface

YEAR = 365 * 24 * 3600

def risk_free_rate():
    """T-bill US 13 semaines (^IRX), en taux continu approché. Convient aux sous-jacents en USD."""
    return log(1 + float(yf.Ticker("^IRX").history(period="10d")["Close"].dropna().iloc[-1]) / 100)

def _mids(table, max_spread):
    """{strike: milieu bid/ask}, sans les cotations absentes ou à fourchette trop large."""
    mids = {}
    for K, bid, ask in zip(table["strike"], table["bid"], table["ask"]):
        mid = (bid + ask) / 2
        if bid > 0 and ask >= bid and mid >= 0.05 and (ask - bid) / mid <= max_spread:
            mids[float(K)] = float(mid)
    return mids

def implied_dividend(calls, puts, S, T, r):
    """q déduit de la parité C - P = S e^{-qT} - K e^{-rT} (médiane des 5 strikes les plus ATM)."""
    common = sorted(set(calls) & set(puts), key=lambda K: abs(K - S))[:5]
    if not common or abs(common[0] / S - 1) > 0.05:
        return None
    return -log(median(calls[K] - puts[K] + K * exp(-r * T) for K in common) / S) / T

def _thin(quotes, size):
    """Garde au plus `size` cotations, régulièrement réparties en strike."""
    if len(quotes) <= size:
        return quotes
    lo, hi = quotes[0][0], quotes[-1][0]
    grid = [lo + i * (hi - lo) / (size - 1) for i in range(size)]
    return sorted({min(quotes, key=lambda x: abs(x[0] - g)) for g in grid})

def fetch(ticker, months=(1, 3, 6, 12, 24), r=None, moneyness=(0.75, 1.25), max_spread=0.25, max_strikes=25):
    """Renvoie dict(S, r, q={T: q}, quotes={T: [(K, prix, kind)]}, expiries={T: date}, asof).

    Prend l'échéance la plus proche de chaque durée de `months`, et uniquement les options OTM.
    """
    tk = yf.Ticker(ticker)
    if not tk.options:
        raise ValueError(f"aucune option trouvée sur Yahoo pour {ticker!r}")
    r = risk_free_rate() if r is None else r
    today = datetime.now(timezone.utc).date()
    days = {e: (datetime.fromisoformat(e).date() - today).days for e in tk.options}
    days = {e: d for e, d in days.items() if d >= 7}
    if not days:
        raise ValueError("aucune échéance à plus de 7 jours")
    chosen = sorted({min(days, key=lambda e: abs(days[e] - m * 365 / 12)) for m in months})

    out = dict(r=r, q={}, quotes={}, expiries={})
    for expiry in chosen:
        chain = tk.option_chain(expiry)
        info = chain.underlying
        S, tz = float(info["regularMarketPrice"]), ZoneInfo(info["exchangeTimezoneName"])
        asof = datetime.fromtimestamp(info["regularMarketTime"], tz)
        close = datetime.fromisoformat(expiry).replace(tzinfo=tz) + timedelta(hours=16)
        T = (close.timestamp() - asof.timestamp()) / YEAR
        out.setdefault("S", S)                 # même spot de référence pour toutes les maturités
        out.setdefault("asof", asof)
        calls, puts = _mids(chain.calls, max_spread), _mids(chain.puts, max_spread)
        q = implied_dividend(calls, puts, S, T, r)
        if q is None:
            print(f"Echéance {expiry} ignorée : pas de cotations bid/ask exploitables près de la monnaie")
            continue
        # q est recalé pour que S0 e^{-qT} donne le même forward si le spot a bougé entre deux appels
        q += log(out["S"] / S) / T
        F = out["S"] * exp((r - q) * T)
        quotes = [(K, p, "put") for K, p in puts.items() if moneyness[0] * F <= K < F]
        quotes += [(K, p, "call") for K, p in calls.items() if F <= K <= moneyness[1] * F]
        if len(quotes) >= 3:
            out["q"][T], out["expiries"][T] = q, expiry
            out["quotes"][T] = _thin(sorted(quotes), max_strikes)
        else:
            print(f"Echéance {expiry} ignorée : moins de 3 cotations exploitables")
    if not out["quotes"]:
        raise ValueError("aucune cotation exploitable (marché fermé sans bid/ask, ou titre peu liquide)")
    return out

if __name__ == "__main__":
    ticker = sys.argv[1].upper() if len(sys.argv) > 1 else "SPY"
    d = fetch(ticker)
    print(f"{ticker} : S = {d['S']:.2f}, r = {d['r']:.2%}, cotations du {d['asof']:%d/%m/%Y %H:%M %Z}")
    for T, quotes in d["quotes"].items():
        print(f"  {d['expiries'][T]}  T = {T:.3f}  q implicite = {d['q'][T]:.2%}  {len(quotes)} strikes")

    stem = "".join(c for c in ticker if c.isalnum())
    folder, stamp = Path(__file__).parent, f"{d['asof']:%d/%m/%Y}"
    T = min(d["quotes"], key=lambda t: abs(t - 0.25))
    path = folder / f"smile_{stem}.png"
    plot_smile(d["quotes"][T], d["S"], T, d["r"], d["q"][T],
               title=f"{ticker}, échéance {d['expiries'][T]} (Yahoo, {stamp})", path=path)
    print("Smile enregistré :", path)
    if len(d["quotes"]) >= 2:
        path = folder / f"surface_{stem}.png"
        plot_surface(d["quotes"], d["S"], d["r"], d["q"],
                     title=f"{ticker} : surface de volatilité implicite (Yahoo, {stamp})", path=path)
        print("Surface enregistrée :", path)
