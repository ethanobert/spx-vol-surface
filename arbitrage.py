"""Contrôle d'arbitrage statique sur les cotations OTM conservées.

Trois conditions :
  - spread vertical : le call baisse avec K, le put monte avec K ;
  - butterfly : le prix du call est convexe en K (densité risque-neutre >= 0) ;
  - calendaire : la variance totale w = sigma^2 T ne baisse pas avec T, à K/F constant.

Deux niveaux :
  - "milieu" : violation sur les milieux bid-ask, souvent du bruit de cotation ;
  - "exécutable" : violation qui subsiste en achetant à l'ask et en vendant au bid.

Les puts OTM sont convertis en calls par parité, avec le F et le r de la régression. Dans un
butterfly le terme de parité, linéaire en K, s'annule : la conversion n'y introduit pas d'erreur.
"""
from math import exp

import numpy as np

from bsm_pricer import implied_vol

TOL = 1e-6

def _hull(x, y):
    """Enveloppe convexe inférieure des points (x, y), évaluée en x."""
    h = []
    for p in zip(x, y):
        while len(h) >= 2 and (h[-1][1] - h[-2][1]) * (p[0] - h[-2][0]) >= (p[1] - h[-2][1]) * (h[-1][0] - h[-2][0]):
            h.pop()
        h.append(p)
    return np.interp(x, *zip(*h))

def check_strikes(rows, F, r, T):
    """rows : [(K, bid, ask, kind)] OTM d'une maturité. Renvoie [(test, niveau, K, montant)]."""
    rows = sorted(rows)
    K, bid, ask = (np.array([row[i] for row in rows], float) for i in range(3))
    is_put = np.array([row[3] == "put" for row in rows])
    disc = exp(-r * T)
    forward = disc * (F - K)                              # C - P
    out = []
    for level, lo, hi in (("milieu", (bid + ask) / 2, (bid + ask) / 2), ("exécutable", bid, ask)):
        c_lo, c_hi = lo + is_put * forward, hi + is_put * forward       # tout en calls
        p_lo, p_hi = c_lo - forward, c_hi - forward                     # tout en puts
        # call plus cher à un strike plus haut / put plus cher à un strike plus bas
        call_gain = c_lo[1:] - np.minimum.accumulate(c_hi)[:-1]
        put_gain = p_lo[:-1] - np.minimum.accumulate(p_hi[::-1])[::-1][1:]
        out += [("vertical", level, k, g) for k, g in zip(K[1:], call_gain) if g > TOL]
        out += [("vertical", level, k, g) for k, g in zip(K[:-1], put_gain) if g > TOL]
        gain = c_lo - _hull(K, c_hi)                      # bid au-dessus de la corde des ask voisins
        out += [("butterfly", level, k, g) for k, g in zip(K, gain) if g > TOL]
    return [(t, level, float(k), float(g)) for t, level, k, g in out]

def total_variance(rows, S, F, r, q, T):
    """{côté: (K/F, w)} pour les vols implicites au bid, au milieu et à l'ask."""
    curves = {}
    for side, value in (("bid", lambda b, a: b), ("mid", lambda b, a: (b + a) / 2), ("ask", lambda b, a: a)):
        x, w = [], []
        for K, b, a, kind in sorted(rows):
            try:
                w.append(implied_vol(value(b, a), S, K, T, r, kind, q)**2 * T)
                x.append(K / F)
            except ValueError:
                continue
        curves[side] = np.array(x), np.array(w)
    return curves

def check_calendar(near, far, step=0.005):
    """Compare deux maturités consécutives sur une grille K/F commune (w interpolée linéairement)."""
    lo = max(c[0].min() for d in (near, far) for c in d.values())
    hi = min(c[0].max() for d in (near, far) for c in d.values())
    grid = np.arange(np.ceil(lo / step), np.floor(hi / step) + 1) * step
    out = []
    for level, a, b in (("milieu", "mid", "mid"), ("exécutable", "bid", "ask")):
        gap = np.interp(grid, *near[a]) - np.interp(grid, *far[b])
        out += [("calendaire", level, float(x), float(g)) for x, g in zip(grid, gap) if g > TOL]
    return out, len(grid)
