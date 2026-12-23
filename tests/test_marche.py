"""Régression de parité, contrôle d'arbitrage et sauvegarde, sur un marché synthétique (sans internet)."""
from datetime import datetime
from math import exp, log
from types import SimpleNamespace
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import pytest

import arbitrage
from bsm_pricer import price
from snapshot import Snapshot, save
from spx_vol_regression import fit_parity, load

S, R, Q = 7000.0, 0.045, 0.012
STRIKES = np.arange(5000, 8800, 25.0)

def vol(K, F):
    return 0.18 - 0.25 * log(K / F)

@pytest.mark.parametrize("T, r, q", [(0.085, 0.045, 0.012), (1, 0.03, -0.005)])
def test_regression_exacte_puis_robuste(T, r, q):
    y = np.array([price(S, K, T, r, 0.17, "call", q) - price(S, K, T, r, 0.17, "put", q) for K in STRIKES])
    fit = fit_parity(STRIKES, y, np.ones(len(y)), S, T)
    assert (fit["r"], fit["q"]) == pytest.approx((r, q), abs=1e-8)
    assert fit["F"] == pytest.approx(S * exp((r - q) * T), abs=1e-5)
    noisy = y + np.random.default_rng(0).normal(0, 0.4, len(y))
    noisy[13] += 319
    noisy[60] -= 50
    fit = fit_parity(STRIKES, noisy, np.ones(len(y)), S, T)
    assert fit["rejected"] >= 2
    assert abs(fit["r"] - r) < 4 * fit["se_r"] and abs(fit["q"] - q) < 4 * fit["se_q"]

def otm_rows(T, half=0.2, sigma=vol):
    F, rows = S * exp((R - Q) * T), []
    for K in STRIKES:
        kind = "put" if K < F else "call"
        p = price(S, K, T, R, sigma(K, F), kind, Q)
        if p > 2 * half:
            rows.append((K, p - half, p + half, kind))
    return rows, F

def test_surface_saine_sans_violation():
    curves = []
    for T in (0.25, 1):
        rows, F = otm_rows(T)
        assert arbitrage.check_strikes(rows, F, R, T) == []
        curves.append(arbitrage.total_variance(rows, S, F, R, Q, T))
    assert arbitrage.check_calendar(*curves)[0] == []

def levels(found, test):
    return {level for t, level, *_ in found if t == test}

@pytest.mark.parametrize("shift, expected", [(0.15, {"milieu"}), (20, {"milieu", "exécutable"})])
def test_butterfly_detecte(shift, expected):
    """Un petit décalage reste dans la fourchette (non exécutable), un grand non."""
    rows, F = otm_rows(0.25)
    K, bid, ask, kind = rows[40]
    rows[40] = (K, bid + shift, ask + shift, kind)
    assert levels(arbitrage.check_strikes(rows, F, R, 0.25), "butterfly") == expected

def test_vertical_detecte():
    rows, F = otm_rows(0.25)
    rows[-1] = (rows[-1][0], 100, 101, "call")
    assert levels(arbitrage.check_strikes(rows, F, R, 0.25), "vertical") == {"milieu", "exécutable"}

def test_calendaire_detecte():
    near, far = (arbitrage.total_variance(*(lambda rows, F: (rows, S, F, R, Q, T))(*otm_rows(T, sigma=lambda K, F: s)))
                 for T, s in ((0.5, 0.30), (1, 0.15)))
    assert levels(arbitrage.check_calendar(near, far)[0], "calendaire") == {"milieu", "exécutable"}

def fake_ticker():
    """Une échéance SPXW dont r, q et le smile sont connus, avec un bid nul et une fourchette large."""
    tz, expiry = ZoneInfo("America/New_York"), "2027-06-17"
    asof = datetime(2026, 12, 22, 16, 0, tzinfo=tz)
    T = (datetime(2027, 6, 17, 16, 0, tzinfo=tz).timestamp() - asof.timestamp()) / (365 * 24 * 3600)
    F, tables = S * exp((R - Q) * T), {}
    for kind in ("call", "put"):
        p = np.array([price(S, K, T, R, vol(K, F), kind, Q) for K in STRIKES])
        t = pd.DataFrame(dict(contractSymbol=[f"SPXW270617{kind[0].upper()}{int(K * 1000):08d}" for K in STRIKES],
                              strike=STRIKES, bid=p * 0.99, ask=p * 1.01))
        if kind == "put":
            t.loc[0, "bid"] = 0
            t.loc[1, "ask"] = t.loc[1, "bid"] * 2
        tables[kind] = t
    info = dict(regularMarketPrice=S, regularMarketTime=int(asof.timestamp()),
                exchangeTimezoneName="America/New_York", marketState="CLOSED")
    chain = SimpleNamespace(calls=tables["call"], puts=tables["put"], underlying=info)
    return SimpleNamespace(options=(expiry,), option_chain=lambda e: chain), expiry

def test_sauvegarde_puis_analyse_identique(tmp_path):
    tk, expiry = fake_ticker()
    live = load(tk, expiry, 0.042)
    replay = load(Snapshot(save(tk, "^SPX", [expiry], 0.042, tmp_path)), expiry, 0.042)
    assert replay == live
    assert (live["r"], live["q"]) == pytest.approx((R, Q), abs=1e-6)
    assert live["why"]["bid nul ou absent"] == 1 and live["why"]["écart bid-ask > 25 %"] == 1
    for K, iv, _ in live["points"]:
        assert iv == pytest.approx(vol(K, live["F"]), abs=1e-5)
