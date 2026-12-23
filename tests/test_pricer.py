from itertools import product

import pytest

from bsm_pricer import greeks, implied_vol, parity_gap, price

CASE = dict(S=100, K=95, T=0.75, r=0.05, sigma=0.25, q=0.02)

def test_valeurs_de_reference():
    assert price(100, 100, 1, 0, 0.20) == pytest.approx(7.9656, abs=1e-4)
    assert greeks(100, 100, 1, 0, 0.20)["delta"] == pytest.approx(0.5398, abs=1e-4)

def test_parite_call_put():
    assert abs(parity_gap(**CASE)) < 1e-12

@pytest.mark.parametrize("kind", ["call", "put"])
def test_grecs_contre_differences_finies(kind):
    def p(**bump):
        return price(**{**CASE, **{k: CASE[k] + v for k, v in bump.items()}}, kind=kind)
    h, g = 1e-4, greeks(**CASE, kind=kind)
    for name, var, scale in (("delta", "S", 1), ("vega", "sigma", 1), ("rho", "r", 1), ("theta", "T", -1 / 365)):
        assert g[name] == pytest.approx(scale * (p(**{var: h}) - p(**{var: -h})) / (2 * h), abs=1e-5)
    assert g["gamma"] == pytest.approx((p(S=0.01) - 2 * p() + p(S=-0.01)) / 0.01**2, abs=1e-6)

def test_limites_sans_alea():
    assert price(110, 100, 0, 0.05, 0.2, "call") == 10
    assert price(110, 100, 0, 0.05, 0.2, "put") == 0
    assert price(100, 95, 0.75, 0.05, 0) == pytest.approx(price(100, 95, 0.75, 0.05, 1e-4), abs=1e-9)

def test_entrees_invalides():
    with pytest.raises(ValueError):
        price(100, 95, 1, 0, 0.2, "Call")
    with pytest.raises(ValueError):
        greeks(100, 95, 0, 0, 0.2)

def test_vol_implicite_aller_retour():
    solved = 0
    for K, T, r, q, s, kind in product((50, 80, 100, 130, 200), (0.02, 0.25, 1, 5), (-0.01, 0.05), (0, 0.03),
                                       (0.03, 0.1, 0.2, 0.5, 1, 2.5), ("call", "put")):
        vega = greeks(100, K, T, r, s, kind, q)["vega"]
        if vega > 1e-3:                        # en dessous, le prix ne contient plus la vol
            assert implied_vol(price(100, K, T, r, s, kind, q), 100, K, T, r, kind, q) == pytest.approx(s, abs=1e-8)
            solved += 1
    assert solved > 500

@pytest.mark.parametrize("p, S", [(101, 100), (1, 120), (20, 120), (float("nan"), 100)])
def test_vol_implicite_refuse_les_prix_impossibles(p, S):
    with pytest.raises(ValueError):
        implied_vol(p, S, 100, 1, 0)
