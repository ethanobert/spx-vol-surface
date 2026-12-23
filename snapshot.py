"""Sauvegarde et relecture des chaînes d'options brutes, pour rejouer une analyse hors ligne.

Un dossier par téléchargement : chain.csv (toutes les cotations, avant tout filtre) et meta.json
(indice, heure, taux, version de yfinance).
"""
import json
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import pandas as pd

INFO = ("regularMarketPrice", "regularMarketTime", "exchangeTimezoneName", "marketState")

def save(tk, name, expiries, r_tbill, folder):
    """Télécharge les échéances demandées et les écrit telles quelles. Renvoie le dossier créé."""
    import yfinance
    fetched = datetime.now(timezone.utc)
    tables, infos = [], {}
    for expiry in expiries:
        chain = tk.option_chain(expiry)
        infos[expiry] = {k: chain.underlying.get(k) for k in INFO}
        tables += [chain.calls.assign(expiry=expiry, kind="call"), chain.puts.assign(expiry=expiry, kind="put")]
    path = Path(folder) / f"{''.join(c for c in name if c.isalnum())}_{fetched:%Y%m%dT%H%M%SZ}"
    path.mkdir(parents=True)                   # échoue si le dossier existe : rien n'est écrasé
    pd.concat(tables).to_csv(path / "chain.csv", index=False)
    meta = dict(ticker=name, fetched_at=fetched.isoformat(timespec="seconds"), r_tbill=r_tbill,
                yfinance=yfinance.__version__, underlying=infos)
    (path / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return path

class Snapshot:
    """Même interface que yfinance.Ticker (options, option_chain), mais lue sur disque."""

    def __init__(self, path):
        path = Path(path)
        self.meta = json.loads((path / "meta.json").read_text(encoding="utf-8"))
        self._table = pd.read_csv(path / "chain.csv", float_precision="round_trip")   # relecture exacte
        self.options = tuple(self.meta["underlying"])

    def option_chain(self, expiry):
        t = self._table[self._table["expiry"] == expiry]
        return SimpleNamespace(calls=t[t["kind"] == "call"], puts=t[t["kind"] == "put"],
                               underlying=self.meta["underlying"][expiry])
