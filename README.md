# Surface de volatilité implicite du S&P 500

Des cotations d'options `^SPX` à une surface de vol contrôlée : pricer Black-Scholes, taux, dividende et
forward déduits des options, vols implicites, puis recherche d'arbitrages statiques.

La démarche complète, étape par étape, est dans le notebook
[pricing_et_surface.ipynb](notebooks/pricing_et_surface.ipynb), lisible directement avec ses résultats.

## Résultats

Indice à 7 318,07 le 22/12/2026 à 16:20 (New York), cotations téléchargées le 23/12/2026 à 13:17 UTC.
Sur 3 542 cotations reçues, 1 443 sont conservées.

![Smile de volatilité implicite pour trois maturités](images/smile.png)

La volatilité est bien plus élevée pour les puts très OTM : c'est le skew typique des indices actions. Il
s'aplatit quand la maturité augmente.

![Surface de volatilité implicite](images/surface.png)

| Échéance | r | q | Forward | Vol ATM |
|---|---|---|---|---|
| 22/01/2027 | 4,99 % | −1,36 % (!) | 7 357,64 | 13,4 % |
| 19/02/2027 | 4,60 % | −0,55 % (!) | 7 378,91 | 14,3 % |
| 19/03/2027 | 4,69 % | 0,10 % | 7 398,30 | 15,0 % |
| 17/06/2027 | 4,90 % | 0,54 % | 7 474,43 | 16,4 % |
| 17/09/2027 | 5,03 % | 0,68 % | 7 556,16 | 17,2 % |
| 17/12/2027 | 5,12 % | 0,79 % | 7 636,73 | 17,7 % |

(!) q négatif : ce n'est pas un vrai dividende, voir les limites.

**Contrôle d'arbitrage**

| Test | Violations au milieu | Violations exécutables |
|---|---|---|
| Vertical (prix monotone en K) | 0 / 2 874 | 0 |
| Butterfly (prix convexe en K) | 577 / 1 431 | 0 |
| Calendaire (σ²T croissante à K/F constant) | 0 / 804 | 0 |

« Exécutable » signifie acheter à l'ask et vendre au bid. Les violations butterfly au milieu ont une médiane de
0,05 point, pour une demi-fourchette médiane de 0,40 point : c'est du bruit de cotation.

## Méthode

1. **Données** : options OTM, milieu bid-ask. Sont écartés les bids nuls, les fourchettes de plus de 25 %
   et le mélange SPX (règlement à l'ouverture) / SPXW (à la clôture).
2. **r, q, F** : régression robuste de C − P = S·e^(−qT) − K·e^(−rT) sur K, pour chaque maturité.
3. **Vol implicite** : Newton, avec repli sur la dichotomie.
4. **Arbitrage** : tests vertical, butterfly et calendaire, au milieu puis aux prix exécutables.

## Limites

- **Données différées** : elles viennent de Yahoo Finance via `yfinance`, une source non officielle, sans heure
  précise pour les bid et ask.
- **Indice parfois périmé** : il peut être figé à la clôture alors que les options sont cotées ensuite. Cela fausse
  q, surtout à court terme, mais pas les vols, qui ne dépendent que du forward.
- **Pas de lissage** : la surface relie linéairement les points cotés. Les milieux bruts ne donnent pas une densité
  de probabilité positive partout ; il faudrait un ajustement de type SVI.
- Le test calendaire interpole σ²T en K/F et ne compare que des maturités consécutives.
- Les tests d'arbitrage ignorent les frais et la profondeur du carnet.

## Lancer

```
python -m pip install -r requirements.txt
python -m pytest        # 19 tests, sans internet
python run.py           # télécharge les cotations du moment, les sauvegarde dans data/ et les analyse
```

Les cotations brutes ne sont pas publiées : `data/` et `outputs/` sont exclus du dépôt. `run.py` crée une nouvelle
sauvegarde, donc les chiffres diffèrent de ceux présentés ici. Pour la rejouer sans internet :
`python run.py data/<nom de la sauvegarde>`.

Pour réexécuter le notebook, après `run.py` (cela remplace aussi les images) :

```
python -m nbconvert --to notebook --execute --inplace notebooks/pricing_et_surface.ipynb
```

## Fichiers

| Fichier | Rôle |
|---|---|
| `notebooks/pricing_et_surface.ipynb` | la démarche expliquée, avec les résultats |
| `run.py` | point d'entrée |
| `bsm_pricer.py` | prix, Grecs, vol implicite |
| `spx_vol_regression.py` | régression de r, q, F, filtres et graphiques |
| `arbitrage.py` | contrôles d'arbitrage |
| `snapshot.py` | sauvegarde et relecture des cotations brutes |
| `spx_vol.py`, `yahoo_options.py` | première version (q à la monnaie), dont des fonctions sont réutilisées |
| `tests/` | tests du pricer et de la chaîne de traitement |
