"""Carga de los insumos de Home Credit para el modelo #2 (solo lectura, rutas relativas).

Lee, sin modificarlos:
- vencer_xgb/cache/y.npy y particiones.npz (80 % / 20 %, semilla 2026);
- vencer_xgb/resultados/pred_<m>.npz de los 24 miembros (márgenes OOF de las repeticiones 0 y 1 y de prueba);
- vencer_xgb/resultados/superlearner_bstacking.json (lista de miembros);
- vencer_xgb/derivados_bstacking/cache_laterales.npy (9 variables laterales; el #2 no las usa).
Los pliegues 5×2 son los de vencer_xgb/comun.pliegues (StratifiedKFold(5, shuffle=True, random_state=rep)),
reproducidos aquí con el mismo código para no importar el módulo que intenta abrir X.npy.
"""
import json
import os

import numpy as np
from sklearn.model_selection import StratifiedKFold

AQUI = os.path.dirname(os.path.abspath(__file__))
M2 = os.path.dirname(AQUI)                      # vencer_xgb/modelo2
VX = os.path.dirname(M2)                        # vencer_xgb
RES = os.path.join(VX, "resultados")
CACHE = os.path.join(VX, "cache")
DB = os.path.join(VX, "derivados_bstacking")
RES_M2 = os.path.join(M2, "resultados")
FIG_M2 = os.path.join(M2, "figuras")
os.makedirs(RES_M2, exist_ok=True)
os.makedirs(FIG_M2, exist_ok=True)


def miembros():
    with open(os.path.join(RES, "superlearner_bstacking.json"), encoding="utf-8") as f:
        return json.load(f)["miembros"]


def particiones():
    d = np.load(os.path.join(CACHE, "particiones.npz"))
    return {k: d[k] for k in d.files}


def pliegues(y_tr, repeticion):
    """Idéntico a vencer_xgb/comun.pliegues."""
    skf = StratifiedKFold(5, shuffle=True, random_state=repeticion)
    return list(skf.split(np.zeros(len(y_tr)), y_tr))


def cargar_pred(nombre, carpeta=RES):
    return dict(np.load(os.path.join(carpeta, f"pred_{nombre}.npz")))


def datos():
    """ytr, yte, oof = [OOF rep0 (n,24), OOF rep1 (n,24)], T = márgenes de prueba (n_te,24), S laterales."""
    y = np.load(os.path.join(CACHE, "y.npy"))
    P = particiones()
    D = [np.load(os.path.join(RES, f"pred_{m}.npz")) for m in miembros()]
    oof = [np.column_stack([d[f"oof{r}"] for d in D]) for r in (0, 1)]
    T = np.column_stack([d["test"] for d in D])
    S = np.load(os.path.join(DB, "cache_laterales.npy"))
    return dict(ytr=y[P["tr"]], yte=y[P["te"]], oof=oof, T=T, Str=S[P["tr"]], Ste=S[P["te"]], P=P,
                nombres=miembros())


def estandarizar(M, ref):
    """Idéntica a superlearner.estandarizar: media y desviación de la referencia (OOF de la repetición)."""
    return (M - ref.mean(0)) / ref.std(0)
