"""Pruebas estadísticas del #2 (protocolo.md §5). Reutiliza sin cambios:
- vencer_xgb/pruebas.py: delong (Sun y Xu), nadeau_bengio, holm (las mismas del protocolo de vencer_xgb);
- comun_elar/estadistica_elar.py (copia de ELAR-R): friedman, diferencia_critica, diagrama_cd, delta_cliff, d_cohen_pareado;
- bca_dif_auc: copia de derivados_bstacking/arnes.py::bca_dif_auc (jackknife exacto, 2000 réplicas).
"""
import os
import sys

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

AQUI = os.path.dirname(os.path.abspath(__file__))
M2 = os.path.dirname(AQUI)
VX = os.path.dirname(M2)
sys.dont_write_bytecode = True
sys.path.insert(0, VX)
sys.path.insert(0, os.path.join(M2, "comun_elar"))
from pruebas import delong, nadeau_bengio, holm  # noqa: E402,F401  (vencer_xgb/pruebas.py, sin cambios)
import estadistica_elar as ee                       # noqa: E402

H0 = {"delong_oof": "AUC_#2 = AUC_ref sobre las mismas filas OOF (rep. 0)",
      "delong_test": "AUC_#2 = AUC_ref sobre el mismo conjunto de prueba (20 %)",
      "nadeau_bengio": "E[ΔAUC por pliegue] = 0 (varianza corregida de Nadeau–Bengio)",
      "wilcoxon": "ΔAUC por pliegue simétrica alrededor de 0"}
NOMBRE_PRUEBA = {"delong_oof": "DeLong (OOF, rep. 0)", "delong_test": "DeLong (prueba 20 %)",
                 "nadeau_bengio": "t corregida de Nadeau–Bengio", "wilcoxon": "Wilcoxon pareado",
                 "delong_rep": "DeLong por repetición"}


# ----------------------------------------------------------------------------- copia de arnes.py
def _auc_y_jack(y, s):
    """COPIA de derivados_bstacking/arnes.py::_auc_y_jack (AUC y jackknife exacto por valores de colocación)."""
    pos, neg = y == 1, y == 0
    m, n = pos.sum(), neg.sum()
    r = stats.rankdata(s)
    rp = r[pos]
    auc = (rp.sum() - m * (m + 1) / 2) / (m * n)
    v10 = (rp - stats.rankdata(s[pos])) / n
    rneg = r[neg]
    u01 = 1 - (rneg - stats.rankdata(s[neg])) / m
    jack = np.empty(len(y))
    jack[pos] = (m * auc - v10) / (m - 1)
    jack[neg] = (n * auc - u01) / (n - 1)
    return auc, jack


def bca_dif_auc(y, a, b, B=2000, semilla=0, alfa=0.05):
    """COPIA de derivados_bstacking/arnes.py::bca_dif_auc: IC BCa (Efron 1987) de AUC(a) − AUC(b)."""
    rng = np.random.default_rng(semilla)
    aa, ja = _auc_y_jack(y, a)
    ab, jb = _auc_y_jack(y, b)
    theta = aa - ab
    n = len(y)
    boot = np.empty(B)
    for i in range(B):
        j = rng.integers(0, n, n)
        boot[i] = roc_auc_score(y[j], a[j]) - roc_auc_score(y[j], b[j])
    z0 = stats.norm.ppf(np.clip((boot < theta).mean(), 1e-6, 1 - 1e-6))
    jd = ja - jb
    dm = jd.mean() - jd
    acc = (dm ** 3).sum() / (6 * ((dm ** 2).sum()) ** 1.5)
    zs = stats.norm.ppf([alfa / 2, 1 - alfa / 2])
    q = stats.norm.cdf(z0 + (z0 + zs) / (1 - acc * (z0 + zs)))
    lo, hi = np.quantile(boot, q)
    return float(theta), float(lo), float(hi)


# ----------------------------------------------------------------------------- utilidades
def recall_top(y, s, frac=0.10):
    """Fracción de los impagos que quedan en el decil de mayor riesgo."""
    k = int(np.ceil(frac * len(y)))
    top = np.argsort(-s, kind="mergesort")[:k]
    return float(y[top].sum() / max(y.sum(), 1))


def cliff(a, b):
    return ee.delta_cliff(a, b)[0]


def cohen(dif):
    return ee.d_cohen_pareado(dif)[0]


def subbloques(ytr, pliegues, n_sub=5):
    """50 sub-bloques (5 por pliegue × 10 pliegues): índices de filas dentro del entrenamiento del 80 %."""
    out = []
    for j, (_, b) in enumerate(pliegues):
        skf = StratifiedKFold(n_sub, shuffle=True, random_state=100 + j)
        for _, s in skf.split(np.zeros(len(b)), ytr[b]):
            out.append((j, b[s]))
    return out


def friedman_nemenyi(matriz, alfa=0.05):
    """Friedman + Iman–Davenport (ee.friedman) y CD de Nemenyi (ee.diferencia_critica). matriz: bloques × modelos."""
    f = ee.friedman(matriz)
    cd = ee.diferencia_critica(matriz.shape[1], matriz.shape[0], alfa)
    return f, cd


def comparar_hc(y_tr, y_te, A, B, ratio=0.25):
    """Las 4 pruebas de HC entre dos modelos con formato pred_*.npz (oof0, test, auc_pliegues)."""
    d_oof, z_oof, p_oof = delong(y_tr, A["oof0"], B["oof0"])
    d_te, z_te, p_te = delong(y_te, A["test"], B["test"])
    dif = np.asarray(A["auc_pliegues"]) - np.asarray(B["auc_pliegues"])
    t_nb, p_nb = nadeau_bengio(dif, ratio)
    w = stats.wilcoxon(dif)
    bca = bca_dif_auc(y_te, A["test"], B["test"])
    sh = stats.shapiro(dif)
    return dict(dif_media=float(dif.mean()), dif_oof=float(d_oof), dif_test=float(d_te), pliegues_ganados=int((dif > 0).sum()),
                pruebas=dict(delong_oof=dict(est=float(z_oof), p=float(p_oof), signo=float(np.sign(d_oof))),
                             delong_test=dict(est=float(z_te), p=float(p_te), signo=float(np.sign(d_te))),
                             nadeau_bengio=dict(est=float(t_nb), p=float(p_nb), signo=float(np.sign(dif.mean()))),
                             wilcoxon=dict(est=float(w.statistic), p=float(w.pvalue), signo=float(np.sign(dif.mean())))),
                cliff=float(cliff(A["auc_pliegues"], B["auc_pliegues"])), cohen_d=float(cohen(dif)),
                bca=dict(dif=bca[0], lo=bca[1], hi=bca[2]), shapiro_W=float(sh.statistic), shapiro_p=float(sh.pvalue),
                asimetria=float(stats.skew(dif)))


def holm_familia(comparaciones, claves=("delong_oof", "delong_test", "nadeau_bengio", "wilcoxon")):
    """Aplica Holm sobre todas las (comparación × prueba) del diccionario {nombre: resultado de comparar_*}."""
    lista = [(n, k) for n in comparaciones for k in claves if k in comparaciones[n]["pruebas"]]
    adj = holm([comparaciones[n]["pruebas"][k]["p"] for n, k in lista])
    for (n, k), a in zip(lista, adj):
        comparaciones[n]["pruebas"][k]["p_holm"] = float(a)
    return len(lista)


def tabla_pruebas(comparaciones, supuestos, a_favor="#2"):
    filas = []
    for n, c in comparaciones.items():
        for k, t in c["pruebas"].items():
            sig = t.get("p_holm", 1) < 0.05
            concl = ("Rechaza H0 a favor de " + a_favor if sig and t["signo"] > 0 else
                     "Rechaza H0 en contra de " + a_favor if sig else "No rechaza H0")
            filas.append(dict(comparacion=f"{a_favor} vs {n}", prueba=NOMBRE_PRUEBA.get(k, k), hipotesis_nula=H0.get(k, ""),
                              supuestos=supuestos.get(k, ""), estadistico=t["est"], p_crudo=t["p"], p_holm=t.get("p_holm"),
                              efecto=f"δ Cliff = {c['cliff']:+.3f}; d Cohen = {c['cohen_d']:+.2f}", conclusion=concl))
    return pd.DataFrame(filas)
