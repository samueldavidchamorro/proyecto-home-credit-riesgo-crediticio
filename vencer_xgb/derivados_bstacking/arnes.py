"""Arnés idéntico al de `bstacking` (#15, superlearner.py --logistica) y pruebas de la regla de victoria.

- Mismos 24 miembros (superlearner_bstacking.json), mismos pliegues 5×2 (comun.pliegues, semillas 0 y 1),
  misma prueba del 20 % (semilla 2026), misma estandarización (media/desv del OOF de la repetición) y mismo
  cruce de pesos: el meta-aprendiz del pliegue k se ajusta con las filas OOF fuera de k; el de prueba, con todo oof0.
- Variables crudas (solo para los candidatos que las necesitan) leídas de cache/X.npy.
- Pruebas: delong, nadeau_bengio y holm importados SIN CAMBIOS de pruebas.py; Wilcoxon = scipy.stats.wilcoxon
  como en pruebas.comparar.
"""
import json
import os
import sys
import time
import numpy as np
from scipy import stats
from sklearn.metrics import roc_auc_score

AQUI = os.path.dirname(os.path.abspath(__file__))
VX = os.path.dirname(AQUI)
sys.path.insert(0, VX)
from comun import cargar, particiones, pliegues, RES, CACHE  # noqa: E402
from pruebas import delong, nadeau_bengio, holm  # noqa: E402

RES_D = os.path.join(AQUI, "resultados")
os.makedirs(RES_D, exist_ok=True)

VARS6 = ["EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3", "AMT_CREDIT", "AMT_INCOME_TOTAL", "AMT_ANNUITY"]
# columnas laterales S: 6 variables + thin file + tasa de faltantes por fila + algún EXT_SOURCE faltante
N_LAT = 9


def miembros():
    with open(os.path.join(RES, "superlearner_bstacking.json"), encoding="utf-8") as f:
        return json.load(f)["miembros"]


def laterales():
    """S (n_total × 9). thin file: BURO_DAYS_CREDIT_MIN es NaN si el cliente no tiene registros en bureau
    (features.buro hace un join por SK_ID_CURR), equivalente a contar registros de bureau.csv == 0."""
    ruta = os.path.join(AQUI, "cache_laterales.npy")
    if os.path.exists(ruta):
        return np.load(ruta)
    X, _ = cargar()
    cols = json.load(open(os.path.join(CACHE, "columnas.json")))
    idx = [cols.index(c) for c in VARS6]
    j_buro = cols.index("BURO_DAYS_CREDIT_MIN")
    n = X.shape[0]
    S = np.zeros((n, N_LAT))
    for i in range(0, n, 20000):
        B = np.asarray(X[i:i + 20000], dtype=np.float64)
        S[i:i + 20000, :6] = B[:, idx]
        S[i:i + 20000, 6] = np.isnan(B[:, j_buro]).astype(float)
        S[i:i + 20000, 7] = np.isnan(B).mean(1)
        S[i:i + 20000, 8] = np.isnan(B[:, idx[:3]]).any(1).astype(float)
    np.save(ruta, S)
    return S


def estandarizar(M, ref):  # idéntica a superlearner.estandarizar
    return (M - ref.mean(0)) / ref.std(0)


def datos():
    _, y = cargar()
    P = particiones()
    ytr, yte = y[P["tr"]], y[P["te"]]
    D = [np.load(os.path.join(RES, f"pred_{m}.npz")) for m in miembros()]
    oof = [np.column_stack([d[f"oof{r}"] for d in D]) for r in (0, 1)]
    T = np.column_stack([d["test"] for d in D])
    S = laterales()
    return dict(ytr=ytr, yte=yte, oof=oof, T=T, Str=S[P["tr"]], Ste=S[P["te"]])


def ejecutar(fabrica, d, ajustar_hp=None, log=print, nombre="cand"):
    """fabrica(params) -> estimador sklearn; ajustar_hp(Xfit, yfit) -> (params, n_trials) o None.
    Devuelve dict con oof0, oof1, test, auc_pliegues y metadatos."""
    ytr = d["ytr"]
    res = dict(oof0=np.zeros(len(ytr)), oof1=np.zeros(len(ytr)), auc_pliegues=np.zeros(10))
    hp, trials, t_fit, t_inf, t_hp = [], 0, 0.0, 0.0, 0.0
    for rep in (0, 1):
        M = estandarizar(d["oof"][rep], d["oof"][rep])
        Xall = np.hstack([M, d["Str"]])
        for k, (_, b) in enumerate(pliegues(ytr, rep)):
            fuera = np.setdiff1d(np.arange(len(ytr)), b)
            t0 = time.time()
            p, nt = ajustar_hp(Xall[fuera], ytr[fuera]) if ajustar_hp else ({}, 0)
            t_hp += time.time() - t0
            trials += nt
            hp.append(p)
            t0 = time.time()
            m = fabrica(p).fit(Xall[fuera], ytr[fuera])
            t_fit += time.time() - t0
            t0 = time.time()
            res[f"oof{rep}"][b] = m.decision_function(Xall[b])
            t_inf += time.time() - t0
            res["auc_pliegues"][rep * 5 + k] = roc_auc_score(ytr[b], res[f"oof{rep}"][b])
            log(f"[{nombre}] rep {rep} pliegue {k} auc {res['auc_pliegues'][rep * 5 + k]:.5f} hp={p}")
    Xfit = np.hstack([estandarizar(d["oof"][0], d["oof"][0]), d["Str"]])
    Xte = np.hstack([estandarizar(d["T"], d["oof"][0]), d["Ste"]])
    t0 = time.time()
    p, nt = ajustar_hp(Xfit, ytr) if ajustar_hp else ({}, 0)
    t_hp += time.time() - t0
    trials += nt
    hp.append(p)
    t0 = time.time()
    m = fabrica(p).fit(Xfit, ytr)
    t_fit += time.time() - t0
    t0 = time.time()
    res["test"] = m.decision_function(Xte)
    t_inf += time.time() - t0
    res.update(hp=hp, hp_final=p, trials=trials, t_ajuste_hp=t_hp, t_entrenamiento=t_fit, t_inferencia=t_inf,
               modelo_final=m)
    return res


# ---------------------------------------------------------------- estadística
def cliff(a, b):
    a, b = np.asarray(a)[:, None], np.asarray(b)[None, :]
    return float((a > b).mean() - (a < b).mean())


def cohen_pareado(dif):
    return float(np.mean(dif) / np.std(dif, ddof=1))


def _auc_y_jack(y, s):
    """AUC y AUC jackknife exacta (dejando fuera cada fila) por valores de colocación (DeLong)."""
    pos, neg = y == 1, y == 0
    m, n = pos.sum(), neg.sum()
    r = stats.rankdata(s)
    rp = r[pos]
    auc = (rp.sum() - m * (m + 1) / 2) / (m * n)
    rpos_in = stats.rankdata(s[pos])
    v10 = (rp - rpos_in) / n            # fracción de negativos bajo cada positivo
    rneg = r[neg]
    rneg_in = stats.rankdata(s[neg])
    u01 = 1 - (rneg - rneg_in) / m      # fracción de positivos sobre cada negativo
    jack = np.empty(len(y))
    jack[pos] = (m * auc - v10) / (m - 1)
    jack[neg] = (n * auc - u01) / (n - 1)
    return auc, jack


def bca_dif_auc(y, a, b, B=2000, semilla=0, alfa=0.05):
    """IC BCa (Efron 1987) de AUC(a) − AUC(b) en prueba; jackknife exacto para la aceleración."""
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
    return float(theta), float(lo), float(hi), float(z0), float(acc)


def comparar(res, d, base_npz):
    """Las 4 pruebas de pruebas.comparar contra una referencia guardada (pred_<base>.npz)."""
    B = np.load(base_npz)
    ytr, yte = d["ytr"], d["yte"]
    d_oof, z_oof, p_oof = delong(ytr, res["oof0"], B["oof0"])
    d_te, z_te, p_te = delong(yte, res["test"], B["test"])
    dif = res["auc_pliegues"] - B["auc_pliegues"]
    t_nb, p_nb = nadeau_bengio(dif)
    w = stats.wilcoxon(dif)
    ps = [p_oof, p_te, p_nb, w.pvalue]
    adj = holm(ps)
    bca = bca_dif_auc(yte, res["test"], B["test"])
    out = dict(
        auc_oof_pooled=roc_auc_score(ytr, res["oof0"]), auc_oof_pooled_base=roc_auc_score(ytr, B["oof0"]),
        auc_oof_media=float(np.mean(res["auc_pliegues"])), auc_oof_desv=float(np.std(res["auc_pliegues"], ddof=1)),
        auc_oof_media_base=float(np.mean(B["auc_pliegues"])), auc_oof_desv_base=float(np.std(B["auc_pliegues"], ddof=1)),
        auc_test=roc_auc_score(yte, res["test"]), auc_test_base=roc_auc_score(yte, B["test"]),
        dif_oof=float(d_oof), dif_test=float(d_te), dif_pliegues_media=float(dif.mean()),
        pruebas=dict(
            delong_oof=dict(estadistico=float(z_oof), p=float(p_oof), p_holm=float(adj[0])),
            delong_test=dict(estadistico=float(z_te), p=float(p_te), p_holm=float(adj[1])),
            nadeau_bengio=dict(estadistico=float(t_nb), p=float(p_nb), p_holm=float(adj[2])),
            wilcoxon=dict(estadistico=float(w.statistic), p=float(w.pvalue), p_holm=float(adj[3]))),
        cliff=cliff(res["auc_pliegues"], B["auc_pliegues"]), cohen_d=cohen_pareado(dif),
        pliegues_ganados=int((dif > 0).sum()),
        bca_dif_test=dict(dif=bca[0], lo=bca[1], hi=bca[2], z0=bca[3], a=bca[4], B=2000))
    out["vence"] = bool(out["auc_oof_media"] > out["auc_oof_media_base"] and out["auc_oof_pooled"] > out["auc_oof_pooled_base"]
                        and out["auc_test"] > out["auc_test_base"] and d_oof > 0 and d_te > 0 and dif.mean() > 0
                        and all(v["p_holm"] < 0.05 for v in out["pruebas"].values()) and abs(out["cliff"]) >= 0.147
                        and out["cliff"] > 0)
    return out
