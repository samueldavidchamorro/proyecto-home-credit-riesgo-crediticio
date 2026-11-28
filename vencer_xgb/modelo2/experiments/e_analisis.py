"""Fase E: pruebas por conjunto, criterio de consistencia (H2), ablación de Γ (H3) y prueba entre conjuntos.

Por conjunto (10 mediciones = 5 repeticiones × 2 pliegues), como ELAR-R (cap. 07 §7.2):
- #2 frente a cada benchmark: Nadeau–Bengio (ratio n_va/n_tr = 1) y Wilcoxon sobre las 10 diferencias; Holm sobre
  (9 benchmarks × 2 pruebas) dentro del conjunto; δ de Cliff; DeLong por repetición (unión de los 2 pliegues de validación,
  Holm sobre las 5 repeticiones); IC BCa de ΔAUC en la repetición 0.
- H2: el #2 tiene mejor AUC media que el mejor benchmark en ≥ 2 de 3 conjuntos y no es significativamente peor
  (NB o Wilcoxon con Holm a favor del benchmark) en ninguno.
- H3: A4 frente a A0, A1 y A2 con NB, Wilcoxon y DeLong de la repetición 0; Holm sobre las 3 × 3 = 9 pruebas.
Entre conjuntos: Friedman + Iman–Davenport (N = 4: los 3 adicionales y Home Credit), z de rangos del #2 contra cada
modelo con Holm, y CD de Nemenyi. Se reportan por separado; no se promedian AUC de conjuntos distintos.
"""
import glob
import json
import os
import sys

sys.dont_write_bytecode = True
AQUI = os.path.dirname(os.path.abspath(__file__))
M2 = os.path.dirname(AQUI)
sys.path.insert(0, os.path.join(M2, "src"))
import numpy as np                        # noqa: E402
import pandas as pd                       # noqa: E402
from scipy import stats                   # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402
import matplotlib                         # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt           # noqa: E402
import conjuntos as cj                    # noqa: E402
import benchmarks as bm                   # noqa: E402
import pruebas_m2 as pm                   # noqa: E402

BASE = os.path.join(M2, "resultados", "conjuntos")
FIG = os.path.join(M2, "figuras")
VARS = ["A0", "A1", "A2", "A3", "A4"]


def cargar(conj):
    y = cj.cargar(conj)[1]
    P = cj.particiones_externas(y)
    D = {}
    for i in range(len(P)):
        for v in VARS:
            r = os.path.join(BASE, conj, f"meta_{i}_{v}.npz")
            if os.path.exists(r):
                D.setdefault(v, {})[i] = dict(np.load(r))
        for b in bm.BENCHMARKS:
            r = os.path.join(BASE, conj, f"bench_{i}_{b}.npz")
            if os.path.exists(r):
                D.setdefault(b, {})[i] = dict(np.load(r))
    completos = {k: v for k, v in D.items() if len(v) == len(P)}
    return y, P, completos, {k: len(v) for k, v in D.items()}


def puntaje_rep(D, k, y, P, rep):
    """Puntaje de toda la muestra en una repetición (unión de los 2 pliegues de validación)."""
    s = np.full(len(y), np.nan)
    for i, p in enumerate(P):
        if p["rep"] == rep:
            s[p["va"]] = D[k][i]["s"]
    return s


def comparar(D, a, b, y, P, con_bca=True):
    A = np.array([D[a][i]["auc"] for i in range(len(P))], dtype=float)
    B = np.array([D[b][i]["auc"] for i in range(len(P))], dtype=float)
    dif = A - B
    t_nb, p_nb = pm.nadeau_bengio(dif, ratio=1.0)
    w = stats.wilcoxon(dif) if np.any(dif != 0) else None
    dl = []
    for rep in cj.SEMILLAS_EXTERNAS:
        dd, z, p = pm.delong(y, puntaje_rep(D, a, y, P, rep), puntaje_rep(D, b, y, P, rep))
        dl.append(dict(rep=rep, dif=float(dd), z=float(z), p=float(p)))
    adj = pm.holm([x["p"] for x in dl])
    for x, q in zip(dl, adj):
        x["p_holm_5"] = float(q)
    s0a, s0b = puntaje_rep(D, a, y, P, 0), puntaje_rep(D, b, y, P, 0)
    bca = pm.bca_dif_auc(y, s0a, s0b) if con_bca else (float("nan"),) * 3
    return dict(auc_media_a=float(A.mean()), auc_media_b=float(B.mean()), dif_media=float(dif.mean()),
                mediciones_ganadas=int((dif > 0).sum()),
                pruebas=dict(nadeau_bengio=dict(est=float(t_nb), p=float(p_nb), signo=float(np.sign(dif.mean()))),
                             wilcoxon=dict(est=float(w.statistic) if w else 0.0, p=float(w.pvalue) if w else 1.0,
                                           signo=float(np.sign(dif.mean()))),
                             delong_rep0=dict(est=dl[0]["z"], p=dl[0]["p"], signo=float(np.sign(dl[0]["dif"])))),
                delong_por_repeticion=dl,
                delong_rep_favor=int(sum(x["p_holm_5"] < 0.05 and x["dif"] > 0 for x in dl)),
                delong_rep_contra=int(sum(x["p_holm_5"] < 0.05 and x["dif"] < 0 for x in dl)),
                cliff=float(pm.cliff(A, B)), cohen_d=float(pm.cohen(dif)) if dif.std() > 0 else 0.0,
                bca_rep0=dict(dif=bca[0], lo=bca[1], hi=bca[2]))


def analizar_conjunto(conj):
    y, P, D, n = cargar(conj)
    bench = [b for b in bm.BENCHMARKS if b in D]
    if "A4" not in D or not bench:
        return dict(conjunto=conj, completo=False, unidades=n)
    auc = {k: float(np.mean([D[k][i]["auc"] for i in range(len(P))])) for k in D}
    sd = {k: float(np.std([D[k][i]["auc"] for i in range(len(P))], ddof=1)) for k in D}
    mejor = max(bench, key=lambda b: auc[b])
    comp = {b: comparar(D, "A4", b, y, P, con_bca=(b == mejor)) for b in bench}  # BCa solo contra el mejor (cómputo)
    pm.holm_familia(comp, claves=("nadeau_bengio", "wilcoxon"))
    c = comp[mejor]
    peor = any(c["pruebas"][k]["p_holm"] < 0.05 and c["pruebas"][k]["signo"] < 0 for k in ("nadeau_bengio", "wilcoxon"))
    abl = {v: comparar(D, "A4", v, y, P, con_bca=(v == "A2")) for v in ("A0", "A1", "A2") if v in D}
    pm.holm_familia(abl, claves=("nadeau_bengio", "wilcoxon", "delong_rep0"))
    a3 = comparar(D, "A4", "A3", y, P, con_bca=False) if "A3" in D else None
    aporte = bool("A2" in abl and sum(t["p_holm"] < 0.05 and t["signo"] > 0 for t in abl["A2"]["pruebas"].values()) >= 2)
    tiempos = {k: dict(t_fit_s=float(np.sum([D[k][i].get("t_fit", 0) + D[k][i].get("t_hp", 0) for i in range(len(P))])),
                       t_inf_s=float(np.sum([D[k][i].get("t_inf", 0) for i in range(len(P))])),
                       trials_por_pliegue=int(D[k][0]["trials"])) for k in D}
    tm = [np.load(f)["t"].sum() for f in sorted(glob.glob(os.path.join(BASE, conj, "miembros_*.npz")))]
    for v in VARS:
        if v in tiempos:
            tiempos[v]["t_miembros_s"] = float(np.sum(tm))
    return dict(conjunto=conj, completo=True, auc_media=auc, auc_desv=sd, mejor_benchmark=mejor,
                m2_mejor=bool(auc["A4"] > auc[mejor]), m2_significativamente_peor=bool(peor), comparaciones=comp,
                ablaciones=abl, ablacion_A3_exploratoria=a3, aporte_gamma_demostrado=aporte, tiempos=tiempos,
                auc_por_medicion={k: [float(D[k][i]["auc"]) for i in range(len(P))] for k in D})


def entre_conjuntos(res, hc):
    modelos = ["A4"] + bm.BENCHMARKS
    filas = {}
    for r in res:
        if r.get("completo") and all(m in r["auc_media"] for m in modelos):
            filas[r["conjunto"]] = {m: r["auc_media"][m] for m in modelos}
    if hc is not None and all(m in hc for m in modelos):
        filas["home_credit"] = {m: hc[m] for m in modelos}
    if len(filas) < 2:
        return None
    Mx = pd.DataFrame(filas).T[modelos]
    f, cd = pm.friedman_nemenyi(Mx)
    rm = f["rangos_medios"]
    N, k = Mx.shape
    se = np.sqrt(k * (k + 1) / (6 * N))
    z = {m: float((rm[m] - rm["A4"]) / se) for m in modelos if m != "A4"}
    p = {m: float(2 * stats.norm.sf(abs(v))) for m, v in z.items()}
    ph = dict(zip(p, pm.holm(list(p.values()))))
    fig, ax = plt.subplots(figsize=(11, 3.4))
    pm.ee.diagrama_cd(rm.rename(index=lambda m: bm.NOMBRES.get("m2" if m == "A4" else m, m)), cd, ax=ax,
                      titulo=f"Entre conjuntos (N = {N}, k = {k}), CD = {cd:.2f}")
    plt.tight_layout()
    plt.savefig(os.path.join(FIG, "e_diagrama_cd_entre_conjuntos.png"), dpi=130)
    plt.close()
    Mx.to_csv(os.path.join(BASE, "matriz_auc_conjuntos.csv"))
    return dict(conjuntos=list(Mx.index), N=int(N), k=int(k), chi2=f["chi2"], p=f["p"], F_iman_davenport=f["F_iman_davenport"],
                p_F=f["p_F"], CD=cd, rangos_medios=rm.to_dict(), z_vs_m2=z, p_vs_m2=p, p_holm_vs_m2=ph)


def main():
    res = [analizar_conjunto(c) for c in cj.CONJUNTOS]
    hc = None
    rh = os.path.join(M2, "resultados", "hc", "analisis_hc.json")
    if os.path.exists(rh):
        A = json.load(open(rh, encoding="utf-8"))
        hc = {r["clave"]: r["auc_media"] for r in A["resumen"]}
        hc["A4"] = hc.get("m2")
    ent = entre_conjuntos(res, hc)
    completos = [r for r in res if r.get("completo")]
    H2 = dict(conjuntos_evaluados=len(completos), m2_mejor_en=sum(r["m2_mejor"] for r in completos),
              m2_significativamente_peor_en=sum(r["m2_significativamente_peor"] for r in completos))
    H2["cumple"] = bool(len(completos) == 3 and H2["m2_mejor_en"] >= 2 and H2["m2_significativamente_peor_en"] == 0)
    out = dict(conjuntos=res, H2=H2, entre_conjuntos=ent)
    json.dump(out, open(os.path.join(BASE, "analisis_conjuntos.json"), "w", encoding="utf-8"), indent=1,
              ensure_ascii=False, default=float)
    for r in res:
        if not r.get("completo"):
            print(r["conjunto"], "INCOMPLETO", r.get("unidades"))
            continue
        c = r["comparaciones"][r["mejor_benchmark"]]
        a2 = r["ablaciones"].get("A2", {})
        print(f"{r['conjunto']}: #2 {r['auc_media']['A4']:.4f} | mejor {r['mejor_benchmark']} {r['auc_media'][r['mejor_benchmark']]:.4f} "
              f"| Δ {c['dif_media']:+.4f} | p_holm NB {c['pruebas']['nadeau_bengio']['p_holm']:.3f} "
              f"W {c['pruebas']['wilcoxon']['p_holm']:.3f} | DeLong reps favor/contra {c['delong_rep_favor']}/{c['delong_rep_contra']} "
              f"| A4−A2 {a2.get('dif_media', float('nan')):+.4f} aporte Γ {r['aporte_gamma_demostrado']}")
    print("H2:", H2)
    if ent:
        print("entre conjuntos:", {k: ent[k] for k in ("N", "k", "chi2", "p", "F_iman_davenport", "p_F", "CD")})


if __name__ == "__main__":
    main()
