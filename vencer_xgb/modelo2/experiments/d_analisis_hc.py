"""Fase D: tablas y pruebas de Home Credit (sección 6.7 de la guía) para el #2 (A4), benchmarks y ablaciones.

Lee: resultados/hc/pred_A0..A4.npz (d_hc_meta.py), resultados/hc/pred_<benchmark>.npz (d_benchmarks_hc.py),
vencer_xgb/resultados/pred_xgb.npz (XGBoost-20) y xgb_500/pred_xgb500.npz (XGBoost-500 = configuración de 620 trials).
Escribe: resultados/hc/analisis_hc.json, tabla_resumen_hc.csv, tabla_pruebas_hc.csv, tabla_ablacion_hc.csv,
friedman_hc.json y figuras/hc_diagrama_cd.png. Los benchmarks que aún no terminaron se reportan como pendientes.
"""
import json
import os
import sys

sys.dont_write_bytecode = True
AQUI = os.path.dirname(os.path.abspath(__file__))
M2 = os.path.dirname(AQUI)
sys.path.insert(0, os.path.join(M2, "src"))
import numpy as np                        # noqa: E402
import pandas as pd                       # noqa: E402
import matplotlib                         # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt           # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402
import datos_hc as dh                     # noqa: E402
import pruebas_m2 as pm                   # noqa: E402

HC = os.path.join(M2, "resultados", "hc")
BASES = ["logistica", "svm", "random_forest", "arbol", "knn", "naive_bayes", "xgboost"]   # los 7 modelos base
NOMBRE = {"m2": "#2 StackingDesacuerdo (A4)", "xgboost": "XGBoost-20", "xgb500": "XGBoost-500/620",
          "lightgbm": "LightGBM", "catboost": "CatBoost", "logistica": "Regresión logística", "svm": "SVM (Nystroem)",
          "random_forest": "Random forest", "arbol": "Árbol de decisión", "knn": "KNN", "naive_bayes": "Naive Bayes",
          "A0": "A0 promedio simple", "A1": "A1 pesos por AUC global", "A2": "A2 stacking lineal",
          "A3": "A3 #2 sin cᵀu", "A4": "A4 #2 completo"}
TRIALS = {"m2": 620, "A4": 620, "A3": 620, "A2": 620, "A1": 400, "A0": 400, "xgboost": 20, "xgb500": 500}
SUP = {"delong_oof": "Normalidad asintótica de la AUC (n = 246 005, 19 860 positivos); pareado por fila; el OOF concatena 5 modelos",
       "delong_test": "Normalidad asintótica (n = 61 502); filas i.i.d. y pareadas; la prueba no se usó en ningún ajuste",
       "nadeau_bengio": "Normalidad de ΔAUC por pliegue (Shapiro–Wilk en la tabla); corrige la dependencia entre pliegues (ratio 1/4)",
       "wilcoxon": "Simetría de ΔAUC (asimetría en la tabla); 10 pares; no corrige la dependencia entre pliegues"}


def cargar_modelos():
    P = {}
    for v in ("A0", "A1", "A2", "A3", "A4"):
        r = os.path.join(HC, f"pred_{v}.npz")
        if os.path.exists(r):
            P[v] = dict(np.load(r))
    P["xgboost"] = dict(np.load(os.path.join(dh.RES, "pred_xgb.npz")))
    P["xgb500"] = dict(np.load(os.path.join(dh.VX, "xgb_500", "pred_xgb500.npz")))
    pend = []
    for b in ("lightgbm", "catboost", "logistica", "svm", "random_forest", "arbol", "knn", "naive_bayes"):
        r = os.path.join(HC, f"pred_{b}.npz")
        if os.path.exists(r):
            d = dict(np.load(r))
            if not np.isnan(d["auc_pliegues"]).any():
                P[b] = d
                continue
        pend.append(b)
    return P, pend


def main():
    d = dh.datos()
    ytr, yte = d["ytr"], d["yte"]
    P, pend = cargar_modelos()
    P["m2"] = P["A4"]
    bench = [k for k in P if k not in ("A0", "A1", "A2", "A3", "A4", "m2")]
    # ---------------- tabla resumen
    filas = []
    for k in ["m2"] + bench + ["A0", "A1", "A2", "A3"]:
        if k not in P:
            continue
        a = np.asarray(P[k]["auc_pliegues"])
        t_fit = float(np.sum(P[k]["t_fit"])) if "t_fit" in P[k] else None
        t_inf = float(np.sum(P[k]["t_inf"])) if "t_inf" in P[k] else None
        if k in ("A0", "A1", "A2", "A3", "A4", "m2"):
            mj = json.load(open(os.path.join(HC, f"meta_{'A4' if k == 'm2' else k}.json"), encoding="utf-8"))
            t_fit, t_inf = mj["t_ajuste_s"], mj["t_inferencia_s"]
        if k not in TRIALS and os.path.exists(os.path.join(HC, f"ajuste_{k}.json")):
            TRIALS[k] = json.load(open(os.path.join(HC, f"ajuste_{k}.json"), encoding="utf-8"))["trials"]
        filas.append(dict(clave=k, modelo=NOMBRE.get(k, k), auc_media=a.mean(), auc_desv=a.std(ddof=1),
                          auc_oof0=roc_auc_score(ytr, P[k]["oof0"]), auc_prueba=roc_auc_score(yte, P[k]["test"]),
                          recall_top10_prueba=pm.recall_top(yte, P[k]["test"]), trials=TRIALS.get(k),
                          t_entrenamiento_s=t_fit, t_inferencia_s=t_inf))
    R = pd.DataFrame(filas).set_index("clave")
    mejor = R.loc[bench, "auc_media"].idxmax()
    # IC BCa de ΔAUC de prueba de cada modelo frente al mejor benchmark
    for k in R.index:
        if k == mejor:
            continue
        b = pm.bca_dif_auc(yte, P[k]["test"], P[mejor]["test"])
        R.loc[k, "dif_prueba_vs_mejor"], R.loc[k, "bca_lo"], R.loc[k, "bca_hi"] = b
    R.to_csv(os.path.join(HC, "tabla_resumen_hc.csv"), encoding="utf-8")
    # ---------------- #2 frente a cada benchmark (familia confirmatoria H1)
    comp = {k: pm.comparar_hc(ytr, yte, P["m2"], P[k]) for k in bench}
    n_comp = pm.holm_familia(comp)
    T = pm.tabla_pruebas({NOMBRE[k]: v for k, v in comp.items()}, SUP)
    T.to_csv(os.path.join(HC, "tabla_pruebas_hc.csv"), index=False, encoding="utf-8")
    # ---------------- Friedman + Iman–Davenport + Nemenyi sobre 50 sub-bloques
    plg = dh.pliegues(ytr, 0) + dh.pliegues(ytr, 1)
    sb = pm.subbloques(ytr, plg)
    univ = ["m2"] + bench
    Mx = pd.DataFrame({NOMBRE[k]: [roc_auc_score(ytr[idx], P[k][f"oof{j // 5}"][idx]) for j, idx in sb] for k in univ})
    f, cd = pm.friedman_nemenyi(Mx)
    rm = f["rangos_medios"]
    dif_rango = float(rm[NOMBRE[mejor]] - rm[NOMBRE["m2"]])
    fig, ax = plt.subplots(figsize=(11, 3.6))
    pm.ee.diagrama_cd(rm, cd, ax=ax, titulo=f"Diferencia crítica (Nemenyi, α = 0,05) — Home Credit, 50 sub-bloques, CD = {cd:.2f}")
    plt.tight_layout()
    plt.savefig(os.path.join(dh.FIG_M2, "hc_diagrama_cd.png"), dpi=130)
    plt.close()
    fried = dict(N=int(Mx.shape[0]), k=int(Mx.shape[1]), chi2=f["chi2"], p=f["p"], F_iman_davenport=f["F_iman_davenport"],
                 p_F=f["p_F"], CD=cd, rangos_medios=rm.to_dict(), dif_rango_mejor_menos_m2=dif_rango,
                 nemenyi_significativo=bool(dif_rango > cd))
    json.dump(fried, open(os.path.join(HC, "friedman_hc.json"), "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    # ---------------- veredicto H1
    c = comp[mejor]
    sig_favor = [k for k, t in c["pruebas"].items() if t["p_holm"] < 0.05 and t["signo"] > 0]
    mejor_base = R.loc[[b for b in BASES if b in R.index], "auc_media"]
    cond1 = bool(R.loc["m2", "auc_media"] > R.loc[mejor, "auc_media"] and (R.loc["m2", "auc_media"] > mejor_base).all())
    cond2 = bool(len(sig_favor) >= 3 and fried["p_F"] < 0.05 and fried["nemenyi_significativo"])
    cond3 = bool((abs(c["cliff"]) >= 0.147 and c["cliff"] > 0) or (abs(c["cohen_d"]) >= 0.2 and c["cohen_d"] > 0))
    # ---------------- ablaciones (H3 en HC): A4 frente a A0, A1, A2; A3 exploratoria
    abl = {k: pm.comparar_hc(ytr, yte, P["A4"], P[k]) for k in ("A0", "A1", "A2") if k in P}
    n_abl = pm.holm_familia(abl)
    TA = pm.tabla_pruebas({NOMBRE[k]: v for k, v in abl.items()}, SUP, a_favor="A4")
    if "A3" in P:
        e = {NOMBRE["A3"]: pm.comparar_hc(ytr, yte, P["A4"], P["A3"])}
        pm.holm_familia(e)
        te = pm.tabla_pruebas(e, SUP, a_favor="A4")
        te["comparacion"] += " (exploratoria)"
        TA = pd.concat([TA, te])
    TA.to_csv(os.path.join(HC, "tabla_ablacion_hc.csv"), index=False, encoding="utf-8")
    gamma = abl.get("A2")
    aporte_gamma = bool(gamma and sum(t["p_holm"] < 0.05 and t["signo"] > 0 for t in gamma["pruebas"].values()) >= 2)
    out = dict(mejor_benchmark=mejor, benchmarks_evaluados=bench, benchmarks_pendientes=pend,
               comparaciones_familia_H1=n_comp, comparaciones=comp, friedman=fried,
               H1=dict(condicion1_media=cond1, condicion2_pruebas=cond2, pruebas_significativas_a_favor=sig_favor,
                       condicion3_efecto=cond3, cumple_sin_H2=bool(cond1 and cond2 and cond3)),
               ablaciones=abl, comparaciones_familia_ablacion=n_abl, aporte_gamma_demostrado_hc=aporte_gamma,
               resumen=R.reset_index().to_dict(orient="records"))
    json.dump(out, open(os.path.join(HC, "analisis_hc.json"), "w", encoding="utf-8"), indent=1, ensure_ascii=False,
              default=float)
    print(R[["modelo", "auc_media", "auc_desv", "auc_prueba", "trials"]].round(5).to_string())
    print("mejor benchmark:", mejor, "| pendientes:", pend)
    print("H1:", out["H1"])
    print("Friedman:", {k: fried[k] for k in ("chi2", "p", "F_iman_davenport", "p_F", "CD", "dif_rango_mejor_menos_m2")})
    print("A4 vs A2:", {k: (round(t["p"], 4), round(t["p_holm"], 4)) for k, t in abl["A2"]["pruebas"].items()},
          "dif media", abl["A2"]["dif_media"], "aporte Γ:", aporte_gamma)


if __name__ == "__main__":
    main()
