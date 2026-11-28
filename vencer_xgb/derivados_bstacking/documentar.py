"""Documentación de la significancia frente a XGBoost con el formato del PDF (sección 6.7).

Genera:
- resultados/significancia_resumen.csv     tabla resumen (media ± desv del bucle externo, IC BCa, tiempos)
- resultados/significancia_pruebas.csv     tabla de pruebas (H0, supuestos, estadístico, p crudo, p Holm global, efecto)
- resultados/friedman_nemenyi.json         prueba global
- figuras/diagrama_cd.png                  diagrama de diferencia crítica (Nemenyi)
- resultados/significancia_practica.json   capturas de impagos en el 10 % / 20 % de mayor riesgo
Holm GLOBAL: sobre las 40 comparaciones confirmatorias (10 candidatos × 4 pruebas frente a XGBoost).
"""
import json
import os
import numpy as np
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import arnes
from arnes import AQUI, RES, RES_D, holm

FIG = os.path.join(AQUI, "figuras")
os.makedirs(FIG, exist_ok=True)
PR = ["delong_oof", "delong_test", "nadeau_bengio", "wilcoxon"]
NOMBRE_PR = {"delong_oof": "DeLong (OOF, rep. 0)", "delong_test": "DeLong (prueba 20 %)",
             "nadeau_bengio": "t corregida de Nadeau–Bengio (10 pliegues)", "wilcoxon": "Wilcoxon pareado (10 pliegues)"}
H0 = {"delong_oof": "AUC_cand = AUC_XGB sobre las mismas filas OOF",
      "delong_test": "AUC_cand = AUC_XGB sobre el mismo conjunto de prueba",
      "nadeau_bengio": "E[ΔAUC por pliegue] = 0 (varianza corregida, ratio prueba/entreno = 0,25)",
      "wilcoxon": "La distribución de ΔAUC por pliegue es simétrica alrededor de 0"}


def main():
    _, y = arnes.cargar()
    P = arnes.particiones()
    ytr, yte = y[P["tr"]], y[P["te"]]
    C = {n: json.load(open(os.path.join(RES_D, f"cand_{n}.json"), encoding="utf-8")) for n in range(1, 11)}
    X = np.load(os.path.join(RES, "pred_xgb.npz"))
    B = np.load(os.path.join(RES, "pred_bstacking.npz"))
    Pn = {n: np.load(os.path.join(RES_D, f"pred_cand_{n}.npz")) for n in C}

    # ---------------- Holm global (40 comparaciones)
    crudos = [(n, k, C[n]["vs_xgb"]["pruebas"][k]["p"]) for n in C for k in PR]
    adj = holm([p for _, _, p in crudos])
    hg = {(n, k): a for (n, k, _), a in zip(crudos, adj)}

    # ---------------- supuestos
    filas_pr, filas_res = [], []
    for n in C:
        c = C[n]["vs_xgb"]
        dif = np.asarray(C[n]["auc_pliegues"]) - X["auc_pliegues"]
        sh = stats.shapiro(dif)
        asim = float(stats.skew(dif))
        sup = {"delong_oof": "Normalidad asintótica de la AUC (n = 246 005, 19 860 positivos); pareado por fila. "
                             "Las filas OOF provienen de 5 modelos distintos por pliegue (concatenación estándar).",
               "delong_test": "Normalidad asintótica (n = 61 502); filas i.i.d. y pareadas; prueba no usada en el ajuste.",
               "nadeau_bengio": f"Normalidad de ΔAUC por pliegue: Shapiro–Wilk W = {sh.statistic:.3f}, p = {sh.pvalue:.3f} "
                                f"({'no se rechaza' if sh.pvalue > 0.05 else 'se rechaza'}); corrige la dependencia entre pliegues.",
               "wilcoxon": f"Simetría de ΔAUC (asimetría = {asim:+.2f}); 10 pares, sin empates en cero. "
                           "No corrige la dependencia entre pliegues (por eso se acompaña de Nadeau–Bengio)."}
        n_sig = 0
        for k in PR:
            t = c["pruebas"][k]
            sig = hg[(n, k)] < 0.05
            favorable = (c["dif_oof"] > 0) if k == "delong_oof" else (c["dif_test"] > 0) if k == "delong_test" else (c["dif_pliegues_media"] > 0)
            n_sig += int(sig and favorable)
            filas_pr.append(dict(candidato=n, nombre=C[n]["nombre"], prueba=NOMBRE_PR[k], h0=H0[k], supuestos=sup[k],
                                 estadistico=t["estadistico"], p_crudo=t["p"], p_holm_4=t["p_holm"], p_holm_global_40=hg[(n, k)],
                                 cliff=c["cliff"], cohen_d=c["cohen_d"],
                                 conclusion=("Rechaza H0 a favor del candidato" if sig and favorable else "No rechaza H0")))
        filas_res.append(dict(candidato=n, nombre=C[n]["nombre"], auc_media=c["auc_oof_media"], auc_desv=c["auc_oof_desv"],
                              auc_test=c["auc_test"], dif_test=c["dif_test"], bca_lo=c["bca_dif_test"]["lo"],
                              bca_hi=c["bca_dif_test"]["hi"], cliff=c["cliff"], cohen_d=c["cohen_d"],
                              pliegues_ganados=c["pliegues_ganados"], pruebas_sig_holm_global=n_sig,
                              t_entrenamiento_s=C[n]["t_entrenamiento_s"], t_inferencia_s=C[n]["t_inferencia_s"],
                              t_ajuste_hp_s=C[n]["t_ajuste_hp_s"], trials=C[n]["trials"],
                              superior=bool(n_sig >= 3 and abs(c["cliff"]) >= 0.147 and c["cliff"] > 0
                                            and c["auc_oof_media"] > c["auc_oof_media_base"] and c["dif_test"] > 0)))

    # ---------------- Friedman (Iman–Davenport) + Nemenyi sobre los 10 pliegues
    modelos = {"XGBoost": X["auc_pliegues"], "bstacking": B["auc_pliegues"]}
    modelos.update({f"#{n}": np.asarray(C[n]["auc_pliegues"]) for n in C})
    nombres = list(modelos)
    A = np.column_stack([modelos[m] for m in nombres])      # (10 bloques, k modelos)
    N, k = A.shape
    R = np.apply_along_axis(lambda r: stats.rankdata(-r), 1, A)
    rm = R.mean(0)
    chi2 = 12 * N / (k * (k + 1)) * (np.sum(rm ** 2) - k * (k + 1) ** 2 / 4)
    p_chi = stats.chi2.sf(chi2, k - 1)
    FF = (N - 1) * chi2 / (N * (k - 1) - chi2)
    p_ff = stats.f.sf(FF, k - 1, (k - 1) * (N - 1))
    q = stats.studentized_range.ppf(0.95, k, np.inf) / np.sqrt(2)
    CD = q * np.sqrt(k * (k + 1) / (6 * N))
    fried = dict(modelos=nombres, rango_medio=dict(zip(nombres, rm.tolist())), N_bloques=N, k=k, chi2=chi2, p_chi2=p_chi,
                 F_iman_davenport=FF, p_iman_davenport=p_ff, q_alpha=q, CD=CD,
                 diferencia_rango_vs_xgb={m: float(rm[nombres.index("XGBoost")] - rm[i]) for i, m in enumerate(nombres)},
                 significativo_nemenyi_vs_xgb={m: bool(rm[nombres.index("XGBoost")] - rm[i] > CD) for i, m in enumerate(nombres)})
    for r in filas_res:  # PDF, Cuadro 3: al menos una de las pruebas debe ser global
        r["nemenyi_vs_xgb_significativo"] = fried["significativo_nemenyi_vs_xgb"][f"#{r['candidato']}"]
        r["superior_con_global"] = bool(r["superior"] and r["nemenyi_vs_xgb_significativo"])
    json.dump(fried, open(os.path.join(RES_D, "friedman_nemenyi.json"), "w", encoding="utf-8"), indent=2, ensure_ascii=False, default=float)

    # diagrama CD
    orden = np.argsort(rm)
    fig, ax = plt.subplots(figsize=(9, 3.6))
    ax.set_xlim(k + 0.5, 0.5)
    ax.set_ylim(0, 1)
    ax.axhline(0.8, color="k", lw=1)
    for r in range(1, k + 1):
        ax.plot([r, r], [0.78, 0.82], color="k", lw=1)
        ax.text(r, 0.86, str(r), ha="center", fontsize=8)
    for j, i in enumerate(orden):
        yy = 0.65 - 0.05 * (j % 12)
        col = "#c0392b" if nombres[i] == "XGBoost" else ("#2c3e50" if nombres[i] == "bstacking" else "#2471a3")
        ax.plot([rm[i], rm[i]], [0.8, yy], color=col, lw=0.8)
        ax.plot([rm[i], k + 0.4 if j >= k / 2 else 0.6], [yy, yy], color=col, lw=0.8)
        ax.text(k + 0.45 if j >= k / 2 else 0.55, yy, f"{nombres[i]} ({rm[i]:.2f})", ha="right" if j >= k / 2 else "left",
                va="center", fontsize=8, color=col)
    ax.plot([1, 1 + CD], [0.95, 0.95], color="k", lw=2)
    ax.text(1 + CD / 2, 0.97, f"CD = {CD:.2f}", ha="center", fontsize=8)
    ax.axis("off")
    ax.set_title("Diagrama de diferencia crítica (Nemenyi, α = 0,05) — AUC por pliegue, 10 pliegues (5×2)", fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "diagrama_cd.png"), dpi=160)

    # ---------------- significancia práctica: impagos capturados en el 10 % / 20 % de mayor riesgo (prueba)
    prac = {}
    for nom, s in [("XGBoost", X["test"]), ("bstacking", B["test"])] + [(f"#{n}", Pn[n]["test"]) for n in C]:
        o = np.argsort(-s)
        prac[nom] = {f"top{q_}": int(yte[o[:int(q_ / 100 * len(s))]].sum()) for q_ in (10, 20)}
    prac["_total_impagos_prueba"] = int(yte.sum())
    prac["_n_prueba"] = int(len(yte))
    json.dump(prac, open(os.path.join(RES_D, "significancia_practica.json"), "w", encoding="utf-8"), indent=2)

    import csv
    for nom, filas in (("significancia_resumen.csv", filas_res), ("significancia_pruebas.csv", filas_pr)):
        with open(os.path.join(RES_D, nom), "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(filas[0]))
            w.writeheader()
            w.writerows(filas)
    json.dump(dict(resumen=filas_res, pruebas=filas_pr), open(os.path.join(RES_D, "significancia.json"), "w", encoding="utf-8"),
              indent=2, ensure_ascii=False, default=float)
    print(json.dumps(dict(friedman=dict(chi2=chi2, p=p_chi, FF=FF, p_ff=p_ff, CD=CD, rangos=dict(zip(nombres, np.round(rm, 2).tolist())),
                                        nemenyi_vs_xgb=fried["significativo_nemenyi_vs_xgb"]),
                          superiores=[r["candidato"] for r in filas_res if r["superior"]],
                          n_sig=[(r["candidato"], r["pruebas_sig_holm_global"]) for r in filas_res], practica=prac),
                     ensure_ascii=False, default=float, indent=1))
    for r in filas_pr:
        if r["candidato"] in (9, 10):
            print(r["candidato"], r["prueba"], round(r["p_crudo"], 5), round(r["p_holm_global_40"], 4), r["supuestos"][:90])


if __name__ == "__main__":
    main()
