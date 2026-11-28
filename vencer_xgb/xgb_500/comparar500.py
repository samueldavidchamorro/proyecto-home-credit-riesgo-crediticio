"""Paso 2.4: #2, #5 y #7 frente a XGBoost-500 con las mismas pruebas de documentar.py / arnes.comparar.

- Pruebas pareadas: arnes.comparar (DeLong OOF, DeLong prueba, Nadeau–Bengio, Wilcoxon; IC BCa 2000; δ de Cliff; d de Cohen).
- Holm sobre las 12 comparaciones principales (3 × 4) y Holm acumulado de 52 (40 del informe anterior + 12).
- Friedman (Iman–Davenport) y Nemenyi, con el mismo cálculo y el mismo diagrama de documentar.py.
- Criterio de «SUPERA» de documentar.py: ≥ 3 de 4 pruebas con Holm < 0,05 a favor, |δ| ≥ 0,147 (> 0),
  AUC media OOF y AUC de prueba mayores, y Nemenyi lo separa de la referencia.
Uso: python comparar500.py [500|620]
"""
import json
import os
import sys
import numpy as np
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

AQUI = os.path.dirname(os.path.abspath(__file__))
VX = os.path.dirname(AQUI)
DB = os.path.join(VX, "derivados_bstacking")
sys.path.insert(0, VX)
sys.path.insert(0, DB)
import arnes  # noqa: E402
from arnes import comparar, holm, RES  # noqa: E402

N = int(sys.argv[1]) if len(sys.argv) > 1 else 500
REF = f"XGBoost-{N}"
PR = ["delong_oof", "delong_test", "nadeau_bengio", "wilcoxon"]
NOMBRE_PR = {"delong_oof": "DeLong (OOF, rep. 0)", "delong_test": "DeLong (prueba 20 %)",
             "nadeau_bengio": "t corregida de Nadeau–Bengio (10 pliegues)", "wilcoxon": "Wilcoxon pareado (10 pliegues)"}
H0 = {"delong_oof": "AUC_cand = AUC_ref sobre las mismas filas OOF",
      "delong_test": "AUC_cand = AUC_ref sobre el mismo conjunto de prueba",
      "nadeau_bengio": "E[ΔAUC por pliegue] = 0 (varianza corregida, ratio 0,25)",
      "wilcoxon": "ΔAUC por pliegue simétrica alrededor de 0"}
CANDS = {2: "Stacking ponderado por desacuerdo", 5: "Stacking que maximiza la AUC (pares)", 7: "Boosting en el espacio de modelos"}


def pred(ruta):
    d = np.load(ruta)
    return dict(oof0=d["oof0"], test=d["test"], auc_pliegues=d["auc_pliegues"])


def friedman_cd(modelos, archivo, titulo):
    """Mismo cálculo y mismo dibujo que documentar.py."""
    nombres = list(modelos)
    A = np.column_stack([modelos[m] for m in nombres])
    Nb, k = A.shape
    R = np.apply_along_axis(lambda r: stats.rankdata(-r), 1, A)
    rm = R.mean(0)
    chi2 = 12 * Nb / (k * (k + 1)) * (np.sum(rm ** 2) - k * (k + 1) ** 2 / 4)
    p_chi = stats.chi2.sf(chi2, k - 1)
    FF = (Nb - 1) * chi2 / (Nb * (k - 1) - chi2)
    p_ff = stats.f.sf(FF, k - 1, (k - 1) * (Nb - 1))
    q = stats.studentized_range.ppf(0.95, k, np.inf) / np.sqrt(2)
    CD = q * np.sqrt(k * (k + 1) / (6 * Nb))
    orden = np.argsort(rm)
    fig, ax = plt.subplots(figsize=(9, 3.2))
    ax.set_xlim(k + 0.5, 0.5)
    ax.set_ylim(0, 1)
    ax.axhline(0.8, color="k", lw=1)
    for r in range(1, k + 1):
        ax.plot([r, r], [0.78, 0.82], color="k", lw=1)
        ax.text(r, 0.86, str(r), ha="center", fontsize=8)
    for j, i in enumerate(orden):
        yy = 0.65 - 0.08 * (j % 12)
        col = "#c0392b" if nombres[i].startswith("XGBoost") else ("#2c3e50" if nombres[i] == "bstacking" else "#2471a3")
        ax.plot([rm[i], rm[i]], [0.8, yy], color=col, lw=0.8)
        ax.plot([rm[i], k + 0.4 if j >= k / 2 else 0.6], [yy, yy], color=col, lw=0.8)
        ax.text(k + 0.45 if j >= k / 2 else 0.55, yy, f"{nombres[i]} ({rm[i]:.2f})", ha="right" if j >= k / 2 else "left",
                va="center", fontsize=8, color=col)
    ax.plot([1, 1 + CD], [0.95, 0.95], color="k", lw=2)
    ax.text(1 + CD / 2, 0.97, f"CD = {CD:.2f}", ha="center", fontsize=8)
    ax.axis("off")
    ax.set_title(titulo, fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(AQUI, archivo), dpi=160)
    return dict(modelos=nombres, rango_medio=dict(zip(nombres, rm.tolist())), N_bloques=Nb, k=k, chi2=chi2, p_chi2=p_chi,
                F_iman_davenport=FF, p_iman_davenport=p_ff, q_alpha=q, CD=CD)


def main():
    _, y = arnes.cargar()
    P = arnes.particiones()
    d = dict(ytr=y[P["tr"]], yte=y[P["te"]])
    x20 = os.path.join(RES, "pred_xgb.npz")
    xN = os.path.join(AQUI, f"pred_xgb{N}.npz")
    bst = os.path.join(RES, "pred_bstacking.npz")
    C = {n: pred(os.path.join(DB, "resultados", f"pred_cand_{n}.npz")) for n in CANDS}

    princ = {n: comparar(C[n], d, xN) for n in CANDS}
    crudos = [princ[n]["pruebas"][k]["p"] for n in CANDS for k in PR]
    h12 = holm(crudos)
    prev = [json.load(open(os.path.join(DB, "resultados", f"cand_{m}.json"), encoding="utf-8"))["vs_xgb"]["pruebas"][k]["p"]
            for m in range(1, 11) for k in PR]
    h52 = holm(prev + crudos)[40:]
    inf = {}
    for nom, a_, b_ in ((f"{REF} vs XGBoost-20", xN, x20), (f"bstacking vs {REF}", bst, xN)):
        try:
            inf[nom] = comparar(pred(a_), d, b_)
        except ValueError as e:  # predicciones (casi) idénticas: el BCa degenera; se reporta sin comparar
            pa, pb = pred(a_), pred(b_)
            inf[nom] = dict(error=f"comparación degenerada ({e}); max|Δ test| = {np.abs(pa['test'] - pb['test']).max():.2e}",
                            auc_oof_media=float(np.mean(pa["auc_pliegues"])), auc_oof_media_base=float(np.mean(pb["auc_pliegues"])),
                            dif_test=0.0, pruebas={})

    mods = {"XGBoost-20": np.load(x20)["auc_pliegues"], REF: np.load(xN)["auc_pliegues"], "bstacking": np.load(bst)["auc_pliegues"]}
    mods.update({f"#{n}": C[n]["auc_pliegues"] for n in CANDS})
    fr = friedman_cd(mods, "diagrama_cd_xgb500.png" if N == 500 else f"diagrama_cd_xgb{N}.png",
                     f"Diferencia crítica (Nemenyi, α = 0,05): AUC por pliegue, 10 pliegues (5×2), con {REF}")
    rm = fr["rango_medio"]
    fr["significativo_nemenyi_vs_ref"] = {m: bool(rm[REF] - rm[m] > fr["CD"]) for m in rm}

    # significancia práctica (mismo cálculo que documentar.py)
    prac = {}
    for nom, ruta in [("XGBoost-20", x20), (REF, xN), ("bstacking", bst)] + [(f"#{n}", os.path.join(DB, "resultados", f"pred_cand_{n}.npz")) for n in CANDS]:
        s = np.load(ruta)["test"]
        o = np.argsort(-s)
        prac[nom] = {f"top{q_}": int(d["yte"][o[:int(q_ / 100 * len(s))]].sum()) for q_ in (10, 20)}

    filas_pr, veredictos = [], {}
    i = 0
    for n in CANDS:
        c = princ[n]
        dif = C[n]["auc_pliegues"] - np.load(xN)["auc_pliegues"]
        sh = stats.shapiro(dif)
        n_sig = 0
        for k in PR:
            t = c["pruebas"][k]
            favorable = (c["dif_oof"] > 0) if k == "delong_oof" else (c["dif_test"] > 0) if k == "delong_test" else (c["dif_pliegues_media"] > 0)
            sig = h12[i] < 0.05 and favorable
            n_sig += int(sig)
            sup = {"delong_oof": "S1", "delong_test": "S2",
                   "nadeau_bengio": f"S3; Shapiro–Wilk W = {sh.statistic:.3f}, p = {sh.pvalue:.3f}",
                   "wilcoxon": f"S4; asimetría = {stats.skew(dif):+.2f}"}[k]
            filas_pr.append(dict(candidato=n, prueba=NOMBRE_PR[k], h0=H0[k], supuestos=sup, estadistico=t["estadistico"],
                                 p_crudo=t["p"], p_holm_12=float(h12[i]), p_holm_52=float(h52[i]),
                                 sig_52=bool(h52[i] < 0.05 and favorable),
                                 conclusion="Rechaza H0 a favor del candidato" if sig else
                                 ("Rechaza H0 en contra del candidato" if h12[i] < 0.05 else "No rechaza H0")))
            i += 1
        nem = fr["significativo_nemenyi_vs_ref"][f"#{n}"]
        razones = []
        if not c["auc_oof_media"] > c["auc_oof_media_base"]:
            razones.append("AUC media OOF no es mayor")
        if not c["dif_test"] > 0:
            razones.append("AUC de prueba no es mayor")
        if n_sig < 3:
            razones.append(f"solo {n_sig}/4 pruebas significativas a favor (Holm 12)")
        if not (abs(c["cliff"]) >= 0.147 and c["cliff"] > 0):
            razones.append(f"δ de Cliff = {c['cliff']:.2f} (< 0,147 o en contra)")
        if not nem:
            razones.append("Nemenyi no lo separa de la referencia")
        veredictos[n] = dict(supera=not razones, n_sig_12=n_sig,
                             n_sig_52=sum(r["sig_52"] for r in filas_pr if r["candidato"] == n),
                             nemenyi=nem, razones=razones)
    out = dict(N=N, principales={str(n): princ[n] for n in CANDS}, pruebas=filas_pr, veredictos=veredictos,
               informativas=inf, friedman=fr, practica=prac)
    json.dump(out, open(os.path.join(AQUI, f"comparacion_xgb{N}.json"), "w", encoding="utf-8"), indent=2, ensure_ascii=False, default=float)
    for n in CANDS:
        c = princ[n]
        print(f"#{n}: ΔOOF {c['auc_oof_media'] - c['auc_oof_media_base']:+.5f} Δprueba {c['dif_test']:+.5f} "
              f"Holm12 {[round(r['p_holm_12'], 4) for r in filas_pr if r['candidato'] == n]} Nemenyi {veredictos[n]['nemenyi']} "
              f"cliff {c['cliff']:.2f} -> {'SUPERA' if veredictos[n]['supera'] else 'NO SUPERA'} {veredictos[n]['razones']}")
    for k_, v in inf.items():
        print(k_, f"ΔOOF {v['auc_oof_media'] - v['auc_oof_media_base']:+.5f} Δprueba {v['dif_test']:+.5f}",
              {a: round(b["p_holm"], 4) for a, b in v["pruebas"].items()})
    print("Friedman", round(fr["chi2"], 2), fr["p_iman_davenport"], "CD", round(fr["CD"], 2), {m: round(v, 2) for m, v in rm.items()})


if __name__ == "__main__":
    main()
