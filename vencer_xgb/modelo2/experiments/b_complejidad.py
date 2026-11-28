"""Fase B.4: tiempo del meta-aprendiz del #2 al variar n (10, 25, 50, 100 %) y M (6, 12, 24) en Home Credit.

Se mide fit (IRLS completo, λ fijos: λ_w = 1, λ_Γ = 10) e inferencia sobre las filas OOF de la repetición 0
(246 005 filas; las fracciones se toman con una permutación fija, semilla 0). M miembros = los M primeros de la lista
(orden de superlearner_bstacking.json). 3 repeticiones por punto (mediana), con complejidad_elar.medir.
Salida: resultados/b_complejidad.csv y figuras/b_complejidad.png; exponente empírico con complejidad_elar.exponente_empirico.
"""
import os
import sys
import time

sys.dont_write_bytecode = True
AQUI = os.path.dirname(os.path.abspath(__file__))
M2 = os.path.dirname(AQUI)
sys.path.insert(0, os.path.join(M2, "src"))
sys.path.insert(0, os.path.join(M2, "comun_elar"))
import numpy as np            # noqa: E402
import pandas as pd           # noqa: E402
import matplotlib             # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import datos_hc as dh         # noqa: E402
from original_model import StackingDesacuerdo  # noqa: E402
import complejidad_elar as cx  # noqa: E402


def main():
    d = dh.datos()
    Mg, y = d["oof"][0], d["ytr"]
    perm = np.random.default_rng(0).permutation(len(y))
    filas = []
    for M in (6, 12, 24):
        for f in (0.10, 0.25, 0.50, 1.00):
            idx = perm[: int(f * len(y))]
            X, yy = Mg[idx, :M], y[idx]
            ts, ti, its = [], [], []
            for _ in range(3):
                t0 = time.perf_counter()
                m = StackingDesacuerdo(entrada="margenes", lam_w=1.0, lam_g=10.0).fit(X, yy)
                ts.append(time.perf_counter() - t0)
                t0 = time.perf_counter()
                m.decision_function(X)
                ti.append(time.perf_counter() - t0)
                its.append(m.n_iter_)
            filas.append(dict(M=M, p=4 * M + 4, fraccion=f, n=len(idx), t_fit_s=float(np.median(ts)),
                              t_inf_s=float(np.median(ti)), iteraciones=int(np.median(its)),
                              t_por_iter_s=float(np.median(ts)) / max(1, int(np.median(its)))))
            print(filas[-1], flush=True)
    T = pd.DataFrame(filas)
    T.to_csv(os.path.join(dh.RES_M2, "b_complejidad.csv"), index=False)
    exps = {M: cx.exponente_empirico(T[T.M == M]["n"].to_numpy(), T[T.M == M]["t_fit_s"].to_numpy()) for M in (6, 12, 24)}
    full = T[T.fraccion == 1.0]
    exp_p = cx.exponente_empirico(full["p"].to_numpy(), full["t_por_iter_s"].to_numpy())
    print("exponente en n:", exps, "exponente en p (por iteración, n completo):", exp_p)
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
    for M in (6, 12, 24):
        g = T[T.M == M]
        ax[0].loglog(g["n"], g["t_fit_s"], "o-", label=f"M = {M} (p = {4 * M + 4})")
        ax[1].loglog(g["n"], g["t_inf_s"], "o-", label=f"M = {M}")
    nn = np.array([T.n.min(), T.n.max()])
    ref = T[(T.M == 24)]["t_fit_s"].iloc[0]
    ax[0].loglog(nn, ref * nn / nn[0], "k--", lw=0.8, label="pendiente 1 (O(n))")
    ax[0].set(title="Ajuste del meta-aprendiz (IRLS completo)", xlabel="n (filas)", ylabel="segundos")
    ax[1].set(title="Inferencia (sin miembros)", xlabel="n (filas)", ylabel="segundos")
    ax[0].legend(fontsize=8)
    ax[1].legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(os.path.join(dh.FIG_M2, "b_complejidad.png"), dpi=120)
    import json
    json.dump(dict(exponente_n={str(k): v for k, v in exps.items()}, exponente_p_por_iteracion=exp_p),
              open(os.path.join(dh.RES_M2, "b_complejidad_exponentes.json"), "w"), indent=1, default=float)


if __name__ == "__main__":
    main()
