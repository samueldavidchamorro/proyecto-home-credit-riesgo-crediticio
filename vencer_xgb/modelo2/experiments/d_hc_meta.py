"""Fase D (Home Credit): el #2 con la clase StackingDesacuerdo y sus ablaciones A0–A4, sobre los márgenes de los 24 miembros.

Arnés de bstacking (mismos pliegues 5×2, misma prueba del 20 %), con una corrección respecto de derivados_bstacking:
la estandarización de los márgenes (μ, s) y la de u(x) se ajustan SOLO con las filas OOF fuera del pliegue k
(StackingDesacuerdo(entrada="margenes") las calcula en fit). Hiperparámetros: TPE 20 trials por pliegue (meta_m2).
Salida: resultados/hc/pred_<A0..A4>.npz (oof0, oof1, test, auc_pliegues) y meta_<A?>.json (hp por pliegue, tiempos).
"""
import json
import os
import sys
import time

sys.dont_write_bytecode = True
AQUI = os.path.dirname(os.path.abspath(__file__))
M2 = os.path.dirname(AQUI)
sys.path.insert(0, os.path.join(M2, "src"))
import numpy as np                        # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402
import datos_hc as dh                     # noqa: E402
import meta_m2                            # noqa: E402

SALIDA = os.path.join(M2, "resultados", "hc")
os.makedirs(SALIDA, exist_ok=True)


def main(variantes):
    d = dh.datos()
    ytr, yte = d["ytr"], d["yte"]
    log_r = os.path.join(M2, "logs", "D_hc_meta.log")

    def log(s):
        linea = f"{time.strftime('%Y-%m-%d %H:%M:%S')} {s}"
        print(linea, flush=True)
        open(log_r, "a", encoding="utf-8").write(linea + "\n")
    for var in variantes:
        ruta = os.path.join(SALIDA, f"pred_{var}.npz")
        if os.path.exists(ruta):
            continue
        oof = [np.zeros(len(ytr)), np.zeros(len(ytr))]
        aucs = np.zeros(10)
        hps, t_fit, t_inf, trials = [], 0.0, 0.0, 0
        for rep in (0, 1):
            Mg = d["oof"][rep]
            for k, (_, b) in enumerate(dh.pliegues(ytr, rep)):
                fuera = np.setdiff1d(np.arange(len(ytr)), b)
                t0 = time.time()
                m, hp, nt = meta_m2.ajustar_variante(var, Mg[fuera], ytr[fuera])
                t_fit += time.time() - t0
                t0 = time.time()
                oof[rep][b] = m.decision_function(Mg[b])
                t_inf += time.time() - t0
                aucs[rep * 5 + k] = roc_auc_score(ytr[b], oof[rep][b])
                hps.append(hp)
                trials += nt
                log(f"{var} rep {rep} pliegue {k}: AUC {aucs[rep * 5 + k]:.5f} hp={hp}")
        t0 = time.time()
        m, hp, nt = meta_m2.ajustar_variante(var, d["oof"][0], ytr)
        t_fit += time.time() - t0
        trials += nt
        test = m.decision_function(d["T"])
        np.savez(ruta, oof0=oof[0], oof1=oof[1], test=test, auc_pliegues=aucs)
        extra = {}
        if hasattr(m, "theta_"):
            extra = dict(theta=m.theta_.tolist(), n_iter=int(m.n_iter_), historial=m.historial_perdida_.tolist())
        json.dump(dict(variante=var, hp_pliegues=hps, hp_final=hp, trials=trials, t_ajuste_s=t_fit, t_inferencia_s=t_inf,
                       auc_media=float(aucs.mean()), auc_test=float(roc_auc_score(yte, test)), **extra),
                  open(os.path.join(SALIDA, f"meta_{var}.json"), "w", encoding="utf-8"), indent=1)
        log(f"{var}: AUC media {aucs.mean():.5f}  prueba {roc_auc_score(yte, test):.5f}  ({t_fit:.0f}s, {trials} trials)")
        if var == "A4":   # modelo final para interpretabilidad, calibración y robustez
            import pickle
            pickle.dump(m, open(os.path.join(SALIDA, "modelo_A4_final.pkl"), "wb"))


if __name__ == "__main__":
    main(sys.argv[1:] or ["A0", "A1", "A2", "A4", "A3"])
