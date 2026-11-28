"""Paso 0.5: reproducir el #2 (clase Desacuerdo original) con los hiperparámetros guardados en cand_2.json.

Criterio: AUC de prueba 0,79459 ± 0,0003. Si no coincide, el script lo reporta y termina con código 1.
No se vuelve a correr Optuna: se usan los λ elegidos en cada pliegue (hp_por_pliegue) y el final (mejores_hp_final).
"""
import json
import os
import sys
import time

sys.dont_write_bytecode = True          # no escribir __pycache__ dentro de derivados_bstacking/
AQUI = os.path.dirname(os.path.abspath(__file__))
M2 = os.path.dirname(AQUI)
sys.path.insert(0, os.path.join(M2, "src"))
import numpy as np                      # noqa: E402
from sklearn.metrics import roc_auc_score   # noqa: E402
import datos_hc as dh                   # noqa: E402

sys.path.insert(0, dh.VX)               # para que modelos_meta encuentre gbdt.xp
sys.path.insert(0, dh.DB)
import modelos_meta as mm               # noqa: E402  (solo lectura; no se modifica)


def main():
    t0 = time.time()
    d = dh.datos()
    c2 = json.load(open(os.path.join(dh.DB, "resultados", "cand_2.json"), encoding="utf-8"))
    ref = np.load(os.path.join(dh.DB, "resultados", "pred_cand_2.npz"))
    ytr = d["ytr"]
    oof = [np.zeros(len(ytr)), np.zeros(len(ytr))]
    aucs = np.zeros(10)
    hp = c2["hp_por_pliegue"]
    for rep in (0, 1):
        Xall = np.hstack([dh.estandarizar(d["oof"][rep], d["oof"][rep]), d["Str"]])
        for k, (_, b) in enumerate(dh.pliegues(ytr, rep)):
            fuera = np.setdiff1d(np.arange(len(ytr)), b)
            m = mm.Desacuerdo(**hp[rep * 5 + k]).fit(Xall[fuera], ytr[fuera])
            oof[rep][b] = m.decision_function(Xall[b])
            aucs[rep * 5 + k] = roc_auc_score(ytr[b], oof[rep][b])
    Xfit = np.hstack([dh.estandarizar(d["oof"][0], d["oof"][0]), d["Str"]])
    Xte = np.hstack([dh.estandarizar(d["T"], d["oof"][0]), d["Ste"]])
    m = mm.Desacuerdo(**c2["mejores_hp_final"]).fit(Xfit, ytr)
    test = m.decision_function(Xte)
    out = dict(auc_test=float(roc_auc_score(d["yte"], test)), auc_test_guardado=c2["vs_xgb"]["auc_test"],
               auc_oof_media=float(aucs.mean()), auc_oof_media_guardado=c2["vs_xgb"]["auc_oof_media"],
               auc_oof0_pooled=float(roc_auc_score(ytr, oof[0])),
               max_abs_dif_oof0=float(np.abs(oof[0] - ref["oof0"]).max()),
               max_abs_dif_test=float(np.abs(test - ref["test"]).max()),
               max_abs_dif_auc_pliegues=float(np.abs(aucs - ref["auc_pliegues"]).max()),
               motor=("cupy" if mm.xp is not np else "numpy"), segundos=time.time() - t0)
    out["reproduce"] = bool(abs(out["auc_test"] - 0.79459) <= 3e-4)
    print(json.dumps(out, indent=2))
    json.dump(out, open(os.path.join(dh.RES_M2, "f0_reproduccion.json"), "w", encoding="utf-8"), indent=2)
    sys.exit(0 if out["reproduce"] else 1)


if __name__ == "__main__":
    main()
