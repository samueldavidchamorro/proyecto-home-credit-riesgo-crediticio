"""Paso 0.3 y 0.4: historial de los 20 trials originales (desde resultados/log_ajuste_xgb.txt) y diferencia de referencias."""
import csv
import os
import re
import sys
import numpy as np
from sklearn.metrics import roc_auc_score

AQUI = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(AQUI))
from comun import cargar, particiones, RES  # noqa: E402

filas, mejor = [], -1
for linea in open(os.path.join(RES, "log_ajuste_xgb.txt"), encoding="utf-8"):
    m = re.match(r"trial (\d+) auc ([\d.]+) it (\d+)", linea)
    if m:
        t, a, it = int(m[1]), float(m[2]), int(m[3])
        mejor = max(mejor, a)
        filas.append(dict(trial=t, auc=a, it=it, mejor_acumulada=mejor))
with open(os.path.join(AQUI, "historial_20.csv"), "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=list(filas[0]))
    w.writeheader()
    w.writerows(filas)
t_mejor = max(filas, key=lambda r: r["auc"])["trial"]

_, y = cargar()
P = particiones()
x = np.load(os.path.join(RES, "pred_xgb.npz"))
ytr = y[P["tr"]]
txt = [
    f"[0.3] Historial de los 20 trials originales (log, 5 decimales): mejor AUC de diseño {max(r['auc'] for r in filas):.5f} "
    f"en el trial {t_mejor} (de 0 a 19). El estudio de Optuna original no se guardó: el log no tiene los parámetros de cada trial.",
    "[0.4] Diferencia de referencias de XGBoost (0,78973 frente a 0,79004): no es una discrepancia, son dos resúmenes "
    "distintos de las mismas predicciones (resultados/pred_xgb.npz, que no se recalculó):",
    f"      AUC OOF agregada de la repetición 0 (las 246 005 filas juntas) = {roc_auc_score(ytr, x['oof0']):.5f}  -> PROTOCOLO.md y pruebas.py",
    f"      AUC OOF agregada de la repetición 1 = {roc_auc_score(ytr, x['oof1']):.5f}",
    f"      Media de las 10 AUC por pliegue = {x['auc_pliegues'].mean():.5f}  -> informe (columna 'media ± desv.')",
    f"      AUC de prueba = {roc_auc_score(y[P['te']], x['test']):.5f} (igual en ambos)",
    "      La media por pliegue es mayor que la AUC agregada porque, al juntar los pliegues, los márgenes de 5 modelos "
    "distintos quedan en escalas un poco diferentes, y eso penaliza la AUC conjunta. No influyen pliegues, semillas ni el "
    "no determinismo de la GPU. En este informe se usan los dos resúmenes con su nombre explícito.",
]
with open(os.path.join(AQUI, "log_ajuste.txt"), "a", encoding="utf-8") as f:
    f.write("\n".join(txt) + "\n")
print("\n".join(txt))
