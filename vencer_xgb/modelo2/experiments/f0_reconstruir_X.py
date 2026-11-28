"""Reconstruye la matriz de Home Credit (787 variables) con vencer_xgb/features.py SIN modificarlo.

Motivo: vencer_xgb/cache/X.npy existe en el PC del equipo (968 MB), pero la sesión de esta corrida no tenía shell en ese PC
y su canal de copia admite archivos de hasta 400 MB; se copiaron los parquet de datos/cache/ y se reconstruyó X aquí.
Salida: modelo2/cache_hc/X.npy (float32), y.npy, ids.npy, columnas.json. Se verifica que y, ids y columnas coincidan
EXACTAMENTE con vencer_xgb/cache/ y que las 6 variables laterales coincidan con derivados_bstacking/cache_laterales.npy.
"""
import json, os, sys
sys.dont_write_bytecode = True
AQUI = os.path.dirname(os.path.abspath(__file__))
M2 = os.path.dirname(AQUI); VX = os.path.dirname(M2)
sys.path.insert(0, VX)
import numpy as np
import features
features.SALIDA = os.path.join(M2, "cache_hc")
if not os.path.exists(os.path.join(features.SALIDA, "X.npy")):
    features.construir()
C = os.path.join(VX, "cache")
ok_y = np.array_equal(np.load(os.path.join(features.SALIDA, "y.npy")), np.load(os.path.join(C, "y.npy")))
ok_id = np.array_equal(np.load(os.path.join(features.SALIDA, "ids.npy"), allow_pickle=True), np.load(os.path.join(C, "ids.npy"), allow_pickle=True))
c1 = json.load(open(os.path.join(features.SALIDA, "columnas.json"))); c0 = json.load(open(os.path.join(C, "columnas.json")))
X = np.load(os.path.join(features.SALIDA, "X.npy"), mmap_mode="r")
S = np.load(os.path.join(VX, "derivados_bstacking", "cache_laterales.npy"))
idx = [c1.index(c) for c in ["EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3", "AMT_CREDIT", "AMT_INCOME_TOTAL", "AMT_ANNUITY"]]
A = np.asarray(X[:, idx], dtype=np.float64)
ok_lat = bool(np.allclose(A, S[:, :6], equal_nan=True))
out = dict(forma=list(X.shape), y_igual=bool(ok_y), ids_iguales=bool(ok_id), columnas_iguales=(c1 == c0), laterales_iguales=ok_lat)
print(out)
json.dump(out, open(os.path.join(M2, "resultados", "f0_reconstruccion_X.json"), "w"), indent=2)
