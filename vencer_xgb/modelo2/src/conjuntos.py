"""Conjuntos adicionales (los mismos 3 de ELAR-R, OpenML) y su preprocesamiento.

Fuente: OpenML (Vanschoren et al., 2014), los mismos identificadores que ELAR-R (cap. 7.1 de Entregable4):
- German credit   OpenML 31     credit-g.arff.gz                       objetivo: class == 'bad'  (30 %)
- Taiwan default  OpenML 42477  default-of-credit-card-clients.arff.gz  objetivo: y == '1'       (22 %); se quita `id`
- Bank marketing  OpenML 1461   bank-marketing.arff.gz                  objetivo: Class == '2'   (11,7 %)
Los .arff.gz están en ENTREGABLE_FINAL_ML/datos/adicionales/ (ver DESVIACIONES.md sobre su obtención).
Los tipos (numérico / nominal) son los declarados en el ARFF de OpenML.

Preprocesamiento: el de ELAR-R (src/preprocesamiento.construir_preprocesador, copiado en comun_elar/), ajustado
SOLO con el entrenamiento de cada pliegue: mediana + estandarización (numéricas); 'Desconocido' + one-hot
(niveles con < 20 casos agrupados) + estandarización (nominales). Es el mismo para todos los modelos.
"""
import gzip
import io
import os

import numpy as np
import pandas as pd
from scipy.io import arff
from sklearn.model_selection import StratifiedKFold

AQUI = os.path.dirname(os.path.abspath(__file__))
RAIZ = os.path.abspath(os.path.join(AQUI, "..", "..", ".."))       # ENTREGABLE_FINAL_ML
DIR_ADIC = os.path.join(RAIZ, "datos", "adicionales")

CONJUNTOS = {  # mismo orden y claves que theme.CONJUNTOS de ELAR-R
    "german_credit": dict(archivo="credit-g.arff.gz", objetivo="class", positivo=b"bad", quitar=[], openml=31),
    "taiwan_default": dict(archivo="default-of-credit-card-clients.arff.gz", objetivo="y", positivo=b"1",
                           quitar=["id"], openml=42477),
    "bank_marketing": dict(archivo="bank-marketing.arff.gz", objetivo="Class", positivo=b"2", quitar=[], openml=1461),
}
SEMILLAS_EXTERNAS = (0, 1, 2, 3, 4)       # ELAR-R: 5 repeticiones × 2 pliegues estratificados


def cargar(nombre):
    """Devuelve (X DataFrame crudo, y int8, columnas numéricas, columnas nominales)."""
    c = CONJUNTOS[nombre]
    ruta = os.path.join(DIR_ADIC, c["archivo"])
    if not os.path.exists(ruta):
        raise FileNotFoundError(f"Falta {ruta}: copie el ARFF de OpenML {c['openml']} en datos/adicionales/")
    with gzip.open(ruta, "rt", encoding="utf-8") as f:
        datos, meta = arff.loadarff(io.StringIO(f.read()))
    df = pd.DataFrame(datos)
    y = (df[c["objetivo"]] == c["positivo"]).astype(np.int8).to_numpy()
    tipos = dict(zip(meta.names(), meta.types()))
    cols = [n for n in meta.names() if n != c["objetivo"] and n not in c["quitar"]]
    X = df[cols].copy()
    cuali = [n for n in cols if tipos[n] == "nominal"]
    for n in cuali:
        X[n] = X[n].map(lambda b: b.decode("utf-8") if isinstance(b, bytes) else b).replace("?", np.nan)
    cuanti = [n for n in cols if n not in cuali]
    X[cuanti] = X[cuanti].astype(np.float64)
    return X, y, cuanti, cuali


def particiones_externas(y):
    """10 particiones externas: para s en 0..4, StratifiedKFold(2, shuffle=True, random_state=s)."""
    out = []
    for s in SEMILLAS_EXTERNAS:
        for k, (a, b) in enumerate(StratifiedKFold(2, shuffle=True, random_state=s).split(np.zeros(len(y)), y)):
            out.append(dict(rep=s, pliegue=k, tr=a, va=b))
    return out


def preprocesar(X_tr, X_va, cuanti, cuali):
    """Ajusta el preprocesador de ELAR-R con X_tr y transforma ambos (float32, sin NaN)."""
    import sys
    sys.path.insert(0, os.path.join(os.path.dirname(AQUI), "comun_elar"))
    from preprocesamiento_elar import construir_preprocesador
    pre = construir_preprocesador(cuanti, cuali).fit(X_tr)
    return (np.asarray(pre.transform(X_tr), dtype=np.float32), np.asarray(pre.transform(X_va), dtype=np.float32))
