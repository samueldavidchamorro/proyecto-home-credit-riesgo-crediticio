"""Artefactos serializados del Entregable 4 (bloque B de la guia).

Cada artefacto es un :class:`ModeloRiesgo`: el preprocesamiento ya ajustado y el
modelo ya ajustado, juntos, para que quien lo cargue (el dashboard de la
Persona 3, una prueba de ida y vuelta) entregue las columnas **crudas** del
conjunto de modelado (``datos/desarrollo.parquet``) y reciba el puntaje.

Uso::

    import joblib
    m = joblib.load("artifacts/xgboost.joblib")
    p = m.predict_proba(X)[:, 1]      # X: DataFrame con m.columnas_entrada
    clase = m.predict(X)              # 1 = incumple, con el umbral de coste del E3

Para ELAR-R, ``X`` lleva ademas las 83 variables de ``datos/variables_iv.parquet``
(misma fila de ``application_train``); el vecindario se calcula dentro.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import modelos as mod
from . import preprocesamiento as prep


class ModeloRiesgo:
    """Preprocesador + modelo ajustados, con la misma interfaz para los 8 modelos.

    Parameters
    ----------
    nombre : str
        ``'xgboost'``, ``'logistica'``, ..., ``'elar_r'``.
    preprocesador : ColumnTransformer
        Ajustado sobre todo el desarrollo (mismo del E3).
    estimador : objeto ajustado
        Modelo final.
    cuantitativas, cualitativas : list of str
        Columnas de entrada (en este orden).
    umbral : float or None
        Umbral de decision por coste elegido en el E3 (mediana de los pliegues).
    es_probabilidad : bool
        False para SVM (devuelve un puntaje de decision, no una probabilidad).
    vecindario : CodificadorVecindario or None
        Solo ELAR-R: tasa de mora de los vecinos, ajustada con el desarrollo.
    columnas_vecindario : tuple of str
        Columnas que usa el vecindario.
    col_vecindario : str
        Nombre de la columna que agrega el vecindario.
    """

    def __init__(self, nombre, preprocesador, estimador, cuantitativas, cualitativas,
                 umbral=None, es_probabilidad=True, vecindario=None,
                 columnas_vecindario=(), col_vecindario=None):
        self.nombre = nombre
        self.preprocesador = preprocesador
        self.estimador = estimador
        self.cuantitativas = list(cuantitativas)
        self.cualitativas = list(cualitativas)
        self.umbral = umbral
        self.es_probabilidad = bool(es_probabilidad)
        self.vecindario = vecindario
        self.columnas_vecindario = tuple(columnas_vecindario)
        self.col_vecindario = col_vecindario

    @property
    def columnas_entrada(self) -> list:
        return self.cuantitativas + self.cualitativas

    def _tipos(self, X: pd.DataFrame) -> pd.DataFrame:
        """Mismos tipos que ``datos.cargar_traspaso`` (object con NaN; float32)."""
        faltan = [c for c in self.columnas_entrada if c not in X.columns]
        if faltan:
            raise ValueError(f"Faltan {len(faltan)} columnas de entrada, p. ej. {faltan[:5]}")
        X = X[self.columnas_entrada].copy()
        for c in self.cualitativas:
            X[c] = X[c].astype(object).where(X[c].notna(), np.nan)
        for c in self.cuantitativas:
            if X[c].dtype == "float64":
                X[c] = X[c].astype("float32")
        return X

    def matriz(self, X: pd.DataFrame) -> np.ndarray:
        """Entrada cruda -> matriz preprocesada (float32)."""
        X = self._tipos(X)
        if self.vecindario is not None:
            v = self.vecindario.transform(X[list(self.columnas_vecindario)].to_numpy(np.float64))
            X = X.assign(**{self.col_vecindario: v.astype(np.float32)})
        return prep.transformar_por_bloques(self.preprocesador, X)

    def puntaje(self, X: pd.DataFrame) -> np.ndarray:
        """Puntaje de riesgo (mayor = mas riesgo). Probabilidad salvo en SVM y ELAR-R (logit)."""
        A = self.matriz(X)
        if self.nombre.startswith("elar"):
            return np.asarray(self.estimador.decision_function(A), dtype=np.float64)
        return mod.puntuar(self.estimador, A, "clasificacion")

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        if self.nombre.startswith("elar"):
            return np.asarray(self.estimador.predict_proba(self.matriz(X)), dtype=np.float64)
        if not self.es_probabilidad:
            raise AttributeError(f"{self.nombre} no entrega probabilidades; use puntaje()")
        p = self.puntaje(X)
        return np.column_stack([1.0 - p, p])

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Clase con el umbral de coste del E3 (1 = incumple)."""
        if self.nombre.startswith("elar"):
            return np.asarray(self.estimador.predict(self.matriz(X)), dtype=int)
        s = self.puntaje(X)
        u = self.umbral if self.umbral is not None else (0.5 if self.es_probabilidad else 0.0)
        return (s >= u).astype(int)
