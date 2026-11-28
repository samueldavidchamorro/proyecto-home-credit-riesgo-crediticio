"""COPIA de referencia_elar/src/preprocesamiento.py :: construir_preprocesador (sin cambios en la lógica).
Origen: ENTREGABLE_FINAL_ML/referencia_elar/src/preprocesamiento.py (ELAR-R, Entregable 3/4). Copiado el 2026-11-25
para el modelo #2; solo se quitó la dependencia de src.config."""
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def construir_preprocesador(cuantitativas, cualitativas) -> ColumnTransformer:
    """Mismo preprocesamiento de la linea base logistica, con salida float32.

    Rama cuantitativa: imputacion por mediana + estandarizacion.
    Rama cualitativa : imputacion por ``'Desconocido'`` + indicadoras (categorias
    con menos de 20 casos se agrupan en un nivel ``infrequent``) + estandarizacion.

    Parameters
    ----------
    cuantitativas, cualitativas : list of str

    Returns
    -------
    ColumnTransformer
    """
    rama_num = Pipeline([
        ("imputador", SimpleImputer(strategy="median")),
        ("escalador", StandardScaler()),
    ])
    rama_cat = Pipeline([
        ("imputador", SimpleImputer(strategy="constant", fill_value="Desconocido")),
        ("indicadora", OneHotEncoder(handle_unknown="infrequent_if_exist",
                                     min_frequency=20, sparse_output=False,
                                     dtype=np.float32)),
        ("escalador", StandardScaler()),
    ])
    return ColumnTransformer([("num", rama_num, list(cuantitativas)),
                              ("cat", rama_cat, list(cualitativas))],
                             sparse_threshold=0.0, verbose_feature_names_out=False)


