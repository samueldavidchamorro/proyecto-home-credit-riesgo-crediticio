"""Capa de servicio del dashboard: lectura de tablas, carga perezosa de los
modelos, prediccion calibrada y explicacion local.

El dashboard solo lee tres carpetas: ``entrega_persona3/`` (tablas de la
Persona 2), ``dashboard_data/`` (lo que escribe ``scripts/preparar_dashboard.py``)
y ``artifacts/`` (modelos serializados). Nunca ``datos/``.

Memoria (Render gratis: 512 MB): ningun ``.joblib`` se carga al importar. Los
modelos pasan por :func:`cargar_modelo`, con ``lru_cache(maxsize=2)``: nunca hay
mas de dos en memoria.
"""
from __future__ import annotations

import base64
import functools
import json
import os
import re
import sys
from math import factorial
from pathlib import Path

import numpy as np
import pandas as pd

# ``src/config.py`` busca una GPU e importa torch (6 s y ~100 MB) solo para decidir
# el motor de KNN, que el dashboard no usa. Estas dos lineas lo evitan sin tocar
# ese archivo: el dashboard predice en CPU y torch se declara "no instalado".
os.environ.setdefault("E3_SIN_GPU", "1")
sys.modules.setdefault("torch", None)

RAIZ = Path(__file__).resolve().parents[1]
P3 = RAIZ / "entrega_persona3"
DD = RAIZ / "dashboard_data"
ART = RAIZ / "artifacts"

VIVOS = ("xgboost", "logistica", "random_forest", "arbol", "naive_bayes", "svm")
DIMENSIONES = ("contrato", "ingreso", "edad", "ext1")
GRUPO_DE = {"contrato": "tipo_contrato", "ingreso": "tipo_ingreso", "edad": "edad", "ext1": "falta_ext_source_1"}


class FaltaArchivo(FileNotFoundError):
    """Un archivo que el dashboard necesita no esta en el repositorio."""


# =============================================================================
# Tablas y archivos
# =============================================================================
@functools.lru_cache(maxsize=32)
def tabla(nombre: str) -> pd.DataFrame:
    """CSV de ``entrega_persona3/``. El resultado se comparte: no modificarlo en sitio."""
    ruta = P3 / nombre
    if not ruta.is_file():
        raise FaltaArchivo(f"Falta entrega_persona3/{nombre}")
    return pd.read_csv(ruta, encoding="utf-8-sig", index_col=0 if nombre == "matriz_auc_conjuntos.csv" else None)


def existe(nombre: str) -> bool:
    return (DD / nombre).is_file()


@functools.lru_cache(maxsize=32)
def datos_csv(nombre: str, indice: bool = False) -> pd.DataFrame:
    """CSV de ``dashboard_data/``. El resultado se comparte: no modificarlo en sitio."""
    if not existe(nombre):
        raise FaltaArchivo(f"Falta dashboard_data/{nombre}. Ejecute scripts/preparar_dashboard.py.")
    return pd.read_csv(DD / nombre, index_col=0 if indice else None, keep_default_na=False,
                       na_values=[""] if indice else None)


@functools.lru_cache(maxsize=16)
def datos_json(nombre: str) -> dict:
    if not existe(nombre):
        raise FaltaArchivo(f"Falta dashboard_data/{nombre}. Ejecute scripts/preparar_dashboard.py.")
    return json.loads((DD / nombre).read_text(encoding="utf-8"))


def resumen() -> dict:
    """``resumen.json`` o un diccionario vacio si aun no se ha preparado nada."""
    try:
        return datos_json("resumen.json")
    except FaltaArchivo:
        return {}


@functools.lru_cache(maxsize=1)
def metadatos() -> dict:
    """``artifacts/metadata.json`` sin el esquema de entrada (que pesa medio mega)."""
    ruta = ART / "metadata.json"
    if not ruta.is_file():
        raise FaltaArchivo("Falta artifacts/metadata.json")
    crudo = json.loads(ruta.read_text(encoding="utf-8"))
    return {k: ({a: b for a, b in v.items() if a != "esquema_entrada"} if isinstance(v, dict) else v)
            for k, v in crudo.items()}


@functools.lru_cache(maxsize=1)
def entradas_igualdad() -> int | None:
    """Numero de entradas de la comparacion en igualdad de condiciones, leido de DATA_STATEMENT.md."""
    try:
        texto = (RAIZ / "DATA_STATEMENT.md").read_text(encoding="utf-8")
        m = re.search(r"\|\s*Entradas\s*\|[^|]*?=\s*(\d+)", texto)
        return int(m.group(1)) if m else None
    except Exception:
        return None


@functools.lru_cache(maxsize=1)
def imagen_cd() -> str | None:
    """``diagrama_cd.png`` como URI de datos (Dash solo sirve lo que hay en assets/)."""
    ruta = P3 / "diagrama_cd.png"
    if not ruta.is_file():
        return None
    return "data:image/png;base64," + base64.b64encode(ruta.read_bytes()).decode("ascii")


def memoria_mb() -> float | None:
    try:
        import os

        import psutil
        return psutil.Process(os.getpid()).memory_info().rss / 2 ** 20
    except Exception:
        return None


def filtrar(df: pd.DataFrame, filtros: dict) -> pd.DataFrame:
    """Filas de una tabla por celdas que cumplen los filtros (``None`` o ``'todos'`` = sin filtro)."""
    mascara = np.ones(len(df), bool)
    for dim in DIMENSIONES:
        v = filtros.get(dim)
        if v and v != "todos" and dim in df:
            mascara &= (df[dim].astype(str) == str(v)).to_numpy()
    return df[mascara]


# =============================================================================
# Modelos, calibracion y prediccion conforme
# =============================================================================
@functools.lru_cache(maxsize=2)
def cargar_modelo(nombre: str):
    """Carga perezosa de un artefacto. Como mucho dos modelos viven en memoria."""
    import joblib
    ruta = ART / f"{nombre}.joblib"
    if not ruta.is_file():
        raise FaltaArchivo(f"Falta artifacts/{nombre}.joblib")
    m = joblib.load(ruta)
    est = m.estimador
    if hasattr(est, "get_booster"):                 # los modelos se entrenaron en GPU; aqui se predice en CPU
        try:
            est.set_params(device="cpu")
            est.get_booster().set_param({"device": "cpu"})
        except Exception:
            pass
    return m


@functools.lru_cache(maxsize=8)
def calibrador(nombre: str) -> dict | None:
    """Calibrador isotonico y cuantiles conformes de un modelo, o ``None`` si no se ha preparado."""
    import joblib
    ruta = DD / "calibradores" / f"{nombre}.joblib"
    return joblib.load(ruta) if ruta.is_file() else None


def aplicar_isotonica(cal: dict, s) -> np.ndarray:
    """La isotonica es una funcion escalonada: basta interpolar sus nodos."""
    return np.interp(np.asarray(s, float), cal["x"], cal["y"])


def etiqueta_conforme(cal: dict, p: float) -> str:
    """Conjunto de prediccion Mondrian al 90 % traducido a una etiqueta."""
    alto, bajo = (1 - p) <= cal["q1"], p <= cal["q0"]
    return "incierto" if (alto and bajo) else ("riesgo alto" if alto else ("riesgo bajo" if bajo else "sin etiqueta"))


def zona_incierta(cal: dict) -> tuple:
    """Tramo de probabilidad calibrada en el que el conjunto conforme contiene las dos clases."""
    return max(0.0, 1 - cal["q1"]), min(1.0, cal["q0"])


@functools.lru_cache(maxsize=8)
def _grupos(nombre: str) -> tuple:
    """Variable original a la que pertenece cada columna de la matriz del modelo."""
    m = cargar_modelo(nombre)
    nombres = [str(c) for c in m.preprocesador.get_feature_names_out()]
    directas = set(m.cuantitativas)

    def original(c):
        if c in directas:
            return c
        cand = [o for o in m.cualitativas if c.startswith(o + "_")]
        return max(cand, key=len) if cand else c
    return tuple(original(c) for c in nombres)


def shap_arbol(arbol, x: np.ndarray) -> tuple:
    """Valores SHAP exactos (dependientes de la ruta, como ``TreeExplainer``) de un
    arbol de scikit-learn, para la probabilidad de la clase positiva.

    Para cada hoja, el juego es un producto sobre las variables de su ruta: cada
    variable aporta ``a`` (1 si la solicitud sigue la rama, 0 si no) cuando se
    conoce y ``b`` (proporcion de casos que siguen la rama) cuando no. El valor de
    Shapley de un juego producto se obtiene de los coeficientes de un polinomio,
    y el del arbol es la suma sobre las hojas.
    """
    t = arbol.tree_
    izq, der, var, corte, peso = t.children_left, t.children_right, t.feature, t.threshold, t.weighted_n_node_samples
    valor = t.value[:, 0, :]
    valor = valor[:, 1] / valor.sum(axis=1)
    phi = np.zeros(x.shape[0])
    pila = [(0, {})]
    while pila:
        nodo, cond = pila.pop()
        if izq[nodo] == -1:                                          # hoja
            vs = list(cond)
            d = len(vs)
            a = np.array([cond[v][0] for v in vs])
            b = np.array([cond[v][1] for v in vs])
            w = [factorial(s) * factorial(d - s - 1) / factorial(d) for s in range(d)]
            for i in range(d):
                if a[i] == b[i]:
                    continue
                pol = np.array([1.0])
                for k in range(d):
                    if k != i:
                        pol = np.convolve(pol, [b[k], a[k]])
                phi[vs[i]] += valor[nodo] * (a[i] - b[i]) * float(np.dot(pol, w))
            continue
        v = var[nodo]
        va_izq = bool(x[v] <= corte[nodo])
        for hijo, sigue in ((izq[nodo], va_izq), (der[nodo], not va_izq)):
            a0, b0 = cond.get(v, (1.0, 1.0))
            nuevo = dict(cond)
            nuevo[v] = (a0 * float(sigue), b0 * peso[hijo] / peso[nodo])
            pila.append((hijo, nuevo))
    return phi, float(valor[0])


def _contribuciones(nombre: str, m, A: np.ndarray):
    """(phi por columna de la matriz, valor base, escala, metodo) o ``None`` si el modelo no tiene explicacion exacta."""
    est = m.estimador
    if hasattr(est, "get_booster"):
        import xgboost as xgb
        # mismas rondas que usa predict_proba (hasta la mejor iteracion de la parada temprana)
        mejor = getattr(est, "best_iteration", None)
        rondas = (0, int(mejor) + 1) if mejor is not None else (0, 0)
        con = est.get_booster().predict(xgb.DMatrix(A), pred_contribs=True, iteration_range=rondas)[0]
        return con[:-1].astype(float), float(con[-1]), "logit", "TreeSHAP exacto de XGBoost (pred_contribs), equivalente a TreeExplainer"
    if hasattr(est, "coef_") and not hasattr(est, "steps"):
        # el fondo es el desarrollo estandarizado (media 0), asi que phi = coeficiente x valor
        return (est.coef_[0] * A[0]).astype(float), float(est.intercept_[0]), "logit", "forma cerrada lineal, equivalente a LinearExplainer"
    if hasattr(est, "tree_"):
        phi, base = shap_arbol(est, A[0].astype(float))
        return phi, base, "probabilidad sin calibrar", "TreeSHAP exacto dependiente de la ruta, equivalente a TreeExplainer"
    return None


def formulario() -> dict:
    return datos_json("formulario.json")


def validar(valores: dict) -> list:
    """Mensajes de error de las entradas del formulario (lista vacia si todo es valido)."""
    errores = []
    for campo in formulario()["campos"]:
        v = valores.get(campo["columna"])
        if campo["tipo"] == "categorica":
            if v not in campo["niveles"]:
                errores.append(f"{campo['etiqueta']}: elija una opción de la lista.")
            continue
        lo, hi = rango_visible(campo)
        if v is None or v == "" or not np.isfinite(float(v)):
            errores.append(f"{campo['etiqueta']}: escriba un número entre {lo:,.{campo['decimales']}f} y "
                           f"{hi:,.{campo['decimales']}f} (el campo está vacío o fuera de ese rango).")
        elif not (lo - 1e-9 <= float(v) <= hi + 1e-9):
            errores.append(f"{campo['etiqueta']}: {float(v):,.{campo['decimales']}f} está fuera del rango "
                           f"{lo:,.{campo['decimales']}f} a {hi:,.{campo['decimales']}f}.")
    return errores


def rango_visible(campo: dict) -> tuple:
    """Rango del campo en las unidades que ve el usuario (anios en vez de dias negativos, etc.)."""
    a, b = campo["min"] * campo["factor"], campo["max"] * campo["factor"]
    d = campo["decimales"]
    return (round(min(a, b), d), round(max(a, b), d))


def valor_visible(campo: dict, crudo: float | None = None) -> float:
    v = campo["defecto"] if crudo is None else crudo
    lo, hi = rango_visible(campo)
    return float(np.clip(round(v * campo["factor"], campo["decimales"]), lo, hi))


def predecir(nombre: str, valores: dict) -> dict:
    """Prediccion en vivo de un modelo del E3 sobre el perfil base editado.

    ``valores`` trae lo que el usuario escribio, en unidades visibles. Devuelve el
    puntaje crudo, la probabilidad isotonica, la decision con el umbral de coste,
    la etiqueta conforme y las contribuciones de las variables del formulario.
    """
    from . import modelos as mod
    if nombre not in VIVOS:
        raise ValueError(f"El modelo {nombre} no está disponible para predicción en vivo.")
    campos = formulario()["campos"]
    fila = dict(datos_json("perfil_base.json")["valores"])
    for campo in campos:
        v = valores[campo["columna"]]
        fila[campo["columna"]] = v if campo["tipo"] == "categorica" else float(v) / campo["factor"]
    m = cargar_modelo(nombre)
    X = pd.DataFrame([fila])[m.columnas_entrada]
    A = m.matriz(X)
    s = float(mod.puntuar(m.estimador, A, "clasificacion")[0])
    umbral = float(metadatos()[nombre]["umbral_coste"])
    salida = {"modelo": nombre, "puntaje": s, "umbral": umbral, "decision": int(s >= umbral),
              "es_probabilidad": bool(m.es_probabilidad), "calibrada": None, "umbral_calibrado": None,
              "conformal": None, "zona_incierta": None, "calibrador": None, "shap": None}
    cal = calibrador(nombre)
    if cal is not None:
        p = float(aplicar_isotonica(cal, s))
        salida.update(calibrada=p, umbral_calibrado=float(aplicar_isotonica(cal, umbral)),
                      conformal=etiqueta_conforme(cal, p), zona_incierta=zona_incierta(cal),
                      calibrador={"n": cal.get("n"), "fuente": cal.get("fuente")})
    con = _contribuciones(nombre, m, A)
    if con is not None:
        phi, base, escala, metodo = con
        por_variable = pd.Series(phi).groupby(np.asarray(_grupos(nombre))).sum()
        items = [(c["etiqueta"], float(por_variable.get(c["columna"], 0.0))) for c in campos]
        resto = float(por_variable.sum() - sum(v for _, v in items))
        items = sorted(items, key=lambda t: -abs(t[1])) + [("Resto del perfil base", resto)]
        salida["shap"] = {"items": items, "base": base, "escala": escala, "metodo": metodo,
                          "total": base + float(por_variable.sum())}
    return salida
