"""Ingenieria de variables al estilo de la solucion ganadora de Home Credit (2018).

Referencia: Tunguz, Grellier, Jahrer, Silogram, RDizzl3 y Lin, "1st Place
Solution", Kaggle, 2018 (equipo Home Aloan). De su informe se toman las
familias de variables que ellos reportan como mas utiles; no se copia codigo
(no lo publicaron) y todo se programa aqui con NumPy, pandas y SciPy.

Dos tipos de variables
----------------------
1. **Deterministas, sin la etiqueta** (:func:`construir_variables`). Se calculan
   una sola vez por solicitante a partir de su propia fila y de su propio
   historial en las tablas secundarias. No usan ``TARGET`` ni informacion de
   otros solicitantes, asi que no pueden filtrar la etiqueta entre pliegues.

   * A. Columnas recuperadas de ``application_train`` que el embudo del E2
     excluyo (``AMT_CREDIT``, ``AMT_GOODS_PRICE``, ``EXT_SOURCE_1``,
     ``EXT_SOURCE_3``) y cocientes financieros: credito/cuota (plazo
     implicito), credito/precio del bien, enganche, cuota/ingreso,
     credito/ingreso, resumenes de las tres fuentes externas, divisiones por
     ``EXT_SOURCE_3``, edad entera y ``REGION_POPULATION_RELATIVE`` como
     categoria (``region_id`` del informe).
   * B. Buro: deuda/credito total, ``DAYS_CREDIT`` del credito activo mas
     reciente, numero de creditos activos y deuda y mora activas.
   * C. Solicitudes previas: tasa de interes anual implicita
     (cuota x plazo / credito), producto y estado de la solicitud mas
     reciente, y agregados de las ultimas 3 y 5 solicitudes.
   * D. Cuotas: ``installment_payment_ratio_1000``, cuota actual / cuota
     maxima historica, y mora y pago parcial en ventanas de 90, 180 y 365 dias
     y en las ultimas 3 y 5 cuotas.
   * E. POS: mora de los ultimos 12 meses y cuotas pendientes del contrato
     mas reciente.
   * F. Tarjeta de credito (tabla excluida en el E2): utilizacion
     saldo/limite global y de los ultimos 6 y 12 meses, mora, disposiciones y
     pago frente al minimo.

2. **Supervisada, con la etiqueta** (:class:`CodificadorVecindario`): la tasa de
   mora de los ``k = 500`` vecinos mas cercanos en el espacio de las tres
   fuentes externas y el cociente credito/cuota (``neighbors_target_mean_500``,
   la variable mas importante del informe ganador). Se ajusta **dentro** de
   cada entrenamiento, con *cross-fitting*: cada fila de entrenamiento recibe la
   tasa de vecinos de los otros pliegues internos, y las filas nuevas la de
   todo el entrenamiento. Asi ninguna fila ve su propia etiqueta.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

__all__ = ["construir_variables", "CodificadorVecindario", "COLUMNAS_VECINDARIO",
           "CATEGORICAS_IV"]

COLUMNAS_VECINDARIO = ("EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3", "IV_CREDITO_CUOTA")
CATEGORICAS_IV = ("IV_REGION_ID", "IV_PREV_ULT_PRODUCTO", "IV_PREV_ULT_ESTADO")

# Enmienda E2 ("igualdad de condiciones"): variables nuevas que reciben TODOS los
# modelos. Regla declarada: se conservan columnas recuperadas, sumas, conteos,
# promedios, maximos, ventanas de tiempo, ultimas k solicitudes y categorias; se
# excluyen todos los cocientes y combinaciones de columnas hechos a mano
# (credito/cuota, utilizacion, tasas de interes, razones de pago, resumenes de
# las fuentes externas, etc.) y la tasa de vecinos como entrada.
COLUMNAS_COMUNES = (
    "AMT_CREDIT", "AMT_GOODS_PRICE", "EXT_SOURCE_1", "EXT_SOURCE_3",
    "IV_EDAD_ANIOS", "IV_REGION_ID",
    "IV_BURO_ULT_ACTIVO_DAYS_CREDIT", "IV_BURO_N_ACTIVOS", "IV_BURO_DEUDA_ACTIVA",
    "IV_BURO_VENCIDO_ACTIVO",
    "IV_PREV_ULT_DAYS_DECISION", "IV_PREV_ULT_PRODUCTO", "IV_PREV_ULT_ESTADO",
    "IV_PREV_ULT3_CUOTA_MEDIA", "IV_PREV_ULT3_CREDITO_MEDIO", "IV_PREV_ULT3_PLAZO_MEDIO",
    "IV_PREV_ULT3_RECHAZOS", "IV_PREV_ULT5_CUOTA_MEDIA", "IV_PREV_ULT5_CREDITO_MEDIO",
    "IV_PREV_ULT5_PLAZO_MEDIO", "IV_PREV_ULT5_RECHAZOS",
    "IV_INS_CUOTA_MAX", "IV_INS_DIF_PAGO_1000",
    "IV_INS_90D_TARDE", "IV_INS_90D_ATRASO_MEDIO", "IV_INS_90D_PARCIAL",
    "IV_INS_180D_TARDE", "IV_INS_180D_ATRASO_MEDIO", "IV_INS_180D_PARCIAL",
    "IV_INS_365D_TARDE", "IV_INS_365D_ATRASO_MEDIO", "IV_INS_365D_PARCIAL",
    "IV_INS_ULT3_TARDE", "IV_INS_ULT5_TARDE",
    "IV_POS_12M_DPD_MEDIO", "IV_POS_12M_DPD_DEF_MAX", "IV_POS_12M_MESES_MORA",
    "IV_POS_ULT_CUOTAS_PENDIENTES",
    "IV_TC_N_TARJETAS", "IV_TC_DPD_MAX", "IV_TC_6M_DISPOSICIONES", "IV_TC_6M_DPD_MEDIO",
    "IV_TC_12M_DISPOSICIONES", "IV_TC_12M_DPD_MEDIO", "IV_TC_ULT_SALDO",
)
_DIA_ANOMALO = 365243


def _div(a, b):
    """Cociente con NaN cuando el denominador es 0 o falta (conserva el indice)."""
    if isinstance(a, pd.Series) or isinstance(b, pd.Series):
        a = a if isinstance(a, pd.Series) else pd.Series(a, index=b.index)
        b = b if isinstance(b, pd.Series) else pd.Series(b, index=a.index)
        a, b = a.astype(np.float64).align(b.astype(np.float64))
        with np.errstate(divide="ignore", invalid="ignore"):
            r = a / b
        return r.where(np.isfinite(r))
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        r = a / b
    r[~np.isfinite(r)] = np.nan
    return r


def _ultimos(df, clave, orden, n, ascendente=False):
    """Las ``n`` filas mas recientes por ``clave`` segun ``orden``."""
    d = df.sort_values([clave, orden], ascending=[True, ascendente])
    return d.groupby(clave, sort=False).head(n)


# =============================================================================
# A. Solicitud actual
# =============================================================================
def _aplicacion(app):
    out = pd.DataFrame(index=app.index)
    for c in ("AMT_CREDIT", "AMT_GOODS_PRICE", "EXT_SOURCE_1", "EXT_SOURCE_3"):
        out[c] = app[c].astype(np.float64)
    cred, cuota = app["AMT_CREDIT"], app["AMT_ANNUITY"]
    precio, ingreso = app["AMT_GOODS_PRICE"], app["AMT_INCOME_TOTAL"]
    out["IV_CREDITO_CUOTA"] = _div(cred, cuota)
    out["IV_CREDITO_PRECIO"] = _div(cred, precio)
    out["IV_ENGANCHE"] = (precio - cred).astype(np.float64)
    out["IV_CUOTA_INGRESO"] = _div(cuota, ingreso)
    out["IV_CREDITO_INGRESO"] = _div(cred, ingreso)
    ext = app[["EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3"]].astype(np.float64)
    out["IV_EXT_MEDIA"] = ext.mean(axis=1)
    out["IV_EXT_MIN"] = ext.min(axis=1)
    out["IV_EXT_MAX"] = ext.max(axis=1)
    out["IV_EXT_STD"] = ext.std(axis=1)
    out["IV_EXT_PROD"] = ext.prod(axis=1, min_count=3)
    out["IV_EXT_PONDERADA"] = (2 * ext["EXT_SOURCE_1"] + ext["EXT_SOURCE_2"] + 3 * ext["EXT_SOURCE_3"]) / 6
    out["IV_EXT2_ENTRE_EXT3"] = _div(ext["EXT_SOURCE_2"], ext["EXT_SOURCE_3"])
    out["IV_CREDITO_CUOTA_ENTRE_EXT3"] = _div(out["IV_CREDITO_CUOTA"], ext["EXT_SOURCE_3"])
    out["IV_EDAD_ANIOS"] = np.floor(-app["DAYS_BIRTH"].astype(np.float64) / 365.0)
    empleo = app["DAYS_EMPLOYED"].astype(np.float64).where(app["DAYS_EMPLOYED"] != _DIA_ANOMALO)
    out["IV_EMPLEO_EDAD"] = _div(empleo, app["DAYS_BIRTH"])
    out["IV_CREDITO_EDAD"] = _div(cred, out["IV_EDAD_ANIOS"])
    out["IV_REGION_ID"] = app["REGION_POPULATION_RELATIVE"].round(6).astype(str)
    return out


# =============================================================================
# B. Buro de credito
# =============================================================================
def _buro(bur):
    g = bur.groupby("SK_ID_CURR")
    out = pd.DataFrame({"IV_BURO_DEUDA_CREDITO": _div(g["AMT_CREDIT_SUM_DEBT"].sum(),
                                                       g["AMT_CREDIT_SUM"].sum())},
                       index=g.size().index)
    act = bur[bur["CREDIT_ACTIVE"] == "Active"]
    ga = act.groupby("SK_ID_CURR")
    out["IV_BURO_ULT_ACTIVO_DAYS_CREDIT"] = ga["DAYS_CREDIT"].max()
    out["IV_BURO_N_ACTIVOS"] = ga.size()
    out["IV_BURO_DEUDA_ACTIVA"] = ga["AMT_CREDIT_SUM_DEBT"].sum()
    out["IV_BURO_VENCIDO_ACTIVO"] = ga["AMT_CREDIT_SUM_OVERDUE"].sum()
    out["IV_BURO_DEUDA_ACTIVA_CREDITO"] = _div(ga["AMT_CREDIT_SUM_DEBT"].sum(), ga["AMT_CREDIT_SUM"].sum())
    out["IV_BURO_N_ACTIVOS"] = out["IV_BURO_N_ACTIVOS"].fillna(0.0)
    return out


# =============================================================================
# C. Solicitudes previas
# =============================================================================
def _previas(prev):
    p = prev.copy()
    for c in ("DAYS_FIRST_DRAWING", "DAYS_FIRST_DUE", "DAYS_LAST_DUE_1ST_VERSION",
              "DAYS_LAST_DUE", "DAYS_TERMINATION"):
        if c in p:
            p.loc[p[c] == _DIA_ANOMALO, c] = np.nan
    valido = (p["CNT_PAYMENT"] > 0) & (p["AMT_CREDIT"] > 0) & (p["AMT_ANNUITY"] > 0)
    total = p["AMT_ANNUITY"] * p["CNT_PAYMENT"]
    # tasa anual simple implicita: (total pagado / credito - 1) / anios del plazo
    p["TASA"] = np.where(valido, (total / p["AMT_CREDIT"] - 1.0) / (p["CNT_PAYMENT"] / 12.0), np.nan)
    p["RECHAZO"] = (p["NAME_CONTRACT_STATUS"] == "Refused").astype(np.float64)
    p["CREDITO_SOLICITADO"] = _div(p["AMT_CREDIT"], p["AMT_APPLICATION"])

    g = p.groupby("SK_ID_CURR")
    out = pd.DataFrame(index=g.size().index)
    out["IV_PREV_TASA_MEDIA"] = g["TASA"].mean()
    out["IV_PREV_TASA_MAX"] = g["TASA"].max()
    apro = p[p["NAME_CONTRACT_STATUS"] == "Approved"].groupby("SK_ID_CURR")
    out["IV_PREV_TASA_APROBADAS"] = apro["TASA"].mean()

    ult = _ultimos(p, "SK_ID_CURR", "DAYS_DECISION", 1).set_index("SK_ID_CURR")
    out["IV_PREV_ULT_TASA"] = ult["TASA"]
    out["IV_PREV_ULT_DAYS_DECISION"] = ult["DAYS_DECISION"].astype(np.float64)
    out["IV_PREV_ULT_PRODUCTO"] = ult["PRODUCT_COMBINATION"].astype(object)
    out["IV_PREV_ULT_ESTADO"] = ult["NAME_CONTRACT_STATUS"].astype(object)
    for n in (3, 5):
        u = _ultimos(p, "SK_ID_CURR", "DAYS_DECISION", n).groupby("SK_ID_CURR")
        out[f"IV_PREV_ULT{n}_CUOTA_MEDIA"] = u["AMT_ANNUITY"].mean()
        out[f"IV_PREV_ULT{n}_CREDITO_MEDIO"] = u["AMT_CREDIT"].mean()
        out[f"IV_PREV_ULT{n}_PLAZO_MEDIO"] = u["CNT_PAYMENT"].mean()
        out[f"IV_PREV_ULT{n}_RECHAZOS"] = u["RECHAZO"].mean()
        out[f"IV_PREV_ULT{n}_CRED_SOLICITADO"] = u["CREDITO_SOLICITADO"].mean()
        out[f"IV_PREV_ULT{n}_TASA_MEDIA"] = u["TASA"].mean()
    return out


# =============================================================================
# D. Cuotas pagadas
# =============================================================================
def _cuotas(ins, cuota_actual):
    i = ins[["SK_ID_PREV", "SK_ID_CURR", "DAYS_INSTALMENT", "DAYS_ENTRY_PAYMENT",
             "AMT_INSTALMENT", "AMT_PAYMENT"]]
    i = i.assign(ATRASO=(i["DAYS_ENTRY_PAYMENT"] - i["DAYS_INSTALMENT"]).clip(lower=0).astype(np.float32))
    i["TARDE"] = (i["ATRASO"] > 0).astype(np.float32)
    i["DIF"] = (i["AMT_PAYMENT"] - i["AMT_INSTALMENT"]).astype(np.float32)
    i["RAZON"] = _div(i["AMT_PAYMENT"], i["AMT_INSTALMENT"]).astype(np.float32)
    i["PARCIAL"] = (i["DIF"] < 0).astype(np.float32)
    i = i.drop(columns=["DAYS_ENTRY_PAYMENT", "AMT_PAYMENT"])

    g = i.groupby("SK_ID_CURR")
    out = pd.DataFrame(index=g.size().index)
    out["IV_INS_CUOTA_MAX"] = g["AMT_INSTALMENT"].max()
    rec = i[i["DAYS_INSTALMENT"] > -1000]
    out["IV_INS_DIF_PAGO_1000"] = rec.groupby(["SK_ID_CURR", "SK_ID_PREV"])["DIF"].mean().groupby(level=0).mean()
    for d in (90, 180, 365):
        v = i[i["DAYS_INSTALMENT"] > -d].groupby("SK_ID_CURR")
        out[f"IV_INS_{d}D_TARDE"] = v["TARDE"].mean()
        out[f"IV_INS_{d}D_ATRASO_MEDIO"] = v["ATRASO"].mean()
        out[f"IV_INS_{d}D_RAZON_PAGO"] = v["RAZON"].mean()
        out[f"IV_INS_{d}D_PARCIAL"] = v["PARCIAL"].mean()
    for n in (3, 5):
        u = _ultimos(i, "SK_ID_CURR", "DAYS_INSTALMENT", n).groupby("SK_ID_CURR")
        out[f"IV_INS_ULT{n}_TARDE"] = u["TARDE"].mean()
        out[f"IV_INS_ULT{n}_RAZON_PAGO"] = u["RAZON"].mean()
    out = out.reindex(cuota_actual.index.union(out.index))
    out["IV_CUOTA_ENTRE_CUOTA_MAX"] = _div(cuota_actual.reindex(out.index), out["IV_INS_CUOTA_MAX"])
    return out


# =============================================================================
# E. POS
# =============================================================================
def _pos(pos):
    q = pos[pos["MONTHS_BALANCE"] >= -12]
    g = q.groupby("SK_ID_CURR")
    out = pd.DataFrame(index=g.size().index)
    out["IV_POS_12M_DPD_MEDIO"] = g["SK_DPD"].mean()
    out["IV_POS_12M_DPD_DEF_MAX"] = g["SK_DPD_DEF"].max()
    out["IV_POS_12M_MESES_MORA"] = (q["SK_DPD"] > 0).groupby(q["SK_ID_CURR"]).mean()
    ult = _ultimos(pos, "SK_ID_CURR", "MONTHS_BALANCE", 1).set_index("SK_ID_CURR")
    out = out.reindex(out.index.union(ult.index))
    out["IV_POS_ULT_CUOTAS_PENDIENTES"] = ult["CNT_INSTALMENT_FUTURE"].astype(np.float64)
    return out


# =============================================================================
# F. Tarjeta de credito
# =============================================================================
def _tarjeta(cc):
    c = cc.copy()
    c["UTIL"] = _div(c["AMT_BALANCE"], c["AMT_CREDIT_LIMIT_ACTUAL"])
    c["PAGO_MIN"] = _div(c["AMT_PAYMENT_TOTAL_CURRENT"], c["AMT_INST_MIN_REGULARITY"])
    g = c.groupby("SK_ID_CURR")
    out = pd.DataFrame(index=g.size().index)
    out["IV_TC_N_TARJETAS"] = g["SK_ID_PREV"].nunique().astype(np.float64)
    out["IV_TC_UTIL_MEDIA"] = g["UTIL"].mean()
    out["IV_TC_UTIL_MAX"] = g["UTIL"].max()
    out["IV_TC_DPD_MAX"] = g["SK_DPD"].max()
    out["IV_TC_PAGO_MIN_MEDIO"] = g["PAGO_MIN"].mean()
    for m in (6, 12):
        v = c[c["MONTHS_BALANCE"] >= -m].groupby("SK_ID_CURR")
        out[f"IV_TC_{m}M_UTIL_MEDIA"] = v["UTIL"].mean()
        out[f"IV_TC_{m}M_DISPOSICIONES"] = v["CNT_DRAWINGS_CURRENT"].mean()
        out[f"IV_TC_{m}M_DPD_MEDIO"] = v["SK_DPD"].mean()
    ult = _ultimos(c, "SK_ID_CURR", "MONTHS_BALANCE", 1).groupby("SK_ID_CURR")
    out["IV_TC_ULT_SALDO"] = ult["AMT_BALANCE"].sum()
    out["IV_TC_ULT_UTIL"] = _div(ult["AMT_BALANCE"].sum(), ult["AMT_CREDIT_LIMIT_ACTUAL"].sum())
    return out


def construir_variables(app, bur, prev, ins, pos, cc):
    """Variables deterministas por fila de ``app`` (mismo indice que ``app``).

    Parameters
    ----------
    app : DataFrame de ``application_train`` (indice = posicion de la fila, el
        mismo que usa el traspaso del E2).
    bur, prev, ins, pos, cc : tablas ``bureau``, ``previous_application``,
        ``installments_payments``, ``POS_CASH_balance`` y ``credit_card_balance``.

    Returns
    -------
    DataFrame con las variables ``IV_*`` y las cuatro columnas recuperadas.
    Ninguna usa ``TARGET``.
    """
    base = _aplicacion(app)
    cuota_actual = pd.Series(app["AMT_ANNUITY"].to_numpy(np.float64), index=app["SK_ID_CURR"].to_numpy())
    partes = [_buro(bur), _previas(prev), _cuotas(ins, cuota_actual), _pos(pos), _tarjeta(cc)]
    ids = app["SK_ID_CURR"].to_numpy()
    for t in partes:
        t = t.reindex(ids)
        t.index = app.index
        base = base.join(t)
    if "TARGET" in base:
        raise AssertionError("TARGET no puede estar entre las variables deterministas.")
    return base


# columnas que necesita cada tabla (para leerlas por partes y ahorrar memoria)
_COLUMNAS_TABLAS = {
    "bureau": ["SK_ID_CURR", "CREDIT_ACTIVE", "DAYS_CREDIT", "AMT_CREDIT_SUM",
               "AMT_CREDIT_SUM_DEBT", "AMT_CREDIT_SUM_OVERDUE"],
    "previous_application": ["SK_ID_CURR", "AMT_ANNUITY", "AMT_APPLICATION", "AMT_CREDIT",
                             "CNT_PAYMENT", "DAYS_DECISION", "NAME_CONTRACT_STATUS",
                             "PRODUCT_COMBINATION"],
    "installments_payments": ["SK_ID_PREV", "SK_ID_CURR", "DAYS_INSTALMENT", "DAYS_ENTRY_PAYMENT",
                              "AMT_INSTALMENT", "AMT_PAYMENT"],
    "POS_CASH_balance": ["SK_ID_CURR", "MONTHS_BALANCE", "SK_DPD", "SK_DPD_DEF",
                         "CNT_INSTALMENT_FUTURE"],
    "credit_card_balance": ["SK_ID_PREV", "SK_ID_CURR", "MONTHS_BALANCE", "AMT_BALANCE",
                            "AMT_CREDIT_LIMIT_ACTUAL", "AMT_PAYMENT_TOTAL_CURRENT",
                            "AMT_INST_MIN_REGULARITY", "CNT_DRAWINGS_CURRENT", "SK_DPD"],
}


def construir_variables_desde_directorio(directorio, app=None):
    """Igual que :func:`construir_variables`, leyendo las tablas una por una.

    ``directorio`` contiene los ``.parquet`` (o ``.csv``) de Kaggle. Cada tabla
    secundaria se lee solo con sus columnas necesarias, se resume por
    solicitante y se libera antes de leer la siguiente.
    """
    import gc
    from pathlib import Path

    d = Path(directorio)

    def leer(nombre, columnas=None):
        pq = d / f"{nombre}.parquet"
        if pq.is_file():
            return pd.read_parquet(pq, columns=columnas)
        return pd.read_csv(d / f"{nombre}.csv", usecols=columnas)

    if app is None:
        app = leer("application_train")
    base = _aplicacion(app)
    ids = app["SK_ID_CURR"].to_numpy()
    cuota_actual = pd.Series(app["AMT_ANNUITY"].to_numpy(np.float64), index=ids)
    pasos = (("bureau", _buro), ("previous_application", _previas),
             ("installments_payments", lambda t: _cuotas(t, cuota_actual)),
             ("POS_CASH_balance", _pos), ("credit_card_balance", _tarjeta))
    for nombre, f in pasos:
        tabla = leer(nombre, _COLUMNAS_TABLAS[nombre])
        parte = f(tabla).reindex(ids)
        del tabla
        gc.collect()
        parte.index = app.index
        base = base.join(parte)
    return base


# =============================================================================
# Variable supervisada: tasa de mora del vecindario (con cross-fitting)
# =============================================================================
class CodificadorVecindario:
    """Tasa de mora de los ``k`` vecinos mas cercanos, sin fuga de la etiqueta.

    El espacio es ``EXT_SOURCE_1``, ``EXT_SOURCE_2``, ``EXT_SOURCE_3`` y el
    cociente credito/cuota, estandarizados con la mediana y la desviacion
    tipica del entrenamiento (los faltantes se imputan con la mediana). La
    busqueda usa un arbol k-d (``scipy.spatial.cKDTree``), distancia euclidea.

    * ``fit(Z, y)`` guarda el entrenamiento y calcula ``oof_``: para cada fila
      de entrenamiento, la tasa de sus ``k`` vecinos **en los otros**
      ``n_pliegues`` pliegues (cross-fitting); nunca su propia etiqueta.
    * ``transform(Z)`` da, para filas nuevas, la tasa de sus ``k`` vecinos en
      todo el entrenamiento.

    Con ``k = 500`` y tasa base del 8 %, el error estandar de la estimacion
    por fila es de alrededor de 0.012; se suaviza con ``m`` pseudo-observaciones
    hacia la tasa ``p`` de las filas donde se buscan los vecinos (en el
    cross-fitting, la de los otros pliegues): ``(sum_vecinos y + m p) / (k + m)``.
    """

    def __init__(self, k=500, n_pliegues=5, m=20.0, semilla=42, bloque=20000):
        self.k = k
        self.n_pliegues = n_pliegues
        self.m = m
        self.semilla = semilla
        self.bloque = bloque

    def _estandarizar(self, Z):
        Z = np.asarray(Z, dtype=np.float64).copy()
        faltan = ~np.isfinite(Z)
        Z[faltan] = np.take(self.mediana_, np.nonzero(faltan)[1])
        return (Z - self.mediana_) / self.escala_

    def _tasa(self, arbol, y_arbol, Q):
        """Tasa suavizada de los ``k`` vecinos en ``arbol``; el prior es la tasa
        de las mismas filas del arbol (nunca incluye a las filas consultadas)."""
        k = min(self.k, len(y_arbol))
        p = float(y_arbol.mean())
        salida = np.empty(len(Q))
        for a in range(0, len(Q), self.bloque):
            _, idx = arbol.query(Q[a:a + self.bloque], k=k, workers=-1)
            idx = idx.reshape(len(idx), -1)
            salida[a:a + self.bloque] = (y_arbol[idx].sum(axis=1) + self.m * p) / (k + self.m)
        return salida

    def fit(self, Z, y):
        Z = np.asarray(Z, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64)
        self.mediana_ = np.nanmedian(Z, axis=0)
        esc = np.nanstd(Z, axis=0)
        self.escala_ = np.where(esc > 1e-12, esc, 1.0)
        self.p_ = float(y.mean())
        E = self._estandarizar(Z)
        rng = np.random.default_rng(self.semilla)
        pliegue = np.empty(len(y), np.intp)
        for clase in (0.0, 1.0):                  # pliegues estratificados
            idx = np.flatnonzero(y == clase)
            pliegue[idx] = rng.permutation(np.arange(idx.size) % self.n_pliegues)
        self.pliegue_ = pliegue
        self.oof_ = np.empty(len(y))
        for f in range(self.n_pliegues):
            dentro = pliegue == f
            arbol = cKDTree(E[~dentro])
            self.oof_[dentro] = self._tasa(arbol, y[~dentro], E[dentro])
        self.arbol_ = cKDTree(E)
        self.y_ = y
        return self

    def transform(self, Z):
        return self._tasa(self.arbol_, self.y_, self._estandarizar(Z))
