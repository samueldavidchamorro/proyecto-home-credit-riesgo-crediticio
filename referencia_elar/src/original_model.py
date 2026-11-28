"""ELAR-MM: ensamble logit-aditivo de tres vistas (lineal, orden <= 2 y orden alto)
ajustadas por mayorizacion-minimizacion (MM) y combinadas por un meta-aprendiz en el simplex.

Modelo original del proyecto (Entregable 4, Persona 1, Bloque C).

Resumen matematico
------------------
Sea ``x in R^p`` el vector de un solicitante y ``y in {0, 1}`` su etiqueta
(1 = incumplimiento). Con pesos de clase ``w_k = n / (2 n_k)`` se minimiza,
para cada componente ``m``, la entropia cruzada ponderada

    L(eta) = sum_i w_{y_i} [ log(1 + exp(eta_i)) - y_i * eta_i ].

Los cuatro componentes posibles se programan desde cero y se ajustan solo con
NumPy/SciPy:

* ``lineal``  (h1): logistica L1, ``s_1(x) = b0 + sum_j b_j (x_j - mu_j)/s_j``,
  ajustada con gradiente proximal monotono (MFISTA) y paso ``1/L`` exacto.
* ``aditivo`` (h2): boosting de tocones (stumps) sobre histogramas; los tocones
  se acumulan en funciones de forma ``g_j`` por intervalo, de modo que
  ``s_2(x) = c + sum_j g_j(x_j)`` (un GAM).
* ``pares``   (h3): boosting de arboles olvidadizos (oblivious) de profundidad
  2; cada arbol depende de un par ``(x_j, x_k)`` y ``s_3`` es un GA2M.
* ``profundo`` (h4): boosting de arboles de profundidad D crecidos por niveles
  sobre histogramas (resta de histogramas), con submuestreo de filas y
  columnas y parada temprana interna; atribucion con TreeSHAP propio.

Por defecto se usan ``lineal``, ``pares`` y ``profundo``; la prediccion promedia
los J modelos del cross-fitting de cada componente.

La regla de actualizacion de las hojas de h2, h3 y h4 es un paso MM: como
``d^2/deta^2 log(1+e^eta) <= 1/4``, la cuadratica con curvatura ``w_i/4``
mayoriza la perdida y su minimizador por hoja es

    delta_b = - nu * G_b / (C_b + lambda_h),   G_b = sum_{i in b} g_i,
    C_b = sum_{i in b} w_i / 4,                g_i = w_i (sigma(eta_i) - y_i).

Con ``nu in (0, 2)`` cada ronda reduce la perdida al menos en
``nu (1 - nu/2) sum_b G_b^2 / (C_b + lambda_h)`` (Proposicion 5.1 del
capitulo 5); la cota se guarda en ``cotas_descenso_`` y se verifica en las
pruebas. Como la curvatura ``C_b`` no depende de ``eta``, sus histogramas se
calculan una sola vez.

Con ``mayorante="agudo"`` (iteracion 8) se usa en su lugar la curvatura del
mayorante cuadratico mas ajustado de ``log(1 + e^eta)``,
``c_i = w_i tanh(eta_i/2) / (2 eta_i) <= w_i/4`` (Jaakkola y Jordan, 2000; de
Leeuw y Lange, 2009). Sigue siendo un mayorante global, asi que la misma cota
de descenso vale con ``C_b = sum_{i in b} c_i``; los pasos son mas largos y
la curvatura se recalcula en cada ronda.

Los margenes fuera de muestra ``s_m^oof`` (cross-fitting de J pliegues) se
estandarizan y se combinan en la escala logit

    eta_b(x) = alpha_0 + gamma * sum_m omega_m z_m(x),  omega en el simplex,

minimizando la entropia ponderada + ``lam * ||omega - 1/M||^2``. La correccion
de prior ``eta = eta_b - log(n_0/n_1)`` devuelve probabilidades poblacionales
y el umbral ``u*`` minimiza ``c_FN FN + c_FP FP`` sobre predicciones fuera de
muestra. ``contribuciones`` da la atribucion exacta del ensamble: valores de
Shapley intervencionales en forma cerrada para h1-h3 (terminos de <= 2
variables) y TreeSHAP exacto dependiente de la ruta para h4.

Restriccion R2: el nucleo del modelo usa solo NumPy y SciPy; de scikit-learn
se usan unicamente la interfaz (``BaseEstimator``, ``ClassifierMixin``), la
validacion de entradas y la particion estratificada ``StratifiedKFold``.
"""

from __future__ import annotations

import numbers
import warnings

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from scipy.stats import rankdata
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.model_selection import StratifiedKFold
from sklearn.utils.multiclass import check_classification_targets, type_of_target
from sklearn.utils.validation import check_array, check_is_fitted, check_X_y

__all__ = [
    "EnsambleLogitAditivoMM",
    "auc_mann_whitney",
    "curvatura_mm",
    "perdida_logistica_ponderada",
    "umbral_optimo",
]

_COMPONENTES_VALIDOS = ("lineal", "aditivo", "pares", "profundo")
_CRITERIOS_UMBRAL = ("coste", "defecto", "bayes", "youden")


# =============================================================================
# Utilidades numericas
# =============================================================================
_MAYORANTES = ("cota", "agudo", "newton")


def curvatura_mm(eta, sw, mayorante="cota"):
    """Curvatura por fila ``c_i = w_i kappa(eta_i)`` del mayorante cuadratico MM.

    * ``"cota"``: ``kappa = 1/4``, la cota global de ``sigma(1 - sigma)``
      (Bohning, 1992). No depende de ``eta``.
    * ``"agudo"``: ``kappa(eta) = tanh(eta/2) / (2 eta)`` (``1/4`` en ``eta = 0``),
      la curvatura del mayorante cuadratico **mas ajustado** de
      ``log(1 + e^eta)`` alrededor de ``eta_i`` (Jaakkola y Jordan, 2000; de
      Leeuw y Lange, 2009). Sigue siendo un mayorante global, de modo que la
      Proposicion 5.1 vale igual con ``C_b = sum_{i in b} w_i kappa(eta_i)``, y
      como ``kappa <= 1/4`` los pasos son mas largos: con una mora del 8 %
      (``eta ~ -2.4``) la curvatura baja de 0.25 a 0.17.
    """
    if mayorante == "cota":
        return sw / 4.0
    if mayorante == "newton":
        # SOLO DIAGNOSTICO (compuerta 6.4): curvatura real sigma(1 - sigma), la del
        # paso de Newton de XGBoost. No es un mayorante global, de modo que la
        # Proposicion 5.1 (descenso monotono con cota) NO se aplica con esta opcion.
        p = expit(np.asarray(eta, dtype=np.float64))
        return sw * p * (1.0 - p)
    e = np.abs(np.asarray(eta, dtype=np.float64))
    pequeno = e < 1e-4
    kappa = np.where(pequeno, 0.25 - e * e / 48.0,
                     np.tanh(e / 2.0) / (2.0 * np.where(pequeno, 1.0, e)))
    return sw * kappa


def perdida_logistica_ponderada(y, eta, sw):
    """Entropia cruzada ponderada media ``(1/n) sum_i w_i [log(1+e^eta_i) - y_i eta_i]``.

    Se usa ``logaddexp`` para que el calculo sea estable con margenes grandes.
    """
    return float(np.sum(sw * (np.logaddexp(0.0, eta) - y * eta)) / y.size)


def auc_mann_whitney(y, s):
    """AUC-ROC como estadistico de Mann-Whitney con empates a 1/2 (Ec. del AUC)."""
    y = np.asarray(y).astype(bool)
    n1 = int(y.sum())
    n0 = y.size - n1
    if n1 == 0 or n0 == 0:
        raise ValueError("El AUC requiere observaciones de ambas clases.")
    rangos = rankdata(np.asarray(s, dtype=float))  # rangos medios en empates
    return float((rangos[y].sum() - n1 * (n1 + 1) / 2.0) / (n0 * n1))


def _pesos_clase(y01):
    """``w_k = n / (2 n_k)``: ambas clases aportan la misma masa total ``n/2``."""
    n = y01.size
    n1 = float(y01.sum())
    n0 = n - n1
    return n / (2.0 * n0), n / (2.0 * n1)


def _log_odds_ponderado(y01, sw):
    """Intercepto inicial: log-odds de la clase 1 bajo los pesos ``sw``."""
    a = float(np.sum(sw * y01))
    b = float(np.sum(sw * (1.0 - y01)))
    return float(np.log(a / b))


def umbral_optimo(p, y, criterio="coste", coste_fn=10.0, coste_fp=1.0):
    """Umbral ``u`` de la regla ``1[p >= u]``.

    ``"coste"`` minimiza ``coste_fn*FN + coste_fp*FP`` sobre todos los cortes
    observados (incluida la opcion de no rechazar a nadie); ``"youden"``
    maximiza ``TPR - FPR``; ``"bayes"`` devuelve ``coste_fp/(coste_fp+coste_fn)``
    y ``"defecto"`` devuelve 0.5.
    """
    if criterio == "defecto":
        return 0.5
    if criterio == "bayes":
        return coste_fp / (coste_fp + coste_fn)
    p = np.asarray(p, dtype=float)
    y = np.asarray(y, dtype=int)
    orden = np.argsort(-p, kind="mergesort")
    p_ord, y_ord = p[orden], y[orden]
    vp = np.cumsum(y_ord)
    fp = np.cumsum(1 - y_ord)
    # ultimo indice de cada grupo de empates: el corte u = p_ord[i] declara
    # positivos todos los puntajes >= u
    fin = np.r_[np.flatnonzero(np.diff(p_ord) != 0), p_ord.size - 1]
    cortes, vp, fp = p_ord[fin], vp[fin], fp[fin]
    n1 = int(y.sum())
    n0 = y.size - n1
    if criterio == "coste":
        coste = coste_fn * (n1 - vp) + coste_fp * fp
        i = int(np.argmin(coste))
        if coste_fn * n1 < coste[i]:  # aprobar a todos es mas barato
            return float(np.nextafter(p_ord[0], np.inf))
        return float(cortes[i])
    if criterio == "youden":
        j = vp / max(n1, 1) - fp / max(n0, 1)
        return float(cortes[int(np.argmax(j))])
    raise ValueError(f"criterio de umbral desconocido: {criterio!r}")


# =============================================================================
# Discretizacion por cuantiles (histogramas)
# =============================================================================
class _Discretizador:
    """Asigna a cada valor el indice de su intervalo de cuantiles.

    El intervalo ``b`` de la variable ``j`` es ``[e_{j,b-1}, e_{j,b})`` con
    ``e_{j,0} < ... < e_{j,B_j-1}`` los cuantiles unicos del entrenamiento. Un
    corte "intervalo <= t" equivale a ``x_j < e_{j,t}`` en la escala original.
    """

    def __init__(self, n_bins):
        self.n_bins = n_bins

    def fit(self, X):
        cuantiles = np.linspace(0.0, 1.0, self.n_bins + 1)[1:-1]
        self.bordes_ = [np.unique(np.quantile(X[:, j], cuantiles)) for j in range(X.shape[1])]
        self.n_intervalos_ = np.array([b.size + 1 for b in self.bordes_], dtype=int)
        self.B_ = int(self.n_intervalos_.max())
        return self

    def transform(self, X):
        codigos = np.empty(X.shape, dtype=np.uint8)
        for j, bordes in enumerate(self.bordes_):
            codigos[:, j] = np.searchsorted(bordes, X[:, j], side="right")
        return codigos


def _histogramas(codigos, pesos, B, columnas):
    """Sumas de ``pesos`` por intervalo para cada columna: matriz (len(columnas), B)."""
    return np.stack([np.bincount(codigos[:, j], weights=pesos, minlength=B)
                     for j in columnas])


def _histogramas_filas(codigos, filas, pesos, B, columnas):
    """Como ``_histogramas`` pero solo sobre ``filas`` (lectura por columna)."""
    w = None if pesos is None else pesos[filas]
    return np.stack([np.bincount(codigos[filas, j], weights=w, minlength=B)
                     for j in columnas])


def _histogramas_por_lado(codigos, lado, pesos, B, columnas):
    """Como ``_histogramas`` pero separando las filas por ``lado in {0,1}``: (P, 2, B)."""
    desplazamiento = lado.astype(np.intp) * B
    return np.stack([
        np.bincount(codigos[:, j].astype(np.intp) + desplazamiento, weights=pesos,
                    minlength=2 * B).reshape(2, B)
        for j in columnas])


def _ganancia_hojas(G, C, lam):
    """Termino ``G^2 / (C + lambda)`` de la reduccion del mayorante cuadratico."""
    return G * G / (C + lam)


def _mejor_corte(GL, CL, NL, lam, min_hoja):
    """Mejor corte binario a partir de histogramas acumulados (P, B).

    Maximiza ``G_I^2/(C_I+l) + G_D^2/(C_D+l)`` (equivalente a maximizar la
    cota de descenso de la Proposicion 5.1) sujeto a ``>= min_hoja`` filas por
    hoja. Devuelve ``(fila, corte)`` o ``None`` si no hay cortes validos.
    """
    GT, CT, NT = GL[:, -1:], CL[:, -1:], NL[:, -1:]
    puntaje = _ganancia_hojas(GL, CL, lam) + _ganancia_hojas(GT - GL, CT - CL, lam)
    validos = (NL >= min_hoja) & ((NT - NL) >= min_hoja)
    puntaje = np.where(validos, puntaje, -np.inf)
    k = int(np.argmax(puntaje))  # primer maximo: desempate determinista
    if not np.isfinite(puntaje.flat[k]):
        return None
    return np.unravel_index(k, puntaje.shape)


def _seleccionar_columnas(rng, p, fraccion):
    """Submuestreo de columnas por ronda (sin reemplazo, ordenado)."""
    if fraccion >= 1.0:
        return np.arange(p)
    k = max(1, int(round(fraccion * p)))
    return np.sort(rng.choice(p, size=k, replace=False))


# =============================================================================
# Componente h1: logistica L1 por gradiente proximal monotono (MFISTA)
# =============================================================================
class _ComponenteLineal:
    """``min_theta (1/n) sum_i w_i l(y_i, b0 + z_i^T b) + alpha ||b||_1``.

    ``z_i`` es ``x_i`` estandarizado con media y desviacion del entrenamiento.
    Se usa MFISTA (Beck y Teboulle, 2009): FISTA con salvaguarda monotona, de
    modo que el objetivo nunca aumenta entre iteraciones. El paso es ``1/L``
    con ``L = lambda_max(Z1^T W Z1) / (4n)``, cota exacta de la constante de
    Lipschitz del gradiente (``Z1 = [1, Z]``, ``W = diag(w)``).
    """

    nombre = "lineal"

    def __init__(self, alpha_l1, max_iter, tol):
        self.alpha_l1 = alpha_l1
        self.max_iter = max_iter
        self.tol = tol

    def _z(self, X):
        return (X - self.media_) / self.escala_

    def _objetivo(self, theta, Z, y, sw):
        eta = theta[0] + Z @ theta[1:]
        return perdida_logistica_ponderada(y, eta, sw) + self.alpha_l1 * np.abs(theta[1:]).sum()

    def fit(self, X, y, sw):
        n, p = X.shape
        self.media_ = X.mean(axis=0)
        self.escala_ = X.std(axis=0)
        self.escala_[self.escala_ < 1e-12] = 1.0
        Z = self._z(X)

        # Constante de Lipschitz exacta del gradiente de la perdida media:
        # Hess <= (1/(4n)) Z1^T W Z1. Se arma la matriz de Gram por bloques.
        gram = np.empty((p + 1, p + 1))
        gram[0, 0] = sw.sum()
        gram[0, 1:] = gram[1:, 0] = sw @ Z
        gram[1:, 1:] = Z.T @ (Z * sw[:, None])
        L = float(np.linalg.eigvalsh(gram)[-1]) / (4.0 * n)
        paso = 1.0 / max(L, 1e-12)
        umbral_suave = self.alpha_l1 * paso

        def gradiente(theta):
            r = sw * (expit(theta[0] + Z @ theta[1:]) - y) / n
            return np.r_[r.sum(), Z.T @ r]

        def prox(v):  # umbral suave sobre b, intercepto libre
            v = v.copy()
            v[1:] = np.sign(v[1:]) * np.maximum(np.abs(v[1:]) - umbral_suave, 0.0)
            return v

        x = np.zeros(p + 1)
        x[0] = _log_odds_ponderado(y, sw)
        F_x = self._objetivo(x, Z, y, sw)
        v, t = x.copy(), 1.0
        historial = [F_x]
        self.convergio_ = False
        for _ in range(self.max_iter):
            z = prox(v - paso * gradiente(v))
            # norma infinito del mapeo de gradiente L * (v - z): es cero solo en
            # un punto estacionario del objetivo compuesto
            mapeo = L * float(np.max(np.abs(v - z)))
            F_z = self._objetivo(z, Z, y, sw)
            x_ant = x
            if F_z <= F_x:  # salvaguarda monotona de MFISTA
                x, F_x = z, F_z
            t_sig = 0.5 * (1.0 + np.sqrt(1.0 + 4.0 * t * t))
            v = x + (t / t_sig) * (z - x) + ((t - 1.0) / t_sig) * (x - x_ant)
            t = t_sig
            historial.append(F_x)
            if mapeo < self.tol:
                self.convergio_ = True
                break
        self.theta_ = x
        self.intercepto_ = float(x[0])
        self.beta_ = x[1:]  # coeficientes en la escala estandarizada
        self.historial_ = np.asarray(historial)
        self.lipschitz_ = L
        return self

    def margen(self, X):
        return self.intercepto_ + self._z(X) @ self.beta_

    def atribucion(self, X):
        """Shapley intervencional exacto de un modelo lineal: ``b_j (z_j - E z_j)``.

        Como ``Z`` esta centrado en el entrenamiento, ``E[z_j] = 0`` y el valor
        base es el intercepto.
        """
        phi = self._z(X) * self.beta_
        return phi, np.full(X.shape[0], self.intercepto_)


# =============================================================================
# Componente h2: boosting MM de tocones -> funciones de forma (GAM)
# =============================================================================
class _ComponenteAditivo:
    """Boosting de tocones con hojas MM acumulado en tablas ``g_j[b]``."""

    nombre = "aditivo"

    def __init__(self, n_rondas, tasa, n_bins, lam_hoja, min_hoja, frac_columnas, semilla,
                 mayorante="cota"):
        self.n_rondas = n_rondas
        self.tasa = tasa
        self.n_bins = n_bins
        self.lam_hoja = lam_hoja
        self.min_hoja = min_hoja
        self.frac_columnas = frac_columnas
        self.semilla = semilla
        self.mayorante = mayorante

    def fit(self, X, y, sw):
        n, p = X.shape
        rng = np.random.default_rng(self.semilla)
        self.disc_ = _Discretizador(self.n_bins).fit(X)
        cod = np.asfortranarray(self.disc_.transform(X))
        B = self.disc_.B_
        todas = np.arange(p)
        agudo = self.mayorante != "cota"     # curvatura que depende de eta (agudo o newton)
        if not agudo:  # curvatura del mayorante constante en eta: un solo histograma
            CL = np.cumsum(_histogramas(cod, curvatura_mm(None, sw), B, todas), axis=1)
        conteos = _histogramas(cod, None, B, todas)
        NL = np.cumsum(conteos, axis=1)

        self.intercepto_ = _log_odds_ponderado(y, sw)
        eta = np.full(n, self.intercepto_)
        forma = np.zeros((p, B))
        historial = [perdida_logistica_ponderada(y, eta, sw)]
        cotas, cortes = [], []
        lam, nu = self.lam_hoja, self.tasa
        for _ in range(self.n_rondas):
            g = sw * (expit(eta) - y)
            cols = _seleccionar_columnas(rng, p, self.frac_columnas)
            GL = np.cumsum(_histogramas(cod, g, B, cols), axis=1)
            # mayorante agudo: la curvatura depende de eta y se recalcula cada ronda
            CLs = (np.cumsum(_histogramas(cod, curvatura_mm(eta, sw, self.mayorante), B, cols), axis=1)
                   if agudo else CL[cols])
            mejor = _mejor_corte(GL, CLs, NL[cols], lam, self.min_hoja)
            if mejor is None:
                break
            f, t = mejor
            j = int(cols[f])
            G_i, G_d = GL[f, t], GL[f, -1] - GL[f, t]
            C_i, C_d = CLs[f, t], CLs[f, -1] - CLs[f, t]
            d_i = -nu * G_i / (C_i + lam)
            d_d = -nu * G_d / (C_d + lam)
            forma[j, : t + 1] += d_i
            forma[j, t + 1:] += d_d
            eta += np.where(cod[:, j] <= t, d_i, d_d)
            historial.append(perdida_logistica_ponderada(y, eta, sw))
            # cota garantizada de descenso (escala media, Proposicion 5.1)
            cotas.append(nu * (1.0 - nu / 2.0)
                         * (_ganancia_hojas(G_i, C_i, lam) + _ganancia_hojas(G_d, C_d, lam)) / n)
            cortes.append((j, int(t)))
        self.forma_ = forma
        # E[g_j(X_j)] bajo la distribucion empirica del entrenamiento (fondo SHAP)
        self.medias_forma_ = np.einsum("jb,jb->j", conteos / n, forma)
        self.historial_ = np.asarray(historial)
        self.cotas_descenso_ = np.asarray(cotas)
        self.cortes_ = cortes
        return self

    def _terminos(self, X):
        cod = self.disc_.transform(X)
        return np.column_stack([self.forma_[j, cod[:, j]] for j in range(cod.shape[1])])

    def margen(self, X):
        return self.intercepto_ + self._terminos(X).sum(axis=1)

    def atribucion(self, X):
        """Shapley intervencional exacto de un GAM: ``g_j(x_j) - E[g_j(X_j)]``."""
        phi = self._terminos(X) - self.medias_forma_
        base = self.intercepto_ + self.medias_forma_.sum()
        return phi, np.full(X.shape[0], base)


# =============================================================================
# Componente h3: boosting MM de arboles olvidadizos de profundidad 2 (GA2M)
# =============================================================================
class _ComponentePares:
    """Cada arbol divide por ``x_j`` (raiz) y luego por ``x_k`` en ambas ramas.

    Un arbol es ``f(x) = delta[1(c_j(x) > a), 1(c_k(x) > b)]`` con cuatro hojas
    MM. Si ninguna segunda division cumple ``min_hoja`` en las cuatro celdas,
    el arbol se reduce a un tocon (se guarda con ``k = j`` y ``b = a``).
    """

    nombre = "pares"

    def __init__(self, n_rondas, tasa, n_bins, lam_hoja, min_hoja, frac_columnas, semilla,
                 mayorante="cota"):
        self.n_rondas = n_rondas
        self.tasa = tasa
        self.n_bins = n_bins
        self.lam_hoja = lam_hoja
        self.min_hoja = min_hoja
        self.frac_columnas = frac_columnas
        self.semilla = semilla
        self.mayorante = mayorante

    def fit(self, X, y, sw):
        n, p = X.shape
        rng = np.random.default_rng(self.semilla)
        self.disc_ = _Discretizador(self.n_bins).fit(X)
        cod = np.asfortranarray(self.disc_.transform(X))
        B = self.disc_.B_
        todas = np.arange(p)
        agudo = self.mayorante != "cota"
        c = curvatura_mm(None, sw)
        if not agudo:
            CL = np.cumsum(_histogramas(cod, c, B, todas), axis=1)
        NL = np.cumsum(_histogramas(cod, None, B, todas), axis=1)

        self.intercepto_ = _log_odds_ponderado(y, sw)
        eta = np.full(n, self.intercepto_)
        historial = [perdida_logistica_ponderada(y, eta, sw)]
        arboles, cotas = [], []
        lam, nu = self.lam_hoja, self.tasa
        for _ in range(self.n_rondas):
            g = sw * (expit(eta) - y)
            cols = _seleccionar_columnas(rng, p, self.frac_columnas)
            # --- raiz: mejor tocon --------------------------------------------
            GL = np.cumsum(_histogramas(cod, g, B, cols), axis=1)
            if agudo:  # curvatura que depende del eta actual
                c = curvatura_mm(eta, sw, self.mayorante)
                CLs = np.cumsum(_histogramas(cod, c, B, cols), axis=1)
            else:
                CLs = CL[cols]
            mejor = _mejor_corte(GL, CLs, NL[cols], lam, self.min_hoja)
            if mejor is None:
                break
            f, a = mejor
            j = int(cols[f])
            u = cod[:, j] > a
            # --- segundo nivel compartido por ambas ramas (arbol olvidadizo) ---
            # truco de resta: histogramas solo del lado con menos filas; el otro
            # lado es la raiz (ya acumulada) menos el lado pequeno
            lado_peq = 1 if 2 * int(u.sum()) <= n else 0
            filas_peq = np.flatnonzero(u == bool(lado_peq))
            G2 = np.empty((cols.size, 2, B))
            C2 = np.empty((cols.size, 2, B))
            N2 = np.empty((cols.size, 2, B))
            for H, pesos, raiz in ((G2, g, GL), (C2, c, CLs), (N2, None, NL[cols])):
                peq = np.cumsum(_histogramas_filas(cod, filas_peq, pesos, B, cols), axis=1)
                H[:, lado_peq] = peq
                H[:, 1 - lado_peq] = raiz - peq
            GT, CT, NT = G2[:, :, -1:], C2[:, :, -1:], N2[:, :, -1:]
            puntaje = (_ganancia_hojas(G2, C2, lam)
                       + _ganancia_hojas(GT - G2, CT - C2, lam)).sum(axis=1)
            validos = ((N2 >= self.min_hoja) & ((NT - N2) >= self.min_hoja)).all(axis=1)
            puntaje = np.where(validos, puntaje, -np.inf)
            q = int(np.argmax(puntaje))
            if np.isfinite(puntaje.flat[q]):
                f2, b = np.unravel_index(q, puntaje.shape)
                k = int(cols[f2])
                # G y C de las cuatro celdas (lado de la raiz, lado del 2o corte)
                Gc = np.column_stack([G2[f2, :, b], GT[f2, :, 0] - G2[f2, :, b]])
                Cc = np.column_stack([C2[f2, :, b], CT[f2, :, 0] - C2[f2, :, b]])
                v = cod[:, k] > b
            else:  # arbol degenerado: tocon en x_j
                k, b = j, a
                Gc = np.zeros((2, 2))
                Cc = np.ones((2, 2))  # celdas vacias: G = 0 -> delta = 0
                Gc[0, 0], Gc[1, 1] = GL[f, a], GL[f, -1] - GL[f, a]
                Cc[0, 0], Cc[1, 1] = CLs[f, a], CLs[f, -1] - CLs[f, a]
                v = u
            delta = -nu * Gc / (Cc + lam)
            eta += delta[u.astype(np.intp), v.astype(np.intp)]
            historial.append(perdida_logistica_ponderada(y, eta, sw))
            cotas.append(nu * (1.0 - nu / 2.0) * _ganancia_hojas(Gc, Cc, lam).sum() / n)
            # distribuciones empiricas de fondo para el Shapley exacto
            pu = np.array([1.0 - u.mean(), u.mean()])
            pv = np.array([1.0 - v.mean(), v.mean()])
            puv = np.bincount(2 * u.astype(np.intp) + v.astype(np.intp), minlength=4).reshape(2, 2) / n
            arboles.append((j, int(a), k, int(b), delta, pu, pv, puv))
        self.arboles_ = arboles
        self.historial_ = np.asarray(historial)
        self.cotas_descenso_ = np.asarray(cotas)
        return self

    def margen(self, X):
        cod = self.disc_.transform(X)
        s = np.full(X.shape[0], self.intercepto_)
        for j, a, k, b, delta, *_ in self.arboles_:
            s += delta[(cod[:, j] > a).astype(np.intp), (cod[:, k] > b).astype(np.intp)]
        return s

    def atribucion(self, X):
        """Shapley intervencional exacto de cada arbol de dos variables.

        Para ``f(x_j, x_k)`` con fondo empirico: ``v(0) = E f``,
        ``v({j}) = E_{X_k} f(x_j, X_k)``, ``v({k}) = E_{X_j} f(X_j, x_k)`` y
        ``phi_j = [v({j}) - v(0)]/2 + [f - v({k})]/2`` (simetrico para k).
        """
        cod = self.disc_.transform(X)
        n, p = X.shape
        phi = np.zeros((n, p))
        base = self.intercepto_
        for j, a, k, b, delta, pu, pv, puv in self.arboles_:
            ui = (cod[:, j] > a).astype(np.intp)
            vi = (cod[:, k] > b).astype(np.intp)
            f = delta[ui, vi]
            e_f = float((puv * delta).sum())
            base += e_f
            if k == j:  # funcion de una sola variable
                phi[:, j] += f - e_f
                continue
            v_j = delta[ui, :] @ pv
            v_k = pu @ delta[:, vi]
            phi[:, j] += 0.5 * (v_j - e_f) + 0.5 * (f - v_k)
            phi[:, k] += 0.5 * (v_k - e_f) + 0.5 * (f - v_j)
        return phi, np.full(n, base)


# =============================================================================
# Componente h4: boosting MM de arboles profundos sobre histogramas
# =============================================================================
class _ComponenteProfundo:
    """Arboles de profundidad ``D`` crecidos por niveles con hojas MM.

    Cada ronda: (1) gradientes ``g_i = w_i (sigma(eta_i) - y_i)``; (2) submuestra
    de filas (``frac_filas``) y de columnas (``frac_columnas``); (3) en cada
    nivel, histogramas de ``g`` y de ``c_i = w_i/4`` por (nodo, variable,
    intervalo) y, por nodo, el corte que maximiza la reduccion del mayorante;
    (4) valores de hoja ``-nu G/(C + lambda)``. La parada temprana usa una
    fraccion estratificada del entrenamiento del componente (nunca la
    validacion externa). La restriccion de hoja minima es sobre la masa
    ponderada ``sum_i w_i >= min_masa`` (analoga a ``min_child_weight``).
    """

    nombre = "profundo"

    def __init__(self, n_rondas, tasa, n_bins, profundidad, lam_hoja, min_masa,
                 frac_columnas, frac_filas, paciencia, frac_validacion, semilla,
                 pares_cociente=0, info_escala=None, mayorante="cota",
                 vecindario_k=0, vecindario_m=4, vecindario_suavizado=20.0,
                 vecindario_pliegues=5):
        self.vecindario_k = vecindario_k
        self.vecindario_m = vecindario_m
        self.vecindario_suavizado = vecindario_suavizado
        self.vecindario_pliegues = vecindario_pliegues
        self.mayorante = mayorante
        self.pares_cociente = pares_cociente
        self.info_escala = info_escala
        self.n_rondas = n_rondas
        self.tasa = tasa
        self.n_bins = n_bins
        self.profundidad = profundidad
        self.lam_hoja = lam_hoja
        self.min_masa = min_masa
        self.frac_columnas = frac_columnas
        self.frac_filas = frac_filas
        self.paciencia = paciencia
        self.frac_validacion = frac_validacion
        self.semilla = semilla

    # ------------------------------------------------------------ un arbol
    @staticmethod
    def _hist(cod, filas, local, pesos_g, pesos_c, cols, K, B):
        """Histogramas de ``g`` y ``c`` por (variable, nodo local, intervalo): (P, K, B)."""
        G = np.empty((cols.size, K, B))
        C = np.empty((cols.size, K, B))
        base = local * B
        for f, j in enumerate(cols):
            idx = base + cod[filas, j]
            G[f] = np.bincount(idx, weights=pesos_g, minlength=K * B).reshape(K, B)
            C[f] = np.bincount(idx, weights=pesos_c, minlength=K * B).reshape(K, B)
        return G, C

    def _construir(self, cod, g, c, cols, B):
        """Crece un arbol por niveles con el truco de resta de histogramas.

        En cada nivel solo se construyen los histogramas del hijo con menos
        filas de cada division; los del hermano son ``padre - hijo pequeno``.
        Devuelve los arrays del arbol y la cota MM de descenso (Prop. 5.1).
        """
        lam, nu, cmin = self.lam_hoja, self.tasa, self.min_masa / 4.0
        feat, umbral, izq, der = [-1], [-1], [-1], [-1]
        valor, masa, G_n, C_n = [0.0], [4.0 * c.sum()], [g.sum()], [c.sum()]
        filas = np.arange(g.size)          # filas que siguen en nodos activos
        nodo = np.zeros(g.size, np.intp)   # indice local del nodo activo de cada fila
        activos = [0]                      # id global de cada nodo activo
        cota = 0.0
        H_G, H_C = self._hist(cod, filas, nodo, g, c, cols, 1, B)

        def cerrar(id_global):
            nonlocal cota
            G, C = G_n[id_global], C_n[id_global]
            valor[id_global] = -nu * G / (C + lam)
            cota += G * G / (C + lam)

        for nivel in range(self.profundidad):
            K = len(activos)
            GL, CL = np.cumsum(H_G, axis=2), np.cumsum(H_C, axis=2)
            GT, CT = GL[:, :, -1:], CL[:, :, -1:]
            puntaje = _ganancia_hojas(GL, CL, lam) + _ganancia_hojas(GT - GL, CT - CL, lam)
            validos = (CL >= cmin) & ((CT - CL) >= cmin)
            por_nodo = np.where(validos, puntaje, -np.inf).transpose(1, 0, 2).reshape(K, -1)
            mejor = np.argmax(por_nodo, axis=1)
            nuevo_activos, mapa, divididos = [], np.full(K, -1, np.intp), []
            for k in range(K):
                id_k = activos[k]
                if not np.isfinite(por_nodo[k, mejor[k]]):
                    cerrar(id_k)                   # sin corte valido: hoja
                    continue
                f, t = divmod(int(mejor[k]), B)
                feat[id_k], umbral[id_k] = int(cols[f]), int(t)
                hijos = ((GL[f, k, t], CL[f, k, t]),
                         (GT[f, k, 0] - GL[f, k, t], CT[f, k, 0] - CL[f, k, t]))
                for lado, (Gh, Ch) in enumerate(hijos):
                    feat.append(-1); umbral.append(-1); izq.append(-1); der.append(-1)
                    valor.append(0.0); masa.append(4.0 * Ch); G_n.append(Gh); C_n.append(Ch)
                    if lado == 0:
                        izq[id_k] = len(feat) - 1
                    else:
                        der[id_k] = len(feat) - 1
                mapa[k] = len(nuevo_activos)
                nuevo_activos += [izq[id_k], der[id_k]]
                divididos.append(k)
            # reasignar filas a los hijos; las de nodos cerrados salen
            sigue = mapa[nodo] >= 0
            padre = nodo[sigue]
            filas = filas[sigue]
            f_k = np.array([feat[a] for a in activos])
            u_k = np.array([umbral[a] for a in activos])
            nodo = mapa[padre] + (cod[filas, f_k[padre]] > u_k[padre])
            activos = nuevo_activos
            if not activos or nivel == self.profundidad - 1:
                break
            # histogramas del siguiente nivel: hijo pequeno por conteo y resta
            K2 = len(activos)
            conteo = np.bincount(nodo, minlength=K2)
            S = len(divididos)
            izq_peq = conteo[0::2] <= conteo[1::2]           # (S,) hijo izquierdo es el pequeno
            peq_local = np.arange(S) * 2 + np.where(izq_peq, 0, 1)
            es_peq = np.zeros(K2, bool)
            es_peq[peq_local] = True
            sel = es_peq[nodo]
            Hs_G, Hs_C = self._hist(cod, filas[sel], nodo[sel] // 2, g[filas[sel]], c[filas[sel]],
                                    cols, S, B)
            padres = np.array(divididos)
            N_G = np.empty((cols.size, K2, B))
            N_C = np.empty((cols.size, K2, B))
            grande_local = peq_local ^ 1
            N_G[:, peq_local], N_C[:, peq_local] = Hs_G, Hs_C
            N_G[:, grande_local] = H_G[:, padres] - Hs_G
            N_C[:, grande_local] = H_C[:, padres] - Hs_C
            H_G, H_C = N_G, N_C
        for id_k in activos:                       # hojas a profundidad maxima
            cerrar(id_k)
        arbol = tuple(np.asarray(a) for a in (feat, umbral, izq, der, valor, masa))
        return arbol, nu * (1.0 - nu / 2.0) * cota

    @staticmethod
    def _predecir_arbol(arbol, cod):
        feat, umbral, izq, der, valor, _ = arbol
        nodo = np.zeros(cod.shape[0], np.intp)
        while True:
            f = feat[nodo]
            interno = np.flatnonzero(f >= 0)
            if interno.size == 0:
                return valor[nodo]
            n_i = nodo[interno]
            derecha = cod[interno, f[interno]] > umbral[n_i]
            nodo[interno] = np.where(derecha, der[n_i], izq[n_i])

    # ----------------------------------------------------------------- fit
    # ------------------------------------------------- cortes de log-cociente
    def _magnitudes(self, X):
        """Columnas numericas en su escala original: x = media + escala * z."""
        info = self.info_escala
        cols = np.asarray(info["columnas"], dtype=np.intp)
        return X[:, cols] * np.asarray(info["escala"], float) + np.asarray(info["media"], float)

    def _elegir_pares(self, X, y):
        """Las ``q`` magnitudes mas informativas del entrenamiento y todos sus pares.

        La informatividad es |AUC univariado - 1/2| calculado SOLO con las filas
        de entrenamiento del componente; se descartan columnas casi constantes o
        binarias (<= 10 valores distintos), cuyo cociente no tiene sentido.
        """
        R = self._magnitudes(X)
        puntaje = np.full(R.shape[1], -1.0)
        for j in range(R.shape[1]):
            if np.unique(R[: min(5000, len(R)), j]).size > 10:
                puntaje[j] = abs(auc_mann_whitney(y, R[:, j]) - 0.5)
        mejores = [j for j in np.argsort(-puntaje)[: self.pares_cociente] if puntaje[j] >= 0]
        self.pares_ = [(int(j), int(k)) for i, j in enumerate(mejores) for k in mejores[i + 1:]]
        absR = np.abs(R)
        self.eps_ = 1e-3 * np.median(absR, axis=0) + 1e-9   # evita log(0)

    def _aumentar(self, X):
        if not self.pares_cociente:
            return X
        L = np.log(np.abs(self._magnitudes(X)) + self.eps_)
        F = np.column_stack([L[:, j] - L[:, k] for j, k in self.pares_]) if self.pares_ else np.empty((len(X), 0))
        return np.hstack([X, F])

    # --------------------------------------------- tasa de riesgo del vecindario
    def _tasa_vecinos(self, arbol, y_arbol, Q):
        """Tasa suavizada de los ``k`` vecinos de cada fila de ``Q`` en ``arbol``.

        El prior es la tasa de las filas del arbol (nunca la de las consultadas).
        """
        from scipy.spatial import cKDTree  # noqa: F401  (el arbol ya es un cKDTree)
        k = min(int(self.vecindario_k), len(y_arbol))
        m, p = float(self.vecindario_suavizado), float(y_arbol.mean())
        salida = np.empty(len(Q))
        for a in range(0, len(Q), 20000):
            _, idx = arbol.query(Q[a:a + 20000], k=k)
            idx = idx.reshape(len(idx), -1)
            salida[a:a + 20000] = (y_arbol[idx].sum(axis=1) + m * p) / (k + m)
        return salida

    def _ajustar_vecindario(self, Xa, y, rng):
        """Elige el espacio del vecindario y calcula su tasa fuera de pliegue.

        1. Espacio: las ``m`` columnas de ``Xa`` (originales y log-cocientes) con
           mayor ``|AUC univariado - 1/2|`` en una submuestra de hasta 20,000
           filas de ESTE entrenamiento, descartando las de <= 10 valores.
        2. Estandarizacion con su mediana y desviacion tipica.
        3. Cross-fitting en ``vecindario_pliegues`` pliegues estratificados: cada
           fila recibe la tasa de sus ``k`` vecinos en los OTROS pliegues, de modo
           que ninguna fila ve su propia etiqueta. Para filas nuevas se usa el
           arbol con todo el entrenamiento.
        """
        from scipy.spatial import cKDTree
        n = len(y)
        muestra = rng.choice(n, size=min(n, 20000), replace=False)
        puntaje = np.full(Xa.shape[1], -1.0)
        for j in range(Xa.shape[1]):
            col = Xa[muestra, j]
            if np.unique(col[:5000]).size > 10:
                puntaje[j] = abs(auc_mann_whitney(y[muestra], col) - 0.5)
        self.vec_cols_ = np.asarray([j for j in np.argsort(-puntaje)[: self.vecindario_m]
                                     if puntaje[j] >= 0], dtype=np.intp)
        Z = Xa[:, self.vec_cols_]
        self.vec_med_ = np.median(Z, axis=0)
        esc = Z.std(axis=0)
        self.vec_esc_ = np.where(esc > 1e-12, esc, 1.0)
        E = (Z - self.vec_med_) / self.vec_esc_
        pliegue = np.empty(n, np.intp)
        for clase in (0.0, 1.0):
            idx = np.flatnonzero(y == clase)
            pliegue[idx] = rng.permutation(np.arange(idx.size) % self.vecindario_pliegues)
        oof = np.empty(n)
        for f in range(self.vecindario_pliegues):
            dentro = pliegue == f
            oof[dentro] = self._tasa_vecinos(cKDTree(E[~dentro]), y[~dentro], E[dentro])
        self.vec_pliegue_ = pliegue
        self.vec_oof_ = oof
        self.vec_arbol_ = cKDTree(E)
        self.vec_y_ = np.asarray(y, dtype=np.float64)
        return oof

    def _vecindario(self, Xa):
        E = (Xa[:, self.vec_cols_] - self.vec_med_) / self.vec_esc_
        return self._tasa_vecinos(self.vec_arbol_, self.vec_y_, E)

    def _aumentar_todo(self, X):
        """Columnas originales + log-cocientes + tasa del vecindario (si aplica)."""
        Xa = self._aumentar(X)
        if self.vecindario_k:
            Xa = np.hstack([Xa, self._vecindario(Xa)[:, None]])
        return Xa

    def fit(self, X, y, sw):
        rng = np.random.default_rng(self.semilla)
        self.n_originales_ = X.shape[1]
        self.pares_ = []
        if self.pares_cociente:
            if self.info_escala is None:
                raise ValueError("pares_cociente > 0 requiere info_escala (media y escala de las columnas numericas).")
            self._elegir_pares(X, y)
        X = self._aumentar(X)
        if self.vecindario_k:
            rng_v = np.random.default_rng(self.semilla + 7919)
            X = np.hstack([X, self._ajustar_vecindario(X, y, rng_v)[:, None]])
        self.disc_ = _Discretizador(self.n_bins).fit(X)
        cod = np.asfortranarray(self.disc_.transform(X))
        B = self.disc_.B_
        n, p = X.shape
        # particion estratificada para la parada temprana
        es_val = np.zeros(n, bool)
        if self.paciencia > 0 and self.frac_validacion > 0:
            for clase in (0.0, 1.0):
                idx = np.flatnonzero(y == clase)
                k = int(round(self.frac_validacion * idx.size))
                es_val[rng.choice(idx, size=k, replace=False)] = True
        tr, va = np.flatnonzero(~es_val), np.flatnonzero(es_val)
        agudo = self.mayorante != "cota"
        c_tr = curvatura_mm(None, sw[tr])
        self.intercepto_ = _log_odds_ponderado(y[tr], sw[tr])
        eta_tr = np.full(tr.size, self.intercepto_)
        eta_va = np.full(va.size, self.intercepto_)
        historial = [perdida_logistica_ponderada(y[tr], eta_tr, sw[tr])]
        hist_val, cotas, arboles = [], [], []
        mejor, mejor_t, sin_mejora = np.inf, 0, 0
        for _ in range(self.n_rondas):
            g = sw[tr] * (expit(eta_tr) - y[tr])
            if self.frac_filas < 1.0:
                sub = np.flatnonzero(rng.random(tr.size) < self.frac_filas)
            else:
                sub = np.arange(tr.size)
            cols = _seleccionar_columnas(rng, p, self.frac_columnas)
            if agudo:  # curvatura que depende del eta actual
                c_tr = curvatura_mm(eta_tr, sw[tr], self.mayorante)
            arbol, cota = self._construir(cod[tr[sub]], g[sub], c_tr[sub], cols, B)
            arboles.append(arbol)
            cotas.append(cota / tr.size)
            eta_tr += self._predecir_arbol(arbol, cod[tr])
            historial.append(perdida_logistica_ponderada(y[tr], eta_tr, sw[tr]))
            if va.size:
                eta_va += self._predecir_arbol(arbol, cod[va])
                perdida_va = perdida_logistica_ponderada(y[va], eta_va, sw[va])
                hist_val.append(perdida_va)
                if perdida_va < mejor - 1e-9:
                    mejor, mejor_t, sin_mejora = perdida_va, len(arboles), 0
                else:
                    sin_mejora += 1
                    if sin_mejora >= self.paciencia:
                        break
        n_arboles = mejor_t if va.size else len(arboles)
        self.arboles_ = arboles[:n_arboles]
        self.historial_ = np.asarray(historial[: n_arboles + 1])
        self.historial_validacion_ = np.asarray(hist_val)
        self.cotas_descenso_ = np.asarray(cotas[:n_arboles])
        self.n_arboles_ = n_arboles
        self.n_features_ = p
        return self

    def margen(self, X):
        cod = self.disc_.transform(self._aumentar_todo(X))
        s = np.full(X.shape[0], self.intercepto_)
        for arbol in self.arboles_:
            s += self._predecir_arbol(arbol, cod)
        return s

    def atribucion(self, X):
        """TreeSHAP exacto dependiente de la ruta (Lundberg et al., 2020), propio.

        El valor de cada log-cociente ``log|x_j| - log|x_k|`` se reparte en
        partes iguales entre ``x_j`` y ``x_k``, y el de la tasa del vecindario en
        partes iguales entre las ``m`` columnas que definen su espacio (si una es
        un log-cociente, su parte se reparte a su vez entre sus dos magnitudes).
        La suma total no cambia, de modo que la eficiencia
        ``base + sum(phi) = margen`` sigue siendo exacta.
        """
        cod = self.disc_.transform(self._aumentar_todo(X))
        phi = np.zeros((X.shape[0], self.n_features_))
        base = self.intercepto_
        for arbol in self.arboles_:
            base += _valor_esperado_arbol(arbol)
            for i in range(X.shape[0]):
                _treeshap_arbol(cod[i], arbol, phi[i])
        p0 = self.n_originales_
        n_aum = p0 + len(self.pares_)
        if self.vecindario_k:                      # tasa del vecindario -> sus m columnas
            for j in self.vec_cols_:
                phi[:, j] += phi[:, n_aum] / len(self.vec_cols_)
        out = phi[:, :p0].copy()
        if self.pares_:
            cols = np.asarray(self.info_escala["columnas"], dtype=np.intp)
            for r, (j, k) in enumerate(self.pares_):
                out[:, cols[j]] += 0.5 * phi[:, p0 + r]
                out[:, cols[k]] += 0.5 * phi[:, p0 + r]
        return out, np.full(X.shape[0], base)


def _valor_esperado_arbol(arbol):
    """E[f] bajo las masas de los nodos (valor base de TreeSHAP)."""
    feat, _, izq, der, valor, masa = arbol

    def rec(j):
        if feat[j] < 0:
            return valor[j]
        return (masa[izq[j]] * rec(izq[j]) + masa[der[j]] * rec(der[j])) / masa[j]
    return float(rec(0))


def _treeshap_arbol(x_cod, arbol, phi):
    """Algoritmo 2 de Lundberg et al. (2020) en O(L D^2); acumula en ``phi``.

    Cada elemento del camino guarda (variable, fraccion cero, fraccion uno,
    peso de permutacion). ``x_cod`` son los codigos de intervalo de una fila.
    """
    feat, umbral, izq, der, valor, masa = arbol

    def extender(camino, z, o, d):
        camino = [list(e) for e in camino]
        prof = len(camino)
        camino.append([d, z, o, 1.0 if prof == 0 else 0.0])
        for i in range(prof - 1, -1, -1):
            camino[i + 1][3] += o * camino[i][3] * (i + 1) / (prof + 1)
            camino[i][3] = z * camino[i][3] * (prof - i) / (prof + 1)
        return camino

    def deshacer(camino, k):
        prof = len(camino) - 1
        z, o = camino[k][1], camino[k][2]
        camino = [list(e) for e in camino]
        siguiente = camino[prof][3]
        for i in range(prof - 1, -1, -1):
            if o != 0:
                tmp = camino[i][3]
                camino[i][3] = siguiente * (prof + 1) / ((i + 1) * o)
                siguiente = tmp - camino[i][3] * z * (prof - i) / (prof + 1)
            else:
                camino[i][3] = camino[i][3] * (prof + 1) / (z * (prof - i))
        for i in range(k, prof):
            camino[i][0], camino[i][1], camino[i][2] = camino[i + 1][0], camino[i + 1][1], camino[i + 1][2]
        return camino[:prof]

    def suma_deshecha(camino, k):
        prof = len(camino) - 1
        z, o = camino[k][1], camino[k][2]
        siguiente = camino[prof][3]
        total = 0.0
        for i in range(prof - 1, -1, -1):
            if o != 0:
                tmp = siguiente * (prof + 1) / ((i + 1) * o)
                total += tmp
                siguiente = camino[i][3] - tmp * z * (prof - i) / (prof + 1)
            else:
                total += (camino[i][3] / z) / ((prof - i) / (prof + 1))
        return total

    def recorrer(j, camino, z, o, d):
        camino = extender(camino, z, o, d)
        if feat[j] < 0:
            for k in range(1, len(camino)):
                w = suma_deshecha(camino, k)
                phi[camino[k][0]] += w * (camino[k][2] - camino[k][1]) * valor[j]
            return
        caliente, frio = (der[j], izq[j]) if x_cod[feat[j]] > umbral[j] else (izq[j], der[j])
        z_in, o_in = 1.0, 1.0
        for k in range(len(camino)):
            if camino[k][0] == feat[j]:
                z_in, o_in = camino[k][1], camino[k][2]
                camino = deshacer(camino, k)
                break
        recorrer(caliente, camino, z_in * masa[caliente] / masa[j], o_in, feat[j])
        recorrer(frio, camino, z_in * masa[frio] / masa[j], 0.0, feat[j])

    recorrer(0, [], 1.0, 1.0, -1)


# =============================================================================
# Meta-aprendiz en el simplex
# =============================================================================
def _desempacar(theta, M):
    """``theta = (alpha_0, rho, nu_1..nu_M)`` -> ``(alpha_0, gamma=e^rho, softmax(nu))``."""
    a0, rho, nu = theta[0], theta[1], theta[2:2 + M]
    w = np.exp(nu - nu.max())
    return a0, float(np.exp(rho)), w / w.sum()


def _objetivo_meta(theta, Z, y, sw, lam):
    """Entropia ponderada media + ``lam ||omega - 1/M||^2`` y su gradiente analitico."""
    n, M = Z.shape
    a0, gamma, omega = _desempacar(theta, M)
    zw = Z @ omega
    eta = a0 + gamma * zw
    dif = omega - 1.0 / M
    valor = np.sum(sw * (np.logaddexp(0.0, eta) - y * eta)) / n + lam * np.dot(dif, dif)
    r = sw * (expit(eta) - y) / n                  # d valor / d eta_i
    d_omega = gamma * (Z.T @ r) + 2.0 * lam * dif
    d_nu = omega * (d_omega - np.dot(omega, d_omega))  # jacobiano de softmax
    return valor, np.r_[r.sum(), gamma * np.dot(r, zw), d_nu]


def _ajustar_meta(Z, y, sw, lam, max_iter):
    M = Z.shape[1]
    theta0 = np.zeros(M + 2)  # omega uniforme, gamma = 1, alpha_0 = 0
    limites = [(None, None), (-10.0, 10.0)] + [(-30.0, 30.0)] * M
    return minimize(_objetivo_meta, theta0, args=(Z, y, sw, lam), jac=True,
                    method="L-BFGS-B", bounds=limites,
                    options={"maxiter": max_iter, "gtol": 1e-8})


def _eta_meta(theta, Z):
    a0, gamma, omega = _desempacar(theta, Z.shape[1])
    return a0 + gamma * (Z @ omega)


# =============================================================================
# Estimador publico
# =============================================================================
class EnsambleLogitAditivoMM(ClassifierMixin, BaseEstimator):
    """ELAR-MM: ensamble logit-aditivo con componentes MM y meta-aprendiz en el simplex.

    Parameters
    ----------
    componentes : tuple of {"lineal", "aditivo", "pares", "profundo"}
        Componentes base ``h_m``. Por defecto ``("lineal", "pares", "profundo")``:
        una vista lineal auditable, una de interacciones de orden <= 2 y una de
        interacciones de orden alto. Subconjuntos permiten la ablacion A5.
    n_pliegues : int, default=3
        Pliegues ``J`` del cross-fitting de margenes y del meta-aprendiz.
    lam : float or "auto", default="auto"
        Regularizacion del meta-aprendiz hacia la combinacion uniforme. Con
        ``"auto"`` se elige en una rejilla log de ``[1e-4, 1e2]`` maximizando el
        AUC del meta-aprendiz por cross-fitting (empates -> mayor ``lam``).
    n_lambdas : int, default=13
        Tamano de la rejilla de ``lam`` cuando ``lam="auto"``.
    reajuste_final : bool, default=False
        ``False``: la prediccion promedia los ``J`` modelos del cross-fitting de
        cada componente (bagging por pliegues, sin coste extra). ``True``:
        reajusta cada componente sobre todo el entrenamiento.
    ponderar_clases : bool, default=True
        Usa ``w_k = n/(2 n_k)`` en todas las perdidas (ablacion A1: ``False``).
    corregir_prior : bool, default=True
        Aplica ``eta = eta_b - log(w_1/w_0)``. Sin efecto si no se pondera.
    coste_fn, coste_fp : float, default=10.0, 1.0
        Costes de falso negativo y falso positivo para el umbral.
    criterio_umbral : {"coste", "defecto", "bayes", "youden"} or float
        Criterio del umbral de decision (ablacion A2).
    alpha_l1 : float, default=1e-3
        Penalizacion L1 del componente lineal (sobre la perdida media).
    max_iter_lineal : int, default=500
        Iteraciones maximas de MFISTA.
    tol_lineal : float, default=1e-7
        Tolerancia de parada de MFISTA.
    n_rondas_aditivo, n_rondas_pares : int, default=200
        Rondas de boosting de los componentes ``aditivo`` y ``pares``.
    tasa_aprendizaje : float in (0, 2), default=0.1
        Contraccion ``nu`` de los pasos MM de ``aditivo`` y ``pares``.
    n_bins : int in [2, 255], default=32
        Intervalos de cuantiles por variable.
    lam_hoja : float >= 0, default=1.0
        Regularizacion L2 de los valores de hoja.
    min_muestras_hoja : int >= 1, default=20
        Filas minimas por hoja (``aditivo``, ``pares``) y masa ponderada minima
        ``sum_i w_i`` por hoja (``profundo``).
    frac_columnas : float in (0, 1], default=1.0
        Fraccion de columnas evaluadas por ronda en ``aditivo`` y ``pares``.
    n_rondas_profundo : int, default=600
        Maximo de arboles del componente ``profundo``.
    tasa_profundo : float in (0, 2), default=0.05
        Contraccion de los pasos MM del componente ``profundo``.
    profundidad : int in [1, 12], default=6
        Profundidad maxima de los arboles de ``profundo``.
    frac_filas : float in (0, 1], default=0.8
        Submuestreo de filas por arbol en ``profundo``.
    frac_columnas_profundo : float in (0, 1], default=0.5
        Submuestreo de columnas por arbol en ``profundo``.
    pares_cociente : int >= 0, default=0
        ELAR-R: numero ``q`` de magnitudes numericas (las mas informativas del
        entrenamiento) cuyos ``q(q-1)/2`` log-cocientes ``log|x_j| - log|x_k|``
        puede usar el componente ``profundo`` como cortes. 0 desactiva la opcion.
    info_escala : dict or None
        ``{"columnas": indices, "media": ..., "escala": ...}`` de las columnas
        numericas estandarizadas por el preprocesador, para reconstruir su
        escala original (requerido si ``pares_cociente > 0``). No contiene
        informacion de la etiqueta.
    mayorante : {"cota", "agudo"}, default="cota"
        Curvatura del mayorante cuadratico de las hojas MM (``aditivo``,
        ``pares`` y ``profundo``). ``"cota"``: ``w_i/4`` (constante).
        ``"agudo"``: ``w_i tanh(eta_i/2)/(2 eta_i)``, el mayorante mas ajustado
        (iteracion 8 del protocolo); conserva la garantia de descenso de la
        Proposicion 5.1 y da pasos mas largos. Con ``"agudo"`` la restriccion de
        hoja minima de ``profundo`` se aplica a la masa de curvatura
        ``4 sum_i c_i`` (analoga a ``min_child_weight`` sobre la hessiana).
    vecindario_k : int >= 0, default=0
        Si es > 0, la vista ``profundo`` construye dentro de ``fit`` una entrada
        adicional: la tasa de mora suavizada de los ``vecindario_k`` vecinos mas
        cercanos (arbol k-d de SciPy) en el espacio de sus ``vecindario_m``
        columnas mas informativas (originales o log-cocientes, elegidas solo con
        su entrenamiento), calculada con cross-fitting para que ninguna fila vea
        su propia etiqueta (enmienda E2 del protocolo). 0 la desactiva.
    vecindario_m : int >= 1, default=4
        Dimension del espacio del vecindario.
    paciencia : int >= 0, default=40
        Rondas sin mejora en la perdida de parada temprana (0 la desactiva).
    frac_validacion : float in [0, 0.5), default=0.1
        Fraccion estratificada del entrenamiento reservada para la parada temprana.
    max_iter_meta : int, default=500
        Iteraciones maximas de L-BFGS-B del meta-aprendiz.
    random_state : int, default=42
        Semilla de pliegues y submuestreos.

    Attributes
    ----------
    classes_, n_features_in_, modelos_ (dict nombre -> lista de componentes
    ajustados), margenes_oof_, mu_, sigma_, lam_, alpha0_, gamma_, omega_,
    theta_, pesos_clase_, proba_oof_, umbral_, busqueda_lambda_,
    convergencia_meta_.
    """

    def __init__(self, componentes=("lineal", "pares", "profundo"), n_pliegues=3, lam="auto",
                 n_lambdas=13, reajuste_final=False, ponderar_clases=True, corregir_prior=True,
                 coste_fn=10.0, coste_fp=1.0, criterio_umbral="coste",
                 alpha_l1=1e-3, max_iter_lineal=500, tol_lineal=1e-7,
                 n_rondas_aditivo=200, n_rondas_pares=200, tasa_aprendizaje=0.1,
                 n_bins=32, lam_hoja=1.0, min_muestras_hoja=20, frac_columnas=1.0,
                 n_rondas_profundo=600, tasa_profundo=0.05, profundidad=6, frac_filas=0.8,
                 frac_columnas_profundo=0.5, paciencia=40, frac_validacion=0.1,
                 pares_cociente=0, info_escala=None, max_iter_meta=500, random_state=42,
                 mayorante="cota", vecindario_k=0, vecindario_m=4):
        self.mayorante = mayorante
        self.vecindario_k = vecindario_k
        self.vecindario_m = vecindario_m
        self.componentes = componentes
        self.n_pliegues = n_pliegues
        self.lam = lam
        self.n_lambdas = n_lambdas
        self.reajuste_final = reajuste_final
        self.ponderar_clases = ponderar_clases
        self.corregir_prior = corregir_prior
        self.coste_fn = coste_fn
        self.coste_fp = coste_fp
        self.criterio_umbral = criterio_umbral
        self.alpha_l1 = alpha_l1
        self.max_iter_lineal = max_iter_lineal
        self.tol_lineal = tol_lineal
        self.n_rondas_aditivo = n_rondas_aditivo
        self.n_rondas_pares = n_rondas_pares
        self.tasa_aprendizaje = tasa_aprendizaje
        self.n_bins = n_bins
        self.lam_hoja = lam_hoja
        self.min_muestras_hoja = min_muestras_hoja
        self.frac_columnas = frac_columnas
        self.n_rondas_profundo = n_rondas_profundo
        self.tasa_profundo = tasa_profundo
        self.profundidad = profundidad
        self.frac_filas = frac_filas
        self.frac_columnas_profundo = frac_columnas_profundo
        self.paciencia = paciencia
        self.frac_validacion = frac_validacion
        self.pares_cociente = pares_cociente
        self.info_escala = info_escala
        self.max_iter_meta = max_iter_meta
        self.random_state = random_state

    # ------------------------------------------------------------------ fit
    def fit(self, X, y):
        """Ajusta ELAR-MM (Algoritmo 5.1 del capitulo 5).

        Parameters
        ----------
        X : array-like of shape (n, p), numerico y sin NaN/inf
        y : array-like of shape (n,), exactamente dos clases

        Returns
        -------
        self
        """
        self._validar_parametros()
        X, y = check_X_y(X, y, dtype=np.float64, y_numeric=False)
        check_classification_targets(y)
        self.classes_ = np.unique(y)
        # type_of_target tambien llama "binary" a un vector de una sola clase
        if type_of_target(y) != "binary" or self.classes_.size != 2:
            raise ValueError("ELAR-MM es un clasificador binario: y debe tener exactamente dos clases.")
        y01 = (y == self.classes_[1]).astype(np.float64)
        n_min = int(min(y01.sum(), y01.size - y01.sum()))
        if n_min < self.n_pliegues:
            raise ValueError(f"Cada clase necesita al menos n_pliegues={self.n_pliegues} observaciones.")
        self.n_features_in_ = X.shape[1]
        nombres = list(self.componentes)
        M = len(nombres)

        self.pesos_clase_ = _pesos_clase(y01) if self.ponderar_clases else (1.0, 1.0)
        w0, w1 = self.pesos_clase_
        sw = np.where(y01 == 1.0, w1, w0)
        pliegues = list(StratifiedKFold(self.n_pliegues, shuffle=True,
                                        random_state=self.random_state).split(X, y01))

        # 1) margenes fuera de muestra por cross-fitting de cada componente;
        #    los J modelos de cada componente se conservan para predecir
        S = np.empty((y01.size, M))
        modelos = {nombre: [] for nombre in nombres}
        for j, (tr, va) in enumerate(pliegues):
            for m, nombre in enumerate(nombres):
                comp = self._crear_componente(nombre, j).fit(X[tr], y01[tr], sw[tr])
                S[va, m] = comp.margen(X[va])
                modelos[nombre].append(comp)
        self.margenes_oof_ = S
        self.y_oof_ = y01

        # 2) estandarizacion con estadisticos fuera de muestra
        self.mu_ = S.mean(axis=0)
        self.sigma_ = S.std(axis=0)
        self.sigma_[self.sigma_ < 1e-12] = 1.0
        Z = (S - self.mu_) / self.sigma_

        # 3) lambda y meta-aprendiz en el simplex
        if self.lam == "auto":
            self.lam_ = self._buscar_lambda(Z, y01, sw, pliegues)
        else:
            self.lam_ = float(self.lam)
            self.busqueda_lambda_ = [(self.lam_, np.nan)]
        res = _ajustar_meta(Z, y01, sw, self.lam_, self.max_iter_meta)
        self.convergencia_meta_ = bool(res.success)
        if not res.success:
            warnings.warn(f"El meta-aprendiz no convergio: {res.message}", RuntimeWarning)
        self.theta_ = res.x
        self.alpha0_, self.gamma_, self.omega_ = _desempacar(res.x, M)

        # 4) umbral con un segundo cross-fitting del meta-aprendiz
        eta_oof = np.empty(y01.size)
        for tr, va in pliegues:
            r = _ajustar_meta(Z[tr], y01[tr], sw[tr], self.lam_, self.max_iter_meta)
            eta_oof[va] = _eta_meta(r.x, Z[va])
        self.proba_oof_ = expit(eta_oof - self._desplazamiento_prior())
        if isinstance(self.criterio_umbral, str):
            self.umbral_ = umbral_optimo(self.proba_oof_, y01, self.criterio_umbral,
                                         self.coste_fn, self.coste_fp)
        else:
            self.umbral_ = float(self.criterio_umbral)

        # 5) modelos de prediccion: promedio de pliegues o reajuste completo
        if self.reajuste_final:
            modelos = {nombre: [self._crear_componente(nombre, self.n_pliegues).fit(X, y01, sw)]
                       for nombre in nombres}
        self.modelos_ = modelos
        return self

    # ----------------------------------------------------------- prediccion
    def decision_function(self, X):
        """Logit poblacional ``eta(x) = alpha_0 + gamma sum_m omega_m z_m(x) - log(w1/w0)``."""
        check_is_fitted(self, "modelos_")
        return _eta_meta(self.theta_, self._z(X)) - self._desplazamiento_prior()

    def predict_proba(self, X):
        """Probabilidades ``[P(classes_[0]), P(classes_[1])]`` de forma (n, 2)."""
        p = expit(self.decision_function(X))
        return np.column_stack([1.0 - p, p])

    def predict(self, X):
        """Decision de coste ``classes_[1]`` si ``pi(x) >= u*``."""
        positivo = self.predict_proba(X)[:, 1] >= self.umbral_
        return self.classes_[positivo.astype(np.intp)]

    def margenes(self, X):
        """Margenes ``s_m(x)`` (promedio de los modelos de cada componente), forma (n, M)."""
        X = self._validar_X(X)
        return np.column_stack([np.mean([c.margen(X) for c in lista], axis=0)
                                for lista in self.modelos_.values()])

    def pesos(self):
        """Parametros del meta-aprendiz y pesos efectivos ``gamma*omega_m/sigma_m``."""
        check_is_fitted(self, "modelos_")
        nombres = list(self.modelos_)
        return {
            "alpha0": float(self.alpha0_),
            "gamma": float(self.gamma_),
            "lambda": float(self.lam_),
            "omega": dict(zip(nombres, map(float, self.omega_))),
            "efectivos": dict(zip(nombres, map(float, self.gamma_ * self.omega_ / self.sigma_))),
            "desplazamiento_prior": float(self._desplazamiento_prior()),
            "umbral": float(self.umbral_),
        }

    def logit_variante(self, X, componentes=None, meta="simplex", lam=None):
        """Logit de una variante de ablacion sin reajustar los componentes.

        Reutiliza los margenes fuera de muestra y los modelos ya ajustados; solo
        cambia el meta-aprendiz, de modo que la comparacion con el modelo
        completo es pareada y exacta.

        Parameters
        ----------
        componentes : sequence of str, optional
            Subconjunto de componentes (ablacion A5). Por defecto, todos.
        meta : {"simplex", "uniforme", "libre"}
            ``"simplex"``: meta-aprendiz del modelo con ``lam``; ``"uniforme"``:
            promedio de margenes estandarizados (A3, Prop. 5.2 con lam -> inf);
            ``"libre"``: logistica ponderada sin restricciones sobre ``z`` (A4).
        lam : float, optional
            Regularizacion para ``meta="simplex"`` (por defecto ``lam_``).
        """
        check_is_fitted(self, "modelos_")
        nombres = list(self.modelos_)
        sel = [nombres.index(c) for c in (componentes or nombres)]
        Z_oof = ((self.margenes_oof_ - self.mu_) / self.sigma_)[:, sel]
        w0, w1 = self.pesos_clase_
        sw = np.where(self.y_oof_ == 1.0, w1, w0)
        Z = self._z(X)[:, sel]
        if meta == "libre":
            Z1 = np.column_stack([np.ones(Z_oof.shape[0]), Z_oof])

            def objetivo(b):
                eta = Z1 @ b
                r = sw * (expit(eta) - self.y_oof_) / eta.size
                return float(np.sum(sw * (np.logaddexp(0.0, eta) - self.y_oof_ * eta)) / eta.size), Z1.T @ r
            b = minimize(objetivo, np.zeros(Z1.shape[1]), jac=True, method="L-BFGS-B",
                         options={"maxiter": self.max_iter_meta, "gtol": 1e-8}).x
            eta = b[0] + Z @ b[1:]
        else:
            lam_v = 1e8 if meta == "uniforme" else (self.lam_ if lam is None else float(lam))
            if meta not in ("simplex", "uniforme"):
                raise ValueError("meta debe ser 'simplex', 'uniforme' o 'libre'.")
            r = _ajustar_meta(Z_oof, self.y_oof_, sw, lam_v, self.max_iter_meta)
            eta = _eta_meta(r.x, Z)
        return eta - self._desplazamiento_prior()

    def historial_perdida(self):
        """Trayectorias de la perdida de entrenamiento del primer modelo de cada componente."""
        check_is_fitted(self, "modelos_")
        return {nombre: lista[0].historial_ for nombre, lista in self.modelos_.items()}

    # ----------------------------------------------------------- atribucion
    def contribuciones(self, X):
        """Atribucion aditiva exacta del logit del ensamble a las variables.

        ``eta`` es lineal en los margenes y cada margen es un promedio de
        modelos; por linealidad del valor de Shapley,
        ``phi_j(x) = sum_m a_m mean_r phi_{m,r,j}(x)`` con ``a_m = gamma omega_m /
        sigma_m``. Para ``lineal``, ``aditivo`` y ``pares`` los valores son
        intervencionales y de forma cerrada; para ``profundo`` son los de
        TreeSHAP dependiente de la ruta. En todos los casos se cumple la
        eficiencia ``base + phi.sum(1) == decision_function(X)``.

        Returns
        -------
        dict con ``phi`` (n, p), ``base`` (n,) y ``por_componente`` (nombre -> (n, p)).
        """
        X = self._validar_X(X)
        coef = self.gamma_ * self.omega_ / self.sigma_
        phi = np.zeros(X.shape)
        base = np.full(X.shape[0], self.alpha0_ - self._desplazamiento_prior())
        por_componente = {}
        for m, (nombre, lista) in enumerate(self.modelos_.items()):
            partes = [c.atribucion(X) for c in lista]
            phi_m = np.mean([p for p, _ in partes], axis=0)
            base_m = np.mean([b for _, b in partes], axis=0)
            por_componente[nombre] = phi_m
            phi += coef[m] * phi_m
            base += coef[m] * (base_m - self.mu_[m])
        return {"phi": phi, "base": base, "por_componente": por_componente}

    # -------------------------------------------------------------- internos
    def _validar_parametros(self):
        comps = self.componentes
        if isinstance(comps, str) or len(comps) == 0:
            raise ValueError("componentes debe ser una secuencia no vacia de nombres.")
        if len(set(comps)) != len(comps) or any(c not in _COMPONENTES_VALIDOS for c in comps):
            raise ValueError(f"componentes debe contener nombres distintos de {_COMPONENTES_VALIDOS}.")
        if not isinstance(self.n_pliegues, numbers.Integral) or self.n_pliegues < 2:
            raise ValueError("n_pliegues debe ser un entero >= 2.")
        if not (self.lam == "auto" or (isinstance(self.lam, numbers.Real) and self.lam >= 0)):
            raise ValueError("lam debe ser 'auto' o un numero >= 0.")
        if isinstance(self.criterio_umbral, str):
            if self.criterio_umbral not in _CRITERIOS_UMBRAL:
                raise ValueError(f"criterio_umbral debe ser uno de {_CRITERIOS_UMBRAL} o un numero.")
        elif not (isinstance(self.criterio_umbral, numbers.Real) and 0.0 <= self.criterio_umbral <= 1.0):
            raise ValueError("Un criterio_umbral numerico debe estar en [0, 1].")
        for nombre in ("tasa_aprendizaje", "tasa_profundo"):
            if not 0.0 < getattr(self, nombre) < 2.0:
                raise ValueError(f"{nombre} debe estar en (0, 2) para garantizar el descenso.")
        if not (isinstance(self.n_bins, numbers.Integral) and 2 <= self.n_bins <= 255):
            raise ValueError("n_bins debe ser un entero en [2, 255].")
        if self.lam_hoja < 0 or self.alpha_l1 < 0:
            raise ValueError("lam_hoja y alpha_l1 deben ser >= 0.")
        if not (isinstance(self.min_muestras_hoja, numbers.Integral) and self.min_muestras_hoja >= 1):
            raise ValueError("min_muestras_hoja debe ser un entero >= 1.")
        for nombre in ("frac_columnas", "frac_columnas_profundo", "frac_filas"):
            if not 0.0 < getattr(self, nombre) <= 1.0:
                raise ValueError(f"{nombre} debe estar en (0, 1].")
        if not 0.0 <= self.frac_validacion < 0.5:
            raise ValueError("frac_validacion debe estar en [0, 0.5).")
        if not (isinstance(self.profundidad, numbers.Integral) and 1 <= self.profundidad <= 12):
            raise ValueError("profundidad debe ser un entero en [1, 12].")
        if not (isinstance(self.pares_cociente, numbers.Integral) and self.pares_cociente >= 0):
            raise ValueError("pares_cociente debe ser un entero >= 0.")
        if self.pares_cociente and self.info_escala is None:
            raise ValueError("pares_cociente > 0 requiere info_escala.")
        if not (isinstance(self.paciencia, numbers.Integral) and self.paciencia >= 0):
            raise ValueError("paciencia debe ser un entero >= 0.")
        for nombre in ("n_rondas_aditivo", "n_rondas_pares", "n_rondas_profundo",
                       "max_iter_lineal", "max_iter_meta", "n_lambdas"):
            valor = getattr(self, nombre)
            if not (isinstance(valor, numbers.Integral) and valor >= 1):
                raise ValueError(f"{nombre} debe ser un entero >= 1.")
        if self.coste_fn <= 0 or self.coste_fp <= 0:
            raise ValueError("coste_fn y coste_fp deben ser positivos.")
        if self.mayorante not in _MAYORANTES:
            raise ValueError(f"mayorante debe ser uno de {_MAYORANTES}.")
        if not (isinstance(self.vecindario_k, numbers.Integral) and self.vecindario_k >= 0):
            raise ValueError("vecindario_k debe ser un entero >= 0.")
        if not (isinstance(self.vecindario_m, numbers.Integral) and self.vecindario_m >= 1):
            raise ValueError("vecindario_m debe ser un entero >= 1.")

    def _crear_componente(self, nombre, pliegue=0):
        """Crea el componente ``nombre``; la semilla cambia con el pliegue para diversificar."""
        semilla = int(self.random_state) + 7919 * int(pliegue)
        if nombre == "lineal":
            return _ComponenteLineal(self.alpha_l1, self.max_iter_lineal, self.tol_lineal)
        if nombre == "profundo":
            return _ComponenteProfundo(self.n_rondas_profundo, self.tasa_profundo, self.n_bins,
                                       self.profundidad, self.lam_hoja, float(self.min_muestras_hoja),
                                       self.frac_columnas_profundo, self.frac_filas,
                                       self.paciencia, self.frac_validacion, semilla,
                                       self.pares_cociente, self.info_escala, self.mayorante,
                                       int(self.vecindario_k), int(self.vecindario_m))
        clase = _ComponenteAditivo if nombre == "aditivo" else _ComponentePares
        rondas = self.n_rondas_aditivo if nombre == "aditivo" else self.n_rondas_pares
        return clase(rondas, self.tasa_aprendizaje, self.n_bins, self.lam_hoja,
                     self.min_muestras_hoja, self.frac_columnas, semilla, self.mayorante)

    def _validar_X(self, X):
        check_is_fitted(self, "modelos_")
        X = check_array(X, dtype=np.float64)
        if X.shape[1] != self.n_features_in_:
            raise ValueError(f"X tiene {X.shape[1]} columnas, pero el modelo se ajusto con "
                             f"{self.n_features_in_}.")
        return X

    def _z(self, X):
        return (self.margenes(X) - self.mu_) / self.sigma_

    def _desplazamiento_prior(self):
        if self.ponderar_clases and self.corregir_prior:
            w0, w1 = self.pesos_clase_
            return float(np.log(w1 / w0))
        return 0.0

    def _buscar_lambda(self, Z, y, sw, pliegues):
        rejilla = np.logspace(-4, 2, self.n_lambdas)
        valores = []
        for lam in rejilla:
            eta = np.empty(y.size)
            for tr, va in pliegues:
                r = _ajustar_meta(Z[tr], y[tr], sw[tr], lam, self.max_iter_meta)
                eta[va] = _eta_meta(r.x, Z[va])
            valores.append(auc_mann_whitney(y, eta))
        self.busqueda_lambda_ = list(zip(rejilla.tolist(), valores))
        mejor = max(valores)
        # ante empates, mas regularizacion (mas cerca del promedio uniforme)
        return float(max(l for l, v in zip(rejilla, valores) if v >= mejor - 1e-12))
