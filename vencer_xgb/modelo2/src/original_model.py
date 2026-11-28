r"""Modelo original #2: stacking ponderado por desacuerdo (StackingDesacuerdo).

Formulación
-----------
Sean M modelos miembro y m_k(x) el margen (logit) del miembro k. Con media μ_k y desviación s_k de los márgenes
fuera de pliegue (OOF) del entrenamiento, el margen estandarizado es z_k(x) = (m_k(x) − μ_k) / s_k.
El vector de desacuerdo entre miembros es

    u(x) = ( sd_k z_k(x),  |mean_k z_k(x)|,  IQR_k z_k(x) ) ∈ R³,

estandarizado con la media y la desviación de u en el entrenamiento: ũ(x) = (u(x) − ν) / τ.
El logit del #2 es

    η(x) = b + Σ_k ( w_k + Γ_kᵀ ũ(x) ) z_k(x) + cᵀ ũ(x)
         = d(x)ᵀ θ,   d(x) = [1 | z(x) | z(x) ⊗ ũ(x) | ũ(x)] ∈ R^p,  p = 1 + M + 3M + 3,

es decir, un peso por miembro que depende del cliente: w_k(x) = w_k + Γ_kᵀ ũ(x). Con θ = (b, w, vec Γ, c) se minimiza

    L(θ) = Σ_i [ log(1 + e^{η_i}) − y_i η_i ] + ½ Σ_j λ_j θ_j²,
    λ = (λ_b, λ_w·1_M, λ_Γ·1_{3M}, λ_c·1_3),  λ_b = 1e-8, λ_c = 1e-6 por defecto,

que es estrictamente convexa (Hessiano Dᵀ W D + Λ ≻ 0, ver TEORIA.md) y se resuelve con Newton/IRLS y búsqueda
lineal por mitades. Con λ_Γ, λ_c → ∞ el #2 se reduce al stacking lineal (logística L2 sobre z).

Entrada
-------
* ``entrada="datos"``: X son las variables; la clase entrena cada miembro de ``estimadores`` con cross-fitting de
  ``n_pliegues`` pliegues, obtiene sus márgenes OOF, los estandariza y ajusta el meta-aprendiz. Para predecir,
  promedia los márgenes de los ``n_pliegues`` modelos de cada miembro (como ELAR-R).
* ``entrada="margenes"``: X ya son los M márgenes (p. ej. los ``pred_*.npz`` de Home Credit); se estandarizan con
  el entrenamiento recibido y se ajusta solo el meta-aprendiz.

Implementación propia en NumPy/SciPy (``xp``); CuPy solo como acelerador opcional (``motor="cupy"``). No usa
xgboost, lightgbm, catboost, torch, tensorflow ni sklearn.linear_model / tree / ensemble. De scikit-learn solo usa
``BaseEstimator``, ``ClassifierMixin``, ``clone``, las utilidades de validación y ``StratifiedKFold``.
"""
from __future__ import annotations

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.model_selection import StratifiedKFold
from sklearn.utils.validation import check_array, check_is_fitted

try:  # acelerador opcional
    import cupy as _cp
except Exception:  # pragma: no cover
    _cp = None

BLOQUE = 65536  # filas por bloque al formar Dᵀ W D (acota la memoria)


# ----------------------------------------------------------------------------- utilidades numéricas
def obtener_xp(motor="numpy"):
    """Devuelve el módulo de arreglos: numpy (por defecto) o cupy si se pide y está disponible."""
    if motor == "cupy":
        if _cp is None:
            raise ValueError("motor='cupy' pedido pero CuPy no está instalado")
        return _cp
    if motor == "auto":
        return _cp if _cp is not None else np
    return np


def a_numpy(a):
    """Copia a NumPy (desde CuPy si hace falta)."""
    return a.get() if hasattr(a, "get") else np.asarray(a)


def log1pexp(xp, eta):
    """log(1 + e^η) estable: max(η, 0) + log1p(e^{−|η|})."""
    return xp.maximum(eta, 0) + xp.log1p(xp.exp(-xp.abs(eta)))


def sigmoide(xp, eta):
    """σ(η) = 1 / (1 + e^{−η}), evaluada de forma estable para |η| grande."""
    e = xp.exp(-xp.abs(eta))
    return xp.where(eta >= 0, 1.0 / (1.0 + e), e / (1.0 + e))


def perdida_penalizada(xp, D, y, theta, pen):
    """L(θ) = Σ_i [log(1+e^{η_i}) − y_i η_i] + ½ Σ_j λ_j θ_j²."""
    eta = D @ theta
    return float(xp.sum(log1pexp(xp, eta) - y * eta) + 0.5 * xp.sum(pen * theta * theta))


def hessiano(xp, D, theta, pen):
    """H(θ) = Dᵀ W D + Λ, W = diag(p_i (1 − p_i)), por bloques de filas."""
    H = xp.diag(pen.astype(xp.float64))
    for i in range(0, D.shape[0], BLOQUE):
        Db = D[i:i + BLOQUE]
        pr = sigmoide(xp, Db @ theta)
        H += (Db * (pr * (1 - pr))[:, None]).T @ Db
    return H


def irls(xp, D, y, pen, theta0=None, max_iter=100, tol=1e-7):
    """Newton/IRLS con búsqueda lineal por mitades para la logística penalizada.

    Parámetros: D (n, p) float64, y (n,) en {0, 1}, pen (p,) = λ_j > 0, theta0 punto inicial.
    Devuelve (θ, historial de L(θ) por iteración, número de iteraciones).
    """
    n, p = D.shape
    th = xp.zeros(p) if theta0 is None else xp.asarray(theta0, dtype=xp.float64).copy()  # punto inicial
    eta = D @ th                                            # η = D θ
    f = float(xp.sum(log1pexp(xp, eta) - y * eta) + 0.5 * xp.sum(pen * th * th))  # L(θ⁰)
    hist = [f]                                              # historial de la pérdida penalizada
    for it in range(max_iter):
        pr = sigmoide(xp, eta)                              # p_i = σ(η_i)
        H = xp.diag(pen)                                    # H ← Λ (parte de la penalización)
        g = -pen * th                                       # g ← −Λθ (gradiente de −L, parte penalizada)
        for i in range(0, n, BLOQUE):                       # acumula por bloques de filas
            Db = D[i:i + BLOQUE]
            wb = pr[i:i + BLOQUE] * (1 - pr[i:i + BLOQUE])  # W_ii = p_i (1 − p_i)
            H += (Db * wb[:, None]).T @ Db                  # H ← H + Dᵀ W D
            g += Db.T @ (y[i:i + BLOQUE] - pr[i:i + BLOQUE])  # g ← g + Dᵀ (y − p) = −∇L
        paso = xp.linalg.solve(H, g)                        # dirección de Newton: H Δ = −∇L
        t = 1.0                                             # búsqueda lineal por mitades (Armijo débil)
        while True:
            th_n = th + t * paso                            # candidato θ + tΔ
            eta_n = D @ th_n
            f_n = float(xp.sum(log1pexp(xp, eta_n) - y * eta_n) + 0.5 * xp.sum(pen * th_n * th_n))
            if f_n <= f or t < 1e-10:                       # acepta si no aumenta la pérdida
                break
            t *= 0.5                                        # si aumenta, divide el paso entre 2
        cambio = abs(f - f_n) / max(abs(f), 1e-12)          # cambio relativo de L
        if f_n <= f:                                        # nunca se acepta un paso que suba la pérdida
            th, eta, f = th_n, eta_n, f_n
        hist.append(f)
        if cambio < tol:                                    # criterio de parada
            return th, hist, it + 1
    return th, hist, max_iter


# ----------------------------------------------------------------------------- márgenes de los miembros
def margen(estimador, X):
    """Margen (logit) de un estimador: decision_function si existe; si no, logit(predict_proba[:, 1])."""
    if hasattr(estimador, "decision_function"):
        s = np.asarray(estimador.decision_function(X), dtype=np.float64)
        return s.ravel()
    p = np.clip(np.asarray(estimador.predict_proba(X))[:, 1], 1e-12, 1 - 1e-12)
    return np.log(p / (1 - p))


# ----------------------------------------------------------------------------- estimador
class StackingDesacuerdo(BaseEstimator, ClassifierMixin):
    """Stacking ponderado por desacuerdo (#2).

    Parameters
    ----------
    estimadores : list of (str, estimator) or None
        Miembros (solo con ``entrada="datos"``). Cada uno debe tener ``fit`` y ``decision_function`` o
        ``predict_proba``. Se clonan; los originales no se modifican.
    n_pliegues : int, default=3
        J pliegues del cross-fitting que produce los márgenes OOF de los miembros.
    entrada : {"datos", "margenes"}, default="datos"
    lam_w, lam_g, lam_c, lam_b : float
        Penalizaciones L2 de w, Γ, c y b (λ_c y λ_b pequeñas: c y b casi libres, como en la clase original).
    usar_gamma, usar_c : bool
        Ablaciones: ``usar_gamma=False`` y ``usar_c=False`` → stacking lineal (A2); ``usar_c=False`` → A3.
    max_iter, tol : int, float
        Criterio de parada del IRLS: cambio relativo de L < tol o max_iter iteraciones.
    random_state : int
        Semilla del cross-fitting (y de los miembros que acepten ``random_state``).
    motor : {"numpy", "cupy", "auto"}
        Módulo de arreglos del meta-aprendiz. El resultado es el mismo (verificado con tolerancia 1e-6).
    """

    def __init__(self, estimadores=None, n_pliegues=3, entrada="datos", lam_w=1.0, lam_g=10.0, lam_c=1e-6,
                 lam_b=1e-8, usar_gamma=True, usar_c=True, max_iter=100, tol=1e-7, random_state=0, motor="numpy"):
        self.estimadores = estimadores
        self.n_pliegues = n_pliegues
        self.entrada = entrada
        self.lam_w = lam_w
        self.lam_g = lam_g
        self.lam_c = lam_c
        self.lam_b = lam_b
        self.usar_gamma = usar_gamma
        self.usar_c = usar_c
        self.max_iter = max_iter
        self.tol = tol
        self.random_state = random_state
        self.motor = motor

    # ------------------------------------------------------------------ validación
    def _validar_parametros(self):
        if self.entrada not in ("datos", "margenes"):
            raise ValueError("entrada debe ser 'datos' o 'margenes'")
        if self.entrada == "datos" and not self.estimadores:
            raise ValueError("con entrada='datos' hay que pasar la lista de estimadores miembro")
        if int(self.n_pliegues) < 2:
            raise ValueError("n_pliegues debe ser >= 2")
        for nombre in ("lam_w", "lam_g", "lam_c", "lam_b"):
            v = getattr(self, nombre)
            if not np.isfinite(v) or v <= 0:
                raise ValueError(f"{nombre} debe ser un real positivo y finito (convexidad estricta)")
        if self.max_iter < 1 or self.tol <= 0:
            raise ValueError("max_iter >= 1 y tol > 0")

    @staticmethod
    def _validar_X(X):
        """Rechaza NaN e infinitos con ValueError (como pide el esqueleto del PDF)."""
        return check_array(X, dtype=np.float64, ensure_all_finite=True)

    # ------------------------------------------------------------------ desacuerdo y diseño
    @staticmethod
    def _u(Z):
        """u(x): desviación estándar, |media| e IQR de los M márgenes estandarizados (por fila)."""
        q75, q25 = np.percentile(Z, [75, 25], axis=1)
        return np.column_stack([Z.std(1), np.abs(Z.mean(1)), q75 - q25])

    def _estandarizar(self, Mg):
        return (Mg - self.mu_z_) / self.sd_z_

    def _diseno(self, Z):
        """D = [1 | Z | Z ⊗ Ũ | Ũ] (las columnas de Γ en orden k-mayor: k = 1..M, luego las 3 de ũ)."""
        n = Z.shape[0]
        partes = [np.ones((n, 1)), Z]
        if self.usar_gamma or self.usar_c:
            U = (self._u(Z) - self.mu_u_) / self.sd_u_
            if self.usar_gamma:
                partes.append((Z[:, :, None] * U[:, None, :]).reshape(n, -1))
            if self.usar_c:
                partes.append(U)
        return np.hstack(partes)

    def _penalizacion(self, M):
        pen = [np.array([self.lam_b]), np.full(M, self.lam_w)]
        if self.usar_gamma:
            pen.append(np.full(3 * M, self.lam_g))
        if self.usar_c:
            pen.append(np.full(3, self.lam_c))
        return np.concatenate(pen)

    # ------------------------------------------------------------------ márgenes OOF (cross-fitting)
    def _margenes_oof(self, X, y):
        J = int(self.n_pliegues)
        skf = StratifiedKFold(J, shuffle=True, random_state=self.random_state)
        M = len(self.estimadores)
        oof = np.zeros((len(y), M))
        self.miembros_ = [[] for _ in range(M)]
        for a, b in skf.split(X, y):
            for k, (_, est) in enumerate(self.estimadores):
                e = clone(est)
                if "random_state" in e.get_params():
                    e.set_params(random_state=self.random_state)
                e.fit(X[a], y[a])
                oof[b, k] = margen(e, X[b])
                self.miembros_[k].append(e)
        return oof

    def _margenes_nuevos(self, X):
        if self.entrada == "margenes":
            if X.shape[1] != self.n_miembros_:
                raise ValueError(f"se esperaban {self.n_miembros_} márgenes y llegaron {X.shape[1]}")
            return X
        return np.column_stack([np.mean([margen(e, X) for e in modelos], axis=0) for modelos in self.miembros_])

    # ------------------------------------------------------------------ API scikit-learn
    def fit(self, X, y):
        """Ajusta (miembros con cross-fitting si entrada='datos') y el meta-aprendiz por IRLS."""
        self._validar_parametros()
        X = self._validar_X(X)
        y = np.asarray(y).ravel()
        if len(y) != X.shape[0]:
            raise ValueError("X e y tienen distinto número de filas")
        self.classes_ = np.unique(y)
        if len(self.classes_) != 2:
            raise ValueError("StackingDesacuerdo es un clasificador binario: y debe tener exactamente 2 clases")
        y01 = (y == self.classes_[1]).astype(np.float64)
        Mg = X if self.entrada == "margenes" else self._margenes_oof(X, y)
        self.n_miembros_ = Mg.shape[1]
        self.n_features_in_ = X.shape[1]
        # estandarización ajustada SOLO con el entrenamiento recibido; miembro constante → z = 0
        self.mu_z_ = Mg.mean(0)
        sd = Mg.std(0)
        self.sd_z_ = np.where(sd > 1e-12, sd, 1.0)
        Z = self._estandarizar(Mg)
        U = self._u(Z)
        self.mu_u_, self.sd_u_ = U.mean(0), U.std(0) + 1e-9
        xp = obtener_xp(self.motor)
        yy = xp.asarray(y01)
        # 1) punto inicial: stacking lineal (logística L2 sobre [1, z]); 2) modelo completo desde (θ_lineal, 0)
        D0 = xp.asarray(np.hstack([np.ones((len(y01), 1)), Z]))
        pen0 = xp.asarray(np.r_[self.lam_b, np.full(self.n_miembros_, self.lam_w)])
        th0, h0, it0 = irls(xp, D0, yy, pen0, max_iter=self.max_iter, tol=self.tol)
        D = xp.asarray(self._diseno(Z))
        pen = xp.asarray(self._penalizacion(self.n_miembros_))
        ini = xp.concatenate([th0, xp.zeros(D.shape[1] - D0.shape[1])])
        th, hist, it = irls(xp, D, yy, pen, theta0=ini, max_iter=self.max_iter, tol=self.tol)
        self.theta_ = a_numpy(th)
        self.historial_perdida_ = np.asarray(hist)
        self.historial_inicial_ = np.asarray(h0)
        self.n_iter_ = it
        self._desempacar()
        return self

    def _desempacar(self):
        M = self.n_miembros_
        t = self.theta_
        self.intercepto_ = float(t[0])
        self.w_ = t[1:1 + M]
        j = 1 + M
        self.Gamma_ = t[j:j + 3 * M].reshape(M, 3) if self.usar_gamma else np.zeros((M, 3))
        j += 3 * M if self.usar_gamma else 0
        self.c_ = t[j:j + 3] if self.usar_c else np.zeros(3)

    def _Z(self, X):
        check_is_fitted(self, "theta_")
        X = self._validar_X(X)
        return self._estandarizar(self._margenes_nuevos(X))

    def decision_function(self, X):
        """Logit η(x) = d(x)ᵀ θ."""
        return self._diseno(self._Z(X)) @ self.theta_

    def predict_proba(self, X):
        p = 1.0 / (1.0 + np.exp(-np.clip(self.decision_function(X), -700, 700)))
        return np.column_stack([1 - p, p])

    def predict(self, X):
        return self.classes_[(self.predict_proba(X)[:, 1] >= 0.5).astype(int)]

    # ------------------------------------------------------------------ interpretabilidad
    def pesos_cliente(self, X):
        """w(x) = w + Γ ũ(x), matriz (n, M): el peso efectivo de cada miembro para cada cliente."""
        Z = self._Z(X)
        U = (self._u(Z) - self.mu_u_) / self.sd_u_
        return self.w_[None, :] + U @ self.Gamma_.T

    def contribuciones(self, X):
        """Atribución exacta del logit: columnas = miembros (w_k(x) z_k(x)), 'desacuerdo' (cᵀũ) e intercepto.
        La suma por fila es igual a decision_function(X)."""
        Z = self._Z(X)
        U = (self._u(Z) - self.mu_u_) / self.sd_u_
        W = self.w_[None, :] + U @ self.Gamma_.T
        return np.column_stack([W * Z, U @ self.c_, np.full(len(Z), self.intercepto_)])

    def hessiano_en_optimo(self, X):
        """H(θ̂) = Dᵀ W D + Λ en el entrenamiento X (para verificar numéricamente la convexidad)."""
        Z = self._Z(X)
        D = self._diseno(Z)
        return hessiano(np, D, self.theta_, self._penalizacion(self.n_miembros_))
