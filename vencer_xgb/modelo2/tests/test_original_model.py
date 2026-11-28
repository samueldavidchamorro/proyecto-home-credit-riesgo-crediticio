"""Pruebas unitarias del modelo original #2 (StackingDesacuerdo). Ejecutar: pytest vencer_xgb/modelo2/tests -q"""
import os
import sys

import numpy as np
import pytest
from scipy.optimize import minimize
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.datasets import make_classification
from sklearn.metrics import roc_auc_score
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from original_model import StackingDesacuerdo, irls, obtener_xp, perdida_penalizada  # noqa: E402


class LogisticaNumpy(BaseEstimator, ClassifierMixin):
    """Miembro de prueba: logística L2 por gradiente (NumPy), con un subconjunto de columnas."""

    def __init__(self, columnas=None, lam=1.0, random_state=0):
        self.columnas, self.lam, self.random_state = columnas, lam, random_state

    def fit(self, X, y):
        self.classes_ = np.unique(y)
        A = X[:, self.columnas] if self.columnas is not None else X
        A = np.c_[np.ones(len(A)), A]
        th = np.zeros(A.shape[1])
        for _ in range(200):
            p = 1 / (1 + np.exp(-A @ th))
            th -= 0.5 * (A.T @ (p - y) / len(y) + self.lam * th / len(y))
        self.th_ = th
        return self

    def decision_function(self, X):
        A = X[:, self.columnas] if self.columnas is not None else X
        return np.c_[np.ones(len(A)), A] @ self.th_


def miembros():
    return [("nb", GaussianNB()), ("knn", KNeighborsClassifier(25)),
            ("log_a", LogisticaNumpy(columnas=[0, 1, 2])), ("log_b", LogisticaNumpy(columnas=[3, 4, 5])),
            ("log_c", LogisticaNumpy())]


@pytest.fixture(scope="module")
def datos():
    X, y = make_classification(n_samples=1200, n_features=8, n_informative=5, random_state=0)
    return X[:900], y[:900], X[900:], y[900:]


@pytest.fixture(scope="module")
def margenes():
    """Márgenes sintéticos de M = 6 miembros correlacionados, con un efecto de desacuerdo conocido."""
    rng = np.random.default_rng(0)
    n, M = 4000, 6
    f = rng.normal(size=n)
    Mg = f[:, None] + rng.normal(scale=0.7, size=(n, M))
    eta = 1.2 * f + 0.4 * Mg.std(1) * Mg.mean(1)
    y = (rng.random(n) < 1 / (1 + np.exp(-eta))).astype(int)
    return Mg, y


def test_aprende_mejor_que_azar(datos):
    Xtr, ytr, Xte, yte = datos
    m = StackingDesacuerdo(estimadores=miembros(), n_pliegues=3).fit(Xtr, ytr)
    assert roc_auc_score(yte, m.predict_proba(Xte)[:, 1]) > 0.85
    assert (m.predict(Xtr) == ytr).mean() > 0.7


def test_reproducible_con_misma_semilla(datos):
    Xtr, ytr, Xte, _ = datos
    p1 = StackingDesacuerdo(estimadores=miembros(), random_state=1).fit(Xtr, ytr).predict_proba(Xte)
    p2 = StackingDesacuerdo(estimadores=miembros(), random_state=1).fit(Xtr, ytr).predict_proba(Xte)
    np.testing.assert_allclose(p1, p2)


def test_clone(margenes):
    Mg, y = margenes
    m = StackingDesacuerdo(entrada="margenes", lam_w=3.0, lam_g=50.0)
    c = clone(m)
    assert c.get_params() == m.get_params()
    m.fit(Mg, y)
    c2 = clone(m)
    assert not hasattr(c2, "theta_")
    np.testing.assert_allclose(c2.fit(Mg, y).decision_function(Mg), m.decision_function(Mg))


def test_entradas_invalidas(margenes, datos):
    Mg, y = margenes
    malo = Mg.copy()
    malo[0, 0] = np.nan
    with pytest.raises(ValueError):
        StackingDesacuerdo(entrada="margenes").fit(malo, y)
    inf = Mg.copy()
    inf[3, 2] = np.inf
    with pytest.raises(ValueError):
        StackingDesacuerdo(entrada="margenes").fit(inf, y)
    with pytest.raises(ValueError):
        StackingDesacuerdo(entrada="margenes").fit(Mg, np.arange(len(y)) % 3)       # 3 clases
    with pytest.raises(ValueError):
        StackingDesacuerdo(entrada="margenes", lam_g=0.0).fit(Mg, y)                 # λ no positiva
    with pytest.raises(ValueError):
        StackingDesacuerdo(entrada="otra").fit(Mg, y)
    with pytest.raises(ValueError):
        StackingDesacuerdo(entrada="datos").fit(*datos[:2])                         # sin miembros
    m = StackingDesacuerdo(entrada="margenes").fit(Mg, y)
    with pytest.raises(ValueError):
        m.predict_proba(Mg[:, :4])                                                  # número de márgenes
    with pytest.raises(ValueError):
        m.predict_proba(malo)


def test_lambda_gamma_infinito_es_stacking_lineal(margenes):
    Mg, y = margenes
    lineal = StackingDesacuerdo(entrada="margenes", lam_w=2.0, usar_gamma=False, usar_c=False).fit(Mg, y)
    limite = StackingDesacuerdo(entrada="margenes", lam_w=2.0, lam_g=1e12, lam_c=1e12).fit(Mg, y)
    assert np.abs(limite.decision_function(Mg) - lineal.decision_function(Mg)).max() < 1e-6


def test_stacking_lineal_coincide_con_optimizador_independiente(margenes):
    """El IRLS propio llega al mismo mínimo que L-BFGS de SciPy sobre la misma pérdida penalizada."""
    Mg, y = margenes
    m = StackingDesacuerdo(entrada="margenes", lam_w=2.0, usar_gamma=False, usar_c=False).fit(Mg, y)
    Z = (Mg - Mg.mean(0)) / Mg.std(0)
    D = np.c_[np.ones(len(Z)), Z]
    pen = np.r_[1e-8, np.full(Z.shape[1], 2.0)]

    def f(t):
        e = D @ t
        return np.sum(np.logaddexp(0, e) - y * e) + 0.5 * np.sum(pen * t * t)

    def g(t):
        p = 1 / (1 + np.exp(-D @ t))
        return D.T @ (p - y) + pen * t
    r = minimize(f, np.zeros(D.shape[1]), jac=g, method="L-BFGS-B", options=dict(gtol=1e-10, maxiter=5000))
    np.testing.assert_allclose(m.theta_, r.x, atol=1e-4)


def test_perdida_desciende_monotonamente(margenes):
    Mg, y = margenes
    for lg in (0.1, 10.0, 1e3):
        m = StackingDesacuerdo(entrada="margenes", lam_w=0.5, lam_g=lg).fit(Mg, y)
        h = m.historial_perdida_
        assert len(h) >= 2
        assert np.all(np.diff(h) <= 1e-9 * np.abs(h[1:]))
        assert np.all(np.diff(m.historial_inicial_) <= 1e-9 * np.abs(m.historial_inicial_[1:]))


def test_hessiano_definido_positivo_y_optimo(margenes):
    Mg, y = margenes
    m = StackingDesacuerdo(entrada="margenes", lam_w=0.5, lam_g=1.0, tol=1e-12).fit(Mg, y)
    H = m.hessiano_en_optimo(Mg)
    assert np.allclose(H, H.T)
    assert np.linalg.eigvalsh(H).min() > 0                   # Dᵀ W D + Λ ≻ 0
    # verificación numérica de convexidad: L(θ̂ + δ) > L(θ̂) y gradiente ≈ 0 en el óptimo
    Z = (Mg - m.mu_z_) / m.sd_z_
    D = m._diseno(Z)
    pen = m._penalizacion(m.n_miembros_)
    f0 = perdida_penalizada(np, D, y.astype(float), m.theta_, pen)
    rng = np.random.default_rng(0)
    for _ in range(20):
        d = rng.normal(size=len(m.theta_)) * 1e-2
        assert perdida_penalizada(np, D, y.astype(float), m.theta_ + d, pen) > f0
    p = 1 / (1 + np.exp(-D @ m.theta_))
    grad = D.T @ (p - y) + pen * m.theta_
    assert np.abs(grad).max() < 1e-4


def test_contribuciones_suman_el_logit(margenes):
    Mg, y = margenes
    m = StackingDesacuerdo(entrada="margenes", lam_g=1.0).fit(Mg, y)
    np.testing.assert_allclose(m.contribuciones(Mg).sum(1), m.decision_function(Mg), atol=1e-9)
    W = m.pesos_cliente(Mg)
    assert W.shape == Mg.shape


def test_irls_numpy_y_cupy_coinciden(margenes):
    cupy = pytest.importorskip("cupy")
    Mg, y = margenes
    a = StackingDesacuerdo(entrada="margenes", lam_g=5.0, motor="numpy").fit(Mg, y).decision_function(Mg)
    b = StackingDesacuerdo(entrada="margenes", lam_g=5.0, motor="cupy").fit(Mg, y).decision_function(Mg)
    assert np.abs(a - b).max() < 1e-6
    assert cupy is not None


def test_irls_motor_numpy_explicito():
    xp = obtener_xp("numpy")
    rng = np.random.default_rng(1)
    D = np.c_[np.ones(500), rng.normal(size=(500, 3))]
    y = (rng.random(500) < 0.4).astype(float)
    th, hist, it = irls(xp, D, y, np.full(4, 1.0))
    assert it >= 1 and np.all(np.diff(hist) <= 0)
