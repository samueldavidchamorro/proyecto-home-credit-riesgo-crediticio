"""Ajuste del #2 (A4) y de sus ablaciones A0–A3 sobre márgenes de miembros (entrada="margenes").

A0  promedio simple de los M márgenes estandarizados (sin ajuste)
A1  pesos por error global: w_k ∝ max(AUC_OOF_k − 0,5, 0) sobre los márgenes estandarizados (sin ajuste)
A2  stacking lineal: StackingDesacuerdo(usar_gamma=False, usar_c=False), λ_w por TPE (20 trials)
A3  #2 sin cᵀu(x): StackingDesacuerdo(usar_c=False), (λ_w, λ_Γ) por TPE (20 trials)
A4  #2 completo: StackingDesacuerdo(), (λ_w, λ_Γ) por TPE (20 trials)
TPE: Optuna, semilla 0, validación interna 80/20 estratificada (semilla 0) dentro del entrenamiento; objetivo AUC.
Espacios (los de derivados_bstacking/correr.py): λ_w ∈ [0,01; 100] log, λ_Γ ∈ [0,1; 10⁴] log.
"""
import numpy as np
import optuna
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

from original_model import StackingDesacuerdo

optuna.logging.set_verbosity(optuna.logging.WARNING)
VARIANTES = {"A2": dict(usar_gamma=False, usar_c=False), "A3": dict(usar_c=False), "A4": dict()}


def _espacio(var, t):
    p = dict(lam_w=t.suggest_float("lam_w", 0.01, 100, log=True))
    if var in ("A3", "A4"):
        p["lam_g"] = t.suggest_float("lam_g", 0.1, 1e4, log=True)
    return p


def ajustar_variante(var, Mg, y, n_trials=20, semilla_tpe=0):
    """Devuelve (modelo ajustado con todo (Mg, y), mejores parámetros, trials usados)."""
    if var in ("A0", "A1"):
        return FijoA0A1(var).fit(Mg, y), {}, 0
    a, v = train_test_split(np.arange(len(y)), test_size=0.2, stratify=y, random_state=0)

    def obj(t):
        m = StackingDesacuerdo(entrada="margenes", **VARIANTES[var], **_espacio(var, t)).fit(Mg[a], y[a])
        return roc_auc_score(y[v], m.decision_function(Mg[v]))
    est = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=semilla_tpe))
    est.optimize(obj, n_trials=n_trials)
    p = _espacio(var, optuna.trial.FixedTrial(est.best_params))
    return StackingDesacuerdo(entrada="margenes", **VARIANTES[var], **p).fit(Mg, y), p, n_trials


class FijoA0A1:
    """A0 (promedio simple) y A1 (pesos por AUC global) sobre márgenes estandarizados con el entrenamiento."""

    def __init__(self, var):
        self.var = var

    def fit(self, Mg, y):
        self.mu_, sd = Mg.mean(0), Mg.std(0)
        self.sd_ = np.where(sd > 1e-12, sd, 1.0)
        Z = (Mg - self.mu_) / self.sd_
        if self.var == "A0":
            self.w_ = np.ones(Mg.shape[1]) / Mg.shape[1]
        else:
            auc = np.array([roc_auc_score(y, Z[:, k]) if Z[:, k].std() > 0 else 0.5 for k in range(Z.shape[1])])
            w = np.maximum(auc - 0.5, 0)
            self.w_ = w / w.sum() if w.sum() > 0 else np.ones(len(w)) / len(w)
        return self

    def decision_function(self, Mg):
        return ((Mg - self.mu_) / self.sd_) @ self.w_
