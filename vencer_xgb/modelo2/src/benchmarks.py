"""Los 9 benchmarks de ELAR-R (theme._NOMBRES_RESPALDO sin ELAR-R), con su construcción y espacios de búsqueda.

Construcción: la de referencia_elar/src/modelos.py::construir (copiada en lo esencial, sin balanceo):
- logistica: LogisticRegression (lbfgs para L2, saga para L1), max_iter 3000
- svm: Nystroem RBF (500 componentes) + LinearSVC, o LinearSVC lineal
- random_forest: XGBRFClassifier (hist, colsample_bynode = max_features, subsample = max_samples,
  min_child_weight = min_samples_leaf · p0(1−p0))
- arbol: DecisionTreeClassifier
- knn: PCA + k vecinos exactos (fuerza bruta; FAISS plano en ELAR-R da los mismos vecinos)
- naive_bayes: GaussianNB
- xgboost: XGBClassifier, hasta 2000 rondas, parada a las 50 en un 10 % interno
- lightgbm, catboost: hasta 2000 rondas, parada a las 50 en un 10 % interno; punto de partida = valores de sus
  autores (ELAR-R, cap. 03 tabla 3.1), que se evalúan como primer trial del TPE.
Espacios: comun_elar/espacios_elar.py (copia de ELAR-R) para los 7 modelos base; LightGBM y CatBoost aquí.
"""
import os
import sys

import numpy as np
import optuna
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "comun_elar"))
import espacios_elar as esp  # noqa: E402

optuna.logging.set_verbosity(optuna.logging.WARNING)
HILOS = int(os.environ.get("M2_HILOS", "2"))
BENCHMARKS = ["xgboost", "lightgbm", "catboost", "logistica", "svm", "random_forest", "arbol", "knn", "naive_bayes"]
NOMBRES = {"xgboost": "XGBoost", "lightgbm": "LightGBM", "catboost": "CatBoost", "logistica": "Regresión logística",
           "svm": "SVM (Nystroem RBF)", "random_forest": "Random forest", "arbol": "Árbol de decisión", "knn": "KNN",
           "naive_bayes": "Naive Bayes", "m2": "#2 StackingDesacuerdo"}
INICIO_AUTORES = {"lightgbm": dict(learning_rate=0.05, num_leaves=31, colsample_bytree=0.8, subsample=0.8,
                                   min_child_samples=20, reg_lambda=1e-3),
                  "catboost": dict(learning_rate=0.05, depth=6, l2_leaf_reg=3.0)}


def espacio(modelo, t):
    if modelo == "lightgbm":
        return dict(learning_rate=t.suggest_float("learning_rate", 0.01, 0.3, log=True),
                    num_leaves=t.suggest_int("num_leaves", 8, 256, log=True),
                    min_child_samples=t.suggest_int("min_child_samples", 5, 200, log=True),
                    subsample=t.suggest_float("subsample", 0.5, 1.0),
                    colsample_bytree=t.suggest_float("colsample_bytree", 0.2, 1.0),
                    reg_lambda=t.suggest_float("reg_lambda", 1e-3, 100.0, log=True))
    if modelo == "catboost":
        return dict(learning_rate=t.suggest_float("learning_rate", 0.01, 0.3, log=True),
                    depth=t.suggest_int("depth", 3, 8),
                    l2_leaf_reg=t.suggest_float("l2_leaf_reg", 1.0, 30.0, log=True))
    return esp.ESPACIOS["clasificacion"][modelo].sugerir(t)


class KNNPCA:
    """PCA (ajustado con el entrenamiento) + k vecinos exactos; puntaje = fracción (ponderada) de positivos."""

    def __init__(self, n_vecinos=50, ponderacion="uniform", n_componentes=40, semilla=0):
        self.k, self.pond, self.d, self.semilla = n_vecinos, ponderacion, n_componentes, semilla

    def fit(self, X, y):
        from sklearn.decomposition import PCA
        from sklearn.neighbors import NearestNeighbors
        d = int(min(self.d, X.shape[1], X.shape[0] - 1))
        self.pca_ = PCA(d, random_state=self.semilla).fit(X)
        self.nn_ = NearestNeighbors(n_neighbors=int(min(self.k, len(y))), algorithm="brute").fit(self.pca_.transform(X))
        self.y_ = np.asarray(y, dtype=float)
        return self

    def puntaje(self, X):
        dist, idx = self.nn_.kneighbors(self.pca_.transform(X))
        if self.pond == "distance":
            w = 1.0 / np.maximum(dist, 1e-12)
            return (w * self.y_[idx]).sum(1) / w.sum(1)
        return self.y_[idx].mean(1)


def construir(modelo, p, semilla=42, p0=0.08):
    if modelo == "xgboost":
        import xgboost as xgb
        return xgb.XGBClassifier(n_estimators=2000, early_stopping_rounds=50, tree_method="hist", max_bin=256,
                                 eval_metric="auc", random_state=semilla, n_jobs=HILOS, **p)
    if modelo == "lightgbm":
        import lightgbm as lgb
        return lgb.LGBMClassifier(n_estimators=2000, subsample_freq=1, random_state=semilla, n_jobs=HILOS, verbose=-1, **p)
    if modelo == "catboost":
        from catboost import CatBoostClassifier
        return CatBoostClassifier(iterations=2000, random_seed=semilla, thread_count=HILOS, verbose=0,
                                  allow_writing_files=False, eval_metric="AUC", od_type="Iter", od_wait=50, **p)
    if modelo == "logistica":
        from sklearn.linear_model import LogisticRegression
        l1 = p["penalizacion"] == "l1"
        return LogisticRegression(C=float(p["C"]), solver="saga" if l1 else "lbfgs", l1_ratio=1.0 if l1 else 0.0,
                                  max_iter=3000, random_state=semilla)
    if modelo == "svm":
        from sklearn.svm import LinearSVC
        lin = LinearSVC(C=float(p["C"]), dual="auto", max_iter=5000, random_state=semilla)
        if p.get("nucleo") == "rbf_nystroem":
            from sklearn.kernel_approximation import Nystroem
            from sklearn.pipeline import Pipeline
            return Pipeline([("nystroem", Nystroem(kernel="rbf", gamma=float(p["gamma"]), n_components=500,
                                                   random_state=semilla)), ("lineal", lin)])
        return lin
    if modelo == "random_forest":
        import xgboost as xgb
        return xgb.XGBRFClassifier(n_estimators=int(p["n_estimators"]), max_depth=int(p["max_depth"]),
                                   colsample_bynode=float(p["max_features"]), subsample=float(p["max_samples"]),
                                   min_child_weight=float(p["min_samples_leaf"]) * p0 * (1 - p0), tree_method="hist",
                                   max_bin=256, random_state=semilla, n_jobs=HILOS,
                                   max_cached_hist_node=64)   # solo memoria: predicciones idénticas (D20)
    if modelo == "arbol":
        from sklearn.tree import DecisionTreeClassifier
        return DecisionTreeClassifier(max_depth=int(p["max_depth"]), min_samples_leaf=int(p["min_samples_leaf"]),
                                      max_features=p["max_features"], random_state=semilla)
    if modelo == "knn":
        return KNNPCA(int(p["n_vecinos"]), p["ponderacion"], int(p["n_componentes"]), semilla)
    if modelo == "naive_bayes":
        from sklearn.naive_bayes import GaussianNB
        return GaussianNB(var_smoothing=float(p["var_smoothing"]))
    raise ValueError(modelo)


CON_PARADA = {"xgboost", "lightgbm", "catboost"}


def ajustar(modelo, p, X, y, semilla=42, frac_parada=0.10):
    """Ajusta; los de boosting reservan un 10 % interno estratificado (semilla) para la parada temprana."""
    p0 = float(np.mean(y))
    est = construir(modelo, p, semilla, p0)
    if modelo in CON_PARADA:
        a, v = train_test_split(np.arange(len(y)), test_size=frac_parada, stratify=y, random_state=semilla)
        if modelo == "xgboost":
            est.fit(X[a], y[a], eval_set=[(X[v], y[v])], verbose=False)
        elif modelo == "lightgbm":
            import lightgbm as lgb
            est.fit(X[a], y[a], eval_set=[(X[v], y[v])], eval_metric="auc",
                    callbacks=[lgb.early_stopping(50, verbose=False)])
        else:
            est.fit(X[a], y[a], eval_set=(X[v], y[v]))
    else:
        est.fit(X, y)
    return est


def puntuar(modelo, est, X):
    """Puntaje continuo (margen o probabilidad); para el AUC basta un orden monótono."""
    if modelo == "knn":
        return est.puntaje(X)
    if modelo == "svm":
        return est.decision_function(X)
    return est.predict_proba(X)[:, 1]


def probabilidad(modelo, est, X):
    """Probabilidad de la clase 1 cuando el modelo la da (SVM: None)."""
    if modelo == "svm":
        return None
    return puntuar(modelo, est, X)


def ajustar_tpe(modelo, X, y, n_trials=20, semilla_tpe=0, semilla=42, log=print):
    """TPE (Optuna, semilla 0) con validación interna 80/20 estratificada (semilla 0); objetivo AUC.
    Devuelve (mejores parámetros, n_trials, historial de AUC por trial)."""
    a, v = train_test_split(np.arange(len(y)), test_size=0.2, stratify=y, random_state=0)

    def obj(t):
        p = espacio(modelo, t)
        try:
            est = ajustar(modelo, p, X[a], y[a], semilla)
            return roc_auc_score(y[v], puntuar(modelo, est, X[v]))
        except Exception as e:  # el trial fallido cuenta en el presupuesto y se registra
            log(f"    trial fallido {modelo} {p}: {e!r}")
            return 0.5
    est_opt = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=semilla_tpe))
    if modelo in INICIO_AUTORES:
        est_opt.enqueue_trial(INICIO_AUTORES[modelo])
    est_opt.optimize(obj, n_trials=n_trials)
    mejor = espacio(modelo, optuna.trial.FixedTrial(est_opt.best_params))
    return mejor, n_trials, [t.value for t in est_opt.trials]
