"""Biblioteca de miembros del #2 para conjuntos nuevos: los 24 miembros (20 familias) de superlearner_bstacking.json.

Cada miembro usa el motor propio de vencer_xgb (gbdt.py / modelos.py, NumPy o CuPy vía `xp`) con los
hiperparámetros que eligió su compuerta en Home Credit (resultados/compuerta_<familia>.json; 20 trials TPE allí).
En un conjunto nuevo NO se vuelven a buscar (0 trials, ver protocolo.md §6); solo el número de rondas se elige
por parada temprana (paciencia 100, evaluación cada 10 rondas) en un 20 % interno estratificado del
entrenamiento que recibe el miembro, igual que XGBoost/LightGBM/CatBoost usan su 10-20 % interno.
Las réplicas `<familia>_s<k>` usan los mismos hiperparámetros con semilla k (MultiBoosting por semillas, como en HC).
"""
import json
import os
import sys

import numpy as np
from sklearn.model_selection import train_test_split

AQUI = os.path.dirname(os.path.abspath(__file__))
VX = os.path.abspath(os.path.join(AQUI, "..", ".."))
sys.path.insert(0, VX)
sys.dont_write_bytecode = True
import gbdt                      # noqa: E402  (motor propio; no se modifica)
import modelos as mod_vx         # noqa: E402

RES = os.path.join(VX, "resultados")
MOTOR_GBDT = {"newton", "hojas_lineales", "heterogeneo", "mvs", "olvidadizo", "dart", "goss"}
MAX_RONDAS = 3000
ACELERAR = 5      # regla uniforme declarada en protocolo.md: tasa × 5 (tope 0,5) y rondas fijas n_r ÷ 5


def _acelerar(base, p, n):
    """Regla de cómputo (CPU sin GPU): misma configuración de HC con paso 5 veces mayor y 5 veces menos rondas
    fijas; DES limita k_vec y d_pca al tamaño disponible. Se aplica igual a todos los miembros y conjuntos."""
    p = dict(p)
    if "tasa" in p:
        p["tasa"] = min(0.5, p["tasa"] * ACELERAR)
    if "n_r" in p:
        p["n_r"] = max(20, int(round(p["n_r"] / ACELERAR)))
    if base == "des":
        p["k_vec"] = int(min(p["k_vec"], max(5, int(0.2 * n * 0.8) - 1)))
    return p


def lista_miembros():
    with open(os.path.join(RES, "superlearner_bstacking.json"), encoding="utf-8") as f:
        return json.load(f)["miembros"]


def _config(nombre):
    base, _, sem = nombre.partition("_s")
    info = json.load(open(os.path.join(RES, f"compuerta_{base}.json"), encoding="utf-8"))
    p = dict(info["params"])
    if sem.isdigit():
        p["semilla"] = int(sem)
    return base, p, info


class Miembro:
    """m = Miembro(nombre, semilla_extra).fit(X, y); m.decision(X) -> márgenes (numpy)."""

    def __init__(self, nombre, semilla=0, frac_val=0.2):
        self.nombre, self.semilla, self.frac_val = nombre, semilla, frac_val

    def fit(self, X, y):
        base, p, info = _config(self.nombre)
        p["semilla"] = p.get("semilla", 0) + 97 * self.semilla
        X = np.asarray(X, dtype=np.float32)
        y = np.asarray(y)
        a, v = train_test_split(np.arange(len(y)), test_size=self.frac_val, stratify=y,
                                random_state=1000 + self.semilla)
        Xa, Xv, ya, yv = X[a], X[v], y[a], y[v]
        p = _acelerar(base, p, len(ya))
        self.params_ = p
        self.base_ = base
        if base in MOTOR_GBDT:
            self.bz_ = gbdt.Binarizador().fit(Xa)
            Z = Zv = None
            if p.get("hojas_lineales"):
                self.mu_, self.sd_ = np.nanmean(Xa, 0), np.nanstd(Xa, 0) + 1e-6
                Z, Zv = self._z(Xa), self._z(Xv)
            self.m_ = gbdt.BoostingNewton(n_rondas=MAX_RONDAS, paciencia=100, eval_cada=10, **p)
            self.m_.fit(gbdt.xp.asarray(self.bz_.transform(Xa)), ya, gbdt.xp.asarray(self.bz_.transform(Xv)), yv,
                        Z=Z, Z_val=Zv)
        else:
            _, _, tipo = mod_vx.CATALOGO[base]
            self.m_ = mod_vx.construir(base, p, n_rondas=MAX_RONDAS if tipo == "rondas" else None)
            self.m_.fit(Xa, ya, Xv, yv)
        self.mejor_it_ = getattr(self.m_, "mejor_it", None)
        return self

    def _z(self, A):
        return gbdt.xp.asarray(np.nan_to_num(np.clip((A - self.mu_) / self.sd_, -5, 5), nan=0.0).astype(np.float16))

    def decision(self, X):
        X = np.asarray(X, dtype=np.float32)
        if self.base_ in MOTOR_GBDT:
            Z = self._z(X) if hasattr(self, "mu_") else None
            return gbdt.a_np(self.m_.decision(gbdt.xp.asarray(self.bz_.transform(X)), Z)).astype(np.float64)
        return np.asarray(self.m_.decision(X), dtype=np.float64)


from sklearn.base import BaseEstimator, ClassifierMixin  # noqa: E402


class MiembroSK(BaseEstimator, ClassifierMixin):
    """Adaptador scikit-learn de un miembro del motor propio (para StackingDesacuerdo(entrada="datos"))."""

    def __init__(self, nombre="newton", random_state=0):
        self.nombre, self.random_state = nombre, random_state

    def fit(self, X, y):
        self.classes_ = np.unique(y)
        self.m_ = Miembro(self.nombre, semilla=int(self.random_state)).fit(X, y)
        return self

    def decision_function(self, X):
        return self.m_.decision(X)
