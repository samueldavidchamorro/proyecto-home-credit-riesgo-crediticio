"""Paso 0.3: reproducir bstacking (AUC OOF 0.79143, prueba 0.79455, ±0.0003) con el arnés nuevo."""
import os
import time
import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
import arnes
from arnes import datos, ejecutar, comparar, RES, RES_D
from superlearner import logistica
from modelos_meta import Bstacking


class Original(BaseEstimator, ClassifierMixin):
    """superlearner.logistica sin cambios (λ=1, 25 iteraciones)."""

    def fit(self, X, y):
        self.w_ = logistica(X[:, :24], y)
        return self

    def decision_function(self, X):
        return self.w_[0] + X[:, :24] @ self.w_[1:]


if __name__ == "__main__":
    d = datos()
    ref = np.load(os.path.join(RES, "pred_bstacking.npz"))
    for nombre, fab in (("original", lambda p: Original()), ("gpu_irls", lambda p: Bstacking(1.0))):
        t0 = time.time()
        r = ejecutar(fab, d, nombre=nombre, log=lambda s: None)
        c = comparar(r, d, os.path.join(RES, "pred_xgb.npz"))
        print(f"{nombre}: OOF0 pooled {c['auc_oof_pooled']:.5f}  media pliegues {c['auc_oof_media']:.5f}  "
              f"prueba {c['auc_test']:.5f}  max|Δ oof0 vs guardado| {np.abs(r['oof0'] - ref['oof0']).max():.2e}  "
              f"max|Δ test| {np.abs(r['test'] - ref['test']).max():.2e}  vence={c['vence']}  "
              f"cliff={c['cliff']:.3f}  p_holm={[round(v['p_holm'], 4) for v in c['pruebas'].values()]}  "
              f"t={time.time() - t0:.0f}s", flush=True)
    print("guardado: OOF0", round(float(np.mean(ref['auc_pliegues'])), 5), flush=True)
