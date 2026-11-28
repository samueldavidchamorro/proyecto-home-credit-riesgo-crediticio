"""Fase D: benchmarks de ELAR-R en Home Credit con el mismo procedimiento con que se ajustó XGBoost-20 (protocolo.md §6).

Uso: python -W ignore experiments/d_benchmarks_hc.py <lightgbm|catboost|logistica|svm|random_forest|arbol|knn|naive_bayes>
1. Ajuste: TPE (Optuna, semilla 0), 20 trials, en la partición de diseño (64k entrenamiento / 16k validación, semilla 11).
   Los de boosting fijan las rondas con parada temprana (paciencia 100) sobre esos 16k, como XGBoost-20.
2. Protocolo: VC 5×2 (semillas 0 y 1) sobre el 80 % + prueba del 20 %; rondas = mejor iteración × 1,2; prueba =
   promedio de los 5 modelos de la repetición 0 (vencer_xgb/protocolo.py).
Los modelos que no admiten NaN reciben mediana + estandarización ajustadas con el entrenamiento de cada ajuste.
Matriz: modelo2/cache_hc/X.npy (reconstrucción verificada de vencer_xgb/cache/X.npy). Reanudable por pliegue.
Salida: modelo2/resultados/hc/pred_<modelo>.npz (oof0, oof1, test, auc_pliegues) y ajuste_<modelo>.json.
"""
import json
import os
import sys
import time

sys.dont_write_bytecode = True
AQUI = os.path.dirname(os.path.abspath(__file__))
M2 = os.path.dirname(AQUI)
sys.path.insert(0, os.path.join(M2, "src"))
import numpy as np                        # noqa: E402
import optuna                             # noqa: E402
from sklearn.impute import SimpleImputer  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402
from sklearn.pipeline import make_pipeline  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402
import benchmarks as bm                   # noqa: E402
import datos_hc as dh                     # noqa: E402

optuna.logging.set_verbosity(optuna.logging.WARNING)
NATIVO_NAN = {"lightgbm", "catboost", "random_forest", "xgboost"}
SALIDA = os.path.join(M2, "resultados", "hc")
os.makedirs(SALIDA, exist_ok=True)


def log_a(nombre):
    ruta = os.path.join(M2, "logs", f"D_hc_{nombre}.log")

    def log(s):
        linea = f"{time.strftime('%Y-%m-%d %H:%M:%S')} {s}"
        print(linea, flush=True)
        open(ruta, "a", encoding="utf-8").write(linea + "\n")
    return log


class MedianaEstandar:
    """Equivalente a make_pipeline(SimpleImputer('median'), StandardScaler()) pero en float32 y por bloques
    (las copias en float64 de 197k × 787 provocaban que el sistema matara el proceso por memoria)."""

    def fit(self, X):
        self.med_ = np.nanmedian(X, axis=0).astype(np.float32)
        self.med_ = np.where(np.isnan(self.med_), 0, self.med_).astype(np.float32)
        Z = self.transform(X, escalar=False)
        self.mu_ = Z.mean(0, dtype=np.float64).astype(np.float32)
        sd = Z.std(0, dtype=np.float64)
        self.sd_ = np.where(sd > 0, sd, 1.0).astype(np.float32)
        return self

    def transform(self, X, escalar=True):
        out = np.empty(X.shape, dtype=np.float32)
        for i in range(0, X.shape[0], 20000):
            B = np.array(X[i:i + 20000], dtype=np.float32)
            m = np.isnan(B)
            B[m] = np.broadcast_to(self.med_, B.shape)[m]
            out[i:i + 20000] = (B - self.mu_) / self.sd_ if escalar else B
        return out


def preparar(modelo, Xa, otros):
    if modelo in NATIVO_NAN:
        return Xa, otros
    pre = MedianaEstandar().fit(Xa)
    return pre.transform(Xa), [pre.transform(o) for o in otros]


def construir_rondas(modelo, p, n_rondas, semilla=0):
    """Boosting con número fijo de rondas (sin parada temprana)."""
    if modelo == "lightgbm":
        import lightgbm as lgb
        return lgb.LGBMClassifier(n_estimators=int(n_rondas), subsample_freq=1, random_state=semilla, n_jobs=bm.HILOS,
                                  verbose=-1, **p)
    from catboost import CatBoostClassifier
    return CatBoostClassifier(iterations=int(n_rondas), random_seed=semilla, thread_count=bm.HILOS, verbose=0,
                              allow_writing_files=False, **p)


def ajuste(modelo, X, y, P, log):
    ruta = os.path.join(SALIDA, f"ajuste_{modelo}.json")
    if os.path.exists(ruta):
        return json.load(open(ruta, encoding="utf-8"))
    Xa, (Xv,) = preparar(modelo, np.asarray(X[P["d_tr"]]), [np.asarray(X[P["d_va"]])])
    ya, yv = y[P["d_tr"]], y[P["d_va"]]
    iters = {}

    def obj(t):
        p = bm.espacio(modelo, t)
        t0 = time.time()
        if modelo == "lightgbm":
            import lightgbm as lgb
            est = construir_rondas(modelo, p, 5000)
            est.fit(Xa, ya, eval_set=[(Xv, yv)], eval_metric="auc", callbacks=[lgb.early_stopping(100, verbose=False)])
            iters[t.number] = int(est.best_iteration_)
            s = est.predict_proba(Xv, num_iteration=est.best_iteration_)[:, 1]
        elif modelo == "catboost":
            from catboost import CatBoostClassifier
            est = CatBoostClassifier(iterations=5000, random_seed=0, thread_count=bm.HILOS, verbose=0, eval_metric="AUC",
                                     od_type="Iter", od_wait=100, use_best_model=True, allow_writing_files=False, **p)
            est.fit(Xa, ya, eval_set=(Xv, yv))
            iters[t.number] = int(est.get_best_iteration()) + 1
            s = est.predict_proba(Xv)[:, 1]
        else:
            est = bm.construir(modelo, p, semilla=0, p0=float(ya.mean())).fit(Xa, ya)
            s = bm.puntuar(modelo, est, Xv)
        auc = roc_auc_score(yv, s)
        log(f"  trial {t.number}: AUC {auc:.5f} it={iters.get(t.number)} {time.time() - t0:.0f}s {p}")
        return auc
    est = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=0))
    if modelo in bm.INICIO_AUTORES:
        est.enqueue_trial(bm.INICIO_AUTORES[modelo])
    t0 = time.time()
    est.optimize(obj, n_trials=20)
    out = dict(modelo=modelo, params=bm.espacio(modelo, optuna.trial.FixedTrial(est.best_params)),
               it=iters.get(est.best_trial.number), auc_diseno=est.best_value, trials=20, segundos=time.time() - t0,
               historial=[t.value for t in est.trials])
    json.dump(out, open(ruta, "w", encoding="utf-8"), indent=2, default=str)
    log(f"ajuste {modelo}: AUC diseño {out['auc_diseno']:.5f} it={out['it']} ({out['segundos'] / 60:.1f} min)")
    return out


def ejecutar(modelo):
    log = log_a(modelo)
    X = np.load(os.path.join(M2, "cache_hc", "X.npy"), mmap_mode="r")
    y = np.load(os.path.join(dh.CACHE, "y.npy"))
    P = dh.particiones()
    info = ajuste(modelo, X, y, P, log)
    tr, te = P["tr"], P["te"]
    ytr = y[tr]
    ruta = os.path.join(SALIDA, f"pred_{modelo}.npz")
    par = dict(np.load(ruta)) if os.path.exists(ruta) else {}
    oof = [par.get("oof0", np.full(len(tr), np.nan)), par.get("oof1", np.full(len(tr), np.nan))]
    test = par.get("test", np.zeros(len(te)))
    aucs = par.get("auc_pliegues", np.full(10, np.nan))
    t_fit = par.get("t_fit", np.zeros(10))
    t_inf = par.get("t_inf", np.zeros(10))
    Xte_crudo = np.asarray(X[te])
    for rep in (0, 1):
        for k, (a, b) in enumerate(dh.pliegues(ytr, rep)):
            j = rep * 5 + k
            if not np.isnan(aucs[j]):
                continue
            t0 = time.time()
            Xa, (Xb, Xt) = preparar(modelo, np.asarray(X[tr[a]]), [np.asarray(X[tr[b]]), Xte_crudo])
            if modelo in ("lightgbm", "catboost"):
                est = construir_rondas(modelo, info["params"], max(1, int(info["it"] * 1.2))).fit(Xa, ytr[a])
            else:
                est = bm.construir(modelo, info["params"], semilla=0, p0=float(ytr[a].mean())).fit(Xa, ytr[a])
            t_fit[j] = time.time() - t0
            t0 = time.time()
            oof[rep][b] = bm.puntuar(modelo, est, Xb)
            if rep == 0:
                test += bm.puntuar(modelo, est, Xt) / 5
            t_inf[j] = time.time() - t0
            aucs[j] = roc_auc_score(ytr[b], oof[rep][b])
            np.savez(ruta, oof0=oof[0], oof1=oof[1], test=test, auc_pliegues=aucs, t_fit=t_fit, t_inf=t_inf)
            log(f"{modelo} rep {rep} pliegue {k}: AUC {aucs[j]:.5f} ({t_fit[j]:.0f}s + {t_inf[j]:.0f}s)")
    log(f"{modelo}: AUC media pliegues {np.mean(aucs):.5f}; prueba {roc_auc_score(y[te], test):.5f}")


if __name__ == "__main__":
    ejecutar(sys.argv[1])
