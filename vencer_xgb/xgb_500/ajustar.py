"""XGBoost con presupuesto equitativo: mismo procedimiento que ajuste_xgb.py, solo cambia el número de trials.

- Estudio Optuna en SQLite (reanudable): optuna_xgb500.db, TPE semilla 0, misma función objetivo
  (ajuste_xgb.entrenar / ajuste_xgb.espacio, sin cambios), partición de diseño 64k/16k (semilla 11).
- El estudio original de 20 trials no se guardó (solo el log con AUC e iteraciones), así que se crea uno nuevo
  con la misma semilla (desviación declarada). Se corre hasta OBJETIVO trials (500; extensión informativa a 620).
Uso: python ajustar.py [objetivo]
"""
import os
import sys
import time
import optuna

AQUI = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(AQUI))
import ajuste_xgb as A  # noqa: E402  (entrenar, espacio y la partición P: idénticos al ajuste original)

optuna.logging.set_verbosity(optuna.logging.WARNING)
OBJETIVO = int(sys.argv[1]) if len(sys.argv) > 1 else 500
LOG = os.path.join(AQUI, "log_ajuste.txt")


def log(s):
    linea = f"{time.strftime('%Y-%m-%d %H:%M:%S')} {s}"
    print(linea, flush=True)
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(linea + "\n")


def estado(s):
    with open(os.path.join(AQUI, "ESTADO.txt"), "w", encoding="utf-8") as f:
        f.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')}  {s}\n")


def main():
    est = optuna.create_study(study_name="xgb500", storage=f"sqlite:///{os.path.join(AQUI, 'optuna_xgb500.db')}",
                              direction="maximize", sampler=optuna.samplers.TPESampler(seed=0), load_if_exists=True)
    # trials que quedaron a medias por un corte no cuentan: se marcan como fallidos y se repiten
    hechos = [t for t in est.trials if t.state == optuna.trial.TrialState.COMPLETE]
    for t in est.trials:
        if t.state == optuna.trial.TrialState.RUNNING:
            est._storage.set_trial_state_values(t._trial_id, optuna.trial.TrialState.FAIL)
            log(f"trial {t.number} interrumpido en una sesión anterior: marcado FAIL (se repone)")
    log(f"reanudando: {len(hechos)} trials completos, objetivo {OBJETIVO}")

    def obj(t):
        t0 = time.time()
        a, it = A.entrenar(A.espacio(t), A.P["d_tr"], A.P["d_va"])
        t.set_user_attr("it", it)
        t.set_user_attr("segundos", time.time() - t0)
        n = len([x for x in est.trials if x.state == optuna.trial.TrialState.COMPLETE]) + 1
        log(f"trial {t.number} auc {a:.5f} it {it} ({time.time() - t0:.0f}s) mejor hasta ahora "
            f"{max(a, est.best_value if n > 1 else a):.5f}")
        estado(f"búsqueda: {n}/{OBJETIVO} trials completos")
        return a

    while True:
        n = len([x for x in est.trials if x.state == optuna.trial.TrialState.COMPLETE])
        if n >= OBJETIVO:
            break
        est.optimize(obj, n_trials=1)
    estado(f"búsqueda terminada: {OBJETIVO} trials")
    log(f"búsqueda terminada: {OBJETIVO} trials; mejor trial {est.best_trial.number} auc {est.best_value:.5f}")


if __name__ == "__main__":
    main()
