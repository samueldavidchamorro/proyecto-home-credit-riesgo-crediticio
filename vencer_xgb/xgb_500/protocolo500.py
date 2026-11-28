"""Pasos 2.1-2.3: historial y curva de ajuste, confirmación en la disjunta y protocolo completo 5×2 + prueba.

Uso: python protocolo500.py <n_trials>   (500 = análisis principal; 620 = extensión informativa)
Usa exactamente ajuste_xgb.entrenar (confirmación) y protocolo.correr_xgb (rondas = it × 1.2, GPU), con los mismos
pliegues (comun.pliegues, semillas 0 y 1) y la misma prueba (semilla 2026). Reanudable por pliegue.
"""
import csv
import json
import os
import sys
import time
import numpy as np
import optuna
from sklearn.metrics import roc_auc_score
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

AQUI = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(AQUI))
import ajuste_xgb as A  # noqa: E402
from protocolo import correr_xgb  # noqa: E402
from comun import pliegues  # noqa: E402

N = int(sys.argv[1]) if len(sys.argv) > 1 else 500
TAG = f"xgb{N}"


def log(s):
    linea = f"{time.strftime('%Y-%m-%d %H:%M:%S')} [{TAG}] {s}"
    print(linea, flush=True)
    with open(os.path.join(AQUI, "log_protocolo.txt"), "a", encoding="utf-8") as f:
        f.write(linea + "\n")


def main():
    est = optuna.load_study(study_name="xgb500", storage=f"sqlite:///{os.path.join(AQUI, 'optuna_xgb500.db')}")
    T = sorted([t for t in est.trials if t.state == optuna.trial.TrialState.COMPLETE], key=lambda t: t.number)[:N]
    assert len(T) == N, f"solo hay {len(T)} trials completos"
    mejor = max(T, key=lambda t: t.value)
    # historial y curva
    filas, m = [], -1
    for i, t in enumerate(T):
        m = max(m, t.value)
        filas.append(dict(trial=i, numero_optuna=t.number, auc=t.value, it=t.user_attrs["it"], mejor_acumulada=m,
                          segundos=t.user_attrs.get("segundos")))
    with open(os.path.join(AQUI, f"historial_{N}.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(filas[0]))
        w.writeheader()
        w.writerows(filas)
    h20 = [r["mejor_acumulada"] for r in csv.DictReader(open(os.path.join(AQUI, "historial_20.csv"), encoding="utf-8"))]
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(range(1, N + 1), [r["mejor_acumulada"] for r in filas], color="#2471a3", lw=1.5, label=f"Estudio nuevo ({N} trials)")
    ax.plot(range(1, 21), [float(v) for v in h20], "o", ms=3, color="#c0392b", label="Estudio original (20 trials, log)")
    for k in sorted({20, 500, N}):
        if k <= N:
            ax.axvline(k, color="gray", ls="--", lw=0.8)
            ax.text(k, filas[k - 1]["mejor_acumulada"], f" trial {k}: {filas[k - 1]['mejor_acumulada']:.5f}", fontsize=8, va="bottom")
    ax.set_xscale("log")
    ax.set_xlabel("Número de trial (escala log)")
    ax.set_ylabel("Mejor AUC acumulada (partición de diseño)")
    ax.set_title(f"Curva de ajuste de XGBoost (TPE, semilla 0): mejor trial = {mejor.number + 1} de {N}", fontsize=10)
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(AQUI, "curva_ajuste.png" if N == 500 else f"curva_ajuste_{N}.png"), dpi=160)

    ruta_aj = os.path.join(AQUI, f"{TAG}_ajuste.json")
    if os.path.exists(ruta_aj):
        info = json.load(open(ruta_aj, encoding="utf-8"))
    else:
        t0 = time.time()
        a_j, it_j = A.entrenar(mejor.params, A.P["j_tr"], A.P["j_va"])
        info = dict(params=mejor.params, it=mejor.user_attrs["it"], auc_diseno=mejor.value, trial_mejor=mejor.number,
                    trial_mejor_1base=filas.index(next(r for r in filas if r["numero_optuna"] == mejor.number)) + 1,
                    auc_disjunta=a_j, it_disjunta=it_j, segundos_confirmacion=time.time() - t0,
                    segundos_busqueda=float(sum(r["segundos"] or 0 for r in filas)), trials=N)
        json.dump(info, open(ruta_aj, "w", encoding="utf-8"), indent=2)
    log(f"mejor trial {info['trial_mejor_1base']} de {N}: diseño {info['auc_diseno']:.5f}, disjunta {info['auc_disjunta']:.5f}, "
        f"it {info['it']}, params {info['params']}")

    X, y = A.X, A.y
    P = A.P
    tr, te = P["tr"], P["te"]
    ytr = y[tr]
    Xte = np.asarray(X[te])
    ruta = os.path.join(AQUI, f"pred_{TAG}.npz")
    parcial = dict(np.load(ruta)) if os.path.exists(ruta) else {}
    oof = [parcial.get("oof0", np.full(len(tr), np.nan)), parcial.get("oof1", np.full(len(tr), np.nan))]
    test = parcial.get("test", np.zeros(len(te)))
    aucs = parcial.get("auc_pliegues", np.full(10, np.nan))
    tiempos = parcial.get("tiempos", np.zeros(10))
    for rep in (0, 1):
        for k, (a, b) in enumerate(pliegues(ytr, rep)):
            j = rep * 5 + k
            if not np.isnan(aucs[j]):
                continue
            t0 = time.time()
            pv, pt = correr_xgb(np.asarray(X[tr[a]]), ytr[a], np.asarray(X[tr[b]]), Xte if rep == 0 else None, info)
            tiempos[j] = time.time() - t0
            oof[rep][b] = pv
            if rep == 0:
                test = test + pt / 5
            aucs[j] = roc_auc_score(ytr[b], pv)
            log(f"rep {rep} pliegue {k} auc {aucs[j]:.5f} ({tiempos[j]:.0f}s, entrenamiento + inferencia)")
            np.savez(ruta, oof0=oof[0], oof1=oof[1], test=test, auc_pliegues=aucs, tiempos=tiempos)
    log(f"OOF0 agregada {roc_auc_score(ytr, oof[0]):.5f}  media pliegues {np.mean(aucs):.5f}  prueba {roc_auc_score(y[te], test):.5f}  "
        f"tiempo total protocolo {tiempos.sum():.0f}s")


if __name__ == "__main__":
    main()
