"""Supervisor reanudable: 10 derivados de bstacking en orden, parada en el primer ganador.

Uso: python -W ignore correr.py
Estado en ESTADO.txt; logs en log_<n>.txt; resultados en resultados/cand_<n>.json y tabla_candidatos.md.
"""
import json
import os
import sys
import time
import traceback
import numpy as np
import optuna
from sklearn.base import clone
from sklearn.datasets import make_classification
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
import arnes
from arnes import AQUI, RES, RES_D, datos, ejecutar, comparar, holm
import modelos_meta as mm

optuna.logging.set_verbosity(optuna.logging.WARNING)
N_TRIALS = 20
# Fase 2 (pedida por el usuario tras ver el #1): sin parada; criterio adicional = superar también a bstacking
TODOS = "--todos" in sys.argv


def estado(txt):
    with open(os.path.join(AQUI, "ESTADO.txt"), "w", encoding="utf-8") as f:
        f.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')}  {txt}\n")


def logger(n):
    ruta = os.path.join(AQUI, f"log_{n}.txt")

    def log(s):
        linea = f"{time.strftime('%H:%M:%S')} {s}"
        print(linea, flush=True)
        with open(ruta, "a", encoding="utf-8") as f:
            f.write(linea + "\n")
    return log


LW = lambda t: t.suggest_float("lam_w", 0.01, 100, log=True)  # noqa: E731  (incluye λ_w = 1)
LD = lambda t, k="lam_d": t.suggest_float(k, 0.1, 1e4, log=True)  # noqa: E731
ARB = lambda t: dict(prof=t.suggest_int("prof", 1, 3), hoja_min=t.suggest_float("hoja_min", 0.05, 0.2))  # noqa: E731

CANDIDATOS = {
    1: ("Stacking por regiones con encogimiento jerárquico", lambda p: mm.Regiones(**p),
        lambda t: dict(**ARB(t), lam_w=LW(t), lam_d=LD(t))),
    2: ("Stacking ponderado por desacuerdo", lambda p: mm.Desacuerdo(**p),
        lambda t: dict(lam_w=LW(t), lam_g=LD(t, "lam_g"))),
    3: ("Stacking con segmentos de negocio fijos", lambda p: mm.Regiones(**p),
        lambda t: dict(fijas=t.suggest_categorical("fijas", ["ab", "abc"]), lam_w=LW(t), lam_d=LD(t))),
    4: ("Regiones + desacuerdo (#1 + #2)", lambda p: mm.Regiones(gamma=True, **p),
        lambda t: dict(**ARB(t), lam_w=LW(t), lam_d=LD(t), lam_g=LD(t, "lam_g"))),
    5: ("Stacking que maximiza la AUC (pares)", lambda p: mm.Pares(**p),
        lambda t: dict(M=t.suggest_categorical("M", [200000, 500000, 1000000]), lam_w=LW(t))),
    6: ("Regiones con objetivo por pares (#1 + #5)", lambda p: mm.Pares(regiones=True, **p),
        lambda t: dict(**ARB(t), M=t.suggest_categorical("M", [200000, 500000, 1000000]), lam_w=LW(t), lam_d=LD(t))),
    7: ("Boosting en el espacio de modelos", lambda p: mm.BoostModelos(**p),
        lambda t: dict(nu=t.suggest_float("nu", 0.05, 1.0, log=True), T_max=t.suggest_int("T_max", 300, 3000))),
    8: ("Mezcla de expertos lineal con encogimiento", lambda p: mm.MezclaExpertos(**p),
        lambda t: dict(G=t.suggest_int("G", 2, 4), lam_e=LD(t, "lam_e"), lam_w=LW(t))),
    9: ("Árbol de modelo logístico sobre márgenes", lambda p: mm.Regiones(independiente=True, **p),
        lambda t: dict(**ARB(t), lam_w=t.suggest_float("lam", 0.01, 100, log=True))),
    10: ("Stacking local por núcleo con anclas", lambda p: mm.AnclasNucleo(**p),
         lambda t: dict(A=t.suggest_categorical("A", [16, 32, 64]), h=t.suggest_float("h", 0.3, 3.0, log=True),
                        lam=LD(t, "lam"), lam_w=LW(t))),
}


def ajustador(espacio, fabrica, log):
    """Optuna TPE, 20 trials, semilla 0, validación interna 80/20 estratificada (semilla 0) dentro del entrenamiento."""
    def ajustar(X, y):
        a, v = train_test_split(np.arange(len(y)), test_size=0.2, stratify=y, random_state=0)

        def obj(t):
            p = espacio(t)
            try:
                m = fabrica(p).fit(X[a], y[a])
                return roc_auc_score(y[v], m.decision_function(X[v]))
            except Exception as e:  # trial fallido: se registra, no se oculta
                log(f"  trial fallido {p}: {e!r}")
                return 0.0
        est = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=0))
        est.optimize(obj, n_trials=N_TRIALS)
        p = espacio(optuna.trial.FixedTrial(est.best_params))
        log(f"  optuna: mejor AUC interna {est.best_value:.5f} con {p}")
        return p, N_TRIALS
    return ajustar


def humo(n, log):
    """≤ 2 min: mejor que el azar, reproducible y compatible con clone, sobre make_classification."""
    _, fab, esp = CANDIDATOS[n]
    Xc, yc = make_classification(6000, 24, n_informative=10, random_state=0, weights=[0.85])
    rng = np.random.default_rng(0)
    S = np.c_[rng.normal(size=(6000, 6)), rng.integers(0, 2, 6000), rng.random(6000), rng.integers(0, 2, 6000)]
    S[rng.random(6000) < 0.2, 0] = np.nan
    X = np.hstack([(Xc - Xc.mean(0)) / Xc.std(0), S])
    p = esp(optuna.trial.FixedTrial({}) if False else _por_defecto(esp))
    p = {k: (min(v, 200000) if k == "M" else v) for k, v in p.items()}
    t0 = time.time()
    m = fab(p).fit(X[:4000], yc[:4000])
    a1 = roc_auc_score(yc[4000:], m.decision_function(X[4000:]))
    a2 = roc_auc_score(yc[4000:], fab(p).fit(X[:4000], yc[:4000]).decision_function(X[4000:]))
    m3 = clone(m).fit(X[:4000], yc[:4000])
    a3 = roc_auc_score(yc[4000:], m3.decision_function(X[4000:]))
    pp = m.predict_proba(X[4000:])
    ok = a1 > 0.6 and abs(a1 - a2) < 1e-4 and abs(a1 - a3) < 1e-4 and pp.shape == (2000, 2) and np.isfinite(pp).all()
    log(f"humo #{n}: auc {a1:.4f} repro {a2:.4f} clone {a3:.4f} proba_ok={pp.shape} t={time.time() - t0:.1f}s -> {'OK' if ok else 'FALLA'}")
    return ok


def _por_defecto(esp):
    """Primera sugerencia determinista del espacio: punto medio (en log) de cada rango."""
    class T:
        def suggest_float(self, k, lo, hi, log=False):
            return float(np.sqrt(lo * hi)) if log else (lo + hi) / 2

        def suggest_int(self, k, lo, hi):
            return (lo + hi) // 2

        def suggest_categorical(self, k, ops):
            return ops[0]
    return T()


def tabla(filas):
    lin = ["| # | Candidato | AUC OOF (media ± desv) | AUC prueba | Δ prueba vs XGB | p Holm (DL-OOF, DL-test, NB, W) | δ Cliff | Veredicto vs XGB | Δ OOF / Δ prueba vs bstacking | p Holm vs bstacking | ¿Supera a bstacking? |",
           "|---|---|---|---|---|---|---|---|---|---|---|"]
    for n in sorted(filas):
        r = filas[n]
        if r.get("veredicto") == "NO EVALUADO":
            lin.append(f"| {n} | {r['nombre']} | – | – | – | – | – | NO EVALUADO ({r.get('causa', '')}) | – | – | – |")
            continue
        c, b = r["vs_xgb"], r["vs_bstacking"]
        ph = ", ".join(f"{v['p_holm']:.4f}" for v in c["pruebas"].values())
        pb = ", ".join(f"{v['p_holm']:.4f}" for v in b["pruebas"].values())
        lin.append(f"| {n} | {r['nombre']} | {c['auc_oof_media']:.5f} ± {c['auc_oof_desv']:.5f} | {c['auc_test']:.5f} | "
                   f"{c['auc_test'] - c['auc_test_base']:+.5f} | {ph} | {c['cliff']:.3f} | {r['veredicto']} | "
                   f"{b['auc_oof_media'] - b['auc_oof_media_base']:+.5f} / {b['auc_test'] - b['auc_test_base']:+.5f} | {pb} | "
                   f"{'SÍ' if b['vence'] else 'no'} |")
    with open(os.path.join(RES_D, "tabla_candidatos.md"), "w", encoding="utf-8") as f:
        f.write("# Derivados de bstacking frente a XGBoost\n\nReferencia XGBoost: OOF 0,78973 (media de pliegues), "
                "prueba 0,79296. Regla: las 4 p de Holm < 0,05, diferencias > 0 y |δ de Cliff| ≥ 0,147.\n\n" + "\n".join(lin) + "\n")


def main():
    d = datos()
    xgb = os.path.join(RES, "pred_xgb.npz")
    bst = os.path.join(RES, "pred_bstacking.npz")
    filas, ps_acum = {}, []
    for n in CANDIDATOS:
        ruta = os.path.join(RES_D, f"cand_{n}.json")
        if os.path.exists(ruta):
            filas[n] = json.load(open(ruta, encoding="utf-8"))
            if filas[n].get("veredicto") != "NO EVALUADO":
                ps_acum += [v["p"] for v in filas[n]["vs_xgb"]["pruebas"].values()]
            if filas[n].get("veredicto") == "VENCE" and not TODOS:
                print(f"ya hay ganador: #{n}; no se ejecuta nada más")
                return
    for n, (nombre, fab, esp) in CANDIDATOS.items():
        if n in filas:
            continue
        log = logger(n)
        estado(f"candidato {n} ({nombre}) fase humo")
        log(f"=== candidato #{n}: {nombre} ===")
        try:
            ok = humo(n, log)
        except Exception:
            log(traceback.format_exc())
            ok = False
        if not ok:
            filas[n] = dict(numero=n, nombre=nombre, veredicto="NO EVALUADO", causa="falla la prueba de humo")
            json.dump(filas[n], open(os.path.join(RES_D, f"cand_{n}.json"), "w", encoding="utf-8"), indent=2, ensure_ascii=False)
            tabla(filas)
            continue
        estado(f"candidato {n} ({nombre}) fase protocolo")
        mm.MEM["pico"] = 0
        t0 = time.time()
        try:
            r = ejecutar(fab, d, ajustador(esp, fab, log), log=log, nombre=f"#{n}")
        except Exception:
            log(traceback.format_exc())
            filas[n] = dict(numero=n, nombre=nombre, veredicto="NO EVALUADO", causa="error en el protocolo (ver log)")
            json.dump(filas[n], open(os.path.join(RES_D, f"cand_{n}.json"), "w", encoding="utf-8"), indent=2, ensure_ascii=False)
            tabla(filas)
            continue
        np.savez(os.path.join(RES_D, f"pred_cand_{n}.npz"), oof0=r["oof0"], oof1=r["oof1"], test=r["test"],
                 auc_pliegues=r["auc_pliegues"])
        estado(f"candidato {n} ({nombre}) fase pruebas")
        cx = comparar(r, d, xgb)
        cb = comparar(r, d, bst)
        ps_acum += [v["p"] for v in cx["pruebas"].values()]
        h_acum = holm(ps_acum)[-4:]
        extra = {}
        if hasattr(r["modelo_final"], "violaciones_monotonia_"):
            extra["violaciones_monotonia_final"] = r["modelo_final"].violaciones_monotonia_
            extra["pasos_T_final"] = r["modelo_final"].T_
        fila = dict(numero=n, nombre=nombre, veredicto="VENCE" if cx["vence"] else "NO VENCE",
                    auc_pliegues=r["auc_pliegues"].tolist(), vs_xgb=cx, vs_bstacking=cb,
                    p_holm_acumulado=dict(zip(cx["pruebas"].keys(), map(float, h_acum))),
                    n_comparaciones_acumuladas=len(ps_acum), mejores_hp_final=r["hp_final"], hp_por_pliegue=r["hp"],
                    trials=r["trials"], t_ajuste_hp_s=r["t_ajuste_hp"], t_entrenamiento_s=r["t_entrenamiento"],
                    t_inferencia_s=r["t_inferencia"], t_total_s=time.time() - t0,
                    memoria_gpu_max_MB=mm.MEM["pico"] / 2 ** 20, **extra)
        json.dump(fila, open(os.path.join(RES_D, f"cand_{n}.json"), "w", encoding="utf-8"), indent=2, ensure_ascii=False, default=float)
        filas[n] = fila
        tabla(filas)
        log(f"#{n}: OOF {cx['auc_oof_media']:.5f}±{cx['auc_oof_desv']:.5f} prueba {cx['auc_test']:.5f} "
            f"p_holm={[round(v['p_holm'], 4) for v in cx['pruebas'].values()]} cliff={cx['cliff']:.3f} "
            f"BCa=[{cx['bca_dif_test']['lo']:+.5f},{cx['bca_dif_test']['hi']:+.5f}] -> {fila['veredicto']} "
            f"({fila['t_total_s'] / 60:.1f} min)")
        log(f"#{n} frente a bstacking: Δ OOF {cb['auc_oof_media'] - cb['auc_oof_media_base']:+.5f} "
            f"Δ prueba {cb['auc_test'] - cb['auc_test_base']:+.5f} "
            f"p_holm={[round(v['p_holm'], 4) for v in cb['pruebas'].values()]} cliff={cb['cliff']:.3f} "
            f"-> {'SUPERA A BSTACKING' if cb['vence'] else 'no supera a bstacking'}")
        if cx["vence"] and not TODOS:
            estado(f"GANADOR: candidato {n} ({nombre}); búsqueda detenida")
            log("GANADOR ENCONTRADO: se detiene la búsqueda (regla de parada)")
            return
    estado("TERMINADO: " + ("fase 2 completa (#1-#10, sin parada)" if TODOS else "ningún candidato venció a XGBoost"))


if __name__ == "__main__":
    main()
