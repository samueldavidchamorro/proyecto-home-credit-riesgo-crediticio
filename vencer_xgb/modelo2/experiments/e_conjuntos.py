"""Fase E: el #2, sus ablaciones A0–A4 y los 9 benchmarks de ELAR-R en un conjunto adicional (protocolo.md §4–§6).

Uso:  python -W ignore experiments/e_conjuntos.py <german_credit|taiwan_default|bank_marketing>
Reanudable: cada unidad (pliegue externo × modelo) se guarda en resultados/conjuntos/<conjunto>/ apenas termina.
Por pliegue externo (10 = 5 repeticiones × 2 pliegues):
  1. preprocesamiento de ELAR-R ajustado con el entrenamiento del pliegue;
  2. miembros: cross-fitting J = 3 (StratifiedKFold, semilla 1000 + pliegue) → márgenes OOF del entrenamiento y
     promedio de los 3 modelos sobre la validación externa;
  3. #2 (A4) y ablaciones A0–A3 sobre esos márgenes (TPE 20 trials las que tienen hiperparámetros);
  4. 9 benchmarks con TPE de 20 trials sobre el mismo entrenamiento y la misma validación interna.
"""
import json
import os
import sys
import time
import traceback

sys.dont_write_bytecode = True
AQUI = os.path.dirname(os.path.abspath(__file__))
M2 = os.path.dirname(AQUI)
sys.path.insert(0, os.path.join(M2, "src"))
import numpy as np                       # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402
from sklearn.model_selection import StratifiedKFold  # noqa: E402
import conjuntos as cj                   # noqa: E402
import miembros as mb                    # noqa: E402
import meta_m2                           # noqa: E402
import benchmarks as bm                  # noqa: E402

J = 3


def registrar(ruta_log):
    def log(s):
        linea = f"{time.strftime('%Y-%m-%d %H:%M:%S')} {s}"
        print(linea, flush=True)
        with open(ruta_log, "a", encoding="utf-8") as f:
            f.write(linea + "\n")
    return log


def estado(txt):
    with open(os.path.join(M2, "ESTADO.txt"), "a", encoding="utf-8") as f:
        f.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')}  {txt}\n")


def miembros_crossfit(Xtr, ytr, Xva, i, log, semilla_base=0):
    nombres = mb.lista_miembros()
    oof = np.zeros((len(ytr), len(nombres)))
    va = np.zeros((len(Xva), len(nombres)))
    t_m = np.zeros(len(nombres))
    rondas = [[] for _ in nombres]
    skf = StratifiedKFold(J, shuffle=True, random_state=1000 + i)
    for a, b in skf.split(Xtr, ytr):
        for k, nm in enumerate(nombres):
            t0 = time.time()
            m = mb.Miembro(nm, semilla=semilla_base).fit(Xtr[a], ytr[a])
            oof[b, k] = m.decision(Xtr[b])
            va[:, k] += m.decision(Xva) / J
            t_m[k] += time.time() - t0
            rondas[k].append(m.mejor_it_)
    return oof, va, t_m, rondas


def main(conj):
    base = os.path.join(M2, "resultados", "conjuntos", conj)
    os.makedirs(base, exist_ok=True)
    log = registrar(os.path.join(M2, "logs", f"E_{conj}.log"))
    X, y, cuanti, cuali = cj.cargar(conj)
    P = cj.particiones_externas(y)
    json.dump(dict(n=len(y), positivos=float(y.mean()), cuanti=cuanti, cuali=cuali,
                   particiones=[dict(rep=p["rep"], pliegue=p["pliegue"], n_tr=len(p["tr"]), n_va=len(p["va"])) for p in P]),
              open(os.path.join(base, "info.json"), "w", encoding="utf-8"), indent=1)
    estado(f"fase E {conj}: inicio")
    for i, p in enumerate(P):
        tr, va = p["tr"], p["va"]
        Xtr, Xva = cj.preprocesar(X.iloc[tr], X.iloc[va], cuanti, cuali)
        ytr, yva = y[tr], y[va]
        # ---------------- miembros
        rm = os.path.join(base, f"miembros_{i}.npz")
        if not os.path.exists(rm):
            t0 = time.time()
            oof, mva, t_m, rondas = miembros_crossfit(Xtr, ytr, Xva, i, log)
            np.savez(rm, oof=oof, va=mva, t=t_m, idx_va=va, rondas=np.array(
                [[r if r is not None else -1 for r in rr] for rr in rondas]))
            aucs = [roc_auc_score(yva, mva[:, k]) if mva[:, k].std() > 0 else 0.5 for k in range(mva.shape[1])]
            log(f"[{conj}] pliegue {i}: miembros listos en {time.time() - t0:.0f}s; AUC val. min {min(aucs):.4f} "
                f"max {max(aucs):.4f}")
        D = np.load(rm)
        # ---------------- #2 y ablaciones
        for var in ("A0", "A1", "A2", "A3", "A4"):
            ruta = os.path.join(base, f"meta_{i}_{var}.npz")
            if os.path.exists(ruta):
                continue
            t0 = time.time()
            m, hp, nt = meta_m2.ajustar_variante(var, D["oof"], ytr)
            t_fit = time.time() - t0
            t0 = time.time()
            s = m.decision_function(D["va"])
            t_inf = time.time() - t0
            auc = roc_auc_score(yva, s)
            np.savez(ruta, s=s, idx_va=va, auc=auc, trials=nt, t_fit=t_fit, t_inf=t_inf, hp=json.dumps(hp))
            log(f"[{conj}] pliegue {i} {var}: AUC {auc:.5f} hp={hp} ({t_fit:.1f}s)")
        # ---------------- benchmarks
        for b in bm.BENCHMARKS:
            ruta = os.path.join(base, f"bench_{i}_{b}.npz")
            if os.path.exists(ruta):
                continue
            try:
                t0 = time.time()
                hp, nt, hist = bm.ajustar_tpe(b, Xtr, ytr, n_trials=20, log=log)
                t_hp = time.time() - t0
                t0 = time.time()
                est = bm.ajustar(b, hp, Xtr, ytr)
                t_fit = time.time() - t0
                t0 = time.time()
                s = bm.puntuar(b, est, Xva)
                t_inf = time.time() - t0
                auc = roc_auc_score(yva, s)
                np.savez(ruta, s=s, idx_va=va, auc=auc, trials=nt, t_hp=t_hp, t_fit=t_fit, t_inf=t_inf,
                         hp=json.dumps(hp, default=str), hist=np.array(hist, dtype=float))
                log(f"[{conj}] pliegue {i} {b}: AUC {auc:.5f} ({t_hp + t_fit:.0f}s) hp={hp}")
            except Exception:
                log(f"[{conj}] pliegue {i} {b}: ERROR\n{traceback.format_exc()}")
        estado(f"fase E {conj}: pliegue externo {i} terminado")
    estado(f"fase E {conj}: TERMINADO")


if __name__ == "__main__":
    main(sys.argv[1])
