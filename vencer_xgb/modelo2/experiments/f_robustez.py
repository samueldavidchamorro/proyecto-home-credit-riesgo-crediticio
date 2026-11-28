"""Fase F: robustez y calidad probabilística (sección 6.6, Cuadro 4). Exploratoria (protocolo.md §2).

Uso: python -W ignore experiments/f_robustez.py hc        (estudios sin reentrenar miembros, Home Credit)
     python -W ignore experiments/f_robustez.py taiwan    (pipeline completo: miembros + meta, Taiwan default)

hc:     calibración (Brier, ECE 15 bins, log-loss; isotónica y Platt ajustadas con OOF), predicción conforme Mondrian 90 %,
        errores por subgrupo (theme.GRUPOS), cambio de distribución (OOF → prueba; por tipo de contrato),
        superficie λ_w × λ_Γ (10 pliegues), interpretabilidad (atribución exacta por miembro, w(x) por desacuerdo).
taiwan: pliegue externo 0 (rep 0, pliegue 0), #2 con los λ del pliegue 0 de la fase E y el mejor benchmark de Taiwan con
        sus hiperparámetros del mismo pliegue: 10 semillas, etiquetas invertidas (5 %, 10 %), ruido gaussiano en las
        entradas escaladas (σ = 0,1; 0,3; 0,5; entrenamiento y validación), desbalance (prevalencia/2 y /4),
        curva de aprendizaje (10, 25, 50, 100 %) con tiempos, y SHAP por variables (#2 contra el mejor benchmark).
"""
import json
import os
import sys
import time

sys.dont_write_bytecode = True
AQUI = os.path.dirname(os.path.abspath(__file__))
M2 = os.path.dirname(AQUI)
sys.path.insert(0, os.path.join(M2, "src"))
sys.path.insert(0, os.path.join(M2, "comun_elar"))
import numpy as np                        # noqa: E402
import pandas as pd                       # noqa: E402
from scipy import stats                   # noqa: E402
from sklearn.metrics import roc_auc_score, log_loss, brier_score_loss  # noqa: E402
from sklearn.model_selection import StratifiedKFold  # noqa: E402
import matplotlib                         # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt           # noqa: E402
import metricas_elar as me                # noqa: E402
import pruebas_m2 as pm                   # noqa: E402

RF = os.path.join(M2, "resultados", "robustez")
FIG = os.path.join(M2, "figuras")
os.makedirs(RF, exist_ok=True)


def sig(e):
    return 1 / (1 + np.exp(-np.clip(e, -700, 700)))


def calidad(y, p):
    p = np.clip(p, 1e-12, 1 - 1e-12)
    return dict(brier=float(brier_score_loss(y, p)), ece=me.ece(y, p), ece_cuantiles=me.ece_cuantiles(y, p),
                log_loss=float(log_loss(y, p)), auc=float(roc_auc_score(y, p)))


def conforme(p_cal, y_cal, p_te, y_te, nivel=0.90):
    """Mondrian por clase (Vovk et al. 2005): no conformidad 1 − p_c; cuantil por clase con la corrección (n+1)."""
    q = {}
    for c in (0, 1):
        s = 1 - (p_cal[y_cal == c] if c == 1 else 1 - p_cal[y_cal == c])
        n = len(s)
        q[c] = float(np.quantile(s, min(1.0, np.ceil((n + 1) * nivel) / n), method="higher"))
    incl1 = (1 - p_te) <= q[1]
    incl0 = p_te <= q[0]
    cub = np.where(y_te == 1, incl1, incl0)
    tam = incl0.astype(int) + incl1.astype(int)
    return dict(nominal=nivel, cobertura=float(cub.mean()), cobertura_clase1=float(cub[y_te == 1].mean()),
                cobertura_clase0=float(cub[y_te == 0].mean()), tamano_medio=float(tam.mean()),
                dobles=float((tam == 2).mean()), vacios=float((tam == 0).mean()))


# =============================================================================== Home Credit
def estudio_hc():
    import datos_hc as dh
    from sklearn.isotonic import IsotonicRegression
    HC = os.path.join(M2, "resultados", "hc")
    d = dh.datos()
    ytr, yte, P = d["ytr"], d["yte"], d["P"]
    A = json.load(open(os.path.join(HC, "analisis_hc.json"), encoding="utf-8"))
    mejor = A["mejor_benchmark"]
    pred = {"m2": dict(np.load(os.path.join(HC, "pred_A4.npz")))}
    pred[mejor] = dict(np.load(os.path.join(dh.RES, "pred_xgb.npz") if mejor == "xgboost" else
                               os.path.join(dh.VX, "xgb_500", "pred_xgb500.npz") if mejor == "xgb500" else
                               os.path.join(HC, f"pred_{mejor}.npz")))
    es_margen = {"m2": True, "xgboost": True, "xgb500": True}
    out = dict(mejor_benchmark=mejor)
    # ---------------- calibración
    cal, curvas = [], []
    for k, R in pred.items():
        f = sig if es_margen.get(k, False) else (lambda v: v)      # m2 y XGBoost guardan márgenes; el resto, probabilidades
        p_oof, p_te = f(R["oof0"]), f(R["test"])
        iso = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(p_oof, ytr)
        variantes = {"crudo": p_te, "isotonica": iso.predict(p_te), "platt": me.recalibrar(p_oof, ytr, p_te, "platt")}
        for v, p in variantes.items():
            cal.append(dict(modelo=k, variante=v, **calidad(yte, p)))
            for pm_, fr, n in me.curva_confiabilidad(yte, p, 15):
                curvas.append(dict(modelo=k, variante=v, p_media=pm_, frecuencia=fr, n=n))
        out.setdefault("conforme", {})[k] = conforme(p_oof, ytr, p_te, yte)
    pd.DataFrame(cal).to_csv(os.path.join(RF, "hc_calibracion.csv"), index=False)
    pd.DataFrame(curvas).to_csv(os.path.join(RF, "hc_curvas_calibracion.csv"), index=False)
    out["calibracion"] = cal
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    C = pd.DataFrame(curvas)
    for j, v in enumerate(("crudo", "isotonica")):
        for k in pred:
            g = C[(C.modelo == k) & (C.variante == v)]
            ax[j].plot(g.p_media, g.frecuencia, "o-", ms=3, label="#2" if k == "m2" else k)
        ax[j].plot([0, 0.6], [0, 0.6], "k--", lw=0.8)
        ax[j].set(title=f"Confiabilidad en la prueba ({v})", xlabel="probabilidad predicha (media del bin)",
                  ylabel="frecuencia observada de impago", xlim=(0, 0.6), ylim=(0, 0.6))
        ax[j].legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG, "f_hc_calibracion.png"), dpi=120)
    plt.close()
    # ---------------- subgrupos (theme.GRUPOS) y cambio de distribución
    app = pd.read_parquet(os.path.join(dh.VX, "..", "datos", "cache", "application_train.parquet"),
                          columns=["SK_ID_CURR", "NAME_CONTRACT_TYPE", "NAME_INCOME_TYPE", "DAYS_BIRTH", "EXT_SOURCE_1",
                                   "EXT_SOURCE_3"]).set_index("SK_ID_CURR")
    ids = np.load(os.path.join(dh.CACHE, "ids.npy"), allow_pickle=True)
    G = app.loc[ids[P["te"]]].reset_index(drop=True)
    for col in ("NAME_CONTRACT_TYPE", "NAME_INCOME_TYPE"):
        G[col] = G[col].astype(str)
    edad = -G["DAYS_BIRTH"] / 365.25
    grupos = {"tipo_contrato": G["NAME_CONTRACT_TYPE"],
              "tipo_ingreso": G["NAME_INCOME_TYPE"].where(G["NAME_INCOME_TYPE"].isin(
                  ["Working", "Commercial associate", "Pensioner", "State servant"]), "Otros"),
              "edad": pd.cut(edad, [0, 30, 50, 60, 200], right=False, labels=["<30", "30-49", "50-59", "60+"]).astype(str),
              "falta_ext_source_1": np.where(G["EXT_SOURCE_1"].isna(), "falta", "presente"),
              "falta_ext_source_3": np.where(G["EXT_SOURCE_3"].isna(), "falta", "presente")}
    filas = []
    for g, v in grupos.items():
        v = np.asarray(v)
        for nivel in sorted(set(v)):
            m = v == nivel
            if m.sum() < 200 or yte[m].sum() < 20:
                continue
            dd, z, p = pm.delong(yte[m], pred["m2"]["test"][m], pred[mejor]["test"][m])
            filas.append(dict(grupo=g, nivel=nivel, n=int(m.sum()), tasa_mora=float(yte[m].mean()),
                              auc_m2=float(roc_auc_score(yte[m], pred["m2"]["test"][m])),
                              auc_mejor=float(roc_auc_score(yte[m], pred[mejor]["test"][m])), dif=float(dd), z=float(z), p=float(p)))
    S = pd.DataFrame(filas)
    S["p_holm"] = pm.holm(S["p"].to_numpy())
    S.to_csv(os.path.join(RF, "hc_errores_subgrupo.csv"), index=False)
    out["subgrupos"] = S.to_dict(orient="records")
    dist = {}
    for k, R in pred.items():
        a = np.asarray(R["auc_pliegues"])
        dist[k] = dict(auc_externo_media=float(a.mean()), auc_externo_de=float(a.std(ddof=1)),
                       auc_prueba=float(roc_auc_score(yte, R["test"])), degradacion=float(a.mean() - roc_auc_score(yte, R["test"])))
        for nivel in ("Cash loans", "Revolving loans"):
            m = np.asarray(grupos["tipo_contrato"]) == nivel
            dist[k][f"auc_prueba_{nivel}"] = float(roc_auc_score(yte[m], R["test"][m]))
    out["cambio_distribucion"] = dist
    # ---------------- superficie λ_w × λ_Γ (10 pliegues, sin TPE)
    from original_model import StackingDesacuerdo
    lw = np.logspace(-2, 2, 5)
    lg = np.logspace(-1, 4, 6)
    sup = []
    ref = json.load(open(os.path.join(HC, "meta_A2.json"), encoding="utf-8"))
    for a in lw:
        for b in lg:
            aucs = []
            for rep in (0, 1):
                Mg = d["oof"][rep]
                for _, bb in dh.pliegues(ytr, rep):
                    fuera = np.setdiff1d(np.arange(len(ytr)), bb)
                    m = StackingDesacuerdo(entrada="margenes", lam_w=a, lam_g=b).fit(Mg[fuera], ytr[fuera])
                    aucs.append(roc_auc_score(ytr[bb], m.decision_function(Mg[bb])))
            sup.append(dict(lam_w=float(a), lam_g=float(b), auc_media=float(np.mean(aucs)), aucs=aucs))
            print("superficie", a, b, round(np.mean(aucs), 5), flush=True)
    xgb = float(np.mean(np.load(os.path.join(dh.RES, "pred_xgb.npz"))["auc_pliegues"]))
    mb = float(np.mean(pred[mejor]["auc_pliegues"]))
    Sf = pd.DataFrame(sup)
    Sf["supera_mejor_benchmark"] = Sf.auc_media > mb
    Sf["supera_A2"] = Sf.auc_media > ref["auc_media"]
    Sf.drop(columns="aucs").to_csv(os.path.join(RF, "hc_superficie_lambdas.csv"), index=False)
    out["superficie"] = dict(mejor_benchmark_auc_media=mb, xgb20_auc_media=xgb, A2_auc_media=ref["auc_media"],
                             fraccion_que_supera_mejor=float(Sf.supera_mejor_benchmark.mean()),
                             fraccion_que_supera_A2=float(Sf.supera_A2.mean()), rango=float(Sf.auc_media.max() - Sf.auc_media.min()))
    Z = Sf.pivot(index="lam_w", columns="lam_g", values="auc_media")
    fig, ax = plt.subplots(figsize=(7, 4.2))
    im = ax.imshow(Z.values, origin="lower", aspect="auto", cmap="viridis")
    for i in range(Z.shape[0]):
        for j in range(Z.shape[1]):
            v = Z.values[i, j]
            ax.text(j, i, f"{v:.4f}" + ("*" if v > mb else ""), ha="center", va="center", fontsize=7,
                    color="white" if v < Z.values.mean() else "black")
    ax.set_xticks(range(Z.shape[1]), [f"{v:g}" for v in Z.columns])
    ax.set_yticks(range(Z.shape[0]), [f"{v:g}" for v in Z.index])
    ax.set(xlabel="λ_Γ", ylabel="λ_w", title=f"AUC media (10 pliegues); * = supera al mejor benchmark ({mb:.4f})")
    plt.colorbar(im, ax=ax)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG, "f_hc_superficie_lambdas.png"), dpi=120)
    plt.close()
    # ---------------- interpretabilidad del #2
    import pickle
    mod = pickle.load(open(os.path.join(HC, "modelo_A4_final.pkl"), "rb"))
    Ct = mod.contribuciones(d["T"])
    nombres = d["nombres"]
    imp = pd.DataFrame(dict(miembro=nombres + ["desacuerdo (cᵀũ)", "intercepto"], media_abs=np.abs(Ct).mean(0),
                            media=Ct.mean(0))).sort_values("media_abs", ascending=False)
    imp.to_csv(os.path.join(RF, "hc_atribucion_miembros.csv"), index=False)
    W = mod.pesos_cliente(d["T"])
    Zt = (d["T"] - mod.mu_z_) / mod.sd_z_
    u_sd = Zt.std(1)
    dec = pd.qcut(u_sd, 10, labels=False)
    Wd = pd.DataFrame(W, columns=nombres).groupby(dec).mean()
    Wd.to_csv(os.path.join(RF, "hc_pesos_por_decil_desacuerdo.csv"))
    out["interpretabilidad"] = dict(top_miembros=imp.head(8).to_dict(orient="records"),
                                    rango_pesos_entre_deciles={n: float(Wd[n].max() - Wd[n].min()) for n in nombres},
                                    Gamma_norma=float(np.linalg.norm(mod.Gamma_)), w_norma=float(np.linalg.norm(mod.w_)),
                                    hp_final=dict(lam_w=mod.lam_w, lam_g=mod.lam_g))
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    top = imp[imp.miembro.isin(nombres)].head(8).miembro.tolist()
    for n in top:
        ax[0].plot(range(10), Wd[n], "o-", ms=3, label=n)
    ax[0].set(title="Peso efectivo w_k(x) por decil de desacuerdo (sd de z)", xlabel="decil de desacuerdo (0 = consenso)",
              ylabel="w_k(x) medio")
    ax[0].legend(fontsize=7)
    ax[1].barh(imp.miembro.head(12)[::-1], imp.media_abs.head(12)[::-1])
    ax[1].set(title="Atribución exacta: media |contribución al logit| (prueba)")
    plt.tight_layout()
    plt.savefig(os.path.join(FIG, "f_hc_interpretabilidad.png"), dpi=120)
    plt.close()
    json.dump(out, open(os.path.join(RF, "hc_robustez.json"), "w", encoding="utf-8"), indent=1, ensure_ascii=False, default=float)
    print(json.dumps({k: out[k] for k in ("conforme", "cambio_distribucion", "superficie")}, indent=1, default=float))


# =============================================================================== Taiwan (pipeline completo)
def estudio_taiwan():
    import conjuntos as cj
    import miembros as mb
    import benchmarks as bm
    from original_model import StackingDesacuerdo
    conj = "taiwan_default"
    A = json.load(open(os.path.join(M2, "resultados", "conjuntos", "analisis_conjuntos.json"), encoding="utf-8"))
    rt = [r for r in A["conjuntos"] if r["conjunto"] == conj][0]
    mejor = rt["mejor_benchmark"]
    base = os.path.join(M2, "resultados", "conjuntos", conj)
    hp2 = json.loads(str(np.load(os.path.join(base, "meta_0_A4.npz"))["hp"]))
    hpb = json.loads(str(np.load(os.path.join(base, f"bench_0_{mejor}.npz"))["hp"]))
    X, y, cu, ca = cj.cargar(conj)
    p = cj.particiones_externas(y)[0]
    Xtr0, Xva0 = cj.preprocesar(X.iloc[p["tr"]], X.iloc[p["va"]], cu, ca)
    ytr0, yva = y[p["tr"]], y[p["va"]]
    ruta = os.path.join(RF, "taiwan_robustez.csv")
    hechos = pd.read_csv(ruta) if os.path.exists(ruta) else pd.DataFrame()

    def correr(estudio, valor, Xtr, ytr, Xva, semilla=0):
        if len(hechos) and ((hechos.estudio == estudio) & (hechos.valor == valor)).any():
            return
        t0 = time.time()
        nombres = mb.lista_miembros()
        oof = np.zeros((len(ytr), len(nombres)))
        va = np.zeros((len(Xva), len(nombres)))
        for a, b in StratifiedKFold(3, shuffle=True, random_state=1000 + semilla).split(Xtr, ytr):
            for k, nm in enumerate(nombres):
                m = mb.Miembro(nm, semilla=semilla).fit(Xtr[a], ytr[a])
                oof[b, k] = m.decision(Xtr[b])
                va[:, k] += m.decision(Xva) / 3
        m2 = StackingDesacuerdo(entrada="margenes", **hp2).fit(oof, ytr)
        t2 = time.time() - t0
        s2 = m2.decision_function(va)
        t0 = time.time()
        est = bm.ajustar(mejor, hpb, Xtr, ytr, semilla=42 + semilla)
        tb = time.time() - t0
        sb = bm.puntuar(mejor, est, Xva)
        fila = dict(estudio=estudio, valor=valor, n_entreno=len(ytr), auc_m2=roc_auc_score(yva, s2),
                    auc_mejor=roc_auc_score(yva, sb), seg_m2=t2, seg_mejor=tb, mejor=mejor)
        print(fila, flush=True)
        pd.concat([pd.read_csv(ruta) if os.path.exists(ruta) else pd.DataFrame(), pd.DataFrame([fila])]).to_csv(ruta, index=False)
        return m2, est, oof

    rng = np.random.default_rng(0)
    for s in range(10):                                           # 10 semillas
        correr("semillas", s, Xtr0, ytr0, Xva0, semilla=s)
    for f in (0.05, 0.10):                                        # etiquetas invertidas
        yy = ytr0.copy()
        i = rng.choice(len(yy), int(f * len(yy)), replace=False)
        yy[i] = 1 - yy[i]
        correr("etiquetas_invertidas", f, Xtr0, yy, Xva0)
    for sg in (0.1, 0.3, 0.5):                                    # ruido gaussiano en entradas escaladas
        r2 = np.random.default_rng(int(sg * 100))
        correr("sigma_entradas", sg, (Xtr0 + r2.normal(0, sg, Xtr0.shape)).astype(np.float32), ytr0,
               (Xva0 + r2.normal(0, sg, Xva0.shape)).astype(np.float32))
    for div in (2, 4):                                            # desbalance
        pos = np.where(ytr0 == 1)[0]
        quitar = rng.choice(pos, int(len(pos) * (1 - 1 / div)), replace=False)
        keep = np.setdiff1d(np.arange(len(ytr0)), quitar)
        correr("desbalance", div, Xtr0[keep], ytr0[keep], Xva0)
    for fr in (0.10, 0.25, 0.50):                                 # curva de aprendizaje (100 % = semilla 0)
        idx = next(StratifiedKFold(int(round(1 / fr)), shuffle=True, random_state=7).split(Xtr0, ytr0))[1]  # fracción fr
        correr("muestra", fr, Xtr0[idx], ytr0[idx], Xva0)
    # ---------------- SHAP por variables (#2 contra el mejor benchmark), 100 filas, fondo de 50
    rs = os.path.join(RF, "taiwan_shap.json")
    if not os.path.exists(rs):
        import shap
        nombres = mb.lista_miembros()
        modelos = [[] for _ in nombres]
        oof = np.zeros((len(ytr0), len(nombres)))
        for a, b in StratifiedKFold(3, shuffle=True, random_state=1000).split(Xtr0, ytr0):
            for k, nm in enumerate(nombres):
                m = mb.Miembro(nm).fit(Xtr0[a], ytr0[a])
                oof[b, k] = m.decision(Xtr0[b])
                modelos[k].append(m)
        m2 = StackingDesacuerdo(entrada="margenes", **hp2).fit(oof, ytr0)

        def f2(Xn):
            Mg = np.column_stack([np.mean([m.decision(np.asarray(Xn, np.float32)) for m in mm], 0) for mm in modelos])
            return m2.decision_function(Mg)
        est = bm.ajustar(mejor, hpb, Xtr0, ytr0)

        def fb(Xn):
            p_ = np.clip(bm.puntuar(mejor, est, np.asarray(Xn, np.float32)), 1e-9, 1 - 1e-9)
            return np.log(p_ / (1 - p_)) if mejor != "svm" else p_
        fondo = Xtr0[np.random.default_rng(1).choice(len(Xtr0), 50, replace=False)]
        expl = Xva0[np.random.default_rng(2).choice(len(Xva0), 100, replace=False)]
        cols = [f"x{i}" for i in range(1, Xtr0.shape[1] + 1)]
        res = {}
        for nombre, f in (("m2", f2), (mejor, fb)):
            e = shap.PermutationExplainer(f, shap.maskers.Independent(fondo))
            sv = e(expl).values
            res[nombre] = dict(media_abs=dict(zip(cols, np.abs(sv).mean(0).tolist())))
        a = np.array(list(res["m2"]["media_abs"].values()))
        b = np.array(list(res[mejor]["media_abs"].values()))
        res["spearman_importancias"] = float(stats.spearmanr(a, b).statistic)
        json.dump(res, open(rs, "w", encoding="utf-8"), indent=1)
        orden = np.argsort(-a)[:12]
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.barh(np.array(cols)[orden][::-1], a[orden][::-1], alpha=0.8, label="#2")
        ax.barh(np.array(cols)[orden][::-1], b[orden][::-1], alpha=0.5, label=bm.NOMBRES[mejor])
        ax.set(title=f"SHAP medio |φ| en Taiwan (100 filas); Spearman = {res['spearman_importancias']:.2f}",
               xlabel="media |φ| (escala logit)")
        ax.legend()
        plt.tight_layout()
        plt.savefig(os.path.join(FIG, "f_taiwan_shap.png"), dpi=120)
        plt.close()
    R = pd.read_csv(ruta)
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.8))
    s = R[R.estudio == "semillas"]
    ax[0].boxplot([s.auc_m2, s.auc_mejor], tick_labels=["#2", mejor])
    ax[0].set(title="10 semillas (pliegue externo 0)", ylabel="AUC")
    base = s[s.valor == 0].iloc[0]
    for est_, col in (("etiquetas_invertidas", "C1"), ("sigma_entradas", "C2")):
        g = R[R.estudio == est_].sort_values("valor")
        ax[1].plot(g.valor, g.auc_m2 - base.auc_m2, "o-", color=col, label=f"#2, {est_}")
        ax[1].plot(g.valor, g.auc_mejor - base.auc_mejor, "s--", color=col, label=f"{mejor}, {est_}")
    ax[1].set(title="Cambio de AUC con ruido", xlabel="nivel", ylabel="ΔAUC")
    ax[1].legend(fontsize=6)
    g = pd.concat([R[R.estudio == "muestra"], s[s.valor == 0].assign(estudio="muestra", valor=1.0)]).sort_values("valor")
    ax[2].plot(g.n_entreno, g.auc_m2, "o-", label="#2")
    ax[2].plot(g.n_entreno, g.auc_mejor, "s--", label=mejor)
    ax[2].set(title="Curva de aprendizaje", xlabel="filas de entrenamiento", ylabel="AUC")
    ax[2].legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG, "f_taiwan_robustez.png"), dpi=120)
    plt.close()


if __name__ == "__main__":
    {"hc": estudio_hc, "taiwan": estudio_taiwan}[sys.argv[1]]()
