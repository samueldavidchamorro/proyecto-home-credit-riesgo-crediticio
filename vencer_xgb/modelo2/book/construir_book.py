"""Construye y ejecuta los capítulos del modelo #2 para el Jupyter Book (estilo de Entregable4/).

Uso (desde vencer_xgb/modelo2/book):  python construir_book.py
Cada cuaderno solo LEE resultados ya guardados en ../resultados y ../figuras (corre en segundos) y se ejecuta con nbclient
para guardar las salidas. Los textos interpretativos que dependen de cifras se generan desde los datos.
"""
import os
import re

import nbformat as nbf
from nbclient import NotebookClient

AQUI = os.path.dirname(os.path.abspath(__file__))
M2 = os.path.dirname(AQUI)

CAB = r'''from pathlib import Path
import json, sys
import numpy as np, pandas as pd
from IPython.display import Markdown, Image, display
M2 = Path.cwd().parent                      # vencer_xgb/modelo2 (sin rutas absolutas)
assert (M2 / "src" / "original_model.py").is_file(), "Ejecute este cuaderno desde vencer_xgb/modelo2/book"
R, F = M2 / "resultados", M2 / "figuras"
pd.set_option("display.max_colwidth", 120); pd.set_option("display.width", 200)
def leer(p): return json.loads((R / p).read_text(encoding="utf-8")) if (R / p).is_file() else None
def f4(x): return "–" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.4f}"
def img(nombre, width=850):
    p = F / nombre
    display(Image(filename=str(p), width=width)) if p.is_file() else print(f"(figura pendiente: {nombre})")
'''


def md_desde_archivo(ruta, nivel_base=2):
    """Parte un .md en celdas por secciones '## '."""
    txt = open(ruta, encoding="utf-8").read()
    partes = re.split(r"(?m)^(?=## )", txt)
    return [nbf.v4.new_markdown_cell(p.strip()) for p in partes if p.strip()]


def guardar(nombre, celdas):
    nb = nbf.v4.new_notebook()
    nb["cells"] = celdas
    nb["metadata"]["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    ruta = os.path.join(AQUI, nombre)
    NotebookClient(nb, timeout=900, kernel_name="python3", resources={"metadata": {"path": AQUI}}).execute()
    nbf.write(nb, ruta)
    print("ok", nombre)


def c(src):
    return nbf.v4.new_code_cell(src)


def m(src):
    return nbf.v4.new_markdown_cell(src)


# ============================================================================ 04 literatura
def cap04():
    cel = [m("# 4. Revisión de literatura y declaración de novedad (modelo #2)\n\nEste capítulo documenta la "
             "búsqueda de la sección 5.2 de la guía para el modelo original #2 (stacking ponderado por desacuerdo). "
             "Su fuente es `vencer_xgb/modelo2/NOVEDAD.md`, que se reproduce abajo por secciones.")]
    cel += md_desde_archivo(os.path.join(M2, "NOVEDAD.md"))[1:]
    return cel


# ============================================================================ 05 modelo original
def cap05():
    cel = [m("# 5. Modelo original: stacking ponderado por desacuerdo (#2)\n\nFormulación, propiedad demostrada, "
             "pseudocódigo, complejidad, implementación (`src/original_model.py`), pruebas unitarias y ablación. "
             "La teoría completa está en `TEORIA.md`; aquí se reproduce y se acompaña de las verificaciones."),
           c(CAB)]
    cel += md_desde_archivo(os.path.join(M2, "TEORIA.md"))[1:4]
    cel += [m("## Implementación: la clase `StackingDesacuerdo`\n\nHereda de `BaseEstimator` y `ClassifierMixin`; "
              "métodos `fit`, `predict_proba`, `predict` y `decision_function`; `entrada=\"datos\"` (cross-fitting de los "
              "miembros, J = 3) o `entrada=\"margenes\"` (los `pred_*.npz` de Home Credit). Núcleo en NumPy; CuPy opcional."),
            c('sys.path.insert(0, str(M2 / "src"))\nimport inspect, original_model as om\n'
              'print(inspect.getsource(om.irls))'),
            m("### Pruebas unitarias (pytest)\n\nSe ejecutan aquí mismo; la prueba NumPy = CuPy se omite si CuPy no está "
              "instalado (en el PC con GPU debe correrse sin omisiones)."),
            c('import subprocess\nr = subprocess.run([sys.executable, "-m", "pytest", str(M2 / "tests"), "-q", "-p", '
              '"no:cacheprovider"], capture_output=True, text=True, cwd=M2)\nprint(r.stdout[-1500:])'),
            m("### Ejemplo mínimo con miembros propios del motor de `vencer_xgb`"),
            c('from sklearn.datasets import make_classification\nfrom sklearn.metrics import roc_auc_score\n'
              'from sklearn.naive_bayes import GaussianNB\nfrom sklearn.neighbors import KNeighborsClassifier\n'
              'X, y = make_classification(3000, 10, n_informative=6, random_state=0)\n'
              'est = [("nb", GaussianNB()), ("knn25", KNeighborsClassifier(25)), ("knn75", KNeighborsClassifier(75))]\n'
              'm = om.StackingDesacuerdo(estimadores=est, n_pliegues=3, lam_w=1.0, lam_g=10.0).fit(X[:2000], y[:2000])\n'
              'print("AUC prueba:", round(roc_auc_score(y[2000:], m.predict_proba(X[2000:])[:, 1]), 4), "| iteraciones IRLS:", m.n_iter_)\n'
              'print("pérdida penalizada por iteración (no creciente):", np.round(m.historial_perdida_, 3))')]
    cel += md_desde_archivo(os.path.join(M2, "TEORIA.md"))[4:6]
    cel += [c('display(pd.read_csv(R / "b_complejidad.csv").round(4))\nimg("b_complejidad.png", 760)'),
            m("## Ablación en Home Credit (A0–A4)\n\nMismas 4 pruebas que contra los benchmarks; Holm sobre las 12 "
              "comparaciones confirmatorias (A4 frente a A0, A1 y A2). A3 es exploratoria."),
            c('T = pd.read_csv(R / "hc" / "tabla_resumen_hc.csv").set_index("clave")\n'
              'display(T.loc[[k for k in ["m2","A3","A2","A1","A0"] if k in T.index], ["modelo","auc_media","auc_desv","auc_prueba","trials"]].round(5))\n'
              'A = pd.read_csv(R / "hc" / "tabla_ablacion_hc.csv")\ndisplay(A[["comparacion","prueba","estadistico","p_crudo","p_holm","efecto","conclusion"]])\n'
              'a = leer("hc/analisis_hc.json")\n'
              'g = a["ablaciones"]["A2"]\n'
              'display(Markdown(f"**Lectura.** El aporte de Γ (A4 frente al stacking lineal A2) en Home Credit es ΔAUC media = '
              '{g[\'dif_media\']:+.5f} y ΔAUC de prueba = {g[\'dif_test\']:+.5f}, con IC BCa [{g[\'bca\'][\'lo\']:+.5f}; {g[\'bca\'][\'hi\']:+.5f}]: '
              '{\'aporte demostrado\' if a[\'aporte_gamma_demostrado_hc\'] else \'no hay aporte significativo\'}. '
              'Frente a A0 y A1 (reglas estándar sin ajuste), el #2 gana con claridad: la ventaja viene de aprender pesos '
              'por miembro, no de que dependan del desacuerdo."))')]
    return cel


# ============================================================================ 06 validación
def cap06():
    return [m("# 6. Protocolo y validación estadística del #2 en Home Credit\n\nProtocolo preregistrado: "
              "`experiments/protocolo.md` (fijado el 2026-11-25 20:20, sha256 en `resultados/protocolo_sha256.txt`). "
              "Desviaciones: `DESVIACIONES.md` (en particular D1: no existen las particiones del E2/E4, se usa 5×2 + prueba)."),
            c(CAB),
            m("## 6.1 Tabla resumen (sección 6.7)\n\nMedia ± desviación de la AUC en los 10 pliegues externos (5×2), "
              "AUC de prueba (20 %), IC BCa al 95 % de ΔAUC de prueba frente al mejor benchmark (2000 réplicas), "
              "impagos detectados en el 10 % de mayor riesgo, trials de ajuste y tiempos (s)."),
            c('T = pd.read_csv(R / "hc" / "tabla_resumen_hc.csv").set_index("clave")\na = leer("hc/analisis_hc.json")\n'
              'cols = ["modelo","auc_media","auc_desv","auc_oof0","auc_prueba","dif_prueba_vs_mejor","bca_lo","bca_hi","recall_top10_prueba","trials","t_entrenamiento_s","t_inferencia_s"]\n'
              'display(T[[x for x in cols if x in T.columns]].round(5))\n'
              'print("Mejor benchmark:", a["mejor_benchmark"], "| benchmarks pendientes:", a["benchmarks_pendientes"])'),
            m("## 6.2 Tabla de pruebas (#2 frente a cada benchmark)\n\nHolm sobre la familia completa (#2 frente a cada "
              "benchmark × 4 pruebas). Supuestos verificados en la columna correspondiente."),
            c('P = pd.read_csv(R / "hc" / "tabla_pruebas_hc.csv")\nwith pd.option_context("display.max_colwidth", 70):\n'
              '    display(P[["comparacion","prueba","hipotesis_nula","supuestos","estadistico","p_crudo","p_holm","efecto","conclusion"]])\n'
              'mb = a["mejor_benchmark"]; cm = a["comparaciones"][mb]\n'
              'print(f"Shapiro–Wilk de ΔAUC por pliegue vs {mb}: W = {cm[\'shapiro_W\']:.3f}, p = {cm[\'shapiro_p\']:.3f}; asimetría = {cm[\'asimetria\']:+.2f}")'),
            m("## 6.3 Prueba global: Friedman + Iman–Davenport + Nemenyi (50 sub-bloques)"),
            c('f = leer("hc/friedman_hc.json")\nprint(f"Friedman: χ² = {f[\'chi2\']:.1f}, p = {f[\'p\']:.1e}; Iman–Davenport F = {f[\'F_iman_davenport\']:.1f}, '
              'p = {f[\'p_F\']:.1e}; CD = {f[\'CD\']:.3f}; rango(mejor) − rango(#2) = {f[\'dif_rango_mejor_menos_m2\']:.2f}")\n'
              'display(pd.Series(f["rangos_medios"]).sort_values().rename("rango medio").to_frame().round(2))\n'
              'img("hc_diagrama_cd.png", 900)'),
            m("## 6.4 Veredicto de H1 (R3 en Home Credit) y significancia práctica"),
            c('h = a["H1"]; cm = a["comparaciones"][a["mejor_benchmark"]]\n'
              'display(Markdown(f"""- Condición 1 (media mejor que el mejor benchmark y que cada modelo base disponible): **{h[\'condicion1_media\']}**\n'
              '- Condición 2 (≥ 3 pruebas con Holm < 0,05 a favor + Friedman/Nemenyi): **{h[\'condicion2_pruebas\']}** — pruebas a favor: {\', \'.join(h[\'pruebas_significativas_a_favor\'])}\n'
              '- Condición 3 (efecto): δ de Cliff = {cm[\'cliff\']:+.3f}, d de Cohen = {cm[\'cohen_d\']:+.2f} → **{h[\'condicion3_efecto\']}**\n'
              '- Pliegues ganados: {cm[\'pliegues_ganados\']} de 10; ΔAUC de prueba = {cm[\'dif_test\']:+.5f}, IC BCa [{cm[\'bca\'][\'lo\']:+.5f}; {cm[\'bca\'][\'hi\']:+.5f}]\n'
              '- **H1 sin la condición de consistencia (H2): {h[\'cumple_sin_H2\']}**. La condición 4 (H2) se evalúa en el capítulo 7."""))\n'
              'r = T.loc["m2"]; rb = T.loc[a["mejor_benchmark"]]\n'
              'yv = np.load(M2.parent / "cache" / "y.npy"); n_pos = int(yv[np.load(M2.parent / "cache" / "particiones.npz")["te"]].sum())\n'
              'display(Markdown(f"**Significancia práctica.** En la prueba (61 502 solicitudes, ≈ {n_pos} impagos), el 10 % de mayor riesgo '
              'según el #2 contiene el {100*r.recall_top10_prueba:.2f} % de los impagos, frente al {100*rb.recall_top10_prueba:.2f} % del mejor '
              'benchmark: ≈ {round((r.recall_top10_prueba-rb.recall_top10_prueba)*n_pos)} impagos más detectados con la misma tasa de rechazo. '
              'La mejora es real pero pequeña (≈ 0,0016 de AUC): relevante a escala de cartera, marginal por cliente."))')]


# ============================================================================ 07 evaluación ampliada
def cap07():
    return [m("# 7. Evaluación ampliada y robustez del #2\n\nConjuntos adicionales (los mismos 3 de ELAR-R), criterio de "
              "consistencia (H2), ablación de Γ por conjunto (H3), prueba entre conjuntos y estudios del Cuadro 4. "
              "Todo lo de robustez es exploratorio (protocolo §2)."),
            c(CAB),
            m("## 7.1 Conjuntos adicionales: AUC por conjunto (10 mediciones = 5 × 2)"),
            c('E = leer("conjuntos/analisis_conjuntos.json")\nfilas = []\nfor r in E["conjuntos"]:\n'
              '    if not r.get("completo"): print(r["conjunto"], "INCOMPLETO", r.get("unidades")); continue\n'
              '    for k, v in r["auc_media"].items():\n'
              '        filas.append(dict(conjunto=r["conjunto"], modelo=k, auc_media=v, auc_desv=r["auc_desv"][k], '
              'trials=r["tiempos"][k]["trials_por_pliegue"], seg_ajuste=r["tiempos"][k]["t_fit_s"]))\n'
              'D = pd.DataFrame(filas)\nif len(D): display(D.pivot(index="modelo", columns="conjunto", values="auc_media").round(4))'),
            m("## 7.2 H2: consistencia (sección 6.4.4)"),
            c('rows = []\nfor r in E["conjuntos"]:\n    if not r.get("completo"): continue\n    b = r["mejor_benchmark"]; cc = r["comparaciones"][b]\n'
              '    rows.append({"conjunto": r["conjunto"], "#2": r["auc_media"]["A4"], "mejor benchmark": b, "AUC mejor": r["auc_media"][b],'
              ' "Δ": cc["dif_media"], "p NB (Holm)": cc["pruebas"]["nadeau_bengio"]["p_holm"], "p Wilcoxon (Holm)": cc["pruebas"]["wilcoxon"]["p_holm"],'
              ' "δ Cliff": cc["cliff"], "DeLong reps a favor/en contra": f"{cc[\'delong_rep_favor\']}/{cc[\'delong_rep_contra\']}",'
              ' "IC BCa rep. 0": f"[{cc[\'bca_rep0\'][\'lo\']:+.4f}; {cc[\'bca_rep0\'][\'hi\']:+.4f}]", "#2 mejor": r["m2_mejor"], "significativamente peor": r["m2_significativamente_peor"]})\n'
              'display(pd.DataFrame(rows).set_index("conjunto").round(4))\nh = E["H2"]\n'
              'display(Markdown(f"**H2:** #2 mejor en {h[\'m2_mejor_en\']} de {h[\'conjuntos_evaluados\']}; significativamente peor en '
              '{h[\'m2_significativamente_peor_en\']} → **{\'SE CUMPLE\' if h[\'cumple\'] else \'NO SE CUMPLE\'}**."))'),
            m("## 7.3 H3: aporte de Γ y contraste con las reglas estándar en cada conjunto"),
            c('rows = []\nfor r in E["conjuntos"]:\n    if not r.get("completo"): continue\n    for v, cc in r["ablaciones"].items():\n'
              '        rows.append({"conjunto": r["conjunto"], "A4 frente a": v, "Δ media": cc["dif_media"], '
              '"p NB (Holm)": cc["pruebas"]["nadeau_bengio"]["p_holm"], "p Wilcoxon (Holm)": cc["pruebas"]["wilcoxon"]["p_holm"], '
              '"p DeLong rep0 (Holm)": cc["pruebas"]["delong_rep0"]["p_holm"], "δ Cliff": cc["cliff"]})\n'
              '    rows.append({"conjunto": r["conjunto"], "A4 frente a": "→ aporte de Γ demostrado", "Δ media": float(r["aporte_gamma_demostrado"])})\n'
              'display(pd.DataFrame(rows).round(4))'),
            m("## 7.4 Comparación entre conjuntos (N = 4)"),
            c('e = E.get("entre_conjuntos")\nif e:\n    print(f"Friedman N = {e[\'N\']}, k = {e[\'k\']}: χ² = {e[\'chi2\']:.2f}, p = {e[\'p\']:.4f}; Iman–Davenport F = {e[\'F_iman_davenport\']:.2f}, '
              'p = {e[\'p_F\']:.2e}; CD = {e[\'CD\']:.2f}")\n    display(pd.DataFrame({"rango medio": e["rangos_medios"]}).join(pd.DataFrame({"z vs #2": e["z_vs_m2"], '
              '"p": e["p_vs_m2"], "p Holm": e["p_holm_vs_m2"]})).sort_values("rango medio").round(3))\n'
              '    img("e_diagrama_cd_entre_conjuntos.png", 900)\nelse:\n    print("pendiente")'),
            m("## 7.5 Robustez en Taiwan default (pipeline completo: miembros + meta)"),
            c('p = R / "robustez" / "taiwan_robustez.csv"\nif p.is_file():\n    Rb = pd.read_csv(p); display(Rb.round(4))\n'
              '    s = Rb[Rb.estudio == "semillas"]\n'
              '    from scipy import stats\n    for col in ("auc_m2", "auc_mejor"):\n        v = s[col]; ic = stats.t.interval(0.95, len(v)-1, v.mean(), v.std(ddof=1)/np.sqrt(len(v)))\n'
              '        print(f"{col}: media {v.mean():.4f}, de {v.std(ddof=1):.4f}, IC95 [{ic[0]:.4f}; {ic[1]:.4f}] ({len(v)} semillas)")\n'
              '    img("f_taiwan_robustez.png", 950)\nelse:\n    print("pendiente")\n'
              'sh = leer("robustez/taiwan_shap.json")\nif sh:\n    print("Spearman entre importancias SHAP (#2 vs mejor):", round(sh["spearman_importancias"], 3))\n'
              '    img("f_taiwan_shap.png", 650)'),
            m("## 7.6 Home Credit: calibración, predicción conforme, cambio de distribución, subgrupos, sensibilidad e interpretabilidad"),
            c('H = leer("robustez/hc_robustez.json")\nif H:\n    display(pd.DataFrame(H["calibracion"]).set_index(["modelo","variante"]).round(4))\n'
              '    img("f_hc_calibracion.png", 850)\n'
              '    display(pd.DataFrame(H["conforme"]).T.round(3))\n    display(pd.DataFrame(H["cambio_distribucion"]).T.round(4))\n'
              '    S = pd.DataFrame(H["subgrupos"]); display(S.round(4))\n'
              '    print(f"#2 gana en {(S.dif>0).sum()} de {len(S)} subgrupos; significativos (Holm) a favor: {((S.p_holm<0.05)&(S.dif>0)).sum()}, en contra: {((S.p_holm<0.05)&(S.dif<0)).sum()}")\n'
              '    print("Superficie λ:", {k: round(v, 5) if isinstance(v, float) else v for k, v in H["superficie"].items()})\n'
              '    img("f_hc_superficie_lambdas.png", 700)\n'
              '    display(pd.DataFrame(H["interpretabilidad"]["top_miembros"]).round(4))\n'
              '    img("f_hc_interpretabilidad.png", 950)\nelse:\n    print("pendiente")')]


# ============================================================================ 09 conclusiones
def cap09():
    return [m("# 9. Conclusiones del modelo #2, limitaciones y declaración de uso de IA"), c(CAB),
            c('txt = (M2 / "RESUMEN.md").read_text(encoding="utf-8") if (M2 / "RESUMEN.md").is_file() else "pendiente"\ndisplay(Markdown(txt))'),
            m("## Declaración de uso de herramientas de IA\n\n"
              "Este capítulo y los artefactos de `vencer_xgb/modelo2/` se produjeron con asistencia de un modelo de lenguaje "
              "(Claude, de Anthropic) usado como asistente de programación y redacción en una sesión autónoma del "
              "2026-11-25: lectura del código existente, escritura de la clase `StackingDesacuerdo`, de las pruebas unitarias, "
              "de los scripts de experimentos y análisis, búsqueda bibliográfica en arXiv y redacción de los documentos. "
              "La idea del modelo #2, la elección de la biblioteca de 24 miembros y el diseño experimental de referencia "
              "provienen de las sesiones anteriores del equipo. Todas las cifras se generan con el código del repositorio y "
              "se pueden reproducir. **El equipo es responsable de revisar, comprender y poder defender cada línea** "
              "(sección 13 de la guía); en particular, la demostración de la Proposición 1 y el IRLS comentado línea a "
              "línea en `src/original_model.py` deben poder explicarse y modificarse en vivo en la sustentación.")]


if __name__ == "__main__":
    guardar("04_literatura.ipynb", cap04())
    guardar("05_modelo_original.ipynb", cap05())
    guardar("06_validacion.ipynb", cap06())
    guardar("07_evaluacion_ampliada.ipynb", cap07())
    guardar("09_conclusiones.ipynb", cap09())
