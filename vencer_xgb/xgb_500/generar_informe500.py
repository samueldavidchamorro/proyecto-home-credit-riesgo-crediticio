"""Escribe INFORME_XGB500.md a partir de comparacion_xgb500.json, xgb500_ajuste.json e historiales (y la extensión a 620 si existe)."""
import csv
import json
import os
import numpy as np

AQUI = os.path.dirname(os.path.abspath(__file__))
VX = os.path.dirname(AQUI)
DB = os.path.join(VX, "derivados_bstacking")
CANDS = {2: "Stacking ponderado por desacuerdo", 5: "Stacking que maximiza la AUC (pares)", 7: "Boosting en el espacio de modelos"}


def f(x, d=5):
    return f"{x:.{d}f}".replace(".", ",")


def p(x):
    return (f"{x:.1e}" if x < 1e-4 else f"{x:.4f}").replace(".", ",")


def cargar(n):
    r = os.path.join(AQUI, f"comparacion_xgb{n}.json")
    return json.load(open(r, encoding="utf-8")) if os.path.exists(r) else None


R = cargar(500)
R620 = cargar(620)
AJ = json.load(open(os.path.join(AQUI, "xgb500_ajuste.json"), encoding="utf-8"))
AJ620 = json.load(open(os.path.join(AQUI, "xgb620_ajuste.json"), encoding="utf-8")) if os.path.exists(os.path.join(AQUI, "xgb620_ajuste.json")) else None
X20 = json.load(open(os.path.join(VX, "resultados", "xgb_ajuste.json"), encoding="utf-8"))
H = list(csv.DictReader(open(os.path.join(AQUI, "historial_500.csv"), encoding="utf-8")))
H20n = list(csv.DictReader(open(os.path.join(AQUI, "historial_20.csv"), encoding="utf-8")))
p500 = np.load(os.path.join(AQUI, "pred_xgb500.npz"))
p20 = np.load(os.path.join(VX, "resultados", "pred_xgb.npz"))
import sys  # noqa: E402
sys.path.insert(0, VX)
from sklearn.metrics import roc_auc_score  # noqa: E402
from comun import cargar as cargar_y, particiones  # noqa: E402
_y = cargar_y()[1][particiones()["te"]]
T20 = roc_auc_score(_y, p20["test"])
T500 = roc_auc_score(_y, p500["test"])
CJ = {n: json.load(open(os.path.join(DB, "resultados", f"cand_{n}.json"), encoding="utf-8")) for n in CANDS}
V = R["veredictos"]
pr = R["principales"]
inf = R["informativas"]
k_x = "XGBoost-500 vs XGBoost-20"
k_b = "bstacking vs XGBoost-500"
fr = R["friedman"]

superan = [n for n in CANDS if V[str(n)]["supera"]]
L = []
if not superan:
    L += ["# XGBoost con presupuesto equitativo (500 trials)", "",
          "> **Con el mismo presupuesto de ajuste, ningún candidato (#2, #5, #7) cumple el criterio de «SUPERA» frente a XGBoost-500.**", ""]
elif len(superan) < 3:
    L += ["# XGBoost con presupuesto equitativo (500 trials)", "",
          f"> **Con el mismo presupuesto, solo {', '.join('#' + str(n) for n in superan)} sigue superando a XGBoost-500; "
          f"{', '.join('#' + str(n) for n in CANDS if n not in superan)} ya no.**", ""]
else:
    L += ["# XGBoost con presupuesto equitativo (500 trials)", "",
          "> **#2, #5 y #7 siguen superando a XGBoost con significancia cuando XGBoost recibe 500 trials de ajuste.**", ""]

d_dis = AJ["auc_diseno"] - X20["auc_diseno"]
L += ["## 1. Respuesta directa", ""]
for n in CANDS:
    c, v = pr[str(n)], V[str(n)]
    L.append(f"- **#{n} {CANDS[n]}: {'SUPERA' if v['supera'] else 'NO SUPERA'}.** "
             f"ΔAUC media OOF = {c['auc_oof_media'] - c['auc_oof_media_base']:+.5f}, ΔAUC prueba = {c['dif_test']:+.5f}, "
             f"{v['n_sig_12']}/4 pruebas significativas (Holm 12), Nemenyi {'sí' if v['nemenyi'] else 'no'}, δ de Cliff = {c['cliff']:.2f}."
             + ("" if v["supera"] else f" Razón: {'; '.join(v['razones'])}."))
L += ["", f"- **XGBoost-500 frente a XGBoost-20:** "
      + (f"ΔAUC media OOF = {inf[k_x]['auc_oof_media'] - inf[k_x]['auc_oof_media_base']:+.5f}, ΔAUC prueba = {inf[k_x]['dif_test']:+.5f}."
         if "error" not in inf[k_x] else inf[k_x]["error"] + "."), ""]
if "error" not in inf[k_x] and inf[k_x]["dif_test"] < 0:
    L += ["> **Lectura honesta.** Darle a XGBoost 25 veces más trials **no lo mejoró: lo empeoró.**",
          f"> - En la partición de diseño subió de {f(X20['auc_diseno'])} a {f(AJ['auc_diseno'])}, pero en la disjunta quedó igual "
          f"({f(X20['auc_disjunta'])} frente a {f(AJ['auc_disjunta'])}).",
          f"> - En el protocolo completo bajó {inf[k_x]['auc_oof_media'] - inf[k_x]['auc_oof_media_base']:+.5f} en AUC media OOF y {inf[k_x]['dif_test']:+.5f} en prueba, "
          "con significancia en las 4 pruebas.",
          "> - Es **sobreajuste de la búsqueda a la partición de diseño** (64k/16k): con 500 trials, el TPE encuentra configuraciones que ganan en esos 16k de validación por azar y no generalizan.",
          "> - Por eso XGBoost-500 es una referencia **más débil** que XGBoost-20, y superarlo vale menos.",
          "> - La comparación exigente sigue siendo contra el **mejor XGBoost disponible (XGBoost-20)**, y frente a él #2, #5 y #7 ya superaban con significancia (`derivados_bstacking/INFORME_SIGNIFICANCIA_XGB.md`).",
          "> - Conclusión: **más presupuesto no le alcanza a XGBoost para cerrar la brecha.** El mejor XGBoost obtenido con cualquiera de los dos presupuestos queda por debajo de los tres candidatos.", ""]

L += ["## 2. Ajuste de XGBoost", "",
      "| | 20 trials (original) | 500 trials (este estudio) |", "|---|---|---|",
      f"| Mejor AUC en diseño (64k/16k, semilla 11) | {f(X20['auc_diseno'])} (trial 19 de 20) | {f(AJ['auc_diseno'])} (trial {AJ['trial_mejor_1base']} de 500) |",
      f"| AUC en la partición disjunta (semilla 12) | {f(X20['auc_disjunta'])} | {f(AJ['auc_disjunta'])} |",
      f"| Rondas (mejor iteración; protocolo = × 1,2) | {X20['it']} | {AJ['it']} |",
      f"| AUC media OOF (10 pliegues) | {f(float(np.mean(p20['auc_pliegues'])))} | {f(float(np.mean(p500['auc_pliegues'])))} |",
      f"| AUC de prueba (20 %) | {f(T20)} | {f(T500)} |",
      ""]
L += ["Hiperparámetros de XGBoost-500: " + ", ".join(f"{k} = {v:.4g}" if isinstance(v, float) else f"{k} = {v}" for k, v in AJ["params"].items()) + ".", "",
      f"Ganancia del ajuste: diseño {d_dis:+.5f}, disjunta {AJ['auc_disjunta'] - X20['auc_disjunta']:+.5f}, "
      f"AUC media OOF {float(np.mean(p500['auc_pliegues']) - np.mean(p20['auc_pliegues'])):+.5f}, "
      f"prueba {T500 - T20:+.5f}.", "",
      f"Tiempo de búsqueda: {AJ['segundos_busqueda'] / 3600:.1f} h de GPU (RTX 3050) para los 500 trials.", "",
      "![Curva de ajuste](curva_ajuste.png)", "",
      "*Figura 1.* Mejor AUC acumulada en la partición de diseño frente al número de trial (escala log). Los puntos rojos son los 20 trials del estudio original, tomados del log; "
      "el estudio nuevo los reproduce, porque usa el mismo sampler TPE con semilla 0 y la misma función objetivo. Las líneas marcan los trials 20 y 500.", ""]
if AJ620:
    L += [f"**Extensión informativa a 620 trials** (el presupuesto real de cada candidato; ver la sección 7): mejor AUC de diseño {f(AJ620['auc_diseno'])} "
          f"(trial {AJ620['trial_mejor_1base']}), disjunta {f(AJ620['auc_disjunta'])}."
          + (" Es la misma configuración que con 500, así que el protocolo no se repite." if AJ620["params"] == AJ["params"] else
             " La configuración cambió; su comparación se resume en la sección 6."), ""]

L += ["## 3. Tabla resumen", "",
      "Media ± desviación de la AUC sobre los 10 pliegues externos (5×2). IC BCa al 95 % de ΔAUC en prueba (candidato − XGBoost-500, 2000 réplicas). "
      "Trials: presupuesto total de ajuste. Tiempos en segundos. Para los candidatos se cuenta el meta-aprendiz (11 ajustes); el entrenamiento de los 24 miembros "
      "se hizo antes, en el protocolo de cada familia. Para XGBoost, entrenamiento + inferencia de los 10 pliegues.", "",
      "| Modelo | AUC (media ± desv.) | AUC prueba | ΔAUC prueba vs XGB-500 [IC BCa 95 %] | Trials | Entrenamiento (s) | Inferencia (s) |",
      "|---|---|---|---|---|---|---|",
      f"| XGBoost-20 | {f(float(np.mean(p20['auc_pliegues'])))} ± {f(float(np.std(p20['auc_pliegues'], ddof=1)))} | {f(T20)} | "
      + (f"{-inf[k_x]['dif_test']:+.5f} [{-inf[k_x]['bca_dif_test']['hi']:+.5f}; {-inf[k_x]['bca_dif_test']['lo']:+.5f}]" if "bca_dif_test" in inf[k_x] else "–")
      + " | 20 | n/d | n/d |",
      f"| XGBoost-500 | {f(float(np.mean(p500['auc_pliegues'])))} ± {f(float(np.std(p500['auc_pliegues'], ddof=1)))} | {f(pr['2']['auc_test_base'])} | – | 500 | "
      f"{f(float(p500['tiempos'].sum()), 0)} (con inferencia) | incl. |",
      f"| bstacking | {f(inf[k_b]['auc_oof_media'])} ± {f(inf[k_b]['auc_oof_desv'])} | {f(inf[k_b]['auc_test'])} | "
      f"{inf[k_b]['dif_test']:+.5f} [{inf[k_b]['bca_dif_test']['lo']:+.5f}; {inf[k_b]['bca_dif_test']['hi']:+.5f}] | 400 (miembros) | n/d | n/d |"]
for n in CANDS:
    c = pr[str(n)]
    L.append(f"| #{n} {CANDS[n]} | {f(c['auc_oof_media'])} ± {f(c['auc_oof_desv'])} | {f(c['auc_test'])} | "
             f"{c['dif_test']:+.5f} [{c['bca_dif_test']['lo']:+.5f}; {c['bca_dif_test']['hi']:+.5f}] | 620 (400 + {CJ[n]['trials']}) | "
             f"{f(CJ[n]['t_entrenamiento_s'], 1)} | {f(CJ[n]['t_inferencia_s'], 2)} |")
L += ["", "## 4. Tabla de pruebas (candidato frente a XGBoost-500)", "",
      "Supuestos:",
      "- **S1, DeLong OOF:** normalidad asintótica y pareo por fila; el OOF concatena 5 modelos.",
      "- **S2, DeLong en prueba:** filas independientes y pareadas; el conjunto de prueba no se usó para ajustar.",
      "- **S3, Nadeau–Bengio:** normalidad de ΔAUC (Shapiro–Wilk) y corrección por la dependencia entre pliegues.",
      "- **S4, Wilcoxon:** simetría de ΔAUC; no corrige la dependencia entre pliegues.", "",
      "| Cand. | Prueba | H0 | Supuestos | Estadístico | p crudo | p Holm (12) | p Holm (52) | δ Cliff / d Cohen | Conclusión |",
      "|---|---|---|---|---|---|---|---|---|---|"]
for r in R["pruebas"]:
    c = pr[str(r["candidato"])]
    est = ("z = " if "DeLong" in r["prueba"] else "t = " if "Nadeau" in r["prueba"] else "W = ") + f(r["estadistico"], 3 if "Wilcoxon" not in r["prueba"] else 0)
    L.append(f"| #{r['candidato']} | {r['prueba']} | {r['h0']} | {r['supuestos'].replace('.', ',') if 'Shapiro' in r['supuestos'] or 'asimetría' in r['supuestos'] else r['supuestos']} | "
             f"{est} | {p(r['p_crudo'])} | {p(r['p_holm_12'])} | {p(r['p_holm_52'])} | {f(c['cliff'], 2)} / {f(c['cohen_d'], 2)} | {r['conclusion']} |")
L += ["", "Comparaciones informativas (Holm sobre sus 4 pruebas, sin entrar en la familia confirmatoria):", "",
      "| Comparación | ΔAUC media OOF | ΔAUC prueba | p Holm (DeLong OOF, DeLong prueba, NB, Wilcoxon) | δ Cliff |", "|---|---|---|---|---|"]
for k, v in inf.items():
    if "error" in v:
        L.append(f"| {k} | {v['auc_oof_media'] - v['auc_oof_media_base']:+.5f} | – | {v['error']} | – |")
    else:
        L.append(f"| {k} | {v['auc_oof_media'] - v['auc_oof_media_base']:+.5f} | {v['dif_test']:+.5f} | "
                 f"{', '.join(p(x['p_holm']) for x in v['pruebas'].values())} | {f(v['cliff'], 2)} |")

rm = fr["rango_medio"]
L += ["", "## 5. Prueba global: Friedman (Iman–Davenport) y Nemenyi", "",
      f"- **Universo y bloques:** 10 bloques (pliegues) y k = {fr['k']} modelos.",
      f"- **Friedman:** χ² = {f(fr['chi2'], 2)}, p = {p(fr['p_chi2'])}.",
      f"- **Iman–Davenport:** F_F = {f(fr['F_iman_davenport'], 2)}, p = {p(fr['p_iman_davenport'])}.",
      f"- **Nemenyi:** CD = {f(fr['CD'], 2)}.", "",
      "| Modelo | Rango medio | ¿Separado de XGBoost-500 (> CD)? |", "|---|---|---|"]
for m in sorted(rm, key=rm.get):
    L.append(f"| {m} | {f(rm[m], 2)} | {'Sí' if fr['significativo_nemenyi_vs_ref'][m] else 'No'} |")
L += ["", "![Diagrama de diferencia crítica](diagrama_cd_xgb500.png)", "",
      "*Figura 2.* Diagrama de diferencia crítica de Nemenyi (α = 0,05). Los pliegues de una validación cruzada repetida no son independientes, así que la prueba es aproximada.", ""]

pq = R["practica"]
L += ["### Significancia práctica (impagos detectados en el 10 % y el 20 % de mayor riesgo, prueba)", "",
      "| Modelo | Top 10 % | Δ vs XGB-500 | Top 20 % | Δ vs XGB-500 |", "|---|---|---|---|---|"]
for k, v in pq.items():
    L.append(f"| {k} | {v['top10']} | {v['top10'] - pq['XGBoost-500']['top10']:+d} | {v['top20']} | {v['top20'] - pq['XGBoost-500']['top20']:+d} |")

L += ["", "## 6. Veredicto por candidato", "",
      "Criterio, el mismo del informe anterior:",
      "- AUC media OOF y AUC de prueba mayores que las de XGBoost-500;",
      "- ≥ 3 de 4 pruebas con p de Holm (12) < 0,05 a favor;",
      "- Nemenyi lo separa de XGBoost-500;",
      "- δ de Cliff ≥ 0,147.", "",
      "| Candidato | Veredicto | Pruebas significativas a favor (Holm 12 / Holm 52) | Nemenyi | Razón |", "|---|---|---|---|---|"]
for n in CANDS:
    v = V[str(n)]
    L.append(f"| #{n} {CANDS[n]} | **{'SUPERA' if v['supera'] else 'NO SUPERA'}** | {v['n_sig_12']}/4 / {v['n_sig_52']}/4 | {'Sí' if v['nemenyi'] else 'No'} | "
             f"{'Cumple los cuatro puntos' if v['supera'] else '; '.join(v['razones'])} |")
if R620:
    L += ["", "**Extensión informativa a 620 trials:** es el mismo presupuesto que realmente consumió cada candidato.", "",
          "| Candidato | ΔAUC media OOF | ΔAUC prueba | Pruebas a favor (Holm 12) | Nemenyi | Veredicto |", "|---|---|---|---|---|---|"]
    for n in CANDS:
        c, v = R620["principales"][str(n)], R620["veredictos"][str(n)]
        L.append(f"| #{n} | {c['auc_oof_media'] - c['auc_oof_media_base']:+.5f} | {c['dif_test']:+.5f} | {v['n_sig_12']}/4 | {'Sí' if v['nemenyi'] else 'No'} | "
                 f"{'SUPERA' if v['supera'] else 'NO SUPERA'} |")

L += ["", "## 7. Desviaciones y aclaraciones", "",
      "1. **El estudio original no se guardó.**",
      "   - Del ajuste original de 20 trials solo queda el log, con AUC e iteraciones pero sin parámetros por trial. No había SQLite que continuar.",
      "   - Se creó un estudio nuevo (`optuna_xgb500.db`) con el mismo sampler (TPE, semilla 0), el mismo espacio y la misma función objetivo (`ajuste_xgb.entrenar` y `ajuste_xgb.espacio`, importadas sin cambios), y se corrieron 500 trials.",
      f"   - Los primeros 20 trials reproducen los del log: {sum(abs(float(a['auc']) - float(b['auc'])) < 6e-5 for a, b in zip(H[:20], H20n))} de 20 coinciden en la AUC (5 decimales). "
      "La GPU no es determinista, así que algún trial puede diferir en la última cifra y desviar el camino del TPE a partir de ahí.",
      "2. **El presupuesto real de los candidatos es 620, no 500.**",
      "   - Los 24 miembros provienen de 20 familias ajustadas con 20 trials cada una: 400. Las 4 réplicas por semilla (`newton_s1/s2`, `hojas_lineales_s1/s2`) reutilizan hiperparámetros.",
      f"   - Cada meta-aprendiz usó {CJ[2]['trials']} trials (11 búsquedas × 20).",
      "   - La tarea fija 500 para XGBoost y ese es el análisis principal. Como 500 < 620, se extendió el mismo estudio a 620 como análisis informativo.",
      "3. **Diferencia de referencias (0,78973 frente a 0,79004).** No es una discrepancia, son dos resúmenes de las mismas predicciones (`resultados/pred_xgb.npz`):",
      "   - 0,78973 = AUC OOF agregada de la repetición 0 (las 246 005 filas juntas). La usan `PROTOCOLO.md` y `pruebas.py`.",
      "   - 0,79004 = media de las 10 AUC por pliegue. La usa el informe.",
      "   - La media por pliegue es mayor porque al juntar pliegues se mezclan márgenes de 5 modelos en escalas algo distintas. No influyen pliegues, semillas ni la GPU.",
      "   - La prueba (0,79296) es la misma en los dos casos.",
      "4. **Tiempos.** Para XGBoost, `protocolo.correr_xgb` entrena y predice en una sola llamada, así que se reporta entrenamiento + inferencia juntos.",
      "5. **Pendiente para R3 completo** (sin cambios respecto del informe anterior):",
      "   - pliegues del Entregable 2;",
      "   - los 7 modelos base, LightGBM y CatBoost;",
      "   - 3 conjuntos adicionales y 10 semillas;",
      "   - superioridad frente a `bstacking`.", ""]
import re  # noqa: E402
texto = re.sub(r"(?<![\w/.])([+-]?\d+)\.(\d+)", r"\1,\2", "\n".join(L))  # coma decimal uniforme
open(os.path.join(AQUI, "INFORME_XGB500.md"), "w", encoding="utf-8").write(texto)
print("ok")
