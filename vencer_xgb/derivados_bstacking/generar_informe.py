"""Escribe INFORME_SIGNIFICANCIA_XGB.md (formato del PDF, sección 6.7) desde los resultados de documentar.py."""
import json
import os
import numpy as np
from arnes import AQUI, RES, RES_D

S = json.load(open(os.path.join(RES_D, "significancia.json"), encoding="utf-8"))
F = json.load(open(os.path.join(RES_D, "friedman_nemenyi.json"), encoding="utf-8"))
PR = json.load(open(os.path.join(RES_D, "significancia_practica.json"), encoding="utf-8"))
C = {n: json.load(open(os.path.join(RES_D, f"cand_{n}.json"), encoding="utf-8")) for n in range(1, 11)}
X = np.load(os.path.join(RES, "pred_xgb.npz"))
B = np.load(os.path.join(RES, "pred_bstacking.npz"))
c1 = C[1]["vs_xgb"]
b1 = C[1]["vs_bstacking"]


def f(x, d=5):
    return f"{x:.{d}f}".replace(".", ",")


def p(x):
    if x < 1e-4:
        return f"{x:.1e}".replace(".", ",")
    return f"{x:.4f}".replace(".", ",")


sup = [r for r in S["resumen"] if r["superior_con_global"]]
sup3 = [r for r in S["resumen"] if r["superior"]]
L = []
L += ["# Significancia frente a XGBoost de los derivados de `bstacking`", "",
      "Formato de la sección 6.7 del PDF del Entregable 3: tabla resumen, tabla de pruebas, diagrama de diferencia crítica, "
      "número total de comparaciones, significancia práctica y discusión honesta. Los resultados se generan con "
      "`documentar.py` y `generar_informe.py`, a partir de `resultados/cand_<n>.json`.", "",
      "## 1. Respuesta directa", "",
      f"**Sí: {len(sup)} de los 10 candidatos superan a XGBoost con significancia estadística en el protocolo usado:** "
      + ", ".join(f"#{r['candidato']} ({r['nombre']})" for r in sup) + ".", "",
      "Cada uno de ellos cumple a la vez los puntos 1 a 3 de la definición operativa de la sección 6.4:", "",
      "1. **Mejor métrica:** su AUC media del bucle externo (10 pliegues) y su AUC en prueba son mayores que las de XGBoost.",
      "2. **Al menos tres pruebas significativas:** de las 4 pruebas pareadas, ≥ 3 rechazan H0 con p ajustado por Holm < 0,05. "
      "El ajuste se hace sobre la **familia completa de 40 comparaciones confirmatorias** (10 candidatos × 4 pruebas). "
      "Además, el procedimiento **global** de Friedman–Nemenyi lo separa de XGBoost, como exige el Cuadro 3.",
      "3. **Efecto no despreciable:** δ de Cliff ≥ 0,147 (todos tienen 0,28–0,30, un efecto pequeño) y d de Cohen pareado ≥ 0,2 (todos ≈ 2).", "",
      f"Los otros {10 - len(sup)} candidatos ("
      + ", ".join(f"#{r['candidato']}" for r in S["resumen"] if not r["superior_con_global"])
      + ") también superan a XGBoost en las pruebas pareadas: "
      + ("todos" if len(sup3) == 10 else f"{len(sup3)}") + " tienen ≥ 3 pruebas significativas con Holm. "
      f"Pero su diferencia de rango medio con XGBoost no alcanza la diferencia crítica de Nemenyi (CD = {f(F['CD'], 2)}).", "",
      "> **Advertencias que limitan el alcance de este «sí».** Se desarrollan en la sección 8.",
      "> - El punto 4 de la sección 6.4 (consistencia en ≥ 3 conjuntos adicionales) **no se ha evaluado**.",
      "> - No se usaron los pliegues de la validación anidada del Entregable 2.",
      "> - No se comparó contra los 7 modelos base ni contra LightGBM o CatBoost.",
      "> - **El presupuesto de ajuste no es equitativo:** la biblioteca de 24 miembros consumió unos 480 trials frente a 20 de XGBoost.",
      "> - **Ningún candidato supera a `bstacking`** (ablación): la ventaja frente a XGBoost viene de la biblioteca, no de la regla de combinación nueva.",
      "> - Por eso **R3 no queda demostrado en el sentido completo del PDF**. Lo demostrado es la superioridad frente a XGBoost dentro de este protocolo.", ""]

L += ["## 2. Protocolo", "",
      "| Elemento | Valor |", "|---|---|",
      "| Pre-registro | `PROMPT_derivados_bstacking.md` (reglas fijadas antes de ejecutar) y `vencer_xgb/PROTOCOLO.md`. Sin *tag* de Git (pendiente). Desviación declarada: `DESVIACIONES.md` (fase 2 sin parada) |",
      "| Hipótesis confirmatoria | H1: el candidato tiene mayor AUC que XGBoost. La comparación frente a `bstacking` es una ablación (informativa) |",
      "| Métrica principal | AUC-ROC (secundarias: δ de Cliff, d de Cohen, impagos capturados en el 10 % / 20 % de mayor riesgo) |",
      "| Datos | Home Credit (`application_train` + tablas auxiliares), 307 507 filas, 787 variables, 8,07 % de impagos |",
      "| Particiones | Prueba del 20 % estratificada (semilla 2026). Validación cruzada estratificada 5×2 sobre el 80 % (semillas 0 y 1): 10 pliegues externos idénticos para todos los modelos |",
      "| Meta-aprendiz | Sobre los márgenes fuera de pliegue (OOF) de 24 modelos propios. Pesos del pliegue k ajustados solo con el OOF fuera de k; pesos de prueba con todo el OOF de la repetición 0 |",
      "| Ajuste de hiperparámetros | Optuna TPE, 20 trials, semilla 0, validación interna 80/20 dentro del entrenamiento de cada pliegue (11 búsquedas = 220 trials por candidato). XGBoost: 20 trials en la partición de diseño |",
      "| Pruebas | DeLong OOF, DeLong en prueba, t de Nadeau–Bengio, Wilcoxon pareado; Friedman con Iman–Davenport y Nemenyi. α = 0,05. Holm sobre las 40 comparaciones confirmatorias |",
      "| Hardware | RTX 3050 Laptop de 4 GB (CuPy), Windows 11. Núcleo propio en NumPy/CuPy, sin librerías de ensambles |", ""]

L += ["## 3. Tabla resumen", "",
      "Media ± desviación de la AUC sobre los 10 pliegues externos; IC BCa al 95 % de ΔAUC en prueba (candidato − XGBoost, 2000 réplicas, "
      "aceleración por jackknife exacto). Tiempos en segundos: entrenamiento e inferencia, sumados en los 11 ajustes; búsqueda = Optuna.", "",
      "| Modelo | AUC (media ± desv.) | AUC prueba | ΔAUC prueba vs XGB [IC BCa 95 %] | Pliegues ganados | Entrenamiento (s) | Inferencia (s) | Búsqueda (s) / trials |",
      "|---|---|---|---|---|---|---|---|",
      f"| XGBoost (referencia) | {f(c1['auc_oof_media_base'])} ± {f(c1['auc_oof_desv_base'])} | {f(c1['auc_test_base'])} | – | – | n/d | n/d | 20 trials |",
      f"| `bstacking` (ablación) | {f(b1['auc_oof_media_base'])} ± {f(b1['auc_oof_desv_base'])} | {f(b1['auc_test_base'])} | – | – | n/d | n/d | 24 × 20 trials (miembros) |"]
for r in S["resumen"]:
    L.append(f"| #{r['candidato']} {r['nombre']} | {f(r['auc_media'])} ± {f(r['auc_desv'])} | {f(r['auc_test'])} | "
             f"{'+' if r['dif_test'] > 0 else ''}{f(r['dif_test'])} [{f(r['bca_lo'])}; {f(r['bca_hi'])}] | {r['pliegues_ganados']}/10 | "
             f"{f(r['t_entrenamiento_s'], 1)} | {f(r['t_inferencia_s'], 2)} | {r['t_ajuste_hp_s']:.0f} / {r['trials']} |")
L += ["", "Ningún IC BCa contiene el 0: todas las mejoras en prueba frente a XGBoost son positivas al 95 %.", ""]

L += ["## 4. Tabla de pruebas de hipótesis (frente a XGBoost)", "",
      "**Supuestos verificados por tipo de prueba**", "",
      "- **S1, DeLong OOF.**",
      "  - Normalidad asintótica de la AUC (n = 246 005, 19 860 positivos) y pareo estricto por fila.",
      "  - Limitación: el OOF concatena predicciones de 5 modelos distintos (uno por pliegue).",
      "- **S2, DeLong en prueba.**",
      "  - Normalidad asintótica (n = 61 502) y filas independientes y pareadas.",
      "  - El conjunto de prueba no intervino en ningún ajuste.",
      "- **S3, Nadeau–Bengio.**",
      "  - Normalidad de ΔAUC por pliegue: Shapiro–Wilk por candidato, en la tabla.",
      "  - La varianza se corrige por la dependencia entre pliegues (ratio prueba/entrenamiento = 0,25).",
      "- **S4, Wilcoxon.**",
      "  - Simetría aproximada de ΔAUC y 10 pares sin empates en cero.",
      "  - No corrige la dependencia entre pliegues; por eso se acompaña de S3.", "",
      "Tamaño del efecto: δ de Cliff sobre las 10 AUC por pliegue (candidato frente a XGBoost) y d de Cohen pareado. p ajustado = Holm sobre las 40 comparaciones.", "",
      "| Cand. | Prueba | H0 | Supuestos | Estadístico | p crudo | p Holm (40) | δ Cliff / d Cohen | Conclusión |",
      "|---|---|---|---|---|---|---|---|---|"]
cod = {"DeLong (OOF, rep. 0)": "S1", "DeLong (prueba 20 %)": "S2", "t corregida de Nadeau–Bengio (10 pliegues)": "S3", "Wilcoxon pareado (10 pliegues)": "S4"}
for r in S["pruebas"]:
    s = cod[r["prueba"]]
    if s == "S3":
        s += "; " + r["supuestos"].split(";")[0].replace("Normalidad de ΔAUC por pliegue: ", "")
    est = ("z = " if "DeLong" in r["prueba"] else "t = " if "Nadeau" in r["prueba"] else "W = ") + f(r["estadistico"], 3 if "Wilcoxon" not in r["prueba"] else 0)
    L.append(f"| #{r['candidato']} | {r['prueba']} | {r['h0']} | {s} | {est} | {p(r['p_crudo'])} | {p(r['p_holm_global_40'])} | "
             f"{f(r['cliff'], 2)} / {f(r['cohen_d'], 2)} | {'**Rechaza H0**' if r['conclusion'].startswith('Rechaza') else 'No rechaza H0'} |")
L += ["", "Pruebas significativas por candidato (Holm sobre 40): " + ", ".join(f"#{r['candidato']}: {r['pruebas_sig_holm_global']}/4" for r in S["resumen"]) + ".",
      "Al pasar de Holm sobre 4 a Holm sobre 40, la t de Nadeau–Bengio de #6 y #9 deja de ser significativa (p de Holm = 0,0645).", ""]

rm = F["rango_medio"]
L += ["## 5. Prueba global: Friedman (Iman–Davenport) y Nemenyi", "",
      f"- **Bloques y modelos:** 10 bloques (pliegues externos) y k = {F['k']} modelos (XGBoost, `bstacking` y los 10 candidatos). Rango 1 = mejor AUC.",
      f"- **Friedman:** χ² = {f(F['chi2'], 2)}, p = {p(F['p_chi2'])}.",
      f"- **Iman–Davenport:** F_F = {f(F['F_iman_davenport'], 2)} con ({F['k'] - 1}, {(F['k'] - 1) * (F['N_bloques'] - 1)}) gl, p = {p(F['p_iman_davenport'])}. "
      "**Se rechaza que todos los modelos sean equivalentes.**",
      f"- **Nemenyi:** q₀,₀₅ = {f(F['q_alpha'], 3)}, CD = {f(F['CD'], 2)}.", "",
      "| Modelo | Rango medio | Diferencia de rango con XGBoost | ¿> CD? |", "|---|---|---|---|"]
for m in sorted(rm, key=rm.get):
    L.append(f"| {m} | {f(rm[m], 2)} | {f(F['diferencia_rango_vs_xgb'][m], 2)} | {'Sí' if F['significativo_nemenyi_vs_xgb'][m] else 'No'} |")
L += ["", "![Diagrama de diferencia crítica](figuras/diagrama_cd.png)", "",
      "*Figura 1.* Diagrama de diferencia crítica de Nemenyi (α = 0,05). La barra superior mide CD.",
      "- XGBoost queda último en los 10 pliegues (rango 12).",
      "- `bstacking`, #2, #5, #7, #8 y #10 se separan de él por más de CD.",
      "- Ningún candidato se separa de `bstacking`: el diagrama no distingue los derivados entre sí ni de `bstacking`.",
      "- Limitación: los 10 bloques provienen de una validación cruzada repetida y no son independientes, de modo que Friedman–Nemenyi es aproximado y algo liberal.", ""]

L += ["## 6. Número total de comparaciones", "",
      "| Familia | Comparaciones | Corrección | Papel |", "|---|---|---|---|",
      "| Candidato frente a XGBoost | 10 × 4 = 40 | Holm (40) | Confirmatoria |",
      "| Candidato frente a `bstacking` (ablación) | 10 × 4 = 40 | Holm (4 por candidato) | Informativa |",
      "| Friedman / Iman–Davenport | 1 | – | Global |",
      f"| Nemenyi por pares | {F['k'] * (F['k'] - 1) // 2} | Incluida en CD | Global |",
      "| Búsquedas previas del proyecto (`sl`, `sl2`, `sl3`, `bstacking` y los 30 algoritmos individuales) | Ver `vencer_xgb/PROTOCOLO.md` | – | Antecedente |", ""]

tot = PR["_total_impagos_prueba"]
gan = [PR[f"#{n}"]["top10"] - PR["XGBoost"]["top10"] for n in range(1, 11)]
gmin, gmax = min(gan), max(gan)
dmin = min(r["dif_test"] for r in S["resumen"])
dmax = max(r["dif_test"] for r in S["resumen"])
L += ["## 7. Significancia práctica", "",
      f"En el conjunto de prueba ({PR['_n_prueba']} solicitudes, {tot} impagos) se cuentan los impagos que cada modelo ubica en el 10 % y el 20 % de mayor riesgo. "
      "Es una política del tipo «rechazar o revisar el tramo más riesgoso».", "",
      "| Modelo | Impagos en el top 10 % | Δ vs XGB | Impagos en el top 20 % | Δ vs XGB |", "|---|---|---|---|---|"]
for k in [k for k in PR if not k.startswith("_")]:
    L.append(f"| {k} | {PR[k]['top10']} | {PR[k]['top10'] - PR['XGBoost']['top10']:+d} | {PR[k]['top20']} | {PR[k]['top20'] - PR['XGBoost']['top20']:+d} |")
L += ["",
      f"- **Mejora práctica:** la ΔAUC de +{f(dmin, 4)} a +{f(dmax, 4)} se traduce en **{gmin} a {gmax} impagos más** detectados en el 10 % más riesgoso "
      f"(sobre {PR['XGBoost']['top10']} que detecta XGBoost), es decir, entre +{f(100 * gmin / PR['XGBoost']['top10'], 1)} % y "
      f"+{f(100 * gmax / PR['XGBoost']['top10'], 1)} % relativo, o de +{f(100 * gmin / tot, 2)} a +{f(100 * gmax / tot, 2)} puntos porcentuales "
      f"de los {tot} impagos.",
      "- **Lectura:** es una mejora real y estable (10 de 10 pliegues, IC BCa lejos de 0), pero **pequeña** en términos de negocio.",
      "- **Frente a `bstacking`:** las diferencias de los derivados son de magnitud similar o menor y no son significativas.", ""]

L += ["## 8. Discusión honesta y limitaciones", "",
      "1. **Qué está demostrado.** Con los mismos pliegues, la misma prueba y las mismas semillas, los meta-aprendices sobre la biblioteca de 24 modelos propios superan a XGBoost con significancia.",
      "   - Cumplen ≥ 3 pruebas con Holm sobre 40, IC BCa > 0 y δ de Cliff ≈ 0,28.",
      "   - Cinco de ellos superan además el procedimiento global de Nemenyi.",
      "2. **Qué no está demostrado.** El aporte de la regla de combinación nueva:",
      "   - Ningún candidato supera a `bstacking` (stacking lineal-logístico) con significancia, y varios son significativamente peores en OOF (#1, #3, #6, #7, #9).",
      "   - El Cuadro 1 del PDF exige contrastar la regla contra el stacking lineal y demostrar su aporte con una ablación. Ese contraste es **negativo**.",
      "   - Por lo tanto, la superioridad frente a XGBoost **no puede atribuirse al mecanismo propuesto**.",
      "3. **Equidad del presupuesto (sección 6.2): problema serio.**",
      "   - Los 24 miembros recibieron 20 trials cada uno y cada meta-aprendiz 220 más, frente a 20 de XGBoost.",
      "   - El PDF lo considera **falta grave** si no se iguala.",
      "   - Antes de cualquier afirmación confirmatoria hay que repetir la comparación con presupuesto equivalente: más trials para XGBoost, o una biblioteca limitada.",
      "4. **Protocolo distinto al del Entregable 2.** Se usó una validación cruzada 5×2 más una prueba del 20 %, no la validación anidada con los pliegues y la semilla del Entregable 2 (secciones 5.3 y 6.5).",
      "5. **Benchmarks incompletos.** No se comparó contra la mejor combinación de cada uno de los 7 modelos base, ni contra ≥ 2 métodos del estado del arte (por ejemplo, LightGBM y CatBoost).",
      "6. **Faltan conjuntos adicionales y semillas.** No hay ≥ 3 conjuntos adicionales (punto 4 de la sección 6.4) ni 10 semillas independientes (sección 6.2).",
      "7. **Supuestos.**",
      "   - Friedman–Nemenyi, Wilcoxon y DeLong-OOF tratan como independientes unidades que no lo son del todo: pliegues de una validación cruzada repetida y OOF concatenado.",
      "   - Nadeau–Bengio corrige esa dependencia y es la prueba más conservadora; es justamente la que pierde significancia en #6 y #9 al corregir por 40 comparaciones.",
      "   - Shapiro–Wilk no rechaza la normalidad de ΔAUC en ningún candidato.",
      "",
      "**Veredicto (frente a XGBoost, dentro de este protocolo):**",
      "- **Superan con significancia y efecto no despreciable:** " + ", ".join(f"#{r['candidato']}" for r in sup) + ". Cumplen ≥ 3 pruebas con Holm sobre 40, la prueba global de Nemenyi y δ de Cliff ≥ 0,147.",
      "- **Superan en las pruebas pareadas, pero no en Nemenyi:** " + ", ".join(f"#{r['candidato']}" for r in S["resumen"] if not r["superior_con_global"]) + ".",
      "- **Condición R3 completa del PDF:** **no demostrada** (puntos 3 a 6 de esta sección).", ""]

open(os.path.join(AQUI, "INFORME_SIGNIFICANCIA_XGB.md"), "w", encoding="utf-8").write("\n".join(L))
print("ok", len(L))
