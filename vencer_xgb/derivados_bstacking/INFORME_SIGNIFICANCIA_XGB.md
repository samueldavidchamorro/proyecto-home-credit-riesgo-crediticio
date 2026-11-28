# Significancia frente a XGBoost de los derivados de `bstacking`

Formato de la sección 6.7 del PDF del Entregable 3: tabla resumen, tabla de pruebas, diagrama de diferencia crítica, número total de comparaciones, significancia práctica y discusión honesta. Los resultados se generan con `documentar.py` y `generar_informe.py`, a partir de `resultados/cand_<n>.json`.

## 1. Respuesta directa

**Sí: 5 de los 10 candidatos superan a XGBoost con significancia estadística en el protocolo usado:** #2 (Stacking ponderado por desacuerdo), #5 (Stacking que maximiza la AUC (pares)), #7 (Boosting en el espacio de modelos), #8 (Mezcla de expertos lineal con encogimiento), #10 (Stacking local por núcleo con anclas).

Cada uno de ellos cumple a la vez los puntos 1 a 3 de la definición operativa de la sección 6.4:

1. **Mejor métrica:** su AUC media del bucle externo (10 pliegues) y su AUC en prueba son mayores que las de XGBoost.
2. **Al menos tres pruebas significativas:** de las 4 pruebas pareadas, ≥ 3 rechazan H0 con p ajustado por Holm < 0,05. El ajuste se hace sobre la **familia completa de 40 comparaciones confirmatorias** (10 candidatos × 4 pruebas). Además, el procedimiento **global** de Friedman–Nemenyi lo separa de XGBoost, como exige el Cuadro 3.
3. **Efecto no despreciable:** δ de Cliff ≥ 0,147 (todos tienen 0,28–0,30, un efecto pequeño) y d de Cohen pareado ≥ 0,2 (todos ≈ 2).

Los otros 5 candidatos (#1, #3, #4, #6, #9) también superan a XGBoost en las pruebas pareadas: todos tienen ≥ 3 pruebas significativas con Holm. Pero su diferencia de rango medio con XGBoost no alcanza la diferencia crítica de Nemenyi (CD = 5,27).

> **Advertencias que limitan el alcance de este «sí».** Se desarrollan en la sección 8.
> - El punto 4 de la sección 6.4 (consistencia en ≥ 3 conjuntos adicionales) **no se ha evaluado**.
> - No se usaron los pliegues de la validación anidada del Entregable 2.
> - No se comparó contra los 7 modelos base ni contra LightGBM o CatBoost.
> - **El presupuesto de ajuste no es equitativo:** la biblioteca de 24 miembros consumió unos 480 trials frente a 20 de XGBoost.
> - **Ningún candidato supera a `bstacking`** (ablación): la ventaja frente a XGBoost viene de la biblioteca, no de la regla de combinación nueva.
> - Por eso **R3 no queda demostrado en el sentido completo del PDF**. Lo demostrado es la superioridad frente a XGBoost dentro de este protocolo.

## 2. Protocolo

| Elemento | Valor |
|---|---|
| Pre-registro | `PROMPT_derivados_bstacking.md` (reglas fijadas antes de ejecutar) y `vencer_xgb/PROTOCOLO.md`. Sin *tag* de Git (pendiente). Desviación declarada: `DESVIACIONES.md` (fase 2 sin parada) |
| Hipótesis confirmatoria | H1: el candidato tiene mayor AUC que XGBoost. La comparación frente a `bstacking` es una ablación (informativa) |
| Métrica principal | AUC-ROC (secundarias: δ de Cliff, d de Cohen, impagos capturados en el 10 % / 20 % de mayor riesgo) |
| Datos | Home Credit (`application_train` + tablas auxiliares), 307 507 filas, 787 variables, 8,07 % de impagos |
| Particiones | Prueba del 20 % estratificada (semilla 2026). Validación cruzada estratificada 5×2 sobre el 80 % (semillas 0 y 1): 10 pliegues externos idénticos para todos los modelos |
| Meta-aprendiz | Sobre los márgenes fuera de pliegue (OOF) de 24 modelos propios. Pesos del pliegue k ajustados solo con el OOF fuera de k; pesos de prueba con todo el OOF de la repetición 0 |
| Ajuste de hiperparámetros | Optuna TPE, 20 trials, semilla 0, validación interna 80/20 dentro del entrenamiento de cada pliegue (11 búsquedas = 220 trials por candidato). XGBoost: 20 trials en la partición de diseño |
| Pruebas | DeLong OOF, DeLong en prueba, t de Nadeau–Bengio, Wilcoxon pareado; Friedman con Iman–Davenport y Nemenyi. α = 0,05. Holm sobre las 40 comparaciones confirmatorias |
| Hardware | RTX 3050 Laptop de 4 GB (CuPy), Windows 11. Núcleo propio en NumPy/CuPy, sin librerías de ensambles |

## 3. Tabla resumen

Media ± desviación de la AUC sobre los 10 pliegues externos; IC BCa al 95 % de ΔAUC en prueba (candidato − XGBoost, 2000 réplicas, aceleración por jackknife exacto). Tiempos en segundos: entrenamiento e inferencia, sumados en los 11 ajustes; búsqueda = Optuna.

| Modelo | AUC (media ± desv.) | AUC prueba | ΔAUC prueba vs XGB [IC BCa 95 %] | Pliegues ganados | Entrenamiento (s) | Inferencia (s) | Búsqueda (s) / trials |
|---|---|---|---|---|---|---|---|
| XGBoost (referencia) | 0,79004 ± 0,00398 | 0,79296 | – | – | n/d | n/d | 20 trials |
| `bstacking` (ablación) | 0,79161 ± 0,00421 | 0,79455 | – | – | n/d | n/d | 24 × 20 trials (miembros) |
| #1 Stacking por regiones con encogimiento jerárquico | 0,79143 ± 0,00417 | 0,79449 | +0,00153 [0,00083; 0,00226] | 10/10 | 5,9 | 0,32 | 108 / 220 |
| #2 Stacking ponderado por desacuerdo | 0,79164 ± 0,00432 | 0,79459 | +0,00162 [0,00089; 0,00239] | 10/10 | 4,5 | 0,24 | 83 / 220 |
| #3 Stacking con segmentos de negocio fijos | 0,79147 ± 0,00407 | 0,79451 | +0,00155 [0,00084; 0,00234] | 10/10 | 6,7 | 0,17 | 122 / 220 |
| #4 Regiones + desacuerdo (#1 + #2) | 0,79145 ± 0,00438 | 0,79479 | +0,00182 [0,00104; 0,00270] | 10/10 | 11,2 | 0,40 | 196 / 220 |
| #5 Stacking que maximiza la AUC (pares) | 0,79158 ± 0,00423 | 0,79469 | +0,00173 [0,00098; 0,00249] | 10/10 | 3,2 | 0,14 | 62 / 220 |
| #6 Regiones con objetivo por pares (#1 + #5) | 0,79137 ± 0,00421 | 0,79476 | +0,00180 [0,00105; 0,00262] | 10/10 | 10,9 | 0,30 | 209 / 220 |
| #7 Boosting en el espacio de modelos | 0,79144 ± 0,00413 | 0,79438 | +0,00142 [0,00076; 0,00209] | 10/10 | 59,5 | 0,13 | 967 / 220 |
| #8 Mezcla de expertos lineal con encogimiento | 0,79158 ± 0,00421 | 0,79469 | +0,00173 [0,00096; 0,00256] | 10/10 | 69,2 | 0,29 | 970 / 220 |
| #9 Árbol de modelo logístico sobre márgenes | 0,79124 ± 0,00426 | 0,79453 | +0,00157 [0,00088; 0,00231] | 10/10 | 5,1 | 0,33 | 101 / 220 |
| #10 Stacking local por núcleo con anclas | 0,79164 ± 0,00426 | 0,79462 | +0,00166 [0,00094; 0,00238] | 10/10 | 20,4 | 0,36 | 369 / 220 |

Ningún IC BCa contiene el 0: todas las mejoras en prueba frente a XGBoost son positivas al 95 %.

## 4. Tabla de pruebas de hipótesis (frente a XGBoost)

**Supuestos verificados por tipo de prueba**

- **S1, DeLong OOF.**
  - Normalidad asintótica de la AUC (n = 246 005, 19 860 positivos) y pareo estricto por fila.
  - Limitación: el OOF concatena predicciones de 5 modelos distintos (uno por pliegue).
- **S2, DeLong en prueba.**
  - Normalidad asintótica (n = 61 502) y filas independientes y pareadas.
  - El conjunto de prueba no intervino en ningún ajuste.
- **S3, Nadeau–Bengio.**
  - Normalidad de ΔAUC por pliegue: Shapiro–Wilk por candidato, en la tabla.
  - La varianza se corrige por la dependencia entre pliegues (ratio prueba/entrenamiento = 0,25).
- **S4, Wilcoxon.**
  - Simetría aproximada de ΔAUC y 10 pares sin empates en cero.
  - No corrige la dependencia entre pliegues; por eso se acompaña de S3.

Tamaño del efecto: δ de Cliff sobre las 10 AUC por pliegue (candidato frente a XGBoost) y d de Cohen pareado. p ajustado = Holm sobre las 40 comparaciones.

| Cand. | Prueba | H0 | Supuestos | Estadístico | p crudo | p Holm (40) | δ Cliff / d Cohen | Conclusión |
|---|---|---|---|---|---|---|---|---|
| #1 | DeLong (OOF, rep. 0) | AUC_cand = AUC_XGB sobre las mismas filas OOF | S1 | z = 5,549 | 2,9e-08 | 1,0e-06 | 0,28 / 2,00 | **Rechaza H0** |
| #1 | DeLong (prueba 20 %) | AUC_cand = AUC_XGB sobre el mismo conjunto de prueba | S2 | z = 4,233 | 2,3e-05 | 0,0006 | 0,28 / 2,00 | **Rechaza H0** |
| #1 | t corregida de Nadeau–Bengio (10 pliegues) | E[ΔAUC por pliegue] = 0 (varianza corregida, ratio prueba/entreno = 0,25) | S3; Shapiro–Wilk W = 0.893, p = 0.185 (no se rechaza) | t = 3,387 | 0,0080 | 0,0469 | 0,28 / 2,00 | **Rechaza H0** |
| #1 | Wilcoxon pareado (10 pliegues) | La distribución de ΔAUC por pliegue es simétrica alrededor de 0 | S4 | W = 0 | 0,0020 | 0,0391 | 0,28 / 2,00 | **Rechaza H0** |
| #2 | DeLong (OOF, rep. 0) | AUC_cand = AUC_XGB sobre las mismas filas OOF | S1 | z = 6,150 | 7,8e-10 | 2,9e-08 | 0,30 / 2,08 | **Rechaza H0** |
| #2 | DeLong (prueba 20 %) | AUC_cand = AUC_XGB sobre el mismo conjunto de prueba | S2 | z = 4,228 | 2,4e-05 | 0,0006 | 0,30 / 2,08 | **Rechaza H0** |
| #2 | t corregida de Nadeau–Bengio (10 pliegues) | E[ΔAUC por pliegue] = 0 (varianza corregida, ratio prueba/entreno = 0,25) | S3; Shapiro–Wilk W = 0.950, p = 0.672 (no se rechaza) | t = 3,514 | 0,0066 | 0,0469 | 0,30 / 2,08 | **Rechaza H0** |
| #2 | Wilcoxon pareado (10 pliegues) | La distribución de ΔAUC por pliegue es simétrica alrededor de 0 | S4 | W = 0 | 0,0020 | 0,0391 | 0,30 / 2,08 | **Rechaza H0** |
| #3 | DeLong (OOF, rep. 0) | AUC_cand = AUC_XGB sobre las mismas filas OOF | S1 | z = 5,503 | 3,7e-08 | 1,3e-06 | 0,30 / 2,18 | **Rechaza H0** |
| #3 | DeLong (prueba 20 %) | AUC_cand = AUC_XGB sobre el mismo conjunto de prueba | S2 | z = 3,981 | 6,9e-05 | 0,0014 | 0,30 / 2,18 | **Rechaza H0** |
| #3 | t corregida de Nadeau–Bengio (10 pliegues) | E[ΔAUC por pliegue] = 0 (varianza corregida, ratio prueba/entreno = 0,25) | S3; Shapiro–Wilk W = 0.942, p = 0.578 (no se rechaza) | t = 3,691 | 0,0050 | 0,0449 | 0,30 / 2,18 | **Rechaza H0** |
| #3 | Wilcoxon pareado (10 pliegues) | La distribución de ΔAUC por pliegue es simétrica alrededor de 0 | S4 | W = 0 | 0,0020 | 0,0391 | 0,30 / 2,18 | **Rechaza H0** |
| #4 | DeLong (OOF, rep. 0) | AUC_cand = AUC_XGB sobre las mismas filas OOF | S1 | z = 5,397 | 6,8e-08 | 2,3e-06 | 0,26 / 1,92 | **Rechaza H0** |
| #4 | DeLong (prueba 20 %) | AUC_cand = AUC_XGB sobre el mismo conjunto de prueba | S2 | z = 4,375 | 1,2e-05 | 0,0003 | 0,26 / 1,92 | **Rechaza H0** |
| #4 | t corregida de Nadeau–Bengio (10 pliegues) | E[ΔAUC por pliegue] = 0 (varianza corregida, ratio prueba/entreno = 0,25) | S3; Shapiro–Wilk W = 0.911, p = 0.291 (no se rechaza) | t = 3,246 | 0,0101 | 0,0469 | 0,26 / 1,92 | **Rechaza H0** |
| #4 | Wilcoxon pareado (10 pliegues) | La distribución de ΔAUC por pliegue es simétrica alrededor de 0 | S4 | W = 0 | 0,0020 | 0,0391 | 0,26 / 1,92 | **Rechaza H0** |
| #5 | DeLong (OOF, rep. 0) | AUC_cand = AUC_XGB sobre las mismas filas OOF | S1 | z = 5,975 | 2,3e-09 | 8,5e-08 | 0,28 / 2,12 | **Rechaza H0** |
| #5 | DeLong (prueba 20 %) | AUC_cand = AUC_XGB sobre el mismo conjunto de prueba | S2 | z = 4,533 | 5,8e-06 | 0,0002 | 0,28 / 2,12 | **Rechaza H0** |
| #5 | t corregida de Nadeau–Bengio (10 pliegues) | E[ΔAUC por pliegue] = 0 (varianza corregida, ratio prueba/entreno = 0,25) | S3; Shapiro–Wilk W = 0.923, p = 0.387 (no se rechaza) | t = 3,587 | 0,0059 | 0,0469 | 0,28 / 2,12 | **Rechaza H0** |
| #5 | Wilcoxon pareado (10 pliegues) | La distribución de ΔAUC por pliegue es simétrica alrededor de 0 | S4 | W = 0 | 0,0020 | 0,0391 | 0,28 / 2,12 | **Rechaza H0** |
| #6 | DeLong (OOF, rep. 0) | AUC_cand = AUC_XGB sobre las mismas filas OOF | S1 | z = 4,471 | 7,8e-06 | 0,0002 | 0,22 / 1,50 | **Rechaza H0** |
| #6 | DeLong (prueba 20 %) | AUC_cand = AUC_XGB sobre el mismo conjunto de prueba | S2 | z = 4,461 | 8,1e-06 | 0,0002 | 0,22 / 1,50 | **Rechaza H0** |
| #6 | t corregida de Nadeau–Bengio (10 pliegues) | E[ΔAUC por pliegue] = 0 (varianza corregida, ratio prueba/entreno = 0,25) | S3; Shapiro–Wilk W = 0.947, p = 0.633 (no se rechaza) | t = 2,529 | 0,0323 | 0,0645 | 0,22 / 1,50 | No rechaza H0 |
| #6 | Wilcoxon pareado (10 pliegues) | La distribución de ΔAUC por pliegue es simétrica alrededor de 0 | S4 | W = 0 | 0,0020 | 0,0391 | 0,22 / 1,50 | **Rechaza H0** |
| #7 | DeLong (OOF, rep. 0) | AUC_cand = AUC_XGB sobre las mismas filas OOF | S1 | z = 4,826 | 1,4e-06 | 4,6e-05 | 0,28 / 1,75 | **Rechaza H0** |
| #7 | DeLong (prueba 20 %) | AUC_cand = AUC_XGB sobre el mismo conjunto de prueba | S2 | z = 4,115 | 3,9e-05 | 0,0009 | 0,28 / 1,75 | **Rechaza H0** |
| #7 | t corregida de Nadeau–Bengio (10 pliegues) | E[ΔAUC por pliegue] = 0 (varianza corregida, ratio prueba/entreno = 0,25) | S3; Shapiro–Wilk W = 0.923, p = 0.381 (no se rechaza) | t = 2,951 | 0,0162 | 0,0486 | 0,28 / 1,75 | **Rechaza H0** |
| #7 | Wilcoxon pareado (10 pliegues) | La distribución de ΔAUC por pliegue es simétrica alrededor de 0 | S4 | W = 0 | 0,0020 | 0,0391 | 0,28 / 1,75 | **Rechaza H0** |
| #8 | DeLong (OOF, rep. 0) | AUC_cand = AUC_XGB sobre las mismas filas OOF | S1 | z = 6,384 | 1,7e-10 | 6,9e-09 | 0,28 / 2,24 | **Rechaza H0** |
| #8 | DeLong (prueba 20 %) | AUC_cand = AUC_XGB sobre el mismo conjunto de prueba | S2 | z = 4,213 | 2,5e-05 | 0,0006 | 0,28 / 2,24 | **Rechaza H0** |
| #8 | t corregida de Nadeau–Bengio (10 pliegues) | E[ΔAUC por pliegue] = 0 (varianza corregida, ratio prueba/entreno = 0,25) | S3; Shapiro–Wilk W = 0.966, p = 0.847 (no se rechaza) | t = 3,782 | 0,0043 | 0,0433 | 0,28 / 2,24 | **Rechaza H0** |
| #8 | Wilcoxon pareado (10 pliegues) | La distribución de ΔAUC por pliegue es simétrica alrededor de 0 | S4 | W = 0 | 0,0020 | 0,0391 | 0,28 / 2,24 | **Rechaza H0** |
| #9 | DeLong (OOF, rep. 0) | AUC_cand = AUC_XGB sobre las mismas filas OOF | S1 | z = 4,192 | 2,8e-05 | 0,0006 | 0,22 / 1,41 | **Rechaza H0** |
| #9 | DeLong (prueba 20 %) | AUC_cand = AUC_XGB sobre el mismo conjunto de prueba | S2 | z = 4,282 | 1,9e-05 | 0,0005 | 0,22 / 1,41 | **Rechaza H0** |
| #9 | t corregida de Nadeau–Bengio (10 pliegues) | E[ΔAUC por pliegue] = 0 (varianza corregida, ratio prueba/entreno = 0,25) | S3; Shapiro–Wilk W = 0.941, p = 0.565 (no se rechaza) | t = 2,387 | 0,0408 | 0,0645 | 0,22 / 1,41 | No rechaza H0 |
| #9 | Wilcoxon pareado (10 pliegues) | La distribución de ΔAUC por pliegue es simétrica alrededor de 0 | S4 | W = 0 | 0,0020 | 0,0391 | 0,22 / 1,41 | **Rechaza H0** |
| #10 | DeLong (OOF, rep. 0) | AUC_cand = AUC_XGB sobre las mismas filas OOF | S1 | z = 6,283 | 3,3e-10 | 1,3e-08 | 0,28 / 2,04 | **Rechaza H0** |
| #10 | DeLong (prueba 20 %) | AUC_cand = AUC_XGB sobre el mismo conjunto de prueba | S2 | z = 4,459 | 8,2e-06 | 0,0002 | 0,28 / 2,04 | **Rechaza H0** |
| #10 | t corregida de Nadeau–Bengio (10 pliegues) | E[ΔAUC por pliegue] = 0 (varianza corregida, ratio prueba/entreno = 0,25) | S3; Shapiro–Wilk W = 0.943, p = 0.592 (no se rechaza) | t = 3,444 | 0,0073 | 0,0469 | 0,28 / 2,04 | **Rechaza H0** |
| #10 | Wilcoxon pareado (10 pliegues) | La distribución de ΔAUC por pliegue es simétrica alrededor de 0 | S4 | W = 0 | 0,0020 | 0,0391 | 0,28 / 2,04 | **Rechaza H0** |

Pruebas significativas por candidato (Holm sobre 40): #1: 4/4, #2: 4/4, #3: 4/4, #4: 4/4, #5: 4/4, #6: 3/4, #7: 4/4, #8: 4/4, #9: 3/4, #10: 4/4.
Al pasar de Holm sobre 4 a Holm sobre 40, la t de Nadeau–Bengio de #6 y #9 deja de ser significativa (p de Holm = 0,0645).

## 5. Prueba global: Friedman (Iman–Davenport) y Nemenyi

- **Bloques y modelos:** 10 bloques (pliegues externos) y k = 12 modelos (XGBoost, `bstacking` y los 10 candidatos). Rango 1 = mejor AUC.
- **Friedman:** χ² = 49,32, p = 8,3e-07.
- **Iman–Davenport:** F_F = 7,32 con (11, 99) gl, p = 5,1e-09. **Se rechaza que todos los modelos sean equivalentes.**
- **Nemenyi:** q₀,₀₅ = 3,268, CD = 5,27.

| Modelo | Rango medio | Diferencia de rango con XGBoost | ¿> CD? |
|---|---|---|---|
| #2 | 3,70 | 8,30 | Sí |
| #10 | 3,70 | 8,30 | Sí |
| #8 | 4,90 | 7,10 | Sí |
| bstacking | 5,00 | 7,00 | Sí |
| #5 | 5,00 | 7,00 | Sí |
| #7 | 5,30 | 6,70 | Sí |
| #4 | 7,10 | 4,90 | No |
| #6 | 7,10 | 4,90 | No |
| #3 | 7,50 | 4,50 | No |
| #1 | 7,60 | 4,40 | No |
| #9 | 9,10 | 2,90 | No |
| XGBoost | 12,00 | 0,00 | No |

![Diagrama de diferencia crítica](figuras/diagrama_cd.png)

*Figura 1.* Diagrama de diferencia crítica de Nemenyi (α = 0,05). La barra superior mide CD.
- XGBoost queda último en los 10 pliegues (rango 12).
- `bstacking`, #2, #5, #7, #8 y #10 se separan de él por más de CD.
- Ningún candidato se separa de `bstacking`: el diagrama no distingue los derivados entre sí ni de `bstacking`.
- Limitación: los 10 bloques provienen de una validación cruzada repetida y no son independientes, de modo que Friedman–Nemenyi es aproximado y algo liberal.

## 6. Número total de comparaciones

| Familia | Comparaciones | Corrección | Papel |
|---|---|---|---|
| Candidato frente a XGBoost | 10 × 4 = 40 | Holm (40) | Confirmatoria |
| Candidato frente a `bstacking` (ablación) | 10 × 4 = 40 | Holm (4 por candidato) | Informativa |
| Friedman / Iman–Davenport | 1 | – | Global |
| Nemenyi por pares | 66 | Incluida en CD | Global |
| Búsquedas previas del proyecto (`sl`, `sl2`, `sl3`, `bstacking` y los 30 algoritmos individuales) | Ver `vencer_xgb/PROTOCOLO.md` | – | Antecedente |

## 7. Significancia práctica

En el conjunto de prueba (61502 solicitudes, 4965 impagos) se cuentan los impagos que cada modelo ubica en el 10 % y el 20 % de mayor riesgo. Es una política del tipo «rechazar o revisar el tramo más riesgoso».

| Modelo | Impagos en el top 10 % | Δ vs XGB | Impagos en el top 20 % | Δ vs XGB |
|---|---|---|---|---|
| XGBoost | 1902 | +0 | 2848 | +0 |
| bstacking | 1904 | +2 | 2863 | +15 |
| #1 | 1905 | +3 | 2858 | +10 |
| #2 | 1918 | +16 | 2868 | +20 |
| #3 | 1914 | +12 | 2868 | +20 |
| #4 | 1921 | +19 | 2856 | +8 |
| #5 | 1907 | +5 | 2855 | +7 |
| #6 | 1907 | +5 | 2856 | +8 |
| #7 | 1912 | +10 | 2867 | +19 |
| #8 | 1919 | +17 | 2858 | +10 |
| #9 | 1913 | +11 | 2860 | +12 |
| #10 | 1910 | +8 | 2864 | +16 |

- **Mejora práctica:** la ΔAUC de +0,0014 a +0,0018 se traduce en **3 a 19 impagos más** detectados en el 10 % más riesgoso (sobre 1902 que detecta XGBoost), es decir, entre +0,2 % y +1,0 % relativo, o de +0,06 a +0,38 puntos porcentuales de los 4965 impagos.
- **Lectura:** es una mejora real y estable (10 de 10 pliegues, IC BCa lejos de 0), pero **pequeña** en términos de negocio.
- **Frente a `bstacking`:** las diferencias de los derivados son de magnitud similar o menor y no son significativas.

## 8. Discusión honesta y limitaciones

1. **Qué está demostrado.** Con los mismos pliegues, la misma prueba y las mismas semillas, los meta-aprendices sobre la biblioteca de 24 modelos propios superan a XGBoost con significancia.
   - Cumplen ≥ 3 pruebas con Holm sobre 40, IC BCa > 0 y δ de Cliff ≈ 0,28.
   - Cinco de ellos superan además el procedimiento global de Nemenyi.
2. **Qué no está demostrado.** El aporte de la regla de combinación nueva:
   - Ningún candidato supera a `bstacking` (stacking lineal-logístico) con significancia, y varios son significativamente peores en OOF (#1, #3, #6, #7, #9).
   - El Cuadro 1 del PDF exige contrastar la regla contra el stacking lineal y demostrar su aporte con una ablación. Ese contraste es **negativo**.
   - Por lo tanto, la superioridad frente a XGBoost **no puede atribuirse al mecanismo propuesto**.
3. **Equidad del presupuesto (sección 6.2): problema serio.**
   - Los 24 miembros recibieron 20 trials cada uno y cada meta-aprendiz 220 más, frente a 20 de XGBoost.
   - El PDF lo considera **falta grave** si no se iguala.
   - Antes de cualquier afirmación confirmatoria hay que repetir la comparación con presupuesto equivalente: más trials para XGBoost, o una biblioteca limitada.
4. **Protocolo distinto al del Entregable 2.** Se usó una validación cruzada 5×2 más una prueba del 20 %, no la validación anidada con los pliegues y la semilla del Entregable 2 (secciones 5.3 y 6.5).
5. **Benchmarks incompletos.** No se comparó contra la mejor combinación de cada uno de los 7 modelos base, ni contra ≥ 2 métodos del estado del arte (por ejemplo, LightGBM y CatBoost).
6. **Faltan conjuntos adicionales y semillas.** No hay ≥ 3 conjuntos adicionales (punto 4 de la sección 6.4) ni 10 semillas independientes (sección 6.2).
7. **Supuestos.**
   - Friedman–Nemenyi, Wilcoxon y DeLong-OOF tratan como independientes unidades que no lo son del todo: pliegues de una validación cruzada repetida y OOF concatenado.
   - Nadeau–Bengio corrige esa dependencia y es la prueba más conservadora; es justamente la que pierde significancia en #6 y #9 al corregir por 40 comparaciones.
   - Shapiro–Wilk no rechaza la normalidad de ΔAUC en ningún candidato.

**Veredicto (frente a XGBoost, dentro de este protocolo):**
- **Superan con significancia y efecto no despreciable:** #2, #5, #7, #8, #10. Cumplen ≥ 3 pruebas con Holm sobre 40, la prueba global de Nemenyi y δ de Cliff ≥ 0,147.
- **Superan en las pruebas pareadas, pero no en Nemenyi:** #1, #3, #4, #6, #9.
- **Condición R3 completa del PDF:** **no demostrada** (puntos 3 a 6 de esta sección).
