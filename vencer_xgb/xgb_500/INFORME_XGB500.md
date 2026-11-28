# XGBoost con presupuesto equitativo (500 trials)

> **#2, #5 y #7 siguen superando a XGBoost con significancia cuando XGBoost recibe 500 trials de ajuste.**

## 1. Respuesta directa

- **#2 Stacking ponderado por desacuerdo: SUPERA.** ΔAUC media OOF = +0,00270, ΔAUC prueba = +0,00329, 4/4 pruebas significativas (Holm 12), Nemenyi sí, δ de Cliff = 0,42.
- **#5 Stacking que maximiza la AUC (pares): SUPERA.** ΔAUC media OOF = +0,00264, ΔAUC prueba = +0,00340, 4/4 pruebas significativas (Holm 12), Nemenyi sí, δ de Cliff = 0,44.
- **#7 Boosting en el espacio de modelos: SUPERA.** ΔAUC media OOF = +0,00250, ΔAUC prueba = +0,00308, 4/4 pruebas significativas (Holm 12), Nemenyi sí, δ de Cliff = 0,44.

- **XGBoost-500 frente a XGBoost-20:** ΔAUC media OOF = -0,00110, ΔAUC prueba = -0,00167.

> **Lectura honesta.** Darle a XGBoost 25 veces más trials **no lo mejoró: lo empeoró.**
> - En la partición de diseño subió de 0,77953 a 0,78073, pero en la disjunta quedó igual (0,77453 frente a 0,77447).
> - En el protocolo completo bajó -0,00110 en AUC media OOF y -0,00167 en prueba, con significancia en las 4 pruebas.
> - Es **sobreajuste de la búsqueda a la partición de diseño** (64k/16k): con 500 trials, el TPE encuentra configuraciones que ganan en esos 16k de validación por azar y no generalizan.
> - Por eso XGBoost-500 es una referencia **más débil** que XGBoost-20, y superarlo vale menos.
> - La comparación exigente sigue siendo contra el **mejor XGBoost disponible (XGBoost-20)**, y frente a él #2, #5 y #7 ya superaban con significancia (`derivados_bstacking/INFORME_SIGNIFICANCIA_XGB.md`).
> - Conclusión: **más presupuesto no le alcanza a XGBoost para cerrar la brecha.** El mejor XGBoost obtenido con cualquiera de los dos presupuestos queda por debajo de los tres candidatos.

## 2. Ajuste de XGBoost

| | 20 trials (original) | 500 trials (este estudio) |
|---|---|---|
| Mejor AUC en diseño (64k/16k, semilla 11) | 0,77953 (trial 19 de 20) | 0,78073 (trial 249 de 500) |
| AUC en la partición disjunta (semilla 12) | 0,77453 | 0,77447 |
| Rondas (mejor iteración; protocolo = × 1,2) | 1873 | 2302 |
| AUC media OOF (10 pliegues) | 0,79004 | 0,78894 |
| AUC de prueba (20 %) | 0,79296 | 0,79129 |

Hiperparámetros de XGBoost-500: eta = 0,0111, max_depth = 4, min_child_weight = 17,64, subsample = 0,7779, colsample_bytree = 0,2857, reg_lambda = 11,16, reg_alpha = 0,0122, gamma = 0,07232, scale_pos_weight = 4,54.

Ganancia del ajuste: diseño +0,00120, disjunta -0,00005, AUC media OOF -0,00110, prueba -0,00167.

Tiempo de búsqueda: 2,8 h de GPU (RTX 3050) para los 500 trials.

![Curva de ajuste](curva_ajuste.png)

*Figura 1.* Mejor AUC acumulada en la partición de diseño frente al número de trial (escala log). Los puntos rojos son los 20 trials del estudio original, tomados del log; el estudio nuevo los reproduce, porque usa el mismo sampler TPE con semilla 0 y la misma función objetivo. Las líneas marcan los trials 20 y 500.

**Extensión informativa a 620 trials** (el presupuesto real de cada candidato; ver la sección 7): mejor AUC de diseño 0,78073 (trial 249), disjunta 0,77447. Es la misma configuración que con 500, así que el protocolo no se repite.

## 3. Tabla resumen

Media ± desviación de la AUC sobre los 10 pliegues externos (5×2). IC BCa al 95 % de ΔAUC en prueba (candidato − XGBoost-500, 2000 réplicas). Trials: presupuesto total de ajuste. Tiempos en segundos. Para los candidatos se cuenta el meta-aprendiz (11 ajustes); el entrenamiento de los 24 miembros se hizo antes, en el protocolo de cada familia. Para XGBoost, entrenamiento + inferencia de los 10 pliegues.

| Modelo | AUC (media ± desv.) | AUC prueba | ΔAUC prueba vs XGB-500 [IC BCa 95 %] | Trials | Entrenamiento (s) | Inferencia (s) |
|---|---|---|---|---|---|---|
| XGBoost-20 | 0,79004 ± 0,00398 | 0,79296 | +0,00167 [+0,00125; +0,00211] | 20 | n/d | n/d |
| XGBoost-500 | 0,78894 ± 0,00405 | 0,79129 | – | 500 | 613 (con inferencia) | incl. |
| bstacking | 0,79161 ± 0,00421 | 0,79455 | +0,00326 [+0,00241; +0,00410] | 400 (miembros) | n/d | n/d |
| #2 Stacking ponderado por desacuerdo | 0,79164 ± 0,00432 | 0,79459 | +0,00329 [+0,00243; +0,00417] | 620 (400 + 220) | 4,5 | 0,24 |
| #5 Stacking que maximiza la AUC (pares) | 0,79158 ± 0,00423 | 0,79469 | +0,00340 [+0,00255; +0,00428] | 620 (400 + 220) | 3,2 | 0,14 |
| #7 Boosting en el espacio de modelos | 0,79144 ± 0,00413 | 0,79438 | +0,00308 [+0,00232; +0,00386] | 620 (400 + 220) | 59,5 | 0,13 |

## 4. Tabla de pruebas (candidato frente a XGBoost-500)

Supuestos:
- **S1, DeLong OOF:** normalidad asintótica y pareo por fila; el OOF concatena 5 modelos.
- **S2, DeLong en prueba:** filas independientes y pareadas; el conjunto de prueba no se usó para ajustar.
- **S3, Nadeau–Bengio:** normalidad de ΔAUC (Shapiro–Wilk) y corrección por la dependencia entre pliegues.
- **S4, Wilcoxon:** simetría de ΔAUC; no corrige la dependencia entre pliegues.

| Cand. | Prueba | H0 | Supuestos | Estadístico | p crudo | p Holm (12) | p Holm (52) | δ Cliff / d Cohen | Conclusión |
|---|---|---|---|---|---|---|---|---|---|
| #2 | DeLong (OOF, rep. 0) | AUC_cand = AUC_ref sobre las mismas filas OOF | S1 | z = 9,110 | 8,3e-20 | 9,9e-19 | 4,3e-18 | 0,42 / 4,47 | Rechaza H0 a favor del candidato |
| #2 | DeLong (prueba 20 %) | AUC_cand = AUC_ref sobre el mismo conjunto de prueba | S2 | z = 7,449 | 9,4e-14 | 6,6e-13 | 4,4e-12 | 0,42 / 4,47 | Rechaza H0 a favor del candidato |
| #2 | t corregida de Nadeau–Bengio (10 pliegues) | E[ΔAUC por pliegue] = 0 (varianza corregida, ratio 0,25) | S3; Shapiro–Wilk W = 0,992, p = 0,999 | t = 7,549 | 3,5e-05 | 0,0002 | 0,0009 | 0,42 / 4,47 | Rechaza H0 a favor del candidato |
| #2 | Wilcoxon pareado (10 pliegues) | ΔAUC por pliegue simétrica alrededor de 0 | S4; asimetría = -0,11 | W = 0 | 0,0020 | 0,0059 | 0,0449 | 0,42 / 4,47 | Rechaza H0 a favor del candidato |
| #5 | DeLong (OOF, rep. 0) | AUC_cand = AUC_ref sobre las mismas filas OOF | S1 | z = 8,919 | 4,7e-19 | 5,2e-18 | 2,4e-17 | 0,44 / 5,08 | Rechaza H0 a favor del candidato |
| #5 | DeLong (prueba 20 %) | AUC_cand = AUC_ref sobre el mismo conjunto de prueba | S2 | z = 7,653 | 2,0e-14 | 1,6e-13 | 9,4e-13 | 0,44 / 5,08 | Rechaza H0 a favor del candidato |
| #5 | t corregida de Nadeau–Bengio (10 pliegues) | E[ΔAUC por pliegue] = 0 (varianza corregida, ratio 0,25) | S3; Shapiro–Wilk W = 0,883, p = 0,142 | t = 8,593 | 1,2e-05 | 7,5e-05 | 0,0004 | 0,44 / 5,08 | Rechaza H0 a favor del candidato |
| #5 | Wilcoxon pareado (10 pliegues) | ΔAUC por pliegue simétrica alrededor de 0 | S4; asimetría = +0,62 | W = 0 | 0,0020 | 0,0059 | 0,0449 | 0,44 / 5,08 | Rechaza H0 a favor del candidato |
| #7 | DeLong (OOF, rep. 0) | AUC_cand = AUC_ref sobre las mismas filas OOF | S1 | z = 8,424 | 3,6e-17 | 3,6e-16 | 1,8e-15 | 0,44 / 3,61 | Rechaza H0 a favor del candidato |
| #7 | DeLong (prueba 20 %) | AUC_cand = AUC_ref sobre el mismo conjunto de prueba | S2 | z = 7,769 | 7,9e-15 | 7,1e-14 | 3,9e-13 | 0,44 / 3,61 | Rechaza H0 a favor del candidato |
| #7 | t corregida de Nadeau–Bengio (10 pliegues) | E[ΔAUC por pliegue] = 0 (varianza corregida, ratio 0,25) | S3; Shapiro–Wilk W = 0,934, p = 0,485 | t = 6,098 | 0,0002 | 0,0007 | 0,0043 | 0,44 / 3,61 | Rechaza H0 a favor del candidato |
| #7 | Wilcoxon pareado (10 pliegues) | ΔAUC por pliegue simétrica alrededor de 0 | S4; asimetría = -0,06 | W = 0 | 0,0020 | 0,0059 | 0,0449 | 0,44 / 3,61 | Rechaza H0 a favor del candidato |

Comparaciones informativas (Holm sobre sus 4 pruebas, sin entrar en la familia confirmatoria):

| Comparación | ΔAUC media OOF | ΔAUC prueba | p Holm (DeLong OOF, DeLong prueba, NB, Wilcoxon) | δ Cliff |
|---|---|---|---|---|
| XGBoost-500 vs XGBoost-20 | -0,00110 | -0,00167 | 1,4e-07, 3,1e-14, 0,0004, 0,0020 | -0,26 |
| bstacking vs XGBoost-500 | +0,00267 | +0,00326 | 1,2e-20, 1,2e-13, 3,9e-05, 0,0020 | 0,44 |

## 5. Prueba global: Friedman (Iman–Davenport) y Nemenyi

- **Universo y bloques:** 10 bloques (pliegues) y k = 6 modelos.
- **Friedman:** χ² = 36,00, p = 9,5e-07.
- **Iman–Davenport:** F_F = 23,14, p = 2,0e-11.
- **Nemenyi:** CD = 2,38.

| Modelo | Rango medio | ¿Separado de XGBoost-500 (> CD)? |
|---|---|---|
| #2 | 2,30 | Sí |
| bstacking | 2,40 | Sí |
| #5 | 2,60 | Sí |
| #7 | 2,70 | Sí |
| XGBoost-20 | 5,00 | No |
| XGBoost-500 | 6,00 | No |

![Diagrama de diferencia crítica](diagrama_cd_xgb500.png)

*Figura 2.* Diagrama de diferencia crítica de Nemenyi (α = 0,05). Los pliegues de una validación cruzada repetida no son independientes, así que la prueba es aproximada.

### Significancia práctica (impagos detectados en el 10 % y el 20 % de mayor riesgo, prueba)

| Modelo | Top 10 % | Δ vs XGB-500 | Top 20 % | Δ vs XGB-500 |
|---|---|---|---|---|
| XGBoost-20 | 1902 | +4 | 2848 | +12 |
| XGBoost-500 | 1898 | +0 | 2836 | +0 |
| bstacking | 1904 | +6 | 2863 | +27 |
| #2 | 1918 | +20 | 2868 | +32 |
| #5 | 1907 | +9 | 2855 | +19 |
| #7 | 1912 | +14 | 2867 | +31 |

## 6. Veredicto por candidato

Criterio, el mismo del informe anterior:
- AUC media OOF y AUC de prueba mayores que las de XGBoost-500;
- ≥ 3 de 4 pruebas con p de Holm (12) < 0,05 a favor;
- Nemenyi lo separa de XGBoost-500;
- δ de Cliff ≥ 0,147.

| Candidato | Veredicto | Pruebas significativas a favor (Holm 12 / Holm 52) | Nemenyi | Razón |
|---|---|---|---|---|
| #2 Stacking ponderado por desacuerdo | **SUPERA** | 4/4 / 4/4 | Sí | Cumple los cuatro puntos |
| #5 Stacking que maximiza la AUC (pares) | **SUPERA** | 4/4 / 4/4 | Sí | Cumple los cuatro puntos |
| #7 Boosting en el espacio de modelos | **SUPERA** | 4/4 / 4/4 | Sí | Cumple los cuatro puntos |

## 7. Desviaciones y aclaraciones

1. **El estudio original no se guardó.**
   - Del ajuste original de 20 trials solo queda el log, con AUC e iteraciones pero sin parámetros por trial. No había SQLite que continuar.
   - Se creó un estudio nuevo (`optuna_xgb500.db`) con el mismo sampler (TPE, semilla 0), el mismo espacio y la misma función objetivo (`ajuste_xgb.entrenar` y `ajuste_xgb.espacio`, importadas sin cambios), y se corrieron 500 trials.
   - Los primeros 20 trials reproducen los del log: 20 de 20 coinciden en la AUC (5 decimales). La GPU no es determinista, así que algún trial puede diferir en la última cifra y desviar el camino del TPE a partir de ahí.
2. **El presupuesto real de los candidatos es 620, no 500.**
   - Los 24 miembros provienen de 20 familias ajustadas con 20 trials cada una: 400. Las 4 réplicas por semilla (`newton_s1/s2`, `hojas_lineales_s1/s2`) reutilizan hiperparámetros.
   - Cada meta-aprendiz usó 220 trials (11 búsquedas × 20).
   - La tarea fija 500 para XGBoost y ese es el análisis principal. Como 500 < 620, se extendió el mismo estudio a 620 como análisis informativo.
3. **Diferencia de referencias (0,78973 frente a 0,79004).** No es una discrepancia, son dos resúmenes de las mismas predicciones (`resultados/pred_xgb.npz`):
   - 0,78973 = AUC OOF agregada de la repetición 0 (las 246 005 filas juntas). La usan `PROTOCOLO.md` y `pruebas.py`.
   - 0,79004 = media de las 10 AUC por pliegue. La usa el informe.
   - La media por pliegue es mayor porque al juntar pliegues se mezclan márgenes de 5 modelos en escalas algo distintas. No influyen pliegues, semillas ni la GPU.
   - La prueba (0,79296) es la misma en los dos casos.
4. **Tiempos.** Para XGBoost, `protocolo.correr_xgb` entrena y predice en una sola llamada, así que se reporta entrenamiento + inferencia juntos.
5. **Pendiente para R3 completo** (sin cambios respecto del informe anterior):
   - pliegues del Entregable 2;
   - los 7 modelos base, LightGBM y CatBoost;
   - 3 conjuntos adicionales y 10 semillas;
   - superioridad frente a `bstacking`.
