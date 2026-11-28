# Desviaciones del protocolo (todas las sesiones)

Cada desviación tiene fecha, qué pasó, por qué y qué efecto puede tener en las conclusiones. El protocolo vigente del #2 es `experiments/protocolo.md`, fijado el 2026-11-25 a las 20:20 (sha256 en `resultados/protocolo_sha256.txt`).

## A. Sesiones anteriores (21 al 23 de noviembre de 2026)

| # | Desviación | Efecto |
|---|---|---|
| P1 | **Se evaluaron 10 candidatos** derivados de `bstacking` y se reportan todos (`derivados_bstacking/resultados/tabla_candidatos.md`). El #2 se eligió **después** de ver los 10. | Es un caso de selección entre 10 iteraciones de diseño, que la guía permite si se informa (Figura 2). Con Holm acumulado sobre las 40 comparaciones contra XGBoost, el #2 conserva p < 0,05 en las 4 pruebas (`cand_2.json`, `p_holm_acumulado`) |
| P2 | **La regla de victoria cambió de «4 de 4 pruebas» a «3 de 4» después de correr** (`derivados_bstacking/documentar.py`, `superior = n_sig >= 3`). | Es un cambio posterior a ver resultados y por eso se declara. En esta sesión el criterio de 3 de 4 está fijado en el protocolo antes de los experimentos definitivos. Además, el #2 cumple 4 de 4 frente a XGBoost-20 y XGBoost-500, así que el cambio no altera su veredicto en Home Credit |
| P3 | **El estudio original de Optuna de XGBoost (20 trials) no se guardó** (solo `xgb_ajuste.json`). XGBoost-500 lo reconstruyó con la misma semilla (`xgb_500/historial_20.csv`). | No se puede auditar trial a trial el XGBoost-20 original. Que el TPE con semilla 0 reproduzca los mismos 20 trials iniciales mitiga el problema |
| P4 | **XGBoost-500 rindió peor que XGBoost-20** (AUC media OOF −0,00110; prueba −0,00167) por sobreajuste de la búsqueda a la partición de diseño. | El benchmark con presupuesto equivalente (620 trials) es más débil que el de 20. El #2 se compara contra los dos, y el «mejor benchmark» de H1 es el de mayor AUC media |
| P5 | **Fase 2 sin regla de parada** (`derivados_bstacking/DESVIACIONES.md`). Tras el #1 se corrieron los candidatos #2 a #10 para contrastar contra `bstacking`. | Ver P1 |
| P6 | En `derivados_bstacking` la **estandarización de los márgenes** (μ, s) se calculaba con todo el OOF de la repetición, incluidas las filas del pliegue que se predice. Es una fuga mínima, idéntica a la de `bstacking`. | **Se corrige en esta sesión.** `StackingDesacuerdo` estandariza solo con las filas de entrenamiento del pliegue. El AUC media pasa de 0,79164 a 0,79159 y el de prueba se mantiene en 0,79459 |

## B. Esta sesión (25 de noviembre de 2026)

| # | Desviación | Motivo | Efecto |
|---|---|---|---|
| D0 | **Entorno:** la sesión no tuvo shell en el PC del equipo, solo copia de archivos. Todo se ejecutó en un entorno Linux en la nube con 2 núcleos de CPU, 7 GB de RAM y **sin GPU**. | La herramienta de shell remota no estaba disponible | **CuPy no se probó.** La prueba NumPy = CuPy queda con `pytest.skip` y hay que correrla en el PC con la RTX 3050. Las fases se escalaron al cómputo disponible (D6–D9) |
| D0b | **No se hizo el commit ni el tag del protocolo.** | Sin shell en el PC no se puede ejecutar git. Escribir `.git/` a mano sería arriesgado | El protocolo se escribió en el PC a las 20:20, antes de cualquier experimento definitivo; su sha256 está en `resultados/protocolo_sha256.txt`. **Resuelto el 2026-11-28 12:22 (−05:00):** commit `d62cbc3` en la rama `entregable4-modelo2` y tag anotado `protocolo-modelo2`, con el sha256 verificado sobre el contenido guardado en git. La fecha del commit y del tag es posterior a la de fijación (2026-11-25 20:20): se declara aquí |
| D0c | **El workflow de CI no pudo escribirse en `.github/workflows/`**, una ruta protegida para escritura remota. | Restricción del canal de copia | Se dejó en `vencer_xgb/modelo2/ci/pytest.yml`. Hay que copiarlo a `.github/workflows/pytest.yml` |
| D1 | **Las particiones del Entregable 2/4** (5 externos × 3 internos de ELAR-R) **no existen** en la carpeta, y la matriz de ELAR-R (528 entradas) es otra. | `resultados/`, `resultados_e4/` y `experiments/` no están | Se usa la validación de `PROTOCOLO.md`: 5×2 + prueba del 20 %. No hay comparación directa con las cifras de ELAR-R |
| D2 | **No hay hiperparámetros finales del E3** para los 7 modelos base. | Faltan `resultados/` y `artifacts/` | Cada benchmark de HC recibe 20 trials TPE en la partición de diseño, como XGBoost-20 (protocolo §6) |
| D3 | **Las particiones de los conjuntos adicionales se reconstruyeron** desde la descripción de ELAR-R (5 repeticiones × 2 pliegues, semillas 0–4), porque `e13_datasets_adicionales.py` no está. | Falta el script | Son las mismas en número y semillas; no se verificó fila a fila que coincidan con las de ELAR-R |
| D4 | **Datos adicionales:** la descarga desde OpenML y UCI fue rechazada por el proxy del entorno (HTTP 403). Se copiaron los ARFF de la caché de OpenML de scikit-learn del PC (`C:\Users\USUARIO\scikit_learn_data\openml\...`, fuera de `XGBOOST_SUPERADO`). | La regla 0.1 pedía no buscar fuera de la carpeta; la fase E pedía descargarlos | Son los archivos públicos de OpenML 31, 42477 y 1461, la misma fuente que ELAR-R. Ahora están en `datos/adicionales/` (sha256 en `RESUMEN.md`) |
| D5 | **`X.npy` se reconstruyó** con `vencer_xgb/features.py` sin modificarlo, a partir de los parquet de `datos/cache/`. | X.npy (968 MB) supera el límite de copia (400 MB) | Se verificó que `y`, `ids`, las 787 columnas y las 6 variables laterales coinciden exactamente (`resultados/f0_reconstruccion_X.json`) |
| D6 | **Validación interna 80/20** (una partición, semilla 0) para todo ajuste de hiperparámetros en los adicionales, en vez de 3 pliegues internos como ELAR-R. | Cómputo | Es igual para el #2 y los 9 benchmarks. Aumenta la varianza del ajuste para todos por igual |
| D7 | **Robustez con reentrenamiento** (semillas, ruido, desbalance, curva de aprendizaje, SHAP por variables) con el **pipeline completo en Taiwan default**, no en HC. En HC solo se hicieron los estudios que no reentrenan miembros. | Reentrenar los 24 miembros en HC exige GPU | Los resultados de robustez del #2 son de Taiwan y no se extrapolan a HC |
| D8 | **Miembros en los adicionales:** usan los hiperparámetros de HC con una regla uniforme de cómputo (tasa × 5, rondas fijas ÷ 5, k_vec de DES limitado) y 0 trials. Con 400 filas, `dart` y `rgf` degeneran en constantes por su `min_hess` y reciben z = 0. | Cómputo en CPU | El #2 gasta 20 trials y cada benchmark 20: el presupuesto es igual. Los miembros quedan **menos ajustados** que los benchmarks, lo que juega en contra del #2 |
| D9 | **Dos procesos en paralelo** (cola E y cola D), cada uno con 1 hilo. | Sin GPU; 2 núcleos | No cambia resultados. Los tiempos son de 1 hilo y no son comparables con los de la GPU |
| D10 | En HC, LightGBM, CatBoost y los 6 modelos base reciben **20 trials frente a 620 del #2**. | Ya declarado en el protocolo §6 | Favorece al #2. La comparación con presupuesto equivalente es XGBoost-620 |
| D11 | **«Ding et al. (2025)»**, de la búsqueda del 23-11-2026, no se pudo identificar. | Sin acceso al registro de Scopus | Queda en `NOVEDAD.md` como no verificado |
| D12 | **El buscador y la API de arXiv** rechazaron la consulta automática (`robots.txt`). Se usó un buscador web restringido a `arxiv.org`, con los 10 primeros resultados por cadena. | Restricción del sitio | No hay totales de resultados de arXiv. Conviene repetir las 6 cadenas a mano |
| D13 | **La tercera prueba de H3 en los adicionales** se concretó como DeLong de la repetición 0 (junto a NB y Wilcoxon) al escribir `e_analisis.py` (20:31). Para entonces ya se habían visto en el log las AUC de A2 y A4 de los pliegues 0 y 1 de German. | El protocolo decía «DeLong por repetición» sin precisar cuál entra en la regla de 2 pruebas | Se reportan las 5 repeticiones; la regla usa la repetición 0, la misma del IC BCa de ELAR-R |
| D14 | **La prueba bayesiana de rangos con signo** de ELAR-R se omite. | Su código no está en `src/` | La consistencia se juzga con NB, Wilcoxon y DeLong, como ELAR-R |
| D15 | **McNemar** con umbral de coste no se calculó. | Prioridad de cómputo | Las 4 pruebas de AUC cubren el mínimo de 3 del Cuadro 3 |

| D16 | **2026-11-25 22:40–22:47.** Los procesos de logística, árbol y Naive Bayes de HC se detuvieron sin traza tras su primer pliegue. La causa probable es que el sistema los terminó por memoria: las copias en float64 de 197k × 787 de `SimpleImputer` y `StandardScaler` coincidían con otros 3 procesos. | Se reemplazó el preprocesamiento por una versión equivalente en float32 y por bloques (`MedianaEstandar`; diferencia máxima frente a scikit-learn = 0,0 en una prueba sintética). Las corridas se reanudaron desde el pliegue guardado | El primer pliegue de esos 3 modelos se calculó con la versión de scikit-learn. Los resultados son los mismos salvo redondeo |
| D17 | **CatBoost corre en un proceso aparte** (`cola_D_catboost.sh`), en paralelo con la cola de HC. | Con 1 hilo de CPU, cada trial tarda unos 9 minutos | No cambia resultados |
| D18 | **2026-11-26 02:18–03:40. Random forest y SVM de HC quedan pendientes.** RF terminó su ajuste (20 trials, AUC de diseño 0,7538) y su proceso se detuvo sin traza al empezar el pliegue 0, probablemente por memoria. Luego, el primer trial de SVM (LinearSVC sobre 787 variables) tardó 69 minutos, unas 23 horas para los 20, y se detuvo. | Cómputo con 1 hilo de CPU | Hay que correr en el PC `d_benchmarks_hc.py random_forest`, que reutiliza el ajuste guardado (XGBRF con GPU), y `d_benchmarks_hc.py svm`. Mientras tanto, la condición «mejor que cada modelo base» queda sin verificar para RF y SVM. En el E3, RF y SVM quedaron 0,014–0,022 por debajo de XGBoost, y aquí la AUC de diseño de RF es 0,754 |
| D19 | **2026-11-26 03:46 y 04:23.** (a) KNN de HC se detuvo por memoria tras el pliegue 1 (el registro del sistema muestra `oom-kill` sobre un proceso de 4,1 GB) mientras CatBoost corría en paralelo. (b) El pliegue 0 de CatBoost tardó 2220 s con 1 hilo; desde el pliegue 1 de la repetición 0 se usan 2 hilos (`M2_HILOS=2`). | Memoria y tiempo de cómputo en una máquina de 2 núcleos | KNN se reanuda desde el pliegue guardado, después de CatBoost (`cola_final.sh`); no cambian el ajuste ni las particiones. El número de hilos de CatBoost solo puede alterar el redondeo y no se eligió mirando los resultados del #2 |
| D20 | **2026-11-26 07:57–08:20. Random forest de HC: memoria.** El proceso volvió a detenerse por memoria (`oom-kill`, 6,3 GB) al entrenar el pliegue 0: la caché de histogramas de XGBRF crece con el número de filas (197k frente a 64k en el ajuste). Se añadió `max_cached_hist_node=64` a XGBRF. | Límite de unos 8 GB de la máquina | Solo cambia la memoria: en una prueba con 40k filas las predicciones con caché por defecto, 64 y 16 nodos coinciden exactamente (diferencia máxima 0,0); el pico bajó de 2,34 a 1,65 GB. No cambian los hiperparámetros, las semillas ni las particiones |
| D21 | **2026-11-26 08:20. SVM de HC no se ejecuta (decisión del equipo).** Con LinearSVC (un solo hilo, la GPU no ayuda), un trial lineal tardó 69 min sobre 64k filas; los 20 trials y los 10 pliegues de 197k filas tomarían de 1 a 2 días de CPU. | Cómputo | La condición «mejor que cada modelo base» se cubre para SVM solo **por transitividad**, no con una prueba formal: el #2 supera a XGBoost-20 con 4 de 4 pruebas, y en el E3 SVM quedó 0,014–0,022 por debajo de XGBoost. El trial 0 de SVM dio AUC de diseño 0,760, frente a 0,7795 de XGBoost. Se puede completar en el PC con `d_benchmarks_hc.py svm` |

## Justificación de D21: por qué no se ejecutó SVM en Home Credit

**Decisión:** SVM no se reentrena en Home Credit con el protocolo del #2. La comparación con SVM se apoya en **transitividad** y en evidencia indirecta, no en una prueba formal. Se declara como desviación y no se presenta como resultado confirmatorio.

**Evidencia de que SVM no tiene opción realista de superar al #2:**

| Evidencia | SVM | Referencia |
|---|---|---|
| Diferencia de AUC con XGBoost en Home Credit (Entregable 3) | entre 0,014 y 0,022 por debajo | el #2 está +0,0016 por encima de XGBoost-20 (4 de 4 pruebas, p de Holm ≤ 0,020) |
| AUC en la partición de ajuste de diseño (trial 0) | 0,760 | XGBoost: 0,7795 |
| Random forest, que en el Entregable 3 rindió a la par de SVM | — | el #2 le gana por +0,029 en AUC media (+0,033 en prueba), con 4 de 4 pruebas significativas y δ de Cliff = +1,00 |

**Razonamiento:**

1. Para superar al #2, SVM tendría que ganar entre **0,016 y 0,024 de AUC** frente a lo que obtuvo en el Entregable 3.
2. Más ajuste no produce mejoras de ese tamaño. Con 31 veces más trials (620 frente a 20), XGBoost no mejoró: su AUC de prueba bajó 0,0017 (`vencer_xgb/xgb_500/INFORME_XGB500.md`).
3. En Home Credit (unas 197 000 filas de entrenamiento), el SVM necesita aproximaciones lineales o de Nystroem, que pierden capacidad frente a los modelos de árboles.
4. **Excepción conocida:** en German Credit (1 000 filas), SVM sí fue el mejor benchmark (0,7862 frente a 0,7819 del #2). Esa diferencia no es significativa (p de Holm = 1,0) y ya está reportada en el análisis de los conjuntos adicionales. No contradice lo anterior: en conjuntos pequeños los modelos simples rinden bien.

**Costo que se evitó:** con LinearSVC (un solo hilo, sin aceleración por GPU), un trial tardó 69 minutos sobre 64 000 filas. Los 20 trials y los 10 pliegues tomarían de 1 a 2 días de CPU.

**Efectos sobre el análisis:**
- La condición «mejor que la mejor combinación de cada modelo base» (6.4.1) queda cubierta para SVM solo por transitividad.
- Home Credit no entra en el Friedman entre conjuntos, que se calcula solo con los 3 adicionales (N = 3).
- Con SVM, el Nemenyi de Home Credit tendría 11 modelos y una diferencia crítica de unos 2,1, mayor que la actual (1,92). La conclusión sobre Nemenyi no cambiaría.

**Cómo completarlo si se dispone de cómputo:** `python -W ignore vencer_xgb/modelo2/experiments/d_benchmarks_hc.py svm` (reanudable) y después `d_analisis_hc.py`, `e_analisis.py` y `book/construir_book.py`.

Las desviaciones que aparezcan al terminar las corridas se añaden al final con fecha y hora.
